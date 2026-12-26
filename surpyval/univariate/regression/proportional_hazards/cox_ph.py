# This code was created for and sponsored by Cartiga (www.cartiga.com).
# Cartiga makes no representations or warranties in connection with the code
# and waives any and all liability in connection therewith. Your use of the
# code constitutes acceptance of these terms.

# Copyright 2022 Cartiga LLC

from __future__ import annotations

import warnings
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from copy import copy
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
from numpy.linalg import inv
from scipy.optimize import OptimizeResult, minimize, root
from scipy.stats import norm

from surpyval.utils.linalg import finite_pinv

if TYPE_CHECKING:
    import pandas as pd

from surpyval.univariate.information_criteria import ic_sample_size
from surpyval.univariate.nonparametric import (
    FlemingHarrington,
    KaplanMeier,
    NelsonAalen,
    Turnbull,
)
from surpyval.univariate.parametric.fitters import is_local_minimum
from surpyval.univariate.regression._aliasing import dataframe_covariates
from surpyval.univariate.regression._penalty_argument import (
    penalised_entry,
    penalty_argument,
    penalty_from_df,
)
from surpyval.utils import (
    check_covariate_rows,
    finite_covariate_mask,
    validate_coxph,
    validate_coxph_df_inputs,
)
from surpyval.utils.covariates import coefficient_floor
from surpyval.utils.fitter_repr import FitterRepr
from surpyval.utils.maximum_proof import (
    PROVEN_WITHIN,
    SIZES,
    ceiling,
    inverse_root,
    log_sum_exp_shortfall,
)
from surpyval.utils.no_maximum import reached, warn_no_maximum, warn_unverified
from surpyval.utils.pickling import Rebuilt
from surpyval.utils.surpyval_data import accepts_surpyval_data
from surpyval.utils.units import takes_unit
from surpyval.utils.validation import check_option
from surpyval.utils.warnings import caller_stacklevel
from surpyval.utils.ways_out import refuses_other_letters

from .._aliasing import (
    Rows,
    aliased_columns,
    constant_columns,
    covariate_columns,
    expand,
    warn_aliased,
)
from .._fit_skeleton import covariate_center
from ..semi_parametric_regression_model import SemiParametricRegressionModel
from ..tvc_fit import fit_tvc_df
from .cox_firth import FIRTH_ADVICE

# at_risk_beta_Z, cox_at_risk_mask, efron_jac, efron_log_denominator and
# not_yet_entered are re-exported: they were defined here.
from .cox_likelihood import (  # noqa: F401
    _DIRECT_ETA,
    _KEPT,
    CoxLikelihoodMixin,
    _combine_generators,
    at_risk_beta_Z,
    baseline_at_origin,
    baselines_at_origin,
    combined_generators,
    cox_at_risk_mask,
    efron_jac,
    efron_log_denominator,
    log_baseline_sums,
    newton_raphson,
    not_yet_entered,
    slope_errors,
    strata_labels,
)
from .cox_separation import (
    FAR,
    LEAVE_OUT,
    information_collapsed,
    newton_converged,
    refuse_if_separated,
    refused_as,
    runoff_direction,
)
from .tvc import handle_tvc, handle_tvc_timeline

nonparametric_dists = {
    "Nelson-Aalen": NelsonAalen,
    "Kaplan-Meier": KaplanMeier,
    "Fleming-Harrington": FlemingHarrington,
    "Turnbull": Turnbull,
}


#: Why a Cox fit aliases a column, for its warning (shared with the
#: weighted fit).
ALIASED_HOW = (
    "the partial likelihood does not depend on them, as they do "
    "not vary within the risk sets at the event times beyond a "
    "combination of the other columns (a constant column -- a Cox "
    "model has no intercept --, one constant within each stratum, "
    "or a linear combination of the others, as the columns of "
    "every level of a factor are)"
)


def _baseline_method(tie_method: str) -> str:
    """The baseline-hazard estimator that goes with a tie method: Efron's
    tie correction for an Efron fit, Breslow's otherwise."""
    return "efron" if str(tie_method).lower() == "efron" else "breslow"


def _sub(a: npt.ArrayLike | None, mask: npt.NDArray) -> npt.NDArray | None:
    """Index ``a`` by ``mask``, passing ``None`` through unchanged."""
    if a is None:
        return None
    return np.asarray(a)[mask]


def _cox_aliased(
    info: npt.NDArray,
    Z: npt.NDArray,
    n: npt.NDArray,
    n_events: float,
    strata: npt.NDArray | None = None,
) -> npt.NDArray:
    """The columns whose coefficients the partial likelihood cannot
    determine (#409, #476), to be aliased (see
    :mod:`surpyval.univariate.regression._aliasing`).

    ``info`` is the information at ``beta = 0``: the sum over the event
    times of the risk sets' covariate covariance. A direction with no
    information is one in which the covariates do not vary within any
    risk set at an event time, and then the partial likelihood does not
    depend on it at all: a constant column (a Cox model has no
    intercept), one constant within each stratum, collinear columns
    (every level of a factor coded, with no intercept), or every unit at
    risk failing at once. Fitted anyway, a coefficient ran off to 5.5e14
    and every prediction was nan, with a misleading "monotone likelihood"
    warning. ``Z`` are the covariates with counts ``n`` (a column's
    spread over the data is what its information is judged against), and
    ``strata`` the stratum labels; with no event nothing is checked.
    """
    info = np.atleast_2d(np.asarray(info, dtype=float))
    p = info.shape[0]
    if not n_events > 0 or p == 0:
        return np.array([], dtype=int)
    Z = np.asarray(Z, dtype=float)
    n = np.asarray(n, dtype=float).reshape(-1)
    Zc = Z - covariate_center(Z, n)
    spread = n_events * (n @ Zc**2) / n.sum()
    # A column whose information, against its spread, is rounding is
    # flat (constant within every risk set). Judged only against the
    # largest eigenvalue, itself small or rounding, it was kept in one
    # row order and aliased in another, and the fit "verified" or not
    # with it (#728).
    with np.errstate(divide="ignore", invalid="ignore"):
        relative = np.diag(info) / spread
    flat = ~(relative > max(p, Z.shape[0]) * np.finfo(float).eps)
    return aliased_columns(
        info, Rows(Z, strata), constant_columns(Z, strata) | flat, spread
    )


def _solve_beta_and_p_values(
    neg_ll: Callable,
    jac: Callable,
    beta_init: npt.NDArray,
    tol: float,
    Z: npt.NDArray,
    n: npt.NDArray,
    n_events: float,
    strata: npt.NDArray | None = None,
    risk_sets: tuple | None = None,
    ways: str = "",
) -> tuple[Any, npt.NDArray, npt.NDArray, npt.NDArray, npt.NDArray]:
    """Maximise the partial likelihood by Newton-Raphson
    (:func:`newton_raphson`; the score's root-finder, then BFGS, if that
    fails) and compute Wald p-values from the observed information;
    shared by ``fit`` and ``_fit_stratified`` so the most-patched block
    in this file exists exactly once. The covariates ``Z``, counts ``n``,
    weighted number of events and stratum labels are for the aliasing
    check (:func:`_cox_aliased`), and with ``risk_sets``, the rows'
    ``(x, c, tl, tie_method)``, for the test of a run-off along a
    combination of the coefficients (:func:`runoff_direction`, #728).
    Data proven to have no finite maximum are refused
    (:func:`refuse_if_separated`), with the ``ways`` out.

    Returns ``(res, p_values, se, aliased, covariance)``: ``res.x`` has 0
    at the aliased columns (the coefficients the predictions use), and
    their p-values, standard errors ``se`` and rows and columns of the
    ``covariance`` (the inverse of the observed information, #613) are
    nan. ``res.maximum`` is what
    the search reached, for the model's ``maximum``: ``"no finite
    maximum"`` where the partial likelihood is monotone (and the caller
    wants such data fitted, or it is only a suspicion), else
    ``"verified"`` where the score is zero and the information positive
    definite (``is_local_minimum``, per event), and otherwise
    ``"unverified"``, which is said."""
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        score_at_start, info_at_start = jac(beta_init)
    p = len(np.atleast_1d(beta_init))
    aliased = _cox_aliased(info_at_start, Z, n, n_events, strata)
    kept = np.setdiff1d(np.arange(p), aliased)
    if aliased.size:
        warn_aliased(aliased, ALIASED_HOW)
        full_neg_ll, full_jac = neg_ll, jac

        def embed(b: npt.NDArray) -> npt.NDArray:
            out = np.zeros(p)
            out[kept] = b
            return out

        def neg_ll(b: npt.NDArray) -> float:
            return full_neg_ll(embed(b))

        def jac(b: npt.NDArray) -> tuple:
            score, hess = full_jac(embed(b))
            score = np.atleast_1d(score)
            hess = np.atleast_2d(hess)
            return score[kept], hess[np.ix_(kept, kept)]

        info_at_start = np.atleast_2d(info_at_start)[np.ix_(kept, kept)]
        score_at_start = np.atleast_1d(score_at_start)[kept]
        beta_init = np.asarray(beta_init, dtype=float)[kept]
        if kept.size == 0:
            res = OptimizeResult(x=np.zeros(p), success=True, fun=0.0)
            # Nothing estimated: the answer is exact
            res.maximum, res.maximum_gap = "verified", 0.0
            nan = np.full(p, np.nan)
            return res, nan, nan.copy(), aliased, np.full((p, p), np.nan)
    # Where the likelihood is monotone (below) the coefficients run off
    # towards infinity and the risk-set sums underflow to 0 on the way;
    # the resulting log(0) and 0/0 are that divergence, which is reported
    # by name below, not as a stream of RuntimeWarnings.
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        res = newton_raphson(
            neg_ll, jac, beta_init, tol, score_at_start, info_at_start
        )
        converged = res is not None and newton_converged(res)
        if res is not None:
            hessian_matrix = res.hess
        else:
            # Newton-Raphson gave up: a singular information (no events),
            # no decrease on halving, or a likelihood with no finite
            # maximum (#392). The score's root-finder (the solver before
            # #516) takes over; ``jac`` returns (score, hessian), hence
            # ``jac=True``.
            res = root(jac, beta_init, jac=True, tol=tol)

            # MINPACK's hybr root-finder can stall on delayed-entry data
            # with staggered risk sets (e.g. the start-stop representation
            # used for time-varying covariates) even though the partial
            # log-likelihood is well behaved there. Fall back to a direct
            # minimisation of the negative partial log-likelihood whenever
            # root-finding fails to converge or lands at a worse point, so
            # such fits still succeed.
            if not res.success:
                fallback = minimize(
                    lambda b: float(neg_ll(b)), beta_init, method="BFGS"
                )
                if float(neg_ll(fallback.x)) < float(neg_ll(res.x)):
                    res = fallback

            hessian_matrix = jac(res.x)[1]
    runoff: Callable | None = None
    far = False
    if risk_sets is not None:
        x, c, tl, tie_method = risk_sets
        Zk = np.asarray(Z, dtype=float)[:, kept]
        with np.errstate(over="ignore", invalid="ignore"):
            eta = (Zk - covariate_center(Zk, n)) @ np.atleast_1d(res.x)
        # A hazard ratio of e^20 between a unit and the average one
        far = not np.all(np.abs(eta) <= FAR)

        def runoff_of_data() -> tuple[npt.NDArray, bool] | None:
            refuse_if_separated(
                (x, Z, c, n, tl, strata), ways, tie_method, kept
            )
            return runoff_direction(x, Zk, c, n, tl, strata, tie_method)

        runoff = runoff_of_data
    # Each coefficient judged in its own covariate's units, as Fine-Gray's
    # and the parametric fits' are (#577, #760)
    floor = coefficient_floor(
        kept.size,
        [(k, int(j)) for k, j in enumerate(kept)],
        np.asarray(Z, dtype=float),
    )
    # The partial likelihood is concave, so its maximum is proven, or
    # the answer is not one
    gap = None
    if risk_sets is not None:
        score = getattr(res, "jac", None)
        if score is None or not isinstance(res.get("hess"), np.ndarray):
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                score = jac(res.x)[0]
        proof = prove_partial_maximum(
            jac,
            (np.atleast_1d(res.x), np.atleast_1d(score), hessian_matrix),
            Zk - covariate_center(Zk, n),
            (tie_method, _most_tied(x, c, n)),
            n_events,
            1.0,
            kept,
        )
        gap = proof[3]
        if gap is not None and not np.array_equal(proof[0], res.x):
            res.x, res.jac, res.hess = proof[:3]
            res.fun = float(neg_ll(res.x))
            hessian_matrix = proof[2]
    res.maximum = _maximum_reached(
        res,
        jac,
        hessian_matrix,
        info_at_start,
        kept,
        n_events,
        runoff,
        far or not converged,
        floor,
        gap,
    )
    res.maximum_gap = gap if res.maximum == "verified" else None
    # An exactly singular information matrix raises before the
    # pseudo-inverse fallback can run (#259); route it there.
    try:
        covariance = np.atleast_2d(inv(hessian_matrix))
        var = np.diag(covariance)
    except np.linalg.LinAlgError:
        var = np.full(len(np.atleast_1d(res.x)), -1.0)
    # Use the pseudo-inverse if the hessian does not have a diagonal that
    # is all positive.
    if np.any(var <= 0):
        covariance = np.atleast_2d(finite_pinv(hessian_matrix))
        var = np.diag(covariance)
    # A near-singular information matrix (e.g. a degenerate start-stop
    # design with duplicated rows) can still leave a non-positive
    # variance; the resulting standard error is simply unavailable (nan),
    # which is the correct signal, so suppress the sqrt-of-negative
    # warning rather than emit it. On a monotone likelihood the variance can
    # also round to exactly 0 (it does on some CPUs), so the z-score is
    # infinite: suppress that division warning too, as the fit has already
    # warned of the monotone likelihood.
    with np.errstate(invalid="ignore", divide="ignore"):
        se = np.sqrt(var)
        z_score = res.x / se
    p_values = 2 * (1 - norm.cdf(np.abs(z_score)))
    if res.maximum == "no finite maximum":
        # A coefficient running off to infinity has no standard error: the
        # pseudo-inverse of its collapsed information gave 0, a confident
        # "exact" estimate. It is nan, as for the parametric families'
        # runaway coefficients (#648), and so are its p-value and its row
        # and column of the covariance.
        # (as are those running off along a combination, #728)
        off = _diverged_columns(hessian_matrix, info_at_start)
        off = np.union1d(off, getattr(res, "runoff_columns", off))
        se = np.array(se, dtype=float)
        p_values = np.array(p_values, dtype=float)
        covariance = np.array(covariance, dtype=float)
        se[off] = np.nan
        p_values[off] = np.nan
        covariance[off, :] = np.nan
        covariance[:, off] = np.nan
    if aliased.size:
        res.x = embed(res.x)
        p_values = expand(p_values, kept, p)
        se = expand(se, kept, p)
        full = np.full((p, p), np.nan)
        full[np.ix_(kept, kept)] = covariance
        covariance = full
    return res, p_values, se, aliased, covariance


def prove_partial_maximum(
    jac: Callable,
    at: "tuple[npt.NDArray, npt.NDArray, npt.NDArray]",
    Z: npt.NDArray,
    ties: "tuple[str, float]",
    n_events: float,
    weight: float = 1.0,
    kept: "npt.NDArray | None" = None,
) -> "tuple[npt.NDArray, npt.NDArray, npt.NDArray, float | None]":
    """``(beta, score, information, gap)``: the coefficients that maximise
    a partial likelihood, and the most that it can be below its maximum
    over every value of them, in log-likelihood, where that is proven to
    be within ``PROVEN_WITHIN``; ``gap`` is ``None``, and the rest as
    given, where it is not (no finite maximum, above all). For sampling
    weights ``weight`` is their mean: it is within ``PROVEN_WITHIN`` with
    the weights at a mean of 1, whatever their size, and ``gap`` is of the
    likelihood given.

    ``jac(beta)`` gives the score and information of the negative log
    partial likelihood, ``at`` is ``(beta, score, information)`` where the
    search stopped, ``Z`` the covariates of the rows, about the centre the
    likelihood takes them from, ``ties`` the tie method and the most deaths
    at one time, and ``n_events`` the deaths, with their weights. The proof
    is that of
    :func:`~surpyval.utils.maximum_proof.log_sum_exp_shortfall`: every term
    is linear in the coefficients less the log of a sum of exponentials of
    them, over the risk set (over its subsets of the size of the tie, with
    Kalbfleisch and Prentice's ties, whose range is up to that many times as
    wide). With the exact ties, the chance that the deaths come before the
    others in some order, the log-likelihood is concave too (a log-concave
    law's probability of a convex set, Prekopa 1973) but not of that form,
    and its tangent planes prove it
    (:func:`~surpyval.utils.maximum_proof.ceiling`). Their slopes are
    integrals taken by the trapezoid rule, and nothing is proven unless the
    bound on its error (``cox_likelihood.slope_errors``) is below
    :func:`_slopes_allow`; ``kept`` are the columns of the covariates that
    ``jac`` is in, of those the likelihood has (all, if not given). A fit
    that is short takes a few more Newton steps first."""
    beta, score, info = (np.array(part, dtype=float) for part in at)
    tie_method, tied = ties
    planes = tie_method == "exact" and tied > 1
    wide = tied if tie_method in ("kalbfleisch-prentice", "kp") else 1.0

    def shortfall(
        beta: npt.NDArray, score: npt.NDArray, info: npt.NDArray
    ) -> "float | None":
        score, info = score / weight, info / weight
        if not planes:
            return log_sum_exp_shortfall(
                score, info, wide * Z, n_events / weight
            )
        S = inverse_root(info)
        if S is None:
            return None
        worst = 0.0

        def slope(b: npt.NDArray) -> npt.NDArray:
            nonlocal worst
            with slope_errors() as errors:
                found = -np.atleast_1d(jac(b)[0]) / weight
            if errors:
                wrong = np.sum(errors, axis=0) / weight
                wrong = wrong if kept is None else wrong[kept]
                off = float(np.linalg.norm(np.abs(S.T) @ wrong))
                # (one that is not a number is not a bound)
                worst = max(worst, off if off >= 0 else np.inf)
            return found

        top = ceiling(slope, beta, S, lambda _: True, -score)
        if top is None or top > PROVEN_WITHIN:
            return top
        # (the slope at the fit was worked out before)
        slope(beta)
        return top if worst < _slopes_allow(beta.size) else None

    with np.errstate(all="ignore"):
        for _ in range(_PROOF_STEPS + 1):
            gap = shortfall(beta, score, info)
            if gap is not None and gap <= PROVEN_WITHIN:
                return beta, score, info, gap * weight
            try:
                beta = beta - np.linalg.solve(info, score)
            except np.linalg.LinAlgError:
                break
            if not np.all(np.isfinite(beta)):
                break
            score, info = jac(beta)
            score, info = np.atleast_1d(score), np.atleast_2d(info)
    return at[0], at[1], at[2], None


def _slopes_allow(p: int) -> float:
    """How far the integration may put a slope of the exact-ties likelihood
    wrong, in standard errors, for its ceiling to stand with ``p``
    coefficients. The slopes at points a distance ``size`` apart may be off
    by ``size / (4 p)``; half of that is left for the rounding of the sums,
    and the least of the sizes is taken."""
    return min(SIZES) / (8 * p)


#: The most Newton steps taken from a partial-likelihood fit that is not
#: proven where the search stopped.
_PROOF_STEPS = 5


def _most_tied(x: npt.ArrayLike, c: npt.ArrayLike, n: npt.ArrayLike) -> float:
    """The most deaths at one time (of all the strata together)."""
    dead = np.asarray(c) == 0
    if not np.any(dead):
        return 0.0
    _, at = np.unique(np.asarray(x, dtype=float)[dead], return_inverse=True)
    return float(np.max(np.bincount(at, np.asarray(n, dtype=float)[dead])))


def _maximum_reached(
    res: Any,
    jac: Callable,
    info: npt.NDArray,
    info_at_start: npt.NDArray,
    kept: npt.NDArray,
    n_events: float,
    runoff: Callable | None = None,
    suspect: bool = False,
    floor: float | npt.NDArray = 1.0,
    gap: "float | None" = None,
) -> str:
    """What the partial-likelihood search reached (see
    :func:`_solve_beta_and_p_values`), with its one warning: no finite
    maximum (:func:`_warn_if_monotone`), else a verified maximum -- the
    score and the information at ``res.x`` (``res.jac`` from
    Newton-Raphson, else ``jac``) pass ``is_local_minimum`` per event,
    each coefficient in units of ``max(|beta_j|, floor_j)`` (its
    covariate's, :func:`~surpyval.utils.covariates.coefficient_floor`, as
    for Fine-Gray and the parametric fits) -- or a search that did not
    reach one.

    With a unit of 1 for every coefficient, the BFGS fallback's answer on
    a covariate spanning 3e-4 (a reciprocal temperature in kelvin) passed
    as verified where BFGS had not moved from its start, 0, with the
    maximum at 15, its gradient below the test only in the wrong units;
    and one on a covariate in units of 1e4 failed 2e-9 nats from its
    maximum (#760).

    A run-off along a combination of the coefficients leaves no column's
    information collapsed, and the search can stop at a point that passes
    as a maximum (#728). Given ``runoff`` (the data's
    :func:`runoff_direction`), the data decide instead, whatever the
    search did, where the search was not verified, or the information
    collapsed in some direction (:func:`information_collapsed`), or the
    search is ``suspect``: it went far (a linear predictor beyond ``FAR``
    of the average unit's), or its answer is not one Newton-Raphson
    converged to (:func:`newton_converged`). Why these suffice is set out
    at ``cox_separation.DECREMENT``. The columns that run off are then
    recorded as ``res.runoff_columns``.

    ``gap`` is how far the answer can be below the maximum, where that is
    proven (:func:`prove_partial_maximum`), and the answer is then a
    maximum, whatever its gradient. The data are asked first all the same
    where the information has collapsed or the search is suspect: far out
    along a run-off the score and the information are rounding, and so is
    a proof made of them (a rise of 5e-12 still to come was "proven" to be
    less than 3e-13). An answer without one is ``"unverified"``."""
    if runoff is None and _warn_if_monotone(info, info_at_start, kept):
        return "no finite maximum"
    score = getattr(res, "jac", None)
    if score is None or not isinstance(res.get("hess"), np.ndarray):
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            score = jac(res.x)[0]
    verified = is_local_minimum(
        lambda _: 0.0,  # (only the derivatives are read)
        lambda _: np.atleast_1d(score),
        lambda _: np.atleast_2d(info),
        np.atleast_1d(res.x),
        floor=floor,
        obj_scale=max(n_events, 1.0),
    )
    if runoff is not None and (
        gap is None or suspect or information_collapsed(info, info_at_start)
    ):
        found = runoff()
        if found is not None:
            direction, alone = found
            off = np.flatnonzero(direction)
            res.runoff_columns = off
            which = str(np.asarray(kept)[off].tolist())
            if alone:
                warn_monotone(which)
            else:
                warn_monotone(which, direction[off])
            return "no finite maximum"
    if gap is not None or (verified and runoff is None):
        return reached(True, proven=gap is not None)
    reason = None if res.success else f"it reported: {res.message}"
    if verified:
        # The data were at hand, and their likelihood is concave
        reason = (
            "a maximum of a partial likelihood can be proven where there is "
            "one, and here it could not be"
        )
    warn_unverified("The partial-likelihood search", reason)
    return "unverified"


def _warn_if_monotone(
    info: npt.NDArray,
    info_at_start: npt.NDArray,
    columns: npt.NDArray | None = None,
) -> bool:
    """Warn when the partial likelihood has no finite maximum.

    When a covariate separates the events from the survivors (every
    failure at each event time has the largest -- or smallest -- value in
    its risk set), the partial likelihood keeps increasing as that
    coefficient grows, and the fit stops wherever the optimiser gave up
    (``beta`` of 35 with a p-value of 1 on such data). The symptom is that
    the information for that coefficient has collapsed: the risk sets'
    weighted covariate variance goes to 0 as the coefficient grows.
    ``columns`` are the columns of ``Z`` the matrices are for (all of
    them by default; the identified ones after aliasing). Returns whether
    it warned.
    """
    diverged = _diverged_columns(info, info_at_start)
    if diverged.size:
        if columns is not None:
            diverged = np.asarray(columns)[diverged]
        warn_monotone(str(diverged.tolist()))
        return True
    return False


def _diverged_columns(
    info: npt.NDArray, info_at_start: npt.NDArray
) -> npt.NDArray:
    """The positions whose information has collapsed from the start (to
    below 1e-8 of it): the coefficients running off to infinity on a
    monotone partial likelihood (see :func:`_warn_if_monotone`)."""
    d = np.diag(np.atleast_2d(info))
    d0 = np.diag(np.atleast_2d(info_at_start))
    return np.flatnonzero((d0 > 0) & ~(np.nan_to_num(d, nan=0.0) > 1e-8 * d0))


def cox_ways(tie_method: str = "efron") -> str:
    """The ways out that ``CoxPH.fit`` names where it refuses data with no
    finite maximum: each works on such data."""
    alone = "" if tie_method == "efron" else " (leave tie_method out)"
    return (
        f"{LEAVE_OUT}; or keep it with CoxPH.fit(..., firth=True){alone}, "
        "whose estimates are finite, with profile-likelihood intervals and a "
        "likelihood-ratio test of each covariate (p_values); with "
        "CoxPH.fit(..., penalizer=0.1); or with CoxPH.fit_bayes(...) and a "
        "prior from what is known."
    )


#: Those of a fit to rows that change over time (``fit_tvc``).
TVC_WAYS = (
    f"{LEAVE_OUT}; or keep it with fit_tvc(..., penalizer=0.1), or with "
    "CoxPH.fit(xr, Z, c=c, tl=xl, firth=True), Firth's fit to the same rows, "
    "whose estimates are finite, with profile-likelihood intervals and a "
    "likelihood-ratio test of each covariate (p_values)."
)

#: The fix the monotone-likelihood warning names for a fit that
#: ``CoxPH.fit(..., firth=True)`` does not take (Fine-Gray, weights).
PENALISED_ADVICE = (
    "consider removing or coarsening the covariate, or a penalised fit"
)


def warn_monotone(
    which: str,
    proportion: npt.ArrayLike | None = None,
    advice: str = FIRTH_ADVICE,
) -> None:
    """Warn that the partial likelihood has no finite maximum in the
    coefficients ``which`` names (``"[0]"``, or ``"[0] (cause 'a')"``);
    shared with the Fine-Gray fit, a weighted partial likelihood (#392).
    With ``proportion``, they run off together, in that proportion to
    each other, and no one of them does alone (#728). ``advice`` is the
    fix named: ``CoxPH.fit(..., firth=True)`` by default,
    ``PENALISED_ADVICE`` for a fit it does not take."""
    if proportion is None:
        what = (
            "the partial likelihood keeps increasing as coefficient(s) {} "
            "grow without bound, so the estimate is infinite (the "
            "covariate separates the events from the survivors)".format(which)
        )
    else:
        what = (
            "the partial likelihood keeps increasing as coefficients {} "
            "grow without bound together, in the proportion {}, so the "
            "estimate is infinite (that combination of the covariates "
            "separates the events from the survivors)".format(
                which,
                " : ".join(f"{float(v):.3g}" for v in np.ravel(proportion)),
            )
        )
    warn_no_maximum(
        what,
        "The reported value, its standard error and its p-value are "
        "meaningless",
        advice,
    )


def _require_an_event(c: npt.NDArray, n: npt.NDArray) -> None:
    """Refuse data with no event, as ProportionalOdds and AdditiveHazards
    do (#648): with every row censored the partial likelihood is flat, its
    information 0, and the fit returned coefficients 0 with standard
    errors 0 -- a confident hazard ratio of exactly 1."""
    if not np.any((np.asarray(c) == 0) & (np.asarray(n) > 0)):
        raise ValueError(
            "CoxPH needs at least one event (c=0); with every observation "
            "censored the partial likelihood carries no information about "
            "the coefficients."
        )


#: How the warning of strata with no event begins (``fit_bayes``
#: passes it on from the maximum-likelihood fit it starts from).
EVENT_FREE_STRATA = "No events in "

#: The subject of each row given to ``fit``, set while ``fit_tvc`` fits a
#: subject's episodes as rows, so that a stratum's units are counted as
#: its subjects, not its rows; ``None`` otherwise.
ROW_SUBJECTS: ContextVar[npt.NDArray | None] = ContextVar(
    "cox_row_subjects", default=None
)


#: Set while a fit that forms its own strata calls ``CoxPH.fit``
#: (:func:`strata_set_internally`), whose user gave no ``strata``.
INTERNAL_STRATA: ContextVar[bool] = ContextVar(
    "cox_internal_strata", default=False
)


@contextmanager
def strata_set_internally() -> Iterator[None]:
    """While a fit that forms its own strata (a Prentice-Williams-Peterson
    fit's event numbers, a landmark fit's landmarks) fits them with
    ``CoxPH.fit``: no warning of a stratum without events, whose advice
    (``strata=None``) its user cannot follow; such a fit says it in its
    own terms where it matters."""
    token = INTERNAL_STRATA.set(True)
    try:
        yield
    finally:
        INTERNAL_STRATA.reset(token)


def warn_event_free_strata(strata: list) -> None:
    """Warn, once for the fit, of every stratum in which no unit failed,
    naming each with its number of units: ``strata`` holds ``(label,
    has_event, units)`` for each of the fit's strata. The fit goes on:
    such a stratum's baseline is 0, so its survival reads 1 with bounds
    ``[1, 1]``, but only because none of its units failed; its baseline
    survival is not defined by the data (principle 22: what happened,
    with counts, and what to do).

    Examples
    --------
    >>> import warnings
    >>> from surpyval.univariate.regression.proportional_hazards import (
    ...     cox_ph,
    ... )
    >>> warn_event_free_strata = cox_ph.warn_event_free_strata
    >>> with warnings.catch_warnings(record=True) as caught:
    ...     warnings.simplefilter("always")
    ...     warn_event_free_strata([("A", True, 2.0), ("B", False, 5.0)])
    >>> print(caught[0].message)  # doctest: +NORMALIZE_WHITESPACE
    No events in 1 of 2 strata: 'B' (5 units). A stratum's baseline
    survival is undefined where none of its units failed: it reads 1,
    with bounds [1, 1], only because there is no failure to estimate it
    from. Merge the stratum with another, or drop the stratification
    (strata=None, or no strata_col).
    """
    empty = []
    for label, has_event, units in strata:
        if has_event:
            continue
        label = label.item() if isinstance(label, np.generic) else label
        word = "unit" if units == 1 else "units"
        empty.append(f"{label!r} ({float(units):g} {word})")
    if not empty or INTERNAL_STRATA.get():
        return
    them = "the stratum" if len(empty) == 1 else "the strata"
    warnings.warn(
        f"{EVENT_FREE_STRATA}{len(empty)} of {len(strata)} strata: "
        f"{', '.join(empty)}. A stratum's baseline survival is undefined "
        "where none of its units failed: it reads 1, with bounds [1, 1], "
        "only because there is no failure to estimate it from. Merge "
        f"{them} with another, or drop the stratification (strata=None, "
        "or no strata_col).",
        UserWarning,
        stacklevel=caller_stacklevel(),
    )


@contextmanager
def _subjects(ident: npt.ArrayLike) -> Iterator[None]:
    """While a fit of episodes runs (``fit_tvc``), each row's subject
    (:data:`ROW_SUBJECTS`)."""
    token = ROW_SUBJECTS.set(np.asarray(ident))
    try:
        yield
    finally:
        ROW_SUBJECTS.reset(token)


def _units(positions: npt.NDArray, counts: npt.NDArray) -> float:
    """The units among the rows at ``positions`` of those given to
    ``fit`` (``counts`` each given row's ``n``): their counts' sum, or,
    while ``fit_tvc`` fits episodes (:data:`ROW_SUBJECTS`), the counts
    of their distinct subjects."""
    mine = counts[positions]
    subjects = ROW_SUBJECTS.get()
    if subjects is not None and len(subjects) == counts.size:
        _, first = np.unique(
            np.asarray(subjects)[positions], return_index=True
        )
        mine = mine[first]
    return float(np.sum(mine))


def _stratified_rows(
    x: npt.ArrayLike,
    Z: npt.ArrayLike,
    c: npt.ArrayLike | None,
    n: npt.ArrayLike | None,
    tl: npt.ArrayLike | None,
    tie_method: str,
    strata: npt.ArrayLike,
    rows: list | None = None,
    warn_empty: bool = True,
) -> tuple[npt.NDArray, list]:
    """The strata of a stratified Cox fit, ``labels``, and each stratum's
    validated rows, ``(label, x, c, n, tl, Z)``: rows with a missing
    covariate or stratum label dropped (with a warning), shared by
    :meth:`CoxPH_._fit_stratified` and the penalised fit. Given a list
    ``rows``, each stratum's positions among the rows given are appended
    to it, in the order of ``validated``. A stratum with no event warns
    (:func:`warn_event_free_strata`) unless ``warn_empty`` is false."""
    labels_arr, missing = strata_labels(strata)
    if len(labels_arr) != len(np.atleast_1d(x)):
        raise ValueError("'strata' must have a label for each observation")
    # A scalar c, n or tl (one value for every row, as the unstratified
    # fit takes it) is spread over the rows before they are split: it was
    # the boolean mask's bare IndexError.
    c, n, tl = (
        (
            np.full(len(labels_arr), given)
            if given is not None and np.ndim(given) == 0
            else given
        )
        for given in (c, n, tl)
    )
    # The per-observation arrays, subset together as rows are dropped,
    # with each row's position among those given.
    obs: list[Any] = [x, c, n, Z, tl, np.arange(len(labels_arr))]
    for name, given in (("c", c), ("n", n), ("tl", tl)):
        # Checked before the per-stratum split, as Z is below: a short
        # array was the boolean mask's bare IndexError.
        if (
            given is not None
            and np.ndim(given)
            and len(given) != len(labels_arr)  # type: ignore[arg-type]
        ):
            raise ValueError(f"'{name}' must be the same length as 'x'")
    if Z is not None:
        # Checked before the per-stratum split, whose boolean mask
        # would otherwise raise a bare IndexError on a Z of the wrong
        # length.
        check_covariate_rows(np.asarray(Z), len(labels_arr))
        # Rows with a missing covariate are dropped here, once, rather
        # than by each stratum's validation (one warning per stratum,
        # each counting only that stratum's rows).
        keep = finite_covariate_mask(np.asarray(Z, dtype=float))
        if not keep.all():
            obs = [_sub(a, keep) for a in obs]
            labels_arr, missing = labels_arr[keep], missing[keep]
    if missing.any():
        # An observation without a stratum has no baseline to belong
        # to; it is dropped, as a row with a missing covariate is.
        if missing.all():
            raise ValueError(
                "Every stratum label is missing; there is nothing to fit."
            )
        warnings.warn(
            "Dropped {} of {} rows with a missing stratum label.".format(
                int(missing.sum()), missing.shape[0]
            ),
            UserWarning,
            stacklevel=caller_stacklevel(),
        )
        obs = [_sub(a, ~missing) for a in obs]
        labels_arr = labels_arr[~missing]
    x_o, c_o, n_o, Z_o, tl_o, at_o = obs

    labels = np.unique(labels_arr)
    validated = []
    units = []
    given = len(np.atleast_1d(x))
    # each given row's count, for the units of a stratum without events
    # (None where n's shape is wrong: validate_coxph refuses it below)
    counts: npt.NDArray | None = np.ones(given)
    if n is not None:
        n_given = np.asarray(n, dtype=float)
        counts = (
            n_given.reshape(-1)
            if n_given.size == given
            else (
                np.full(given, float(n_given.reshape(-1)[0]))
                if n_given.size == 1
                else None
            )
        )
    for s in labels:
        mask = labels_arr == s
        if rows is not None:
            rows.append(at_o[mask])
        units.append(None if counts is None else _units(at_o[mask], counts))
        xs, cs, ns_, tls, Zs = validate_coxph(
            _sub(x_o, mask),
            _sub(c_o, mask),
            _sub(n_o, mask),
            _sub(Z_o, mask),
            _sub(tl_o, mask),
            tie_method,
        )
        validated.append((s, xs, cs, ns_, tls, Zs))

    if not validated:
        raise ValueError("no observations to fit")
    _require_an_event(
        np.concatenate([v[2] for v in validated]),
        np.concatenate([v[3] for v in validated]),
    )
    if warn_empty:
        warn_event_free_strata(
            [
                (
                    v[0],
                    bool(np.any((v[2] == 0) & (v[3] > 0))),
                    float(np.sum(v[3])) if u is None else u,
                )
                for v, u in zip(validated, units)
            ]
        )
    return labels, validated


def _stratified_fit_data(validated: list, positions: list) -> dict:
    """A stratified fit's rows as one ``_fit_data`` dict, in the order the
    rows were given: ``x``, ``c``, ``n``, ``Z`` (as given, not centred),
    ``tl`` and ``strata``, each row's stratum as its position among the
    fit's ``strata_labels``."""
    order = np.argsort(np.concatenate(positions), kind="stable")
    codes = np.concatenate(
        [np.full(len(v[1]), k) for k, v in enumerate(validated)]
    )

    def stacked(j: int, dtype: Any) -> npt.NDArray:
        parts = [np.asarray(v[j], dtype=dtype) for v in validated]
        out = np.vstack(parts) if parts[0].ndim == 2 else np.concatenate(parts)
        return out[order]

    return {
        "x": stacked(1, float),
        "c": stacked(2, int),
        "n": stacked(3, float),
        "Z": stacked(5, float),
        "tl": stacked(4, float),
        "strata": codes[order],
    }


def _stratified_baselines(
    fitter: CoxPH_,
    model: SemiParametricRegressionModel,
    beta: npt.NDArray,
    mean: npt.NDArray,
    validated: list,
    per_stratum: list,
    labels: npt.NDArray,
    tie_method: str,
    center: bool,
) -> None:
    """Set each stratum's baseline on a stratified Cox ``model`` with
    coefficients ``beta`` (see :meth:`CoxPH_._fit_stratified`)."""
    # A separate baseline per stratum, each that of a unit at the
    # centre, moved to Z = 0 by default. Prediction selects the
    # stratum's baseline via the ``stratum`` argument to ``hf``/``Hf``.
    Z_all = np.vstack([v[5] for v in validated])
    fitted = [
        (s, fitter.baseline(beta, xs, cs, ns_, Zs, tls, tie_method))
        for s, _, (xs, cs, ns_, Zs, tls) in per_stratum
    ]
    pairs = [(br, bh0) for _, (_, br, _, bh0) in fitted]
    moved = False
    if not center:
        # Every stratum moved to Z = 0, or (a fit with no finite maximum
        # that cannot be moved) every one kept at the centre, with a
        # warning.
        pairs, moved = baselines_at_origin(
            beta, mean, Z_all, pairs, model.maximum
        )
    model.center = np.zeros_like(mean) if moved else mean
    baselines: dict[Any, dict[str, npt.NDArray]] = {}
    for (s, (bx, _, bd, _)), (br, bh0) in zip(fitted, pairs):
        baselines[s] = {
            "x": bx,
            "r": br,
            "d": bd,
            "h0": bh0,
            "H0": bh0.cumsum(),
        }
    model.strata_baselines = baselines

    # Expose the first stratum's baseline as the default so generic
    # attribute access (e.g. ``model.x``) still works; correct prediction
    # must pass an explicit ``stratum``.
    first = baselines[labels[0]]
    model.x = first["x"]
    model.r = first["r"]
    model.d = first["d"]
    model.h0 = first["h0"]
    model.H0 = first["H0"]
    model.tl = None


class CoxPH_(FitterRepr, CoxLikelihoodMixin):
    """
    The Cox proportional hazards model: a baseline hazard left entirely
    to the data, multiplied by :math:`e^{\\beta' Z}`,

    .. math::
        h(x \\mid Z) = h_0(x)\\, e^{\\beta' Z}.

    The coefficients are estimated from the partial likelihood (with a
    choice of tie handling, Efron's by default) and the baseline by the
    Breslow estimator, with Efron's tie correction after an Efron fit.
    As in R's ``coxph``, the fit centres the covariates on their
    (``n``-weighted) means, which leaves the coefficients unchanged and
    keeps a covariate far from 0 (a year, a date) from overflowing
    :math:`e^{\\beta' Z}`. The baseline is then reported at ``Z = 0``
    (R's ``basehaz(fit, centered = FALSE)``), or, with ``center=True``, at
    the means, stored as the model's ``center``. Supports right censoring, left
    truncation (delayed entry), stratification and time-varying
    covariates in start-stop form. Left- and interval-censored rows and
    right truncation, which the partial likelihood has no term for, are
    fitted by the full likelihood with a non-parametric baseline
    (:meth:`fit` says which options that takes).
    ``CoxPH`` is an instance of this class; its fit methods return a
    :class:`~surpyval.univariate.regression.semi_parametric_regression_model.SemiParametricRegressionModel`.
    """

    #: The ``repr`` (#614)
    fitter_kind = "semi-parametric proportional hazards fitter"

    # Best reference I can find that covers all the
    # possibilities for estimating betas
    # http://www-personal.umich.edu/~yili/lect4notes.pdf

    def baseline(
        self,
        beta: npt.NDArray,
        x: npt.NDArray,
        c: npt.NDArray,
        n: npt.NDArray,
        Z: npt.NDArray,
        tl: npt.NDArray | None = None,
        tie_method: str = "breslow",
    ) -> tuple[npt.NDArray, npt.NDArray, npt.NDArray, npt.NDArray]:
        # Baseline hazard increments at each distinct time -- the hazard of
        # a unit whose covariates are 0 in the ``Z`` given; ``fit`` passes
        # the centred covariates (#459), and moves the result to Z = 0
        # unless ``center=True`` (#463) -- returned with the risk weight
        # ``r`` and the deaths ``d``. Breslow's increment is
        # ``d / r``. With Efron ties (``tie_method="efron"``) the ``m`` tied
        # deaths at a time see the risk set step down, ``r - (l / m) * r_D``
        # for ``l = 0 .. m-1`` with ``r_D`` the tied deaths' own weight, and
        # the increment is ``sum_l 1 / (r - (l / m) * r_D)``: the
        # covariate-weighted Fleming-Harrington estimator, and the baseline
        # that matches the Efron partial likelihood (R's ``survfit.coxph``
        # does the same). Without ties the two are identical.
        #
        # The risk set at each event time ``tau_i``
        # follows ``cox_at_risk_mask`` (entered ``tl < tau_i``, not yet
        # exited ``x >= tau_i``), each row weighted by its count ``n`` and
        # hazard multiplier ``exp(Z'beta)``. Respecting ``tl`` is what makes
        # the baseline correct for left-truncated and time-varying-covariate
        # (start-stop) data. Computed by suffix sums — the risk set is
        # everyone with ``x >= tau_i`` minus the not-yet-entered
        # ``tl >= tau_i`` (valid because ``tl < x`` on every row) — the same
        # subtraction the Efron generator uses, replacing the previous
        # O(K·N) Python loop (#299).
        #
        # Where a linear predictor is beyond ``_DIRECT_ETA`` (a coefficient
        # running off), or the weight not yet entered all but cancels a
        # risk set with a death, the sums are taken in logs instead
        # (:func:`log_baseline_sums`): ``exp`` overflowed, with numpy's
        # RuntimeWarning, and the increments were 0 (#760).

        unique_x = np.unique(x)
        if tl is None:
            tl = np.full(x.shape[0], -np.inf)

        with np.errstate(over="ignore", invalid="ignore"):
            eta = np.asarray(Z, dtype=float) @ np.asarray(beta, dtype=float)

        event = c == 0
        d = np.zeros_like(unique_x)
        np.add.at(d, np.searchsorted(unique_x, x[event]), n[event])

        if not np.all(np.abs(eta) <= _DIRECT_ETA):
            return self._log_baseline(
                x, c, n, eta, tl, tie_method, unique_x, d
            )
        w = n * np.exp(eta)

        r_exit = np.zeros_like(unique_x)
        np.add.at(r_exit, np.searchsorted(unique_x, x), w)
        r_exit = r_exit[::-1].cumsum()[::-1]

        # Bucket each row at the largest event time <= its entry time; the
        # suffix sum then gives, at each tau_i, the weight not yet entered.
        k = np.searchsorted(unique_x, tl, side="right") - 1
        entered_late = k >= 0
        r_pre = np.zeros_like(unique_x)
        np.add.at(r_pre, k[entered_late], w[entered_late])
        r_pre = r_pre[::-1].cumsum()[::-1]
        r = r_exit - r_pre
        if np.any((d > 0) & ~(r > _KEPT * r_exit)):
            return self._log_baseline(
                x, c, n, eta, tl, tie_method, unique_x, d
            )

        with np.errstate(divide="ignore", invalid="ignore"):
            h0 = d / r
        if str(tie_method).lower() == "efron":
            r_tied = np.zeros_like(unique_x)
            np.add.at(r_tied, np.searchsorted(unique_x, x[event]), w[event])
            for t in np.flatnonzero(d > 1):
                m = int(round(float(d[t])))
                steps = r[t] - (np.arange(m) / m) * r_tied[t]
                h0[t] = np.sum(1.0 / steps)
        return unique_x, r, d, h0

    @staticmethod
    def _log_baseline(
        x: npt.NDArray,
        c: npt.NDArray,
        n: npt.NDArray,
        eta: npt.NDArray,
        tl: npt.NDArray,
        tie_method: str,
        unique_x: npt.NDArray,
        d: npt.NDArray,
    ) -> tuple[npt.NDArray, npt.NDArray, npt.NDArray, npt.NDArray]:
        # ``baseline`` with the risk sets summed in logs: each increment is
        # ``d / r`` (Efron's, ``sum_l 1 / (r - (l / m) r_D)``) formed as
        # ``exp(-log r)`` times a factor of order 1, so it is right where
        # ``r`` itself is not representable (that ``r`` is inf, or 0).
        log_r, log_rD = log_baseline_sums(x, c, n, eta, tl, unique_x)
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            r = np.exp(log_r)
            h0 = np.where(d > 0, np.exp(np.log(d) - log_r), 0.0)
            if str(tie_method).lower() == "efron":
                share = np.exp(log_rD - log_r)
                for t in np.flatnonzero(d > 1):
                    m = int(round(float(d[t])))
                    steps = 1.0 - (np.arange(m) / m) * share[t]
                    h0[t] = np.exp(-log_r[t]) * np.sum(1.0 / steps)
        return unique_x, r, d, h0

    @refuses_other_letters("e", "t", "tr")
    @accepts_surpyval_data
    def fit_bayes(
        self,
        x: npt.ArrayLike,
        Z: npt.ArrayLike,
        c: npt.ArrayLike | None = None,
        n: npt.ArrayLike | None = None,
        tl: npt.ArrayLike | None = None,
        *,
        strata: npt.ArrayLike | None = None,
        priors: Any = None,
        tie_method: str | None = None,
        breakpoints: Any = None,
        baseline_prior: Any = None,
        baseline_strength: float = 1.0,
        importance: bool = False,
        method: str = "auto",
        **options: Any,
    ) -> Any:
        """
        Fit the Cox model by Bayes' rule: priors on the coefficients,
        and a piecewise-constant baseline hazard whose heights have
        gamma priors (Kalbfleisch's gamma process, on a grid).

        Given the coefficients the heights' posterior is a gamma
        distribution in closed form, so they are integrated out: the
        coefficients' posterior is computed from their marginal
        likelihood, exactly on a grid for one to three coefficients and
        by a checked normal (Laplace) approximation beyond, and the
        baseline is drawn exactly given the coefficients. With the
        defaults (a cut at every distinct time in the data, and no prior
        on the heights) the marginal likelihood is the partial
        likelihood with the same ties, Efron's by default, so the fit is
        ``CoxPH.fit`` with priors on the coefficients and credible
        intervals in place of confidence bounds (the summary's
        comparison column is that fit). ``tie_method="breslow"`` is the
        textbook construction (Kalbfleisch 1978; Ibrahim, Chen and Sinha
        2001, chapter 3), one height for all of an interval's tied
        failures. See :mod:`surpyval.bayes.cox`.

        Where the partial likelihood has no maximum in a coefficient (a
        covariate orders the failures completely), its posterior rests
        on its prior, and the fit warns. With no prior on the heights,
        an interval with no failure (before the first failure, or all
        of a stratum with none) has height 0: survival 1 and a credible
        interval of ``[1, 1]`` there are the limit's values, not
        knowledge. A stratum with no failure warns, as ``fit`` does.

        Parameters
        ----------
        x, Z, c, n, tl
            The data, as for ``fit``: times, covariates, censoring
            codes (0 observed, 1 right censored), counts and entry
            times (left truncation). The times are positive.
        strata : array like, optional
            A stratum for each row: a baseline of its own for each,
            with shared coefficients.
        priors : dict, joint prior or list, optional
            A prior for each coefficient it names (``coef_0``, or the
            covariate's column for ``fit_bayes_from_df``), as for
            ``WeibullPH.fit_bayes``: ``surpyval.Normal.from_params([0.5,
            0.2])``, ``surpyval.prior.between(low, high)``,
            ``surpyval.prior.fixed(value)``. A coefficient with none
            gets ``Normal(0, 2.5 / sd)``, ``sd`` its covariate's
            standard deviation in the data.
        tie_method : {'efron', 'breslow'}, optional
            How tied failure times are handled: Efron's method, as
            ``fit``'s default (each tied failure has a step of its own,
            the tied units' weight at risk falling from step to step),
            or Breslow's. Without ties the two are the same. Refused
            with ``breakpoints``, whose model counts each unit's time at
            risk up to its own time and has no ties to handle. Default
            ``None``: Efron's, or with ``breakpoints`` neither.
        breakpoints : int or array like, optional
            The grid of the baseline, in place of a cut at every
            distinct time: the cuts between the intervals (increasing
            positive times), or a number of intervals, cut at the
            quantiles of the failure times. The grid starts at 0 and its
            last cut is the largest time in the data, unless the cuts
            given go further (which needs a ``baseline_prior``). The
            model is then a piecewise-exponential one, not Cox's in the
            limit.
        baseline_prior : model, callable or dict, optional
            **A guess of the baseline at covariates of 0, so the fit
            then depends on where the covariates are measured from:**
            adding a constant to a covariate changes the model (the
            default, with no guess, does not depend on it). Measure
            each covariate from a value for which the guess is meant
            (an age from 25, not from birth). It is a guess ``H*`` of
            the baseline's cumulative hazard, which the heights' priors
            are centred on; it must rise over every interval of the
            grid: a model with ``Hf`` (a distribution with its
            parameters, ``surpyval.Weibull.from_params([50, 1.5])``, or
            an earlier fit), a function of time, or a dict of these by
            stratum. The cumulative hazard over an interval is then
            ``Gamma(c dH*, c)``: mean ``dH*`` (the guess's increment
            there) and variance ``dH* / c``. By default none: each
            height is flat on its log (the limit of ``Gamma(eps,
            eps)``), which is Cox's model.
        baseline_strength : float, optional
            ``c``: how many units at covariates of 0, followed over the
            whole grid, the guess is worth. Default 1.
        importance : bool, optional
            Reweight the Laplace engine's draws towards the exact
            posterior (where that engine is used). False by default.
        method : {'auto', 'grid', 'laplace'}, optional
            The engine for the coefficients. ``'auto'`` (the default)
            is the grid for one to three coefficients and the Laplace
            approximation beyond.

        Returns
        -------
        surpyval.bayes.BayesianCox
            ``params`` (the coefficients' posterior medians),
            ``param_cri(name)``, ``hazard_ratios()``, ``sf`` / ``ff`` /
            ``Hf`` / ``qf`` at covariates ``Z`` (posterior predictive),
            ``cri`` and ``quantile_cri``, ``baseline()``,
            ``draw_models()``, ``summary()`` and ``to_dict()``. After
            the grid's last cut every function and credible interval
            holds its value there, as this class's ``fit`` does.

        Not taken, each refused with what to use: left- and
        interval-censored rows (``IntervalCoxPH.fit``, or a parametric
        fitter's ``fit_bayes``), weights ``w`` (``fit``), a penalty (a
        prior), right truncation, causes ``e``, time-varying covariates
        and time-varying coefficients.

        Examples
        --------
        >>> import numpy as np
        >>> import surpyval as sp
        >>> rng = np.random.default_rng(3)
        >>> Z = rng.normal(size=(60, 1))
        >>> x = rng.exponential(10.0 * np.exp(-0.7 * Z[:, 0]))
        >>> c = (x > 15).astype(int)
        >>> x = np.minimum(x, 15)
        >>> model = sp.CoxPH.fit_bayes(x, Z, c)
        >>> type(model).__name__, model.method
        ('BayesianCox', 'grid')
        >>> cox = sp.CoxPH.fit(x, Z, c)
        >>> bool(abs(model.params[0] - cox.params[0]) < 0.05)
        True
        >>> model.param_cri("coef_0").shape
        (2,)
        """
        from surpyval.bayes.cox import fit as _fit

        return _fit(
            self,
            x,
            Z,
            c,
            n,
            tl,
            strata=strata,
            priors=priors,
            tie_method=tie_method,
            breakpoints=breakpoints,
            baseline_prior=baseline_prior,
            baseline_strength=baseline_strength,
            importance=importance,
            method=method,
            **options,
        )

    @refuses_other_letters("e", "t", "tr", "xl", "xr")
    def fit_bayes_from_df(
        self,
        df: Any,
        x_col: str | None = None,
        Z_cols: str | list[str] | None = None,
        c_col: str | None = None,
        n_col: str | None = None,
        formula: str | None = None,
        strata_col: str | None = None,
        tl_col: str | None = None,
        *,
        priors: Any = None,
        tie_method: str | None = None,
        breakpoints: Any = None,
        baseline_prior: Any = None,
        baseline_strength: float = 1.0,
        importance: bool = False,
        method: str = "auto",
        **options: Any,
    ) -> Any:
        """
        :meth:`fit_bayes` on the columns of a DataFrame, named as
        :meth:`fit_from_df` names them; a coefficient's prior is given
        by its column's name.

        Parameters
        ----------
        df : pandas.DataFrame
            The data.
        x_col, Z_cols, c_col, n_col, formula, strata_col, tl_col
            The columns, as for :meth:`fit_from_df`.
        priors, tie_method, breakpoints, baseline_prior, baseline_strength
            As for :meth:`fit_bayes`.
        importance, method
            As for :meth:`fit_bayes`.

        Returns
        -------
        surpyval.bayes.BayesianCox

        Examples
        --------
        >>> import numpy as np
        >>> import pandas as pd
        >>> import surpyval as sp
        >>> rng = np.random.default_rng(3)
        >>> df = pd.DataFrame({"load": rng.normal(size=60)})
        >>> df["hours"] = rng.exponential(10.0 * np.exp(-0.7 * df["load"]))
        >>> model = sp.CoxPH.fit_bayes_from_df(
        ...     df, x_col="hours", Z_cols=["load"],
        ...     priors={"load": sp.Normal.from_params([0.5, 0.5])})
        >>> model.parameter_names
        ['load']
        >>> same = sp.CoxPH.fit_bayes(
        ...     df["hours"].to_numpy(), df[["load"]].to_numpy(),
        ...     priors={"coef_0": sp.Normal.from_params([0.5, 0.5])})
        >>> bool(np.allclose(model.params, same.params))
        True
        """
        from surpyval.bayes.cox import fit_from_df as _fit_from_df

        return _fit_from_df(
            self,
            df,
            priors=priors,
            tie_method=tie_method,
            breakpoints=breakpoints,
            baseline_prior=baseline_prior,
            baseline_strength=baseline_strength,
            importance=importance,
            method=method,
            x_col=x_col,
            Z_cols=Z_cols,
            c_col=c_col,
            n_col=n_col,
            formula=formula,
            strata_col=strata_col,
            tl_col=tl_col,
            **options,
        )

    @refuses_other_letters()
    @dataframe_covariates
    def fit_case_cohort(
        self,
        x: npt.ArrayLike,
        Z: npt.ArrayLike,
        subcohort: npt.ArrayLike,
        cohort_size: Any,
        c: npt.ArrayLike | None = None,
        tl: npt.ArrayLike | None = None,
        method: str = "prentice",
        sampling_strata: npt.ArrayLike | None = None,
        robust: bool = False,
        tie_method: str = "efron",
        tol: float = 1e-10,
    ) -> Any:
        """Fits the Cox model to a case-cohort sample: a random subcohort
        of the cohort plus every case from outside it, with the
        estimators of R's ``survival::cch`` (Prentice, Self-Prentice,
        Lin-Ying, Borgan I and II) and Barlow's weighting, each with its
        design-based variance. See
        :func:`~surpyval.univariate.regression.proportional_hazards.case_cohort.fit_case_cohort`
        for the estimators, their variances and the arguments.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import CoxPH
        >>> rng = np.random.default_rng(1)
        >>> z = rng.normal(size=2000)
        >>> t = rng.exponential(1 / (0.02 * np.exp(0.7 * z)))
        >>> x, c = np.minimum(t, 10.0), (t > 10.0).astype(int)
        >>> sub = rng.random(2000) < 0.15
        >>> keep = sub | (c == 0)
        >>> model = CoxPH.fit_case_cohort(
        ...     x[keep], z[keep], subcohort=sub[keep], cohort_size=2000,
        ...     c=c[keep],
        ... )
        >>> model.params.round(3), model.standard_errors().round(3)
        (array([0.71]), array([0.089]))
        """
        from .case_cohort import fit_case_cohort

        return fit_case_cohort(
            x,
            Z,
            subcohort,
            cohort_size,
            c=c,
            tl=tl,
            method=method,
            sampling_strata=sampling_strata,
            robust=robust,
            tie_method=tie_method,
            tol=tol,
        )

    @refuses_other_letters()
    @dataframe_covariates
    def fit_nested_case_control(
        self,
        Z: npt.ArrayLike,
        case: npt.ArrayLike,
        sets: npt.ArrayLike,
        tie_method: str = "exact",
        tol: float = 1e-10,
        x: npt.ArrayLike | None = None,
        at_risk: npt.ArrayLike | None = None,
    ) -> Any:
        """Fits the Cox model to a nested case-control sample, each case
        with the controls drawn from its risk set (a matched set), by the
        conditional logistic likelihood, as R's ``survival::clogit``.
        Given each set's event time ``x`` and how many of the cohort were
        ``at_risk`` then, also the baseline hazard, so the curves and
        their bounds. See
        :func:`~surpyval.univariate.regression.proportional_hazards.case_cohort.fit_nested_case_control`.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import CoxPH
        >>> Z = np.array([1.2, 0.1, -0.4, 0.8, 0.3, -1.0, 0.0, 0.5, -0.2])
        >>> case = np.array([1, 0, 0, 1, 0, 0, 1, 0, 0])
        >>> sets = np.repeat([1, 2, 3], 3)
        >>> model = CoxPH.fit_nested_case_control(Z, case, sets)
        >>> model.params.round(3)
        array([2.146])

        With 50, 41 and 30 of the cohort at risk at the three event times,
        the survival curve of a unit at ``Z = 0``, and its bounds:

        >>> model = CoxPH.fit_nested_case_control(
        ...     Z, case, sets, x=2.0 * sets, at_risk=np.repeat([50, 41, 30], 3)
        ... )
        >>> model.sf([2, 4, 6], [0]).round(3)
        array([0.996, 0.986, 0.965])
        >>> model.cb(6, [0]).round(3)
        array([0.746, 0.996])
        """
        from .case_cohort import fit_nested_case_control

        return fit_nested_case_control(
            self, Z, case, sets, tie_method, tol, x, at_risk
        )

    @penalty_argument("_fit_penalised", firth="_fit_firth", groups=True)
    @dataframe_covariates
    @takes_unit
    @accepts_surpyval_data
    def fit(
        self,
        x: npt.ArrayLike,
        Z: npt.ArrayLike,
        c: npt.ArrayLike | None = None,
        n: npt.ArrayLike | None = None,
        tl: npt.ArrayLike | None = None,
        tie_method: str = "efron",
        tol: float = 1e-10,
        strata: npt.ArrayLike | None = None,
        center: bool = False,
        w: npt.ArrayLike | float | None = None,
        time_interaction: dict | None = None,
        tr: npt.ArrayLike | None = None,
        e: npt.ArrayLike | None = None,
        masked: str = "refuse",
    ) -> Any:
        """
        Fits Cox Proportional Hazards model to the provided data.

        Every kind of row is taken. Exact and right-censored rows, with
        or without left truncation, are fitted by Cox's partial
        likelihood, as always. A left-censored (``c = -1``) or
        interval-censored (``c = 2``) row, or a right-truncation time
        ``tr``, cannot enter the partial likelihood, so such data are
        fitted by the full likelihood with a non-parametric
        (NPMLE) baseline on the Turnbull intervals, returning a
        :class:`~surpyval.univariate.regression.proportional_hazards.cox_npmle.CoxNPMLEModel`.
        Every model says which was used in ``estimator``
        (``"partial likelihood"`` or ``"NPMLE"``). With causes
        ``e`` the model is the cause-specific one: each cause has its
        own coefficients, by the partial likelihood (a
        ``CompetingRisksProportionalHazards``, one Cox fit per cause)
        or by the full likelihood (one joint fit of every cause).

        Parameters
        ----------

        x: array-like
            The observed times of the events.
        Z: array-like
            The covariates of the model, one row per observation. Rows with
            a missing or infinite covariate are dropped, with a warning. A
            column whose coefficient the partial likelihood cannot
            determine -- a constant column (a Cox model has no
            intercept), one constant within each stratum, or a linear
            combination of the others (every level of a factor, with no
            intercept) -- is aliased, as R's ``coxph`` does: the fit runs
            on the other columns, its coefficient and p-value are ``nan``
            (``model.aliased`` lists it), predictions take it as 0, and
            one warning names it (#476).
        c: array-like, optional
            The censoring indicator. 0 if observed (event),
            1 if right-censored. Defaults to all observed. An exactly
            observed time must be finite. Left-censored (-1) and
            interval-censored (2) rows are fitted by the full likelihood,
            as said above.
        n: array-like, optional
            The number of observations at each time point.
        tl: array-like, optional
            The left-truncation times of the observations.
        tie_method: str, optional
            The method to use for tie handling. One of ``'efron'``
            (default), ``'breslow'``, ``'exact'`` (the average-over-orderings
            exact partial likelihood, for ties from coarse rounding of
            continuous time) or ``'kalbfleisch-prentice'`` (alias ``'kp'`` --
            the exact discrete/conditional-logistic likelihood, for genuinely
            discrete time). Without ties they all agree. With ties Efron is
            far closer to the exact likelihood than Breslow, which biases
            coefficients towards zero, at almost no extra cost; the baseline
            hazard then uses the matching Efron (Fleming-Harrington style)
            increments. ``'exact'`` removes the remaining bias under heavy
            ties at several times the cost.
        tol: float, optional
            The convergence tolerance. The coefficients are found by
            Newton-Raphson with step-halving on the partial
            log-likelihood (as R's ``coxph`` and lifelines), which stops
            once a step is at most ``tol`` standard errors long (measured
            by the observed information), leaving an error of the order of
            its square. Should Newton-Raphson fail -- as it does where the
            likelihood has no finite maximum -- the score is root-found
            instead, to a relative change in ``beta`` of ``tol``.
        strata: array-like, optional
            Stratum label for each observation. When supplied the model is
            *stratified*: a separate baseline hazard is estimated per stratum
            while the coefficients ``beta`` are shared. The partial likelihood
            is summed within strata (risk sets never cross a stratum boundary),
            which is the standard remedy when proportional hazards fails for a
            nuisance covariate that you would rather not model. Prediction
            (``hf``/``Hf``/``sf``/``ff``/``df``) then takes a ``stratum``
            argument to select that stratum's baseline. Observations with a
            missing label (``None``, ``NaN`` or pandas ``NA``) are dropped,
            with a warning. A stratum in which no unit failed is fitted
            (its survival reads 1, with bounds ``[1, 1]``) with one
            warning naming every such stratum and its number of units:
            its baseline survival is undefined. Merge it with another
            stratum, or drop the stratification.
        center: bool, optional
            ``False`` (the default) reports the baseline (``h0``, ``H0``,
            each stratum's) at ``Z = 0``; ``True`` reports it at the
            covariate means, stored as ``model.center`` (as R's ``coxph``
            and ``basehaz(fit)``), and ``phi(Z)`` is then relative to them.
            The fit runs on centred covariates either way, so the
            coefficients and predictions are the same; the default refuses,
            with a ``ValueError``, covariates so far from 0 that the
            baseline there over- or underflows.
        w: array-like or float, optional
            Sampling, propensity or censoring weights, one positive number
            per row (beside its count ``n``). The fit maximises the
            weighted partial likelihood (ties as R's ``coxph`` takes them
            with weights: each of the tied deaths at their mean weight),
            and ``covariance()`` is the robust (Lin-Wei sandwich)
            covariance, as R's ``coxph(..., weights = w, robust =
            TRUE)``; ``robust_covariance(cluster)`` sums it within
            clusters. ``tie_method`` ``'efron'`` or ``'breslow'``, no
            ``strata``; the information criteria, the residuals and
            ``diagnose()`` refuse (see :doc:`/Weighted Data`).
        time_interaction: dict, optional
            Time-varying coefficients, for a covariate whose effect
            changes with time (one that fails the proportional-hazards
            test of ``diagnose()``): ``{column: g}`` gives that column of
            ``Z`` the coefficient :math:`\\beta + \\gamma g(t)`, with
            ``g`` ``"t"``, ``"log"`` or a function of time (vectorised,
            finite at every event time), several of one column in a list.
            A column is its position in ``Z``, or its name for a ``Z``
            with named columns (a DataFrame, ``fit_from_df``). The rows
            are split at the event times and fitted with :meth:`fit_tvc`
            with the extra covariates ``Z_j g(t)``, exactly R's
            ``coxph(Surv(time, status) ~ z + tt(z), tt = function(z, t,
            ...) z * g(t))``. The model returned is a
            :class:`~surpyval.univariate.regression.proportional_hazards.time_interaction.TimeVaryingCoefficientModel`:
            its coefficients are the covariates' then the interactions'
            (``karno:log(t)``), ``time_varying_effect()`` gives
            :math:`\\beta(t)` with Wald bounds, and its predictions at
            ``Z`` use :math:`\\beta(t)` at each time. The split has
            about one row per event time for each row whose interacting
            covariates are not all 0, so it grows as rows times events.
            Default ``None``, proportional hazards.

        tr: array-like, optional
            Right-truncation times: a row is in the data only because its
            event (of any cause) came by ``tr``, and its likelihood is
            divided by the probability of that. Takes the full-likelihood
            route. Where every row is right truncated, the data say
            nothing after the largest ``tr``: the curves are those of
            units known to fail by then, ``nan`` after it, with a
            warning.
        e: array-like, optional
            The cause of each failure, for competing risks; ``None`` (or
            ``NaN``) for a right-censored row. Each cause gets its own
            coefficients, which multiply its own hazard; ``cif(x, Z,
            event)`` gives a cause's cumulative incidence.
        masked: str, optional
            For the full-likelihood route with causes, a failure with no
            cause in ``e``: ``"refuse"`` (the default) or ``"include"``
            (counted as a failure from some cause in its window; assumes
            whether a cause was recorded does not depend on which cause
            it was).

        Returns
        -------

        model: SemiParametricRegressionModel
            The fitted model: ``params`` (also ``beta``) are the
            coefficients and ``p_values`` their Wald p-values; the
            baseline (``h0``, ``H0``) is that of a unit at ``center``
            (zeros unless ``center=True``).

        Raises
        ------
        NoFiniteMaximumError
            If a covariate, or a combination of them, separates the
            events from the survivors, as a group in which nothing failed
            does: the partial likelihood then rises for ever as the
            coefficients run off, and there is no best estimate. It is a
            ``ValueError``. The message names the covariates and which way
            they run, and what to do instead (``firth=True``, a
            ``penalizer``, :meth:`fit_bayes`). It is proven from the data
            in exact arithmetic before it is said. A covariate that falls
            short of separating the events by less than 1e-7 of its
            spread is fitted, with a "No finite maximum" warning.

        Examples
        --------
        In the Rossi recidivism data ``arrest`` is 1 for a subject
        arrested during follow-up, so the censoring flag is
        ``1 - arrest``:

        >>> from surpyval import CoxPH
        >>> from surpyval.datasets import load_rossi_static
        >>> df = load_rossi_static()
        >>> x, c = df["week"].values, 1 - df["arrest"].values
        >>> Z = df[["fin", "age", "prio"]].values
        >>> model = CoxPH.fit(x, Z, c=c)
        >>> model.params.round(4)
        array([-0.347 , -0.0671,  0.0969])
        >>> model.p_values.round(4)
        array([0.0682, 0.0013, 0.0004])
        >>> model.sf([20, 52], [1, 25, 3]).round(4)
        array([0.9326, 0.7963])
        """
        from .cox_npmle import MASKED, MASKED_NOTE, needs_full_likelihood

        # Checked whichever likelihood the data take: an unknown value
        # was ignored where the option was not used (principle 2).
        check_option("masked", masked, MASKED, MASKED_NOTE)
        self._resolve_func_generator(tie_method)
        if needs_full_likelihood(x, c, tr, masked):
            return self._fit_full_likelihood(
                x,
                Z,
                c,
                n,
                tl,
                tr,
                e,
                masked,
                tol,
                strata,
                center,
                w,
                time_interaction,
            )
        if e is not None:
            return self._fit_cause_specific(
                x,
                Z,
                e,
                c,
                n,
                tl,
                tie_method,
                tol,
                strata,
                center,
                w,
                time_interaction,
            )
        if time_interaction is not None:
            from .time_interaction import fit_time_interaction

            return fit_time_interaction(
                self,
                x,
                Z,
                c,
                n,
                tl,
                tie_method,
                tol,
                strata,
                center,
                w,
                time_interaction,
            )

        func_generator = self._resolve_func_generator(tie_method)

        if w is not None:
            from ._weighted_cox import fit_weighted_cox

            if strata is not None:
                from surpyval.utils.weights import refuse_weighted

                raise refuse_weighted(
                    "A stratified Cox fit",
                    "its weighted form is not built yet",
                    "Fit each stratum with w, or put the stratum in Z.",
                )
            return fit_weighted_cox(x, Z, c, n, tl, w, tie_method, tol, center)

        if strata is not None:
            return self._fit_stratified(
                x, Z, c, n, tl, tie_method, tol, strata, func_generator, center
            )

        x, c, n, tl, Z = validate_coxph(x, c, n, Z, tl, tie_method)
        _require_an_event(c, n)

        # Good initial guess assumes no impact
        beta_init = np.zeros(Z.shape[1])

        # Fitted on centred covariates, so exp(beta'Z) cannot overflow on a
        # column far from 0 (#459); see ``covariate_center``.
        mean = covariate_center(Z, n)
        Zc = Z - mean
        likelihood_args = (x, Zc, c, n, tl)
        neg_ll, jac = func_generator(*likelihood_args)

        res, p_values, se, aliased, covariance = _solve_beta_and_p_values(
            neg_ll,
            jac,
            beta_init,
            tol,
            Z,
            n,
            float(n[c == 0].sum()),
            risk_sets=(x, c, tl, tie_method),
            ways=cox_ways(tie_method),
        )

        model = SemiParametricRegressionModel("Cox", "Semi-Parametric")
        model._neg_ll = float(neg_ll(res.x))
        model.p_values = p_values
        model._se = se
        model._covariance = covariance
        # Kept as what they are built from, so the model pickles (#573)
        model.neg_ll_of = Rebuilt(
            func_generator, likelihood_args, item=0, built=neg_ll
        )
        # BIC's sample size, the events (R's ``nobs.coxph``, ``nevent``).
        model._ic_n = ic_sample_size(c, n)
        model.jac = Rebuilt(func_generator, likelihood_args, item=1, built=jac)
        model.tie_method = tie_method
        model.baseline_method = _baseline_method(tie_method)
        model.res = res
        model.maximum = res.maximum
        model.maximum_gap = res.maximum_gap
        model.beta = copy(res.x)
        model.params = res.x
        if aliased.size:
            # Reported as nan (R's NA); ``res.x`` keeps the 0 the
            # predictions use (#476).
            model.beta = np.array(res.x, dtype=float)
            model.beta[aliased] = np.nan
            model.params = model.beta.copy()

        # Retain the per-observation training data (before ``baseline``
        # reassigns ``x`` to the unique event times) so the model can compute
        # residuals (Schoenfeld, martingale, ...) and the proportional-
        # hazards test.
        model._fit_data = {
            "x": np.asarray(x, dtype=float),
            "c": np.asarray(c, dtype=int),
            "n": np.asarray(n, dtype=float),
            "Z": np.asarray(Z, dtype=float),
            "tl": np.asarray(tl, dtype=float),
        }

        # The baseline of a unit at the centre, moved to Z = 0 by default.
        x, r, d, h0 = self.baseline(res.x, x, c, n, Zc, tl, tie_method)
        moved = False
        if not center:
            # Kept at the centre, with a warning, where a fit with no
            # finite maximum cannot be moved to Z = 0.
            [(r, h0)], moved = baselines_at_origin(
                res.x, mean, Z, [(r, h0)], res.maximum
            )
        model.center = np.zeros_like(mean) if moved else mean
        # Where the fit centred, for the residuals and diagnostics.
        model._fit_center = mean
        model.x = x
        model.r = r
        model.d = d
        model.tl = tl
        model.h0 = h0
        model.H0 = model.h0.cumsum()
        # The fit's own tol, for the bootstrap's refits
        model._fit_tol = tol

        return model

    @staticmethod
    def _fit_full_likelihood(
        x: Any,
        Z: Any,
        c: Any,
        n: Any,
        tl: Any,
        tr: Any,
        e: Any,
        masked: str,
        tol: float,
        strata: Any,
        center: bool,
        w: Any,
        time_interaction: Any,
    ) -> Any:
        """The full-likelihood route (``cox_npmle``): left- or
        interval-censored rows, or right truncation."""
        from .cox_npmle import fit_npmle, parse

        for name, value, instead in (
            ("strata", strata, "put the stratum in Z"),
            (
                "w",
                w,
                "weights are not built for this route, but the parametric "
                "regressions (WeibullPH, WeibullAFT) take them with every "
                "kind of censoring and truncation",
            ),
            (
                "time_interaction",
                time_interaction,
                "fit a parametric model (e.g. WeibullPH) with the "
                "interaction as a covariate",
            ),
        ):
            if value is not None:
                raise ValueError(
                    f"CoxPH takes {name!r} with exact and right-censored "
                    "data only (the partial likelihood); with left- or "
                    "interval-censored rows or right truncation ('tr') the "
                    "fit is "
                    f"by the full likelihood, which has no {name!r}: "
                    f"{instead}."
                )
        rows, causes, single = parse(x, Z, c, n, tl, tr, e, masked)
        return fit_npmle(rows, causes, single, tol=tol, center=center)

    @staticmethod
    def _fit_cause_specific(
        x: Any,
        Z: Any,
        e: Any,
        c: Any,
        n: Any,
        tl: Any,
        tie_method: str,
        tol: float,
        strata: Any,
        center: bool,
        w: Any,
        time_interaction: Any,
    ) -> Any:
        """Exact and right-censored data with causes: the cause-specific
        Cox model by the partial likelihood, one fit per cause
        (``CompetingRisksProportionalHazards(model="Cox")``)."""
        from surpyval.univariate.competing_risks import (
            CompetingRisksProportionalHazards,
        )

        if strata is not None or time_interaction is not None:
            raise ValueError(
                "CoxPH with causes e takes no 'strata' or "
                "'time_interaction'; fit each cause with CoxPH (the other "
                "causes as right censored) to use them."
            )
        if tol != 1e-10:
            raise ValueError(
                "CoxPH with causes e uses each cause's default tolerance; "
                "leave 'tol' at its default."
            )
        return CompetingRisksProportionalHazards.fit(
            x,
            Z,
            e,
            c=c,
            n=n,
            model="Cox",
            tie_method=tie_method,
            center=center,
            w=w,
            tl=tl,
        )

    def _fit_stratified(
        self,
        x: npt.ArrayLike,
        Z: npt.ArrayLike,
        c: npt.ArrayLike | None,
        n: npt.ArrayLike | None,
        tl: npt.ArrayLike | None,
        tie_method: str,
        tol: float,
        strata: npt.ArrayLike,
        func_generator: Callable,
        center: bool = False,
    ) -> SemiParametricRegressionModel:
        """Fit a stratified Cox model (shared ``beta``, per-stratum baseline).

        Each stratum is validated and turned into its own partial-likelihood
        generator; the generators are summed (see :func:`_combine_generators`)
        so the score equations are solved once for the shared coefficients.
        A separate baseline hazard is then estimated within each stratum.
        """
        positions: list = []
        labels, validated = _stratified_rows(
            x, Z, c, n, tl, tie_method, strata, rows=positions
        )
        n_params = validated[0][5].shape[1]
        # One centre for every stratum, the mean over all the rows (as R's
        # coxph), so the strata's baselines stay comparable (#459).
        mean = covariate_center(
            np.vstack([v[5] for v in validated]),
            np.concatenate([v[3] for v in validated]),
        )
        per_stratum = []
        for s, xs, cs, ns_, tls, Zs in validated:
            Zcs = Zs - mean
            gen = func_generator(xs, Zcs, cs, ns_, tls)
            per_stratum.append((s, gen, (xs, cs, ns_, Zcs, tls)))

        gens = [g for _, g, _ in per_stratum]
        neg_ll, jac = _combine_generators(gens)
        strata_args = (
            func_generator,
            [
                (xs, Zcs, cs, ns_, tls)
                for _, _, (xs, cs, ns_, Zcs, tls) in per_stratum
            ],
        )

        beta_init = np.zeros(n_params)
        res, p_values, se, aliased, covariance = _solve_beta_and_p_values(
            neg_ll,
            jac,
            beta_init,
            tol,
            # The covariates, counts and strata, for the aliasing check.
            np.vstack([v[5] for v in validated]),
            np.concatenate([v[3] for v in validated]),
            sum(
                float(data[2][data[1] == 0].sum())
                for _, _, data in per_stratum
            ),
            np.concatenate(
                [np.full(len(v[1]), k) for k, v in enumerate(validated)]
            ),
            risk_sets=(
                np.concatenate([v[1] for v in validated]),
                np.concatenate([v[2] for v in validated]),
                np.concatenate([v[4] for v in validated]),
                tie_method,
            ),
            ways=cox_ways(tie_method),
        )

        model = SemiParametricRegressionModel("Cox", "Semi-Parametric")
        model._neg_ll = float(neg_ll(res.x))
        model.p_values = p_values
        model._se = se
        model._covariance = covariance
        # Kept as what they are built from, so the model pickles (#573)
        model.neg_ll_of = Rebuilt(
            combined_generators, strata_args, item=0, built=neg_ll
        )
        model._ic_n = ic_sample_size(
            np.concatenate([v[2] for v in validated]),
            np.concatenate([v[3] for v in validated]),
        )
        model.jac = Rebuilt(
            combined_generators, strata_args, item=1, built=jac
        )
        model.tie_method = tie_method
        model.baseline_method = _baseline_method(tie_method)
        model.res = res
        model.maximum = res.maximum
        model.maximum_gap = res.maximum_gap
        model.beta = copy(res.x)
        model.params = res.x
        if aliased.size:
            # Reported as nan (R's NA); ``res.x`` keeps the 0 the
            # predictions use (#476).
            model.beta = np.array(res.x, dtype=float)
            model.beta[aliased] = np.nan
            model.params = model.beta.copy()
        model.is_stratified = True
        model.strata_labels = list(labels)
        # The rows kept, in the order given (as an unstratified fit keeps
        # them), each with its stratum's position in ``strata_labels``:
        # the residuals and diagnostics work within each stratum's risk
        # sets from these.
        model._fit_data = _stratified_fit_data(validated, positions)
        model._fit_center = mean
        # The fit's own tol, for the bootstrap's refits
        model._fit_tol = tol

        _stratified_baselines(
            self,
            model,
            res.x,
            mean,
            validated,
            per_stratum,
            labels,
            tie_method,
            center,
        )

        return model

    fit_penalised = penalised_entry(
        "_fit_penalised",
        "call fit(..., penalizer=...); its default was penalizer=0.1",
    )

    @dataframe_covariates
    @takes_unit
    @accepts_surpyval_data
    def _fit_penalised(
        self,
        x: npt.ArrayLike,
        Z: npt.ArrayLike,
        c: npt.ArrayLike | None = None,
        n: npt.ArrayLike | None = None,
        tl: npt.ArrayLike | None = None,
        penalizer: float | npt.ArrayLike = 0.1,
        l1_ratio: float = 0.0,
        standardise: bool = True,
        tie_method: str = "efron",
        center: bool = False,
        tol: float = 1e-10,
        strata: npt.ArrayLike | None = None,
        w: npt.ArrayLike | float | None = None,
        tr: npt.ArrayLike | None = None,
        t: npt.ArrayLike | None = None,
        penalty_groups: Any = None,
    ) -> SemiParametricRegressionModel:
        """
        Fit the Cox model with a ridge, lasso or elastic-net penalty on the
        coefficients: for many covariates, or correlated ones, where the
        unpenalised fit is unstable or does not exist.

        The fit minimises the negative partial log-likelihood divided by
        the number of units ``N`` (the sum of ``n``) plus

        .. math::
            \\sum_j \\lambda_j \\left( \\frac{1 - a}{2} \\beta_j^2
            + a |\\beta_j| \\right),

        with :math:`\\lambda_j` the ``penalizer`` and :math:`a` the
        ``l1_ratio``: glmnet's objective for the Cox model (Simon et al.
        2011) and lifelines' ``CoxPHFitter(penalizer, l1_ratio)``. A lasso
        or elastic-net penalty sets some coefficients exactly to 0. The
        L1 part is minimised exactly, not smoothed: each coefficient is
        the difference of two non-negative parts (L-BFGS-B), then polished
        by Newton steps on those not at 0, with the optimality conditions
        of those at 0 checked; ``model.maximum`` is ``"not proven"`` when
        they hold.

        A penalised model predicts like any Cox model (``sf``, ``hf``,
        ...), but has no standard errors, covariance, p-values or
        confidence bounds: the estimates are biased towards 0 by design,
        and intervals from the penalised curvature would not have their
        stated coverage. Those calls raise an error saying so (its
        ``summary()`` has them as ``nan``). For inference, refit the
        unpenalised model on covariates chosen before seeing the data.

        Parameters
        ----------
        x, Z, c, n, tl : array_like
            As for :meth:`fit` (observed and right-censored rows, with
            delayed entry ``tl``: a unit enters the risk sets at its
            ``tl``, as for start-stop rows ``Surv(start, stop, event)``).
            ``N`` counts rows, weighted by ``n``: for start-stop data,
            where one subject has several rows, it is the number of rows,
            as glmnet's, not of subjects.
        penalizer : float or array_like, optional
            :math:`\\lambda`: one value, or one per column of ``Z`` (0
            leaves that coefficient unpenalised). Default 0.1.
        l1_ratio : float, optional
            :math:`a`, from 0 (ridge, the default) to 1 (lasso).
        standardise : bool, optional
            ``True`` (the default, as glmnet and lifelines) penalises the
            coefficients of the covariates divided by their standard
            deviations (count-weighted, divisor ``N``), so the penalty
            does not depend on their units; the coefficients are reported
            on the covariates' own scale either way. ``False`` penalises
            the coefficients as they are. The divisor is glmnet's ``N``,
            not lifelines' ``N - 1``, because the objective is glmnet's
            (the mean negative partial log-likelihood plus the penalty);
            lifelines' standard deviations are larger by
            :math:`\\sqrt{N / (N - 1)}` (0.5% at ``N = 100``, 5% at ``N =
            10``), so its penalty is that much stronger. To reproduce a
            lifelines fit, pass ``Z / Z.std(axis=0, ddof=1)`` with
            ``standardise=False`` and divide the coefficients by the same
            standard deviations.
        tie_method : str, optional
            As for :meth:`fit`. Default ``"efron"`` (glmnet's default is
            Breslow's).
        center : bool, optional
            As for :meth:`fit`.
        tol : float, optional
            The optimality tolerance on the gradient of the objective.
        strata : array_like, optional
            As for :meth:`fit`: a stratum label per row, a baseline hazard
            per stratum and one set of coefficients (glmnet's
            ``stratifySurv``). ``N`` is the number of units over all the
            strata, and the covariates are standardised over all the
            rows, not within each stratum.
        w : array_like, optional
            Sampling, propensity or censoring weights, one positive
            number per row (or one for every row). The partial
            likelihood is the weighted one of :meth:`fit` with ``w``
            (each row's death and risk-set terms multiplied by ``n * w``,
            ties as R's ``coxph`` takes them with weights), ``N`` is
            :math:`N_w = \\sum n w` and the covariates are centred and
            standardised weighted by ``n * w`` (divisor :math:`N_w`):
            glmnet's ``weights``, which it matches. So ``w`` and ``c *
            w`` give the same fit, and whole-number weights the fit of
            the rows repeated. As every penalised fit, a weighted one
            has no standard errors (robust ones included) or bounds; its
            ``aic`` and ``bic`` are refused, as for every weighted fit.
            Not with ``strata`` (refused, as for :meth:`fit`).
        tr, t : array_like, optional
            Refused when they truncate on the right (a finite upper
            bound): the partial likelihood has no term for right
            truncation (:meth:`fit` without a penalty takes it, by the full
            likelihood). The parametric penalised fits
            (``WeibullPH.fit_penalised`` and the other PH, AFT and PO
            families) take it. A ``t`` with no upper bounds gives the left
            truncation ``tl``.
        penalty_groups : array_like or dict, optional
            Groups of columns that enter or leave together: see
            ``penalty_groups`` of :meth:`fit`, and
            :mod:`~surpyval.univariate.regression._group_penalty`.

        Returns
        -------
        SemiParametricRegressionModel
            The fitted model, with ``penalty`` recording the
            ``penalizer`` (per column), ``l1_ratio``, ``standardise`` and
            the columns' ``scale``.

        Examples
        --------
        >>> from surpyval import CoxPH
        >>> from surpyval.datasets import load_rossi_static
        >>> df = load_rossi_static()
        >>> x, c = df["week"].values, 1 - df["arrest"].values
        >>> Z = df[["fin", "age", "race", "wexp", "mar", "paro", "prio"]]
        >>> lasso = CoxPH.fit(
        ...     x, Z.values, c=c, penalizer=0.05, l1_ratio=1.0
        ... )
        >>> lasso.params.round(4)
        array([ 0.    , -0.0235,  0.    , -0.0442,  0.    ,  0.    ,  0.0451])
        """
        from .cox_penalised import fit_cox_penalised

        return fit_cox_penalised(
            self,
            x,
            Z,
            c,
            n,
            tl,
            penalizer,
            l1_ratio,
            standardise,
            tie_method,
            center,
            tol,
            strata,
            w,
            tr,
            t,
            penalty_groups=penalty_groups,
        )

    fit_firth = penalised_entry(
        "_fit_firth",
        "call fit(..., firth=True)",
    )

    @dataframe_covariates
    @takes_unit
    @accepts_surpyval_data
    def _fit_firth(
        self,
        x: npt.ArrayLike,
        Z: npt.ArrayLike,
        c: npt.ArrayLike | None = None,
        n: npt.ArrayLike | None = None,
        tl: npt.ArrayLike | None = None,
        strata: npt.ArrayLike | None = None,
        alpha_ci: float = 0.05,
        profile: bool = True,
        center: bool = False,
        tol: float = 1e-10,
    ) -> SemiParametricRegressionModel:
        """
        Fit the Cox model with Firth's penalty (Heinze and Schemper
        2001): finite estimates, with intervals and tests, where a
        covariate separates the events from the survivors.

        When every event at each event time has the largest (or the
        smallest) value of a covariate in its risk set -- every death in
        one group, say -- the partial likelihood keeps increasing as that
        coefficient grows, and :meth:`fit` refuses the data.
        Firth's fit maximises the partial log-likelihood plus half the
        log determinant of its information,

        .. math::
            \\ell^*(\\beta) = \\ell(\\beta) + \\tfrac{1}{2}
            \\log |I(\\beta)|,

        Jeffreys' prior. The information falls to 0 as a coefficient runs
        off, so the penalty keeps the estimate finite; where the data
        carry the coefficients it changes them little, and it removes the
        first-order bias of the maximum likelihood estimate in small
        samples. Ties are Breslow's, as R's ``coxphf`` (its only ones).

        Unlike :meth:`fit_penalised`, the fit has inference: the
        standard errors and ``covariance()`` are the inverse of the
        partial likelihood's information at the estimate (``coxphf``'s);
        the intervals and p-values are by the profile penalised
        likelihood (``coxphf``'s ``pl=TRUE``), which follows the
        asymmetric shape of the likelihood where the Wald ones do not;
        and ``likelihood_ratio_test()`` is the penalised
        likelihood-ratio test of every coefficient being 0. They agree
        with ``coxphf`` to 1e-6 (coefficients, standard errors) and 1e-5
        (bounds).

        Parameters
        ----------
        x : array_like
            As for :meth:`fit`.
        Z : array_like
            As for :meth:`fit`. A column the partial likelihood cannot
            determine (a constant one, one constant within each stratum,
            or a combination of the others) is refused, not aliased:
            the penalty has no value there.
        c : array_like, optional
            As for :meth:`fit` (0 an event, 1 right censored).
        n : array_like, optional
            As for :meth:`fit`.
        tl : array_like, optional
            Delayed entry, as for :meth:`fit`; with ``tl`` the start
            times, ``x`` the stop times, the rows are start-stop
            intervals (``Surv(start, stop, event)``).
        strata : array_like, optional
            As for :meth:`fit`: one set of coefficients, a baseline per
            stratum; the penalty is of the information summed over the
            strata.
        alpha_ci : float, optional
            The intervals' total tail probability. Default 0.05.
        profile : bool, optional
            ``True`` (the default) gives profile penalised-likelihood
            intervals and penalised likelihood-ratio p-values; ``False``
            Wald's, from ``covariance()`` (``coxphf``'s ``pl=FALSE``),
            which is faster: each profile bound is a search over refits.
        center : bool, optional
            As for :meth:`fit`.
        tol : float, optional
            The convergence tolerance: the Newton step, in standardised
            coefficients, and the Newton decrement.

        Returns
        -------
        SemiParametricRegressionModel
            The fitted model. ``params`` are the Firth estimates,
            ``p_values`` the tests of ``model.firth.p_values``, and
            ``model.firth`` (a
            :class:`~surpyval.univariate.regression.proportional_hazards.cox_firth.FirthResult`)
            holds the intervals (``lower``, ``upper``), the Wald ones
            beside them and the penalised log-likelihoods. ``summary()``
            shows the profile intervals at ``alpha_ci``. ``neg_ll()`` is
            the unpenalised partial likelihood at the estimate;
            ``likelihood_ratio_test()`` is the penalised test.

        Notes
        -----
        ``aic()``, ``bic()`` and ``aic_c()`` refuse (a ``FirthRefusal``,
        a ``ValueError``): the penalised likelihood is not a likelihood
        to compare models by. Refit with :meth:`fit` for them, or use
        ``likelihood_ratio_test()``.

        Examples
        --------
        Every death in the group ``z1 = 1``, so the ordinary coefficient
        of ``z1`` is infinite:

        >>> import numpy as np
        >>> from surpyval import CoxPH
        >>> x = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
        >>> c = np.array([0, 0, 1, 0, 1, 1, 0, 1, 1, 1])
        >>> Z = np.array([[1, 0.5], [1, -1.2], [0, 0.3], [1, 0.8],
        ...               [0, -0.4], [1, 1.1], [1, -0.6], [0, 0.9],
        ...               [0, 0.2], [1, -0.1]])
        >>> model = CoxPH.fit(x, Z, c=c, firth=True)
        >>> model.params.round(3)
        array([ 1.924, -0.246])
        >>> model.firth.lower.round(3), model.firth.upper.round(3)
        (array([-0.38 , -1.658]), array([6.822, 1.089]))
        """
        from .cox_firth import fit_cox_firth

        return fit_cox_firth(
            self, x, Z, c, n, tl, strata, alpha_ci, profile, center, tol
        )

    @penalty_from_df
    @takes_unit
    def fit_from_df(
        self,
        df: pd.DataFrame,
        x_col: str | None = None,
        Z_cols: str | list[str] | None = None,
        c_col: str | None = None,
        n_col: str | None = None,
        formula: str | None = None,
        tie_method: str = "efron",
        strata_col: str | None = None,
        tl_col: str | None = None,
        center: bool = False,
        w_col: str | None = None,
        time_interaction: dict | None = None,
        xl_col: str | None = None,
        xr_col: str | None = None,
        tr_col: str | None = None,
        e_col: str | None = None,
        masked: str = "refuse",
    ) -> Any:
        """
        Fits a Cox PH model using a pandas dataframe as the input.

        Parameters
        ----------

        df: pandas.DataFrame
            The dataframe containing the data.
        x_col: str
            The column name of the observed times.
        Z_cols: str or list of str, optional
            The column name(s) of the covariates. Give this or ``formula``.
        c_col: str, optional
            The column name of the censoring indicator.
        n_col: str, optional
            The column name of the number of observations at each time point.
        formula: str, optional
            A ``formulaic`` formula for the covariates (e.g.
            ``"age + site"``), instead of ``Z_cols``; categorical columns get
            reference-level coding. Rows with a missing covariate (in
            ``Z_cols`` or a formula column) are dropped, with a warning.
        tie_method: str, optional
            The tie-handling method: ``'efron'`` (default), ``'breslow'``,
            ``'exact'`` or ``'kalbfleisch-prentice'`` (alias ``'kp'``). See
            :meth:`fit`.
        strata_col: str, optional
            The column name of the stratum label. When supplied the model is
            fitted stratified (a separate baseline hazard per stratum, shared
            coefficients); see :meth:`fit`. Rows with a missing label are
            dropped, with a warning.
        tl_col: str, optional
            The column name of the left-truncation (delayed-entry) times,
            passed to :meth:`fit` as ``tl``. A subject enters the risk sets
            only after its entry time.
        center: bool, optional
            Report the baseline at the covariate means (``model.center``)
            instead of at ``Z = 0``; see :meth:`fit`.
        w_col: str, optional
            The column name of the sampling, propensity or censoring
            weights, passed to :meth:`fit` as ``w`` (lifelines'
            ``weights_col``). A row dropped for a missing covariate drops
            its weight with it, so the fit is ``fit(..., w=)`` of the rows
            kept.
        time_interaction: dict, optional
            Time-varying coefficients, ``{column: g}`` with the column by
            its name (a covariate column, or a column of the formula's
            design); see :meth:`fit`.
        xl_col, xr_col: str, optional
            In place of ``x_col``: each row's interval ``(xl, xr]``, equal
            for an exact time, ``xr`` infinite (or blank) for a
            right-censored row and ``xl`` blank or ``-inf`` for a
            left-censored one; the censoring flags are read from them when
            ``c_col`` is not given. Takes the full-likelihood route where
            a row is an interval or left censored.
        tr_col: str, optional
            The column of right-truncation times (the full-likelihood
            route); see :meth:`fit`.
        e_col: str, optional
            The column of causes, for competing risks (blank for a
            censored row); see :meth:`fit`.
        masked: str, optional
            See :meth:`fit`.

        Returns
        -------

        model: SemiParametricRegressionModel
            The fitted model.
        """
        from surpyval.utils.dataframe import as_pandas as _as_pandas

        df = _as_pandas(df)
        if (
            xl_col is not None
            or xr_col is not None
            or tr_col is not None
            or e_col is not None
        ):
            return self._fit_from_df_general(
                df,
                x_col,
                Z_cols,
                c_col,
                n_col,
                formula,
                tie_method,
                strata_col,
                tl_col,
                center,
                w_col,
                time_interaction,
                xl_col,
                xr_col,
                tr_col,
                e_col,
                masked,
            )
        if x_col is None:
            raise ValueError(
                "Give the times: 'x_col', or 'xl_col' and 'xr_col'."
            )
        arrays = validate_coxph_df_inputs(
            df,
            x_col,
            c_col,
            n_col,
            Z_cols,
            formula,
            tl_col=tl_col,
            strata_col=strata_col,
            w_col=w_col,
        )
        x, c, n, tl, strata, Z, form, feature_names, model_spec = arrays[:9]
        w = arrays[9] if w_col is not None else None

        with covariate_columns(feature_names, Z, model_spec):
            model = self.fit(
                x,
                Z,
                c,
                n,
                tl=tl,
                tie_method=tie_method,
                strata=strata,
                center=center,
                w=w,
                time_interaction=time_interaction,
            )
        model.formula = form
        model.feature_names = feature_names
        model._model_spec = model_spec

        return model

    def _fit_from_df_general(
        self,
        df: pd.DataFrame,
        x_col: str | None,
        Z_cols: Any,
        c_col: str | None,
        n_col: str | None,
        formula: str | None,
        tie_method: str,
        strata_col: str | None,
        tl_col: str | None,
        center: bool,
        w_col: str | None,
        time_interaction: dict | None,
        xl_col: str | None,
        xr_col: str | None,
        tr_col: str | None,
        e_col: str | None,
        masked: str,
    ) -> Any:
        """``fit_from_df`` with intervals, right truncation or causes."""
        from surpyval.utils.dataframe import as_pandas as _as_pandas

        df = _as_pandas(df)
        from surpyval.utils.dataframe import check_columns

        from ..regression_data import FrameDesign

        check_columns(
            df,
            x_col=x_col,
            c_col=c_col,
            n_col=n_col,
            tl_col=tl_col,
            tr_col=tr_col,
            xl_col=xl_col,
            xr_col=xr_col,
            e_col=e_col,
            strata_col=strata_col,
            w_col=w_col,
        )
        design = FrameDesign(df, Z_cols, formula)
        if (xl_col is None) != (xr_col is None):
            raise ValueError(
                "Give both 'xl_col' and 'xr_col' (each row's interval), or "
                "'x_col' alone."
            )
        c = design.column(c_col)
        if xl_col is not None:
            if x_col is not None:
                raise ValueError(
                    "Give either 'x_col' or 'xl_col' and 'xr_col', not both."
                )
            xl = np.asarray(design.column(xl_col), dtype=float)
            xr = np.asarray(design.column(xr_col), dtype=float)
            xl = np.where(np.isnan(xl), -np.inf, xl)
            xr = np.where(np.isnan(xr), np.inf, xr)
            if c is None:
                c = np.where(
                    xl == xr,
                    0,
                    np.where(np.isinf(xr), 1, np.where(np.isinf(xl), -1, 2)),
                )
            c_arr = np.asarray(c)
            x: Any = np.column_stack(
                [
                    np.where(c_arr == -1, xr, xl),
                    np.where(c_arr == 1, xl, xr),
                ]
            )
        elif x_col is None:
            raise ValueError(
                "Give the times: 'x_col', or 'xl_col' and 'xr_col'."
            )
        else:
            x = design.column(x_col)
        return design.fit(
            self.fit,
            x,
            design.Z,
            c=c,
            n=design.column(n_col),
            tl=design.column(tl_col),
            tr=design.column(tr_col),
            e=None if e_col is None else design.causes(e_col),
            masked=masked,
            tie_method=tie_method,
            strata=design.column(strata_col),
            center=center,
            w=design.column(w_col),
            time_interaction=time_interaction,
        )

    @refuses_other_letters()
    @penalty_argument("_fit_tvc_penalised", groups=True)
    def fit_tvc(
        self,
        i: npt.ArrayLike,
        xl: npt.ArrayLike,
        xr: npt.ArrayLike,
        c: npt.ArrayLike,
        Z: npt.ArrayLike,
        n: npt.ArrayLike | None = None,
        tie_method: str = "efron",
        tol: float = 1e-10,
        center: bool = False,
        strata: npt.ArrayLike | None = None,
        w: npt.ArrayLike | float | None = None,
    ) -> SemiParametricRegressionModel:
        """
        Fit a Cox model with time-varying covariates in start-stop format.

        Each row is one observation interval ``(xl, xr]`` of a subject
        (identified by ``i``) on which the covariate row ``Z`` is constant;
        ``c`` is ``0`` (event) only on the interval that ends at the subject's
        event and ``1`` (right-censored) otherwise. The rows are validated (see
        :func:`~surpyval.univariate.regression.proportional_hazards.tvc.
        handle_tvc`) and fitted as delayed-entry observations -- exact for the
        Cox partial likelihood.

        Parameters
        ----------
        i, xl, xr, c, Z : array_like
            The start-stop interval data: subject id, interval entry time
            ``xl``, exit time ``xr``, censoring flag ``c`` (``0`` event at
            ``xr``, ``1`` right-censored -- surpyval's convention), and the
            per-interval covariates.
        n : array_like, optional
            Count weight per interval row.
        tie_method : str, optional
            Tie-handling method: ``'efron'`` (default), ``'breslow'``,
            ``'exact'`` or ``'kalbfleisch-prentice'`` (``'kp'``); see
            :meth:`fit`.
        tol : float, optional
            Convergence tolerance; see :meth:`fit`.
        center : bool, optional
            Report the baseline at the covariate means of the interval rows
            (``model.center``) instead of at ``Z = 0``; see :meth:`fit`.
        strata : array_like, optional
            The stratum label of each interval row, for a stratified fit:
            a baseline hazard per stratum and shared coefficients, as
            :meth:`fit` with ``strata``. The label is per row, so a subject
            may move between strata (R's ``coxph`` with ``strata()`` on
            counting-process data). Predict with ``sf_tvc(...,
            stratum=)``.
        w : array_like or scalar, optional
            Sampling, propensity or censoring weights, one per interval
            row (or one for every row), as :meth:`fit` takes them: give
            each of a subject's rows the subject's weight (a weight may
            also change between a subject's rows, as a time-varying
            inverse-probability-of-censoring weight does). The covariance
            is the robust one clustered by subject, R's ``coxph(Surv(start,
            stop, event) ~ ..., weights = w, robust = TRUE, id = id)``.
            Not with ``strata`` yet.

        Returns
        -------
        SemiParametricRegressionModel
            The fitted model, with ``is_tvc`` set. Evaluate it along a
            covariate path with ``sf_tvc`` / ``Hf_tvc`` (or the
            interval-oriented ``predict_tvc``); its cluster-robust standard
            errors cluster the rows by subject.

        Examples
        --------
        Seven subjects; four of them move from ``Z = 0`` to ``Z = 1`` part
        way through follow-up, so they contribute two rows each, and only
        the row ending in an event carries ``c = 0``:

        >>> from surpyval import CoxPH
        >>> from surpyval.univariate.regression import StepSchedule
        >>> i  = [0, 0, 1, 2, 2, 3, 4, 4, 5, 6]
        >>> xl = [0, 2, 0, 0, 1, 0, 0, 3, 0, 0]
        >>> xr = [2, 5, 3, 1, 4, 6, 3, 7, 2, 8]
        >>> c  = [1, 0, 0, 1, 0, 1, 1, 0, 0, 1]
        >>> Z  = [0, 1, 0, 0, 1, 0, 0, 1, 1, 0]
        >>> model = CoxPH.fit_tvc(i, xl, xr, c, Z)
        >>> model.beta.round(4)
        array([1.6982])

        Survival of a unit that switches to ``Z = 1`` at time 2:

        >>> path = StepSchedule.from_changepoints([0, 2], [[0], [1]])
        >>> model.sf_tvc([1, 3, 5], path).round(4)
        array([1.    , 0.6513, 0.3171])
        """
        x, c, n_arr, tl, Z_arr, ident, row_order, strata_arr = _tvc_rows(
            i, xl, xr, c, Z, n, strata
        )
        if w is not None:
            if strata_arr is not None:
                from surpyval.utils.weights import refuse_weighted

                raise refuse_weighted(
                    "A stratified Cox fit",
                    "its weighted form is not built yet",
                    "Fit each stratum with w, or put the stratum in Z.",
                )
            from ._weighted_cox import fit_weighted_cox

            model = fit_weighted_cox(
                x,
                Z_arr,
                c,
                n_arr,
                tl,
                _row_weights(w, row_order),
                tie_method,
                tol,
                center,
                cluster=ident,
            )
            return _as_tvc(model, ident, row_order)
        with _subjects(ident), refused_as(TVC_WAYS):
            model = self.fit(
                x=x,
                Z=Z_arr,
                c=c,
                n=n_arr,
                tl=tl,
                tie_method=tie_method,
                tol=tol,
                center=center,
                strata=strata_arr,
            )
        return _as_tvc(model, ident, row_order)

    @penalty_from_df
    def fit_tvc_from_df(
        self,
        df: pd.DataFrame,
        i_col: str,
        xl_col: str,
        xr_col: str,
        c_col: str,
        Z_cols: str | list[str] | None = None,
        n_col: str | None = None,
        tie_method: str = "efron",
        center: bool = False,
        formula: str | None = None,
        strata_col: str | None = None,
        w_col: str | None = None,
    ) -> SemiParametricRegressionModel:
        """
        Fit a time-varying-covariate Cox model from a start-stop DataFrame.

        See :meth:`fit_tvc`; ``Z_cols`` names the covariate column(s) and the
        remaining arguments name the id / ``xl`` / ``xr`` / ``c`` columns.
        ``tie_method`` and ``center`` are as for :meth:`fit`. Instead of
        ``Z_cols``, ``formula`` (as in :meth:`fit_from_df`) gives the
        covariates as a ``formulaic`` formula, which codes categorical
        (e.g. ``"yes"`` / ``"no"``) columns. ``strata_col`` names the
        column of each row's stratum, for a stratified fit, and ``w_col``
        that of each row's weight (``w`` of :meth:`fit_tvc`).
        ``penalizer``, ``l1_ratio``, ``standardise`` and
        ``penalty_groups`` give a penalty, as for :meth:`fit_from_df`.
        """
        from surpyval.utils.dataframe import as_pandas as _as_pandas

        df = _as_pandas(df)
        columns = {"i": i_col, "xl": xl_col, "xr": xr_col, "c": c_col}
        if strata_col is not None:
            columns["strata"] = strata_col
        if w_col is not None:
            columns["w"] = w_col
        return fit_tvc_df(
            self.fit_tvc,
            df,
            columns,
            Z_cols,
            formula,
            n_col,
            tie_method=tie_method,
            center=center,
        )

    @penalty_argument("_fit_tvc_timeline_penalised", groups=True)
    def fit_tvc_timeline(
        self,
        i: npt.ArrayLike,
        x: npt.ArrayLike,
        Z: npt.ArrayLike,
        c: npt.ArrayLike,
        n: npt.ArrayLike | None = None,
        tie_method: str = "efron",
        tol: float = 1e-10,
        center: bool = False,
    ) -> SemiParametricRegressionModel:
        """
        Fit a time-varying-covariate Cox model from a covariate *timeline*.

        This is the timeline / ``xicnt``-style alternative to
        :meth:`fit_tvc`'s explicit ``(start, stop]`` intervals. Each subject's
        rows give its covariate history: a covariate value ``Z`` takes effect
        at time ``x`` and holds until the subject's next row, with the terminal
        event / censoring marked on the last row's ``c``. The timeline is
        expanded to start-stop intervals (see
        :func:`~surpyval.univariate.regression.proportional_hazards.tvc.
        handle_tvc_timeline`) and fitted exactly as :meth:`fit_tvc`, so it
        gives an identical fit to the equivalent start-stop data.

        Parameters
        ----------
        i : array_like
            Subject identifier for each timeline row (the ``xicnt`` item id).
        x : array_like
            The time each row's covariate value takes effect. Strictly
            increasing within a subject; the first is the entry
            (delayed-entry) time, the last is the event / censoring time.
        Z : array_like
            The covariate vector effective from this row's ``x``. The value on
            a subject's terminal (last) row is ignored.
        c : array_like
            Censoring status; only each subject's last row is read (``0``
            event, ``1`` right-censored).
        n : array_like, optional
            Per-subject count weight (read from the terminal row).
        tie_method : str, optional
            Tie-handling method: ``'efron'`` (default), ``'breslow'``,
            ``'exact'`` or ``'kalbfleisch-prentice'`` (``'kp'``); see
            :meth:`fit`.
        tol : float, optional
            Convergence tolerance; see :meth:`fit`.
        center : bool, optional
            Report the baseline at the covariate means (``model.center``)
            instead of at ``Z = 0``; see :meth:`fit`.

        Returns
        -------
        SemiParametricRegressionModel
            The fitted model, with ``is_tvc`` set.
        """
        i_ss, xl, xr, c_ss, Z_ss, n_ss = handle_tvc_timeline(i, x, Z, c, n)
        return self.fit_tvc(
            i=i_ss,
            xl=xl,
            xr=xr,
            c=c_ss,
            Z=Z_ss,
            n=n_ss,
            tie_method=tie_method,
            tol=tol,
            center=center,
        )

    fit_tvc_penalised = penalised_entry(
        "_fit_tvc_penalised",
        "call fit_tvc(..., penalizer=...); its default was penalizer=0.1",
    )

    def _fit_tvc_penalised(
        self,
        i: npt.ArrayLike,
        xl: npt.ArrayLike,
        xr: npt.ArrayLike,
        c: npt.ArrayLike,
        Z: npt.ArrayLike,
        n: npt.ArrayLike | None = None,
        penalizer: float | npt.ArrayLike = 0.1,
        l1_ratio: float = 0.0,
        standardise: bool = True,
        tie_method: str = "efron",
        tol: float = 1e-10,
        center: bool = False,
        strata: npt.ArrayLike | None = None,
        w: npt.ArrayLike | float | None = None,
        penalty_groups: Any = None,
    ) -> SemiParametricRegressionModel:
        """
        Fit a Cox model with time-varying covariates in start-stop format
        (as :meth:`fit_tvc`) with a ridge, lasso or elastic-net penalty on
        the coefficients (as :meth:`fit_penalised`).

        The rows are validated and fitted as delayed-entry rows, as
        :meth:`fit_tvc` fits them, and the penalised objective is
        :meth:`fit_penalised`'s, with ``N`` the number of *subjects* (the
        distinct ``i``, each weighted by the ``n`` of its last row), not of
        rows, and the covariates standardised over the subjects: each
        subject's covariate is its average over its follow-up, each row
        weighted by its length ``xr - xl``. Splitting a subject's
        follow-up into more rows (monthly rows for a covariate that
        changes) leaves the partial likelihood unchanged, and so, with
        ``N`` and the scale per subject, it leaves the fit unchanged too.
        (glmnet's ``family = "cox"`` on ``Surv(start, stop, event)``, and
        :meth:`fit_penalised` with ``tl=start``, which has no ids, count
        the rows instead, so a penalty there shrinks harder the more rows
        a subject is split into.) The model has no covariance, standard
        errors, bounds or tests (see :meth:`fit_penalised`).

        Parameters
        ----------
        i, xl, xr, c, Z, n, strata : array_like
            As for :meth:`fit_tvc`.
        penalizer, l1_ratio, standardise, tol, penalty_groups
            As for :meth:`fit_penalised`.
        w : array_like, optional
            Sampling weights, one per row (or one for every row), as for
            :meth:`fit_tvc` and :meth:`fit_penalised`. The rows' terms in
            the partial likelihood take their own weights; ``N`` is the
            sum over the subjects of ``n`` times the subject's weight, its
            rows' weights averaged over its follow-up (each weighted by
            its length ``xr - xl``; the weight itself where it is the same
            on every row), and the standardisation weights each subject
            by the same. Rescaling the weights changes nothing.
        tie_method, center
            As for :meth:`fit_tvc`.

        Returns
        -------
        SemiParametricRegressionModel
            The fitted model, with ``is_tvc`` and ``penalty`` set.

        Examples
        --------
        >>> from surpyval import CoxPH
        >>> i  = [0, 0, 1, 2, 2, 3, 4, 4, 5, 6]
        >>> xl = [0, 2, 0, 0, 1, 0, 0, 3, 0, 0]
        >>> xr = [2, 5, 3, 1, 4, 6, 3, 7, 2, 8]
        >>> c  = [1, 0, 0, 1, 0, 1, 1, 0, 0, 1]
        >>> Z  = [0, 1, 0, 0, 1, 0, 0, 1, 1, 0]
        >>> model = CoxPH.fit_tvc(i, xl, xr, c, Z, penalizer=0.1)
        >>> model.beta.round(4)
        array([1.5068])
        """
        from .cox_penalised import fit_cox_penalised

        x, c_, n_arr, tl, Z_arr, ident, row_order, strata_arr = _tvc_rows(
            i, xl, xr, c, Z, n, strata
        )
        w_rows = _row_weights(w, row_order)
        with _subjects(ident):
            model = fit_cox_penalised(
                self,
                x,
                Z_arr,
                c_,
                n_arr,
                tl,
                penalizer,
                l1_ratio,
                standardise,
                tie_method,
                center,
                tol,
                strata=strata_arr,
                w=w_rows,
                units=_subject_covariates(x, tl, Z_arr, n_arr, ident, w_rows),
                penalty_groups=penalty_groups,
            )
        return _as_tvc(model, ident, row_order)

    fit_tvc_timeline_penalised = penalised_entry(
        "_fit_tvc_timeline_penalised",
        "call fit_tvc_timeline(..., penalizer=...); its default was "
        "penalizer=0.1",
    )

    def _fit_tvc_timeline_penalised(
        self,
        i: npt.ArrayLike,
        x: npt.ArrayLike,
        Z: npt.ArrayLike,
        c: npt.ArrayLike,
        n: npt.ArrayLike | None = None,
        penalizer: float | npt.ArrayLike = 0.1,
        l1_ratio: float = 0.0,
        standardise: bool = True,
        tie_method: str = "efron",
        tol: float = 1e-10,
        center: bool = False,
        w: npt.ArrayLike | float | None = None,
        penalty_groups: Any = None,
    ) -> SemiParametricRegressionModel:
        """
        :meth:`fit_tvc_timeline` with a ridge, lasso or elastic-net
        penalty: the timeline is expanded to start-stop rows and fitted
        by :meth:`fit_tvc_penalised`, so it gives the same fit as the
        equivalent start-stop data.

        Parameters
        ----------
        i, x, Z, c, n : array_like
            As for :meth:`fit_tvc_timeline`.
        penalizer, l1_ratio, standardise, penalty_groups, tie_method, tol, \
center
            As for :meth:`fit_tvc_penalised`.
        w : None
            Refused, as :meth:`fit_tvc_timeline` takes no weights: give
            the start-stop rows to :meth:`fit_tvc_penalised` with ``w``.

        Returns
        -------
        SemiParametricRegressionModel
            The fitted model, with ``is_tvc`` and ``penalty`` set.
        """
        from .._penalised import refuse_weights

        refuse_weights(w)
        i_ss, xl, xr, c_ss, Z_ss, n_ss = handle_tvc_timeline(i, x, Z, c, n)
        return self._fit_tvc_penalised(
            i_ss,
            xl,
            xr,
            c_ss,
            Z_ss,
            n=n_ss,
            penalizer=penalizer,
            l1_ratio=l1_ratio,
            standardise=standardise,
            tie_method=tie_method,
            tol=tol,
            center=center,
            penalty_groups=penalty_groups,
        )

    @penalty_from_df
    def fit_tvc_timeline_from_df(
        self,
        df: pd.DataFrame,
        i_col: str,
        x_col: str,
        Z_cols: str | list[str] | None,
        c_col: str,
        n_col: str | None = None,
        tie_method: str = "efron",
        center: bool = False,
        formula: str | None = None,
    ) -> SemiParametricRegressionModel:
        """
        Fit a timeline TVC Cox model from a DataFrame.

        See :meth:`fit_tvc_timeline`; ``x_col`` names the change-point time
        column (``x``), ``Z_cols`` the covariate column(s) and ``c_col`` the
        terminal event / censoring column (``0`` event, ``1`` censored).
        ``tie_method`` and ``center`` are as for :meth:`fit`. Instead of
        ``Z_cols`` (pass ``None``), ``formula`` gives the covariates as a
        ``formulaic`` formula, as in :meth:`fit_from_df`.
        ``penalizer``, ``l1_ratio``, ``standardise`` and
        ``penalty_groups`` give a penalty, as for :meth:`fit_from_df`.
        """
        from surpyval.utils.dataframe import as_pandas as _as_pandas

        df = _as_pandas(df)
        return fit_tvc_df(
            self.fit_tvc_timeline,
            df,
            {"i": i_col, "x": x_col, "c": c_col},
            Z_cols,
            formula,
            n_col,
            tie_method=tie_method,
            center=center,
        )


CoxPH = CoxPH_()


def _tvc_rows(
    i: npt.ArrayLike,
    xl: npt.ArrayLike,
    xr: npt.ArrayLike,
    c: npt.ArrayLike,
    Z: npt.ArrayLike,
    n: npt.ArrayLike | None,
    strata: npt.ArrayLike | None,
) -> tuple:
    """The start-stop rows of :meth:`CoxPH_.fit_tvc` as delayed-entry
    rows: ``(x, c, n, tl, Z, ident, row_order, strata)``, the strata (if
    any) in the internal row order."""
    x, c, n_arr, tl, Z_arr, ident = handle_tvc(i, xl, xr, c, Z, n)
    # The permutation from the caller's row order to the internal
    # (subject, entry) order that ``handle_tvc`` sorts the rows into.
    row_order = np.lexsort((np.asarray(xl, dtype=float), np.asarray(i)))
    strata_arr = None
    if strata is not None:
        strata_arr = np.asarray(strata)
        if strata_arr.ndim != 1 or len(strata_arr) != len(row_order):
            raise ValueError(
                "'strata' must have a label for each interval row; got "
                "{} labels for {} rows".format(
                    np.size(strata_arr), len(row_order)
                )
            )
        import pandas as pd

        if pd.isna(strata_arr).any():
            # Dropping the rows would cut a subject's path short.
            raise ValueError(
                "'strata' has {} missing (NaN or None) labels; give "
                "every interval row a stratum, or drop the subjects "
                "with a missing one".format(int(pd.isna(strata_arr).sum()))
            )
        strata_arr = strata_arr[row_order]
    return x, c, n_arr, tl, Z_arr, ident, row_order, strata_arr


def _row_weights(
    w: npt.ArrayLike | float | None, row_order: npt.NDArray
) -> npt.NDArray | None:
    """The weights ``w`` of :meth:`CoxPH_.fit_tvc`'s start-stop rows
    (one per row, or one for every row), checked and put in the internal
    row order of :func:`_tvc_rows`; ``None`` for no weights."""
    if w is None:
        return None
    from surpyval.utils.weights import check_weights

    return check_weights(w, len(row_order))[row_order]


def _as_tvc(
    model: SemiParametricRegressionModel,
    ident: npt.NDArray,
    row_order: npt.NDArray,
) -> SemiParametricRegressionModel:
    """Mark a Cox ``model`` fitted to start-stop rows: ``is_tvc``, the
    subject of each *internal* (sorted) row, and the permutation from the
    caller's row order to the internal order. Residuals and cluster-robust
    standard errors align with the internal order, so per-row labels a
    user supplies must be permuted the same way (#259)."""
    model.is_tvc = True
    model.tvc_subject_ids = ident
    model.tvc_row_order = row_order
    return model


def _subject_covariates(
    x: npt.NDArray,
    tl: npt.NDArray,
    Z: npt.NDArray,
    n: npt.NDArray,
    ident: npt.NDArray,
    w: npt.NDArray | None = None,
) -> tuple[npt.NDArray, npt.NDArray]:
    """One covariate row and one count per subject of start-stop rows
    ``(tl, x]``, for a penalised fit's ``N`` and standardisation: each
    subject's covariates averaged over its follow-up, weighted by the
    length of each row (so splitting a row into several with the same
    covariates leaves it unchanged), and the count ``n`` of its last
    row; with weights ``w`` (one per row), that count times the
    subject's weight, its rows' weights averaged over its follow-up in
    the same way."""
    ident = np.asarray(ident)
    Z = np.asarray(Z, dtype=float)
    length = np.asarray(x, dtype=float) - np.asarray(tl, dtype=float)
    labels, inverse = np.unique(ident, return_inverse=True)
    k = labels.size
    total = np.bincount(inverse, weights=length, minlength=k)
    Z_units = (
        np.column_stack(
            [
                np.bincount(inverse, weights=length * Z[:, j], minlength=k)
                for j in range(Z.shape[1])
            ]
        ).reshape(k, Z.shape[1])
        / total[:, None]
    )
    last = np.zeros(k, dtype=int)
    order = np.lexsort((np.asarray(x, dtype=float), inverse))
    last[inverse[order]] = order
    n_units = np.asarray(n, dtype=float)[last]
    if w is not None:
        w_units = (
            np.bincount(
                inverse, weights=length * np.asarray(w, float), minlength=k
            )
            / total
        )
        n_units = n_units * w_units
    return Z_units, n_units
