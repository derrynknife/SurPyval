"""
The semi-parametric proportional odds model (Bennett 1983; Murphy, Rossini
and van der Vaart 1997).

The covariates multiply the *survival odds*, as in the parametric
``ProportionalOddsFitter`` (``LogisticPO``, ``WeibullPO``, ...), but the
baseline is left to the data:

.. math::
    \\frac{S(x \\mid Z)}{F(x \\mid Z)} = e^{\\beta' Z}\\,
    \\frac{S_0(x)}{F_0(x)}, \\qquad
    S(x \\mid Z) = \\frac{1}{1 + G_0(x)\\, e^{-\\beta' Z}},

with :math:`G_0 = F_0 / S_0` the baseline *failure* odds, an unspecified
non-decreasing step function that jumps at the event times. A positive
coefficient raises the odds of survival (a longer life), as in the
package's parametric PO models; R's ``timereg::prop.odds`` and
``mets::logitSurv``, and Murphy et al., model the odds of failure, so
their coefficients are the negatives of these.

Estimation
----------
``beta`` and the jumps :math:`g_k` of :math:`G_0` are estimated jointly by
nonparametric maximum likelihood (NPMLE), with the likelihood of Murphy et
al. (1997), in which the jump at an event time takes the place of the
density of the baseline odds:

.. math::
    \\ell(\\beta, g) = \\sum_{i} \\delta_i \\log\\big(g_{k(i)}
    e^{\\eta_i}\\big) - (1 + \\delta_i) \\log\\big(1 + G(x_i)
    e^{\\eta_i}\\big) + \\log\\big(1 + G(t_{l,i}) e^{\\eta_i}\\big),
    \\qquad \\eta_i = -\\beta' Z_i,

the last term for a row with a delayed entry :math:`t_{l,i}`. It is the
marginal likelihood of a Cox model with a unit-exponential (gamma, variance
1) frailty, which is the proportional odds model.

The coefficients maximise the *profile* likelihood
:math:`p\\ell(\\beta) = \\max_g \\ell(\\beta, g)`, by Newton-Raphson with
step-halving on :math:`p\\ell`. For each ``beta`` the baseline is solved
exactly, by Newton-Raphson on the log jumps (falling back to the
self-consistency (EM) step, which always increases the likelihood, where
the Newton step does not). Both Newton steps are exact and cost
:math:`O(m)` for :math:`m` event times however many there are: the
Hessian in the jumps is a diagonal plus a sum of rank-one blocks over
nested risk sets, which a change of variables (the jumps' partial sums)
turns into a tridiagonal matrix. The profile's gradient is the
likelihood's gradient in ``beta`` at the solved baseline (the envelope
theorem), and its Hessian the Schur complement of the full observed
information, so the outer iteration converges quadratically too.

The standard errors are those of the profile likelihood (Murphy and van
der Vaart 2000): the inverse of the negative Hessian of :math:`p\\ell` at
the maximum, which is the ``beta`` block of the inverse observed
information of the full NPMLE.

References
----------
Bennett, S. (1983), "Analysis of survival data by the proportional odds
model", Statistics in Medicine 2, 273-277.

Murphy, S. A., Rossini, A. J. and van der Vaart, A. W. (1997), "Maximum
likelihood estimation in the proportional odds model", Journal of the
American Statistical Association 92, 968-976.

Murphy, S. A. and van der Vaart, A. W. (2000), "On profile likelihood",
Journal of the American Statistical Association 95, 449-465.
"""

from __future__ import annotations

from collections.abc import Callable
from copy import copy
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
from scipy.linalg import LinAlgError
from scipy.special import expit
from scipy.stats import norm

from surpyval._parameter_bounds import ParameterBoundsMixin
from surpyval.diagnostics.mixin import DiagnoseMixin
from surpyval.serialisation import (
    SerialisableMixin,
    require_model_tag,
    stamp_schema,
)
from surpyval.univariate.information_criteria import (
    InformationCriteriaMixin,
    ic_sample_size,
)
from surpyval.univariate.regression._aliasing import dataframe_covariates
from surpyval.univariate.regression._penalty_argument import (
    penalised_entry,
    penalty_argument,
    penalty_from_df,
)
from surpyval.utils.covariance_state import says_its_state
from surpyval.utils.data_summary import data_summary
from surpyval.utils.dataframe import fit_from_columns
from surpyval.utils.fitter_repr import FitterRepr
from surpyval.utils.linalg import finite_pinv, wald_bound_on_support
from surpyval.utils.no_bayes import NO_FINITE_BASELINE, refuses_fit_bayes
from surpyval.utils.no_maximum import (
    maximum_entry,
    reached,
    restored_gap,
    restored_maximum,
    warn_no_maximum,
    warn_unverified,
)
from surpyval.utils.shapes import (
    check_paired_rows,
    covariate_rows,
    keeps_query_shape,
)
from surpyval.utils.surpyval_data import accepts_surpyval_data
from surpyval.utils.units import takes_unit
from surpyval.utils.validation import (
    BOUNDS,
    check_alpha_ci,
    check_bound_method,
    check_option,
    no_covariance_error,
    warn_past_tested,
)
from surpyval.utils.wald_maximum import wald_needs_a_maximum
from surpyval.utils.ways_out import names_its_missing_bounds

from .._aliasing import (
    aliased_bound,
    aliased_columns,
    constant_columns,
    expand,
    warn_aliased,
)
from .._baseline_exists import odds_exist
from .._baseline_runoff import curve_rows
from .._concordance import ConcordanceMixin
from .._fit_skeleton import (
    LOG_MAX,
    baseline_at_origin_error,
    covariate_center,
)
from .._no_maximum import PENALISE_IT
from .._penalised import PenalisedModelMixin, curves_at_a_peak
from .._prediction import (
    ConditionalSurvivalMixin,
    paired_probabilities,
    step_quantiles,
    unique_rows,
)
from .._ran_off import at_its_limit
from .._resampled_curves import ResampledCurvesMixin
from .._step_mean import StepRestrictedMeanMixin
from .._summary import coefficient_names, coefficient_repr, coefficient_table
from ..kinds import PROPORTIONAL_ODDS
from ..life_at import (
    AtCovariatesMixin,
    checked_params,
    draws_by_quantile,
    rebuilt,
)
from ..proportional_hazards.cox_separation import (
    LEAVE_OUT,
    refuse_if_separated,
    unpenalised,
)
from ..regression_data import (
    LinearPredictorMixin,
    canonical_rows,
    restore_covariate_meta,
    semi_parametric_inputs,
    serialise_covariate_meta,
)
from ..semi_parametric_regression_model import (
    SemiParametricRegressionModel,
    hazard_steps,
)
from ._proof import shortfall, solve_tridiagonal

if TYPE_CHECKING:
    import pandas as pd

_INNER_MAX_ITER = 500
_OUTER_MAX_ITER = 50
_MAX_HALVINGS = 40


def _rev_cumsum(v: npt.NDArray) -> npt.NDArray:
    """Reverse cumulative sum along the first axis: ``out[k] =
    v[k:].sum(axis=0)``."""
    return np.cumsum(v[::-1], axis=0)[::-1]


class _POLikelihood:
    """The NPMLE log-likelihood of the proportional odds model, with its
    derivatives, for fixed data.

    The parameters are the failure-odds coefficients ``gamma`` (``-beta``;
    the linear predictor is ``eta = Z @ gamma``) and the log jumps ``u``
    of the baseline failure odds at the ``m`` distinct event times. Each
    row gives a term ``a * log(1 + exp(eta) * G(x))`` with ``a = -(1 +
    delta) n`` and, with a delayed entry, one ``n * log(1 + exp(eta) *
    G(tl))``; ``K`` is the number of jumps at or before the term's time.
    """

    def __init__(
        self,
        x: npt.NDArray,
        c: npt.NDArray,
        n: npt.NDArray,
        tl: npt.NDArray,
        Z: npt.NDArray,
    ) -> None:
        event = c == 0
        self.t = np.unique(x[event])
        self.m = self.t.size
        self.d = np.bincount(
            np.searchsorted(self.t, x[event]),
            weights=n[event],
            minlength=self.m,
        )
        delta = event.astype(float)
        # Jumps at or before x (a censored row at an event time has
        # survived it, as in the Kaplan-Meier estimate).
        K_x = np.searchsorted(self.t, x, side="right")
        K_tl = np.searchsorted(self.t, tl, side="right")
        entered = K_tl > 0
        self.entered = entered
        # A row with no event time in its window (tl, x] has terms that
        # cancel: the likelihood does not depend on it.
        self.informative = K_x > K_tl
        self.K = np.concatenate([K_x, K_tl[entered]])
        self.a = np.concatenate([-(1.0 + delta) * n, n[entered]])
        self.Zt = np.concatenate([Z, Z[entered]])
        # The linear part sum_i n_i delta_i eta_i = gamma @ zsum.
        self.zsum = Z.T @ (n * delta)

    def _terms(self, u: npt.NDArray, gamma: npt.NDArray) -> tuple:
        g = np.exp(u)
        G = np.concatenate([[0.0], np.cumsum(g)])
        eta = self.Zt @ gamma
        with np.errstate(divide="ignore"):
            log_s = eta + np.log(G[self.K])
        log1ps = np.logaddexp(0.0, log_s)
        return g, eta, log_s, log1ps

    def value(self, u: npt.NDArray, gamma: npt.NDArray) -> float:
        """The log-likelihood."""
        _, _, _, log1ps = self._terms(u, gamma)
        return float(self.d @ u + self.zsum @ gamma + self.a @ log1ps)

    def derivatives(self, u: npt.NDArray, gamma: npt.NDArray) -> dict:
        """The log-likelihood with its gradient and the pieces of the
        negative Hessian (see :meth:`solve_uu`)."""
        g, eta, log_s, log1ps = self._terms(u, gamma)
        m = self.m
        p = expit(log_s)  # s / (1 + s)
        q = np.exp(eta - log1ps)  # e^eta / (1 + s)
        aq = self.a * q
        # r[k]: the sum of a q over the terms whose G includes jump k.
        r = _rev_cumsum(np.bincount(self.K, aq, m + 1))[1:]
        grad_u = self.d + g * r
        apq = self.a * p
        grad_g = self.zsum + self.Zt.T @ apq
        # -d2l/du2 = diag(D) - G U diag(w) U' G, U upper triangular ones.
        D = -g * r
        w = np.bincount(self.K, -aq * q, m + 1)[1:]
        # -d2l/du dgamma = -g * (U B), B the per-K sums of a q (1-p) Z.
        w_b = aq * (1.0 - p)
        # (no column at all where every covariate is aliased)
        B = np.reshape(
            [np.bincount(self.K, w_b * z, m + 1) for z in self.Zt.T],
            (self.Zt.shape[1], m + 1),
        ).T
        N_ug = -g[:, None] * _rev_cumsum(B)[1:]
        N_gg = -(self.Zt * (apq * (1.0 - p))[:, None]).T @ self.Zt
        return {
            "value": float(self.d @ u + self.zsum @ gamma + self.a @ log1ps),
            "g": g,
            "grad_u": grad_u,
            "grad_gamma": grad_g,
            "D": D,
            "w": w,
            "N_ug": N_ug,
            "N_gg": N_gg,
        }

    @staticmethod
    def solve_uu(der: dict, rhs: npt.NDArray) -> npt.NDArray:
        """Solve ``N_uu x = rhs`` for the negative Hessian in the log
        jumps, ``N_uu = diag(D) - G U diag(w) U' G`` (``G = diag(g)``,
        ``U`` the upper triangular matrix of ones), in O(m).

        ``N_uu = G U T U' G`` with ``T = U^-1 diag(D / g^2) U^-T -
        diag(w)``, which is tridiagonal: ``U^-1`` takes differences of
        neighbours. Raises ``LinAlgError`` where ``T``, and so ``N_uu``,
        is not positive definite.
        """
        g = der["g"]
        e = der["D"] / g**2
        e_next = np.append(e[1:], 0.0)
        diag = e + e_next - der["w"]
        ab = np.zeros((2, g.size))
        ab[0, 1:] = -e[1:]
        ab[1] = diag
        if not (np.all(np.isfinite(ab)) and np.all(np.isfinite(rhs))):
            raise LinAlgError("not finite")
        y = rhs / (g[:, None] if rhs.ndim == 2 else g)
        # U^-1 y: y[k] - y[k + 1].
        y = y - np.concatenate([y[1:], np.zeros_like(y[:1])])
        z = solve_tridiagonal(ab, y)
        # U^-T z: z[k] - z[k - 1].
        z = z - np.concatenate([np.zeros_like(z[:1]), z[:-1]])
        return z / (g[:, None] if rhs.ndim == 2 else g)

    def schur(self, der: dict) -> npt.NDArray:
        """The negative Hessian of the profile log-likelihood in
        ``gamma``: ``N_gg - N_gu N_uu^-1 N_ug``."""
        X = self.solve_uu(der, der["N_ug"])
        S = der["N_gg"] - der["N_ug"].T @ X
        return 0.5 * (S + S.T)

    def start(
        self, x: npt.NDArray, n: npt.NDArray, tl: npt.NDArray
    ) -> npt.NDArray:
        """Log jumps to start from: the Nelson-Aalen increments,
        ``d / (number at risk)`` (the odds and the cumulative hazard
        agree where both are small); a row is at risk at ``t`` once it
        has entered (``tl < t``) and until it exits (``x >= t``)."""

        def at_or_above(times: npt.NDArray) -> npt.NDArray:
            order = np.argsort(times)
            tail = _rev_cumsum(np.append(n[order], 0.0))
            return tail[np.searchsorted(times[order], self.t, side="left")]

        at_risk = at_or_above(x) - at_or_above(tl)
        return np.log(self.d / np.maximum(at_risk, self.d))


def _inner(
    lik: _POLikelihood, gamma: npt.NDArray, u: npt.NDArray, tol: float
) -> tuple[npt.NDArray, dict]:
    """The baseline that maximises the likelihood at ``gamma``: Newton's
    method on the log jumps ``u``, with step-halving, from ``u``. Where
    the Newton step is not an ascent direction (the Hessian is not
    negative definite away from the maximum) the self-consistency step is
    taken instead: each jump moved to ``d / (its risk-set sum)``, which
    has the sign of the gradient in every component (it is the EM step of
    the gamma-frailty representation without delayed entry).

    Stops when the Newton decrement ``sqrt(grad' N^-1 grad)`` is at most
    ``tol`` (or has stopped shrinking below ``1e-8``, at rounding)."""
    der = lik.derivatives(u, gamma)
    lam_prev = np.inf
    for _ in range(_INNER_MAX_ITER):
        grad = der["grad_u"]
        step = None
        try:
            # Raises where the Hessian is not negative definite; there the
            # decrement can be 0 only by rounding, at the maximum.
            step = lik.solve_uu(der, grad)
            lam2 = max(float(grad @ step), 0.0)
            if not (np.isfinite(lam2) and np.all(np.isfinite(step))):
                step = None
        except (LinAlgError, ValueError):
            step = None
        if step is None:
            # The self-consistency step, where its denominator is
            # positive; a scaled gradient step elsewhere.
            denom = der["D"]
            with np.errstate(divide="ignore", invalid="ignore"):
                em = np.log(lik.d / denom)
            step = np.where(denom > 0, em, grad / lik.d)
            # (no decrement: far out, the gradient is past squaring)
            lam2 = np.inf
            newton = False
        else:
            newton = True
        lam = np.sqrt(lam2)
        if newton and (lam <= tol or (lam <= 1e-8 and lam >= lam_prev / 2)):
            return u, der
        f = der["value"]
        slack = 1e3 * np.finfo(float).eps * max(abs(f), 1.0)
        t = 1.0
        for _ in range(_MAX_HALVINGS):
            new = u + t * step
            f_new = lik.value(new, gamma)
            if np.isfinite(f_new) and f_new >= f - slack:
                break
            t /= 2
        else:
            return u, der
        u = new
        der = lik.derivatives(u, gamma)
        lam_prev = lam if (newton and t == 1.0) else np.inf
    return u, der


#: The furthest that a unit's log odds move in a step of :func:`_walked`, and
#: the most steps that it takes.
_STRIDE, _MOST_STEPS = 2.0, 60

#: How far the likelihood of a penalised search may be below that of the best
#: baseline at its answer (relative, or absolute below 1), and the most
#: searches that go on from the better baseline.
_SHORT, _MOST_SEARCHES = 1e-6, 3


def _walked(
    lik: _POLikelihood,
    before: npt.NDArray,
    gamma: npt.NDArray,
    u: npt.NDArray,
    tol: float,
) -> tuple[npt.NDArray, dict]:
    """:func:`_inner` at ``gamma``, from the baseline ``u`` that is the best
    at ``before``. From coefficients that are far away Newton's method can
    end at a baseline that is not the best: it is led there by the best ones
    of the points between."""
    moved = float(np.max(np.abs(lik.Zt @ (gamma - before)), initial=0.0))
    steps = 1
    if np.isfinite(moved) and moved > _STRIDE:
        steps = min(int(np.ceil(moved / _STRIDE)), _MOST_STEPS)
    for k in range(1, steps):
        between = before + (k / steps) * (gamma - before)
        on_the_way, _ = _inner(lik, between, u, tol)
        if not np.all(np.isfinite(on_the_way)):
            break
        u = on_the_way
    return _inner(lik, gamma, u, tol)


def _profile_fit(
    lik: _POLikelihood,
    u: npt.NDArray,
    gamma: npt.NDArray,
    tol: float,
    max_iter: int,
) -> tuple:
    """Maximise the profile log-likelihood in ``gamma`` by Newton-Raphson
    with step-halving, solving the baseline (:func:`_inner`) at each
    ``gamma``. Returns ``(gamma, u, der, S, converged, iterations)``."""
    inner_tol = min(tol, 1e-10) * 1e-2
    u, der = _inner(lik, gamma, u, inner_tol)
    S = _safe_schur(lik, der)
    lam_prev = np.inf
    for it in range(1, max_iter + 1):
        grad = der["grad_gamma"]
        try:
            # The Newton step where the profile information is positive
            # definite (its Cholesky factor exists).
            L = np.linalg.cholesky(S)
            step = np.linalg.solve(L.T, np.linalg.solve(L, grad))
            newton = bool(np.all(np.isfinite(step)))
        except np.linalg.LinAlgError:
            newton = False
        if not newton:
            # The profile is not concave here: a gradient step, scaled by
            # the diagonal of the information where it is positive.
            diag = np.nan_to_num(np.diag(S), nan=0.0)
            step = grad / np.where(diag > 0, diag, 1.0)
        lam = np.sqrt(max(float(grad @ step), 0.0))
        if newton and (lam <= tol or (lam <= 1e-8 and lam >= lam_prev / 2)):
            return gamma, u, der, S, True, it - 1
        f = der["value"]
        slack = 1e3 * np.finfo(float).eps * max(abs(f), 1.0)
        t = 1.0
        for _ in range(_MAX_HALVINGS):
            gamma_new = gamma + t * step
            u_new, der_new = _inner(lik, gamma_new, u, inner_tol)
            if np.isfinite(der_new["value"]) and der_new["value"] >= f - slack:
                break
            t /= 2
        else:
            return gamma, u, der, S, False, it
        gamma, u, der = gamma_new, u_new, der_new
        S = _safe_schur(lik, der)
        lam_prev = lam if (newton and t == 1.0) else np.inf
    return gamma, u, der, S, False, max_iter


def _safe_schur(lik: _POLikelihood, der: dict) -> npt.NDArray:
    """:meth:`_POLikelihood.schur`, ``nan`` where the baseline's Hessian
    cannot be solved."""
    try:
        return lik.schur(der)
    except (LinAlgError, ValueError):
        k = der["N_gg"].shape[0]
        return np.full((k, k), np.nan)


def _validate(
    x: npt.ArrayLike,
    Z: npt.ArrayLike,
    c: npt.ArrayLike | None,
    n: npt.ArrayLike | None,
    tl: npt.ArrayLike | None,
) -> tuple[npt.NDArray, npt.NDArray, npt.NDArray, npt.NDArray, npt.NDArray]:
    x_arr, c_arr, n_arr, tl_arr, Z_arr = semi_parametric_inputs(
        x,
        Z,
        c,
        n,
        tl,
        censoring=(
            "ProportionalOdds supports only observed (c=0) and "
            "right-censored (c=1) observations, with optional left "
            "truncation (`tl`); its baseline jumps at the event times, so "
            "it has no term for left-censored (c=-1) or interval-censored "
            "(c=2) data. Use a parametric proportional odds model instead, "
            "e.g. PO(LogLogistic).fit(x, Z, c=c) or WeibullPO.fit(x, Z, "
            "c=c), which handle every censoring type."
        ),
        truncation=(
            "ProportionalOdds supports left truncation (delayed entry) "
            "only, given as a one-dimensional `tl`; right or interval "
            "truncation is not available. Use a parametric proportional "
            "odds model (e.g. PO(LogLogistic)) with t=[tl, tr] for such "
            "data."
        ),
    )
    if not np.any(c_arr == 0):
        raise ValueError(
            "ProportionalOdds needs at least one event (c=0); with every "
            "observation censored there is no baseline to estimate."
        )
    # The rows in one order, every column sorted, so the fit is the same
    # to the last digit whatever order they are given in (#760)
    order = canonical_rows(x_arr, c_arr, n_arr, tl_arr, Z_arr)
    return (
        x_arr[order],
        c_arr[order],
        n_arr[order],
        tl_arr[order],
        Z_arr[order],
    )


def _po_aliased(
    Z: npt.NDArray, n: npt.NDArray, n_events: float
) -> tuple[npt.NDArray, npt.NDArray]:
    """The columns whose coefficients the likelihood cannot determine
    (#476), and the scale of the information about each coefficient.

    The likelihood depends on ``Z`` only through ``eta = -beta'Z``, and a
    shift of ``eta`` common to every row is absorbed by the baseline odds
    (a constant factor on ``G0``). A direction of ``beta`` along which
    ``Z beta`` is constant over the rows ``Z`` (those the likelihood
    depends on) is therefore not determined: a constant column, or a
    linear combination of the others. These are the null directions of
    the ``n``-weighted Gram matrix of the centred rows, as for the
    parametric models; the profile information at ``beta = 0``, Cox's
    yardstick, need not be positive definite here.

    The scale is the number of events times each column's weighted
    variance, the yardstick of
    :func:`~..proportional_hazards.cox_ph._cox_aliased`."""
    Zc = Z - covariate_center(Z, n)
    gram = (Zc * n[:, None]).T @ Zc
    aliased = aliased_columns(gram, Z, constant_columns(Z))
    return aliased, n_events * np.diag(gram) / n.sum()


_LOG_TINY = float(np.log(np.finfo(float).tiny))


def _baseline_at_origin(
    log_g: npt.NDArray, shift: float, lp: npt.NDArray, center: npt.NDArray
) -> npt.NDArray:
    """The log jumps of the baseline odds fitted at the covariate means
    moved to ``Z = 0``: ``log_g + shift``, ``shift = -gamma'center``.
    Refused, with a ``ValueError`` pointing to ``center=True``, where a
    jump there over- or underflows, or the linear predictor ``lp`` of a
    fitted row does (as CoxPH and the parametric fits refuse, #463)."""
    out = log_g + shift
    moved = bool(np.all((out < LOG_MAX) & (out > _LOG_TINY)))
    if not (moved and bool(np.all(np.abs(lp) < LOG_MAX))):
        # shift = -gamma'center = beta'center, the model's coefficients
        # being beta = -gamma. (The rows' lp, where only they overflow.)
        raise baseline_at_origin_error(
            "baseline odds", center, shift, shift, lp=lp if moved else None
        )
    return out


@names_its_missing_bounds
class ProportionalOddsModel(
    ResampledCurvesMixin,
    ParameterBoundsMixin,
    PenalisedModelMixin,
    AtCovariatesMixin,
    StepRestrictedMeanMixin,
    ConditionalSurvivalMixin,
    InformationCriteriaMixin,
    LinearPredictorMixin,
    ConcordanceMixin,
    DiagnoseMixin,
    SerialisableMixin,
):
    """
    A fitted semi-parametric proportional odds model, returned by
    :meth:`ProportionalOdds.fit <ProportionalOdds_.fit>` and
    ``fit_from_df``.

    The covariates multiply the survival odds of a baseline whose
    failure odds :math:`G_0 = F_0 / S_0` is a step function:

    .. math::
        S(x \\mid Z) = \\frac{1}{1 + G_0(x)\\, e^{-\\beta' (Z -
        \\text{center})}},

    so ``exp(beta)`` are survival odds ratios, as in the parametric
    ``LogisticPO`` / ``WeibullPO`` models (a positive coefficient means a
    longer life). ``x`` are the distinct observed times, ``g0`` the
    baseline's jumps there (0 at a time with no event) and ``G0`` its
    cumulative value, the baseline failure odds; the baseline is that of
    a unit at ``center``, ``Z = 0`` unless fitted with ``center=True``.
    Before the first time the survival is 1 and after the last it holds
    its last value, as for ``CoxPH``.

    Examples
    --------
    On the Rossi recidivism data (``arrest`` is 1 for an arrest, so ``c =
    1 - arrest``), financial aid raises the odds of staying out of
    prison by about 48 %, and each prior conviction lowers them by
    about 11 %:

    >>> from surpyval import ProportionalOdds
    >>> from surpyval.datasets import load_rossi_static
    >>> df = load_rossi_static()
    >>> x, c = df["week"].values, 1 - df["arrest"].values
    >>> model = ProportionalOdds.fit(x, df[["fin", "age", "prio"]].values, c=c)
    >>> model.beta.round(4)
    array([ 0.391 ,  0.0701, -0.1116])
    >>> model.sf([20, 52], [1, 25, 3]).round(4)
    array([0.9351, 0.7938])
    """

    #: The name a refusal of a bound gives this model: the fitter that
    #: returns it (#1693), as ``KaplanMeier`` for a ``NonParametric``.
    _bound_label = "ProportionalOdds"

    # Covariate metadata populated by ``fit_from_df``.
    feature_names: list[str] | None = None
    #: Covariates of the wrong width are refused by name (#657).
    _CHECKS_WIDTH = True
    formula: str | None = None
    _model_spec: Any = None

    # Fitted quantities set by ``ProportionalOdds.fit``.
    beta: npt.NDArray
    params: npt.NDArray
    #: The coefficients' standard errors, ``standard_errors()``.
    _se: npt.NDArray
    #: The coefficients' covariance, ``covariance()`` (#605).
    _covariance: npt.NDArray | None
    p_values: npt.NDArray
    x: npt.NDArray
    d: npt.NDArray
    g0: npt.NDArray
    G0: npt.NDArray
    #: The covariate values the baseline is at: zeros by default, the
    #: ``n``-weighted covariate means for a fit with ``center=True``.
    center: npt.NDArray | None = None
    #: Newton iterations of the profile likelihood.
    n_iter: int = 0
    #: What the fit reached, one of ``MAXIMUM_STATES``
    #: (``surpyval.utils.no_maximum``), as its warnings say; ``"unknown"``
    #: for a model restored from a dict saved without it.
    maximum: str = "unknown"
    #: The most that the log-likelihood can be below its maximum, where that
    #: is proven (``maximum`` is ``"verified"``); ``None`` otherwise.
    maximum_gap: float | None = None
    #: The rows fitted, ``{"x", "c", "n", "Z", "tl"}``, for
    #: ``concordance`` and the printout; not saved.
    _fit_data: dict | None = None
    #: The printout's data line of a restored model.
    _data_summary: str | None = None
    #: The likelihood-ratio searches of ``param_cb(method="lr")`` over the
    #: profile likelihood, with what they have found, while the
    #: coefficients stay as they are; not pickled (``__getstate__``).
    _lr_search: Any = None
    #: The family (``"Proportional Odds"``) and ``"Semi-Parametric"``,
    #: which the printout shows and ``to_dict`` stores.
    kind: str
    parameterization: str

    def __init__(self) -> None:
        self.kind = PROPORTIONAL_ODDS
        self.parameterization = "Semi-Parametric"

    @property
    def parameter_names(self) -> list[str]:
        """The names of ``params``, entry by entry: each covariate's
        column (a formula, ``fit_from_df`` or a DataFrame ``Z``), else
        ``coef_0``, ``coef_1``, ... (#614), as in the parametric
        regression models."""
        return coefficient_names(self, len(self.params))

    _ALIASED_WHY = (
        "a constant column, which the baseline odds absorb, or a linear "
        "combination of the others"
    )

    def phi(self, Z: npt.ArrayLike | pd.DataFrame) -> npt.NDArray:
        """
        The survival odds multiplier :math:`e^{\\beta' (Z -
        \\text{center})}` of covariates ``Z`` (one row, or one per
        prediction): the survival odds ratio of ``Z`` against a unit at
        ``center``. On covariates far from ``center`` it can overflow to
        ``inf``; the predictions work on the log scale and do not.

        Examples
        --------
        >>> from surpyval import ProportionalOdds
        >>> from surpyval.datasets import load_rossi_static
        >>> df = load_rossi_static()
        >>> x, c = df["week"].values, 1 - df["arrest"].values
        >>> model = ProportionalOdds.fit(x, df[["fin", "prio"]].values, c=c)
        >>> model.phi([[1, 0], [0, 0]]).round(4)
        array([1.5334, 1.    ])
        """
        with np.errstate(over="ignore"):
            return np.exp(self._log_phi(Z))

    def _concordance_risk(self, x: npt.NDArray, Z: Any) -> npt.NDArray:
        # A higher survival odds is a later event: the risk is -beta'Z.
        Z_arr = np.asarray(self._prepare_Z(Z), dtype=float)
        return -self._log_phi(Z_arr.reshape(x.size, -1))

    def _concordance_data(self) -> tuple | None:
        data = self._fit_data
        if data is None:
            return None
        return data["x"], data["c"], data["n"], data["Z"]

    # -- the baseline at the query times -------------------------------

    def _parts(
        self, x: npt.ArrayLike, Z: npt.ArrayLike | pd.DataFrame, grid: bool
    ) -> tuple:
        """``(log g, log G, log G_prev, eta)`` broadcast for the query:
        the log jump at the last baseline time at or before ``x`` (-inf
        strictly after the last), the log baseline odds at ``x`` and just
        before that jump, and the log
        failure odds multiplier ``eta = -beta'(Z - center)``; paired
        (row ``i`` with ``x[i]``, or one of them single), or on the grid
        ``(len(Z), len(x))``. A missing time gives nan."""
        x = np.atleast_1d(np.asarray(x, dtype=float))
        G0 = np.asarray(self.G0, dtype=float)
        # The jumps, with a zero jump just after the last time: 0 strictly
        # after it, where Hf is flat (#1623, #1628); and the odds just
        # before each jump.
        bx, g = hazard_steps(self.x, self.g0)
        step = SemiParametricRegressionModel._baseline_step
        with np.errstate(divide="ignore"):
            lg = np.log(step(bx, g, x))
            lG = np.log(step(self.x, G0, x))
            lGp = np.log(step(bx, np.append(0.0, G0), x))
        if grid:
            rows = covariate_rows(
                self._prepare_Z(Z), np.asarray(self.beta).shape[0]
            )
            eta = -((rows - self._center()) @ self._coef())[:, None]
            return lg[None, :], lG[None, :], lGp[None, :], eta
        eta = -self._log_phi(Z)
        check_paired_rows(x.size, np.size(eta))
        return lg, lG, lGp, eta

    @keeps_query_shape
    def Hf(
        self,
        x: npt.ArrayLike,
        Z: npt.ArrayLike | pd.DataFrame,
        *,
        grid: bool = False,
    ) -> npt.NDArray:
        """
        Cumulative hazard :math:`\\log(1 + G_0(x)\\, e^{-\\beta' (Z -
        \\text{center})})` at ``x`` for covariates ``Z`` (one row for every
        ``x``, or one row per ``x``, paired in the order given; a DataFrame
        for a model fitted with ``fit_from_df``). 0 before the first time,
        held after the last. With ``grid=True`` every time is evaluated
        for every row of ``Z``, giving shape ``(len(Z),) + x.shape``.
        """
        _, lG, _, eta = self._parts(x, Z, grid)
        with np.errstate(invalid="ignore"):  # a missing value is nan
            return np.logaddexp(0.0, lG + eta)

    @keeps_query_shape
    def sf(
        self,
        x: npt.ArrayLike,
        Z: npt.ArrayLike | pd.DataFrame,
        *,
        grid: bool = False,
    ) -> npt.NDArray:
        """
        Survival :math:`1 / (1 + G_0(x)\\, e^{-\\beta' (Z -
        \\text{center})})` at ``x`` for covariates ``Z``; arguments as for
        :meth:`Hf`. A missing time or covariate gives ``nan``.

        Examples
        --------
        >>> from surpyval import ProportionalOdds
        >>> from surpyval.datasets import load_rossi_static
        >>> df = load_rossi_static()
        >>> x, c = df["week"].values, 1 - df["arrest"].values
        >>> model = ProportionalOdds.fit(x, df[["fin", "age"]].values, c=c)
        >>> model.sf([10, 30, 50], [[0, 20], [1, 20]], grid=True).round(3)
        array([[0.948, 0.801, 0.65 ],
               [0.964, 0.856, 0.733]])
        """
        _, lG, _, eta = self._parts(x, Z, grid)
        with np.errstate(invalid="ignore"):
            return expit(-(lG + eta))

    @keeps_query_shape
    def ff(
        self,
        x: npt.ArrayLike,
        Z: npt.ArrayLike | pd.DataFrame,
        *,
        grid: bool = False,
    ) -> npt.NDArray:
        """Failure probability ``1 - sf`` at ``x`` for covariates ``Z``;
        arguments as for :meth:`Hf`."""
        _, lG, _, eta = self._parts(x, Z, grid)
        with np.errstate(invalid="ignore"):
            return expit(lG + eta)

    @keeps_query_shape
    def hf(
        self,
        x: npt.ArrayLike,
        Z: npt.ArrayLike | pd.DataFrame,
        *,
        grid: bool = False,
    ) -> npt.NDArray:
        """
        The jump of the cumulative hazard :meth:`Hf` at the last baseline
        time at or before ``x`` (0 at a time with no event, before the
        first time, and strictly after the last, where ``Hf`` is flat): a
        step size, not a hazard rate, as ``CoxPH``'s ``hf`` is. Arguments
        as for :meth:`Hf`.
        """
        lg, _, lGp, eta = self._parts(x, Z, grid)
        # log(1 + g e / (1 + G_prev e)), e = exp(eta), on the log scale.
        with np.errstate(invalid="ignore"):
            return np.logaddexp(0.0, lg + eta - np.logaddexp(0.0, lGp + eta))

    @keeps_query_shape
    def df(
        self,
        x: npt.ArrayLike,
        Z: npt.ArrayLike | pd.DataFrame,
        *,
        grid: bool = False,
    ) -> npt.NDArray:
        """
        The probability mass at the last baseline time at or before ``x``,
        ``ff`` there less ``ff`` at the time before (0 at a time with no
        event, before the first time, and strictly after the last): the
        baseline is a step function, so this is a jump, not a density.
        Arguments as for :meth:`Hf`.
        """
        lg, lG, lGp, eta = self._parts(x, Z, grid)
        # g e / ((1 + G e)(1 + G_prev e)), e = exp(eta), on the log scale.
        with np.errstate(invalid="ignore"):
            return np.exp(
                lg
                + eta
                - np.logaddexp(0.0, lG + eta)
                - np.logaddexp(0.0, lGp + eta)
            )

    @keeps_query_shape
    def qf(
        self,
        p: npt.ArrayLike,
        Z: npt.ArrayLike | pd.DataFrame,
        *,
        grid: bool = False,
    ) -> npt.NDArray:
        """
        The quantile function: the first baseline time at which the
        predicted failure probability ``ff(x, Z)`` reaches ``p`` (#662),
        ``nan`` where it never does -- the curve stops at the last
        observed time, above ``1 - p`` where the data end censored -- as
        the non-parametric estimates' ``qf`` gives it. The median life of
        a unit with covariates ``Z`` is ``qf(0.5, Z)`` (R's
        ``quantile(survfit(fit, newdata))``, lifelines'
        ``predict_median``), its B10 life ``qf(0.1, Z)``.

        ``Z`` is paired with ``p`` as :meth:`sf` pairs it with ``x``: one
        row for every ``p``, or one ``p`` for every row; ``grid=True``
        gives every ``p`` for every row, with shape ``(len(Z),) +
        p.shape``. A predicted curve within ``1e-9`` of ``p``
        counts as reaching it (round-off would otherwise put the quantile
        a step late), and ``qf(0, Z)`` is the first time the curve rises
        above 0. A probability outside [0, 1] gives ``nan``, with a
        warning, as every model's ``qf``.

        Examples
        --------
        >>> from surpyval import ProportionalOdds
        >>> from surpyval.datasets import load_rossi_static
        >>> df = load_rossi_static()
        >>> x, c = df["week"].values, 1 - df["arrest"].values
        >>> model = ProportionalOdds.fit(x, df[["fin", "prio"]].values, c=c)
        >>> model.qf(0.1, [[0, 0], [1, 0], [0, 10]])
        array([26., 37., 12.])
        """
        rows = covariate_rows(
            self._prepare_Z(Z), np.asarray(self.beta).shape[0]
        )
        u, rows, shape = paired_probabilities(p, rows, grid)
        uniq, which = unique_rows(rows)
        F = np.atleast_2d(self.ff(self.x, uniq, grid=True))
        out = step_quantiles(F[which], self.x, u)
        return out if shape is None else out.reshape(shape)

    # -- model comparison (#604) -------------------------------------------

    def _ic_k(self) -> float:
        # A penalised fit counts its effective degrees of freedom.
        penalised_k = self._penalised_ic_k()
        if penalised_k is not None:
            return penalised_k
        # The estimated coefficients; the baseline is profiled out, as a
        # Cox model's is (an aliased coefficient, nan, is not counted).
        return int(np.isfinite(np.asarray(self.params, dtype=float)).sum())

    def _ic_sample_size_from_data(self) -> float:
        if self._fit_data is not None:
            return ic_sample_size(self._fit_data["c"], self._fit_data["n"])
        # A model restored from a dict saved without "ic_n": the events,
        # which the baseline counts at each time.
        return float(np.sum(self.d))

    def likelihood_ratio_test(self) -> dict:
        """
        The global likelihood-ratio test of the model: do the covariates,
        taken together, explain anything? It compares the fit with the one
        in which every coefficient is 0, the baseline odds alone,
        re-estimated on the same rows: twice the gain in the log-likelihood
        is chi-squared on as many degrees of freedom as there are estimated
        coefficients when none has an effect (the baseline profiled out;
        Murphy and van der Vaart 2000).

        Returns
        -------
        dict
            ``{"statistic", "df", "p_value", "log_likelihood",
            "log_likelihood_null"}``.

        Raises
        ------
        ValueError
            For a model that does not keep its data (restored from a dict,
            or built with :meth:`with_params`), a penalised fit, or one with
            no estimated coefficient.

        Examples
        --------
        >>> from surpyval import ProportionalOdds
        >>> from surpyval.datasets import load_rossi_static
        >>> df = load_rossi_static()
        >>> x, c = df["week"].values, 1 - df["arrest"].values
        >>> model = ProportionalOdds.fit(x, df[["fin", "age", "prio"]], c=c)
        >>> res = model.likelihood_ratio_test()
        >>> round(res["statistic"], 2), res["df"]
        (27.23, 3)
        """
        from .._global_test import lr_test_result
        from .._penalised import refuse_lr_test

        refuse_lr_test(self)
        data = self._fit_data
        if data is None:
            raise ValueError(
                "likelihood_ratio_test fits the model without covariates to "
                "the data, which a model restored from a dict, or built with "
                "with_params, does not keep. Call it on the fitted model."
            )
        x, c, n, tl = (data[k] for k in ("x", "c", "n", "tl"))
        lik = _POLikelihood(x, c, n, tl, np.zeros((x.size, 0)))
        with np.errstate(all="ignore"):
            _, null = _inner(lik, np.zeros(0), lik.start(x, n, tl), 1e-12)
        return lr_test_result(
            self.log_likelihood, float(null["value"]), int(self._ic_k())
        )

    # -- inference -------------------------------------------------------

    @says_its_state
    def covariance(self) -> npt.NDArray:
        """The covariance of the coefficients: the inverse of the
        negative Hessian of the profile log-likelihood at the maximum
        (``nan`` rows and columns for an aliased coefficient)."""
        return self._require_covariance()

    @says_its_state
    def standard_errors(self) -> npt.NDArray:
        """The coefficients' standard errors, from :meth:`covariance`.
        They were the attribute ``se`` before v0.23."""
        self._require_covariance()
        return self._se

    def _require_covariance(self) -> npt.NDArray:
        """The covariance, refused for a penalised fit and for a model
        built by with_params."""
        self._refuse_if_penalised()
        if self._covariance is None:
            raise no_covariance_error(
                "it was built from coefficients with with_params; use the "
                "fitted model's"
            )
        return self._covariance

    # -- with_params, random -----------------------------------------------

    @property
    def covariance_names(self) -> list[str]:
        """The names of the rows (and columns) of :meth:`covariance`: the
        coefficients, :attr:`parameter_names`."""
        return list(self.parameter_names)

    def _estimates(self) -> npt.NDArray:
        """The fitted coefficients, in the order of
        :attr:`covariance_names` (an aliased one is ``nan``)."""
        return np.array(self.params, dtype=float)

    def _profile_baseline(self, beta: npt.NDArray) -> npt.NDArray:
        """The baseline odds jumps ``g0`` (on the grid ``x``) that
        maximise the likelihood at the coefficients ``beta``: the profile
        likelihood's baseline, found as the fit finds it (:func:`_inner`
        on the centred covariates), and moved to the model's centre."""
        data = self._fit_data
        if data is None:
            raise ValueError(
                "with_params re-estimates the baseline odds at the new "
                "coefficients from the data fitted to (the profile "
                "likelihood's baseline), which a model restored from a "
                "dict, or built with with_params, does not keep. Call it "
                "on the fitted model, or refit."
            )
        x, c, n, tl, Z = (data[k] for k in ("x", "c", "n", "tl", "Z"))
        mean = covariate_center(Z, n)
        kept = np.flatnonzero(~np.isnan(np.asarray(self.beta, dtype=float)))
        lik = _POLikelihood(x, c, n, tl, (Z - mean)[:, kept])
        gamma = np.zeros(Z.shape[1])
        gamma[kept] = -beta[kept]
        with np.errstate(all="ignore"):
            u, _ = _inner(lik, gamma[kept], lik.start(x, n, tl), 1e-12)
        if np.any(self._center()):
            log_g = u
        else:
            log_g = _baseline_at_origin(
                u, -float(gamma @ mean), Z @ gamma, mean
            )
        g0 = np.zeros(self.x.size)
        g0[np.searchsorted(self.x, lik.t)] = np.exp(log_g)
        return g0

    #: What a model built by :meth:`with_params` does not keep.
    _FIT_STATE = (
        "_covariance",
        "_se",
        "p_values",
        "_fit_data",
        "_lr_search",
        "_neg_ll",
        "_aic",
        "_bic",
        "_aic_c",
        "_ic_n",
        "_data_summary",
        "n_iter",
        "maximum",
        "maximum_gap",
    )

    def with_params(self, params: npt.ArrayLike) -> ProportionalOddsModel:
        """
        The same model with other coefficients, and the baseline odds the
        profile likelihood gives at them.

        The baseline is left to the data, so at other coefficients it is
        the one that maximises the likelihood there (the profile
        likelihood's, as the fit's is at its estimate), found from the
        data the model was fitted to; at the fitted coefficients it is
        the fitted baseline itself. The covariate names, formula and its
        encoding of a DataFrame and the centre are kept.

        Parameters
        ----------
        params : array like
            The coefficients, in the order of :attr:`covariance_names`:
            a draw from :meth:`covariance`, say. An aliased coefficient
            stays ``nan`` (taken as 0).

        Returns
        -------
        ProportionalOddsModel
            A model without the data, covariance or likelihood:
            ``covariance``, ``standard_errors``, ``param_cb``, ``aic`` and
            the others that need them refuse, as does its own
            ``with_params`` (call it on the fitted model).

        Raises
        ------
        ValueError
            For a vector of the wrong length; or on a model without its
            data (restored from a dict, or built with ``with_params``).

        Examples
        --------
        >>> from surpyval import ProportionalOdds
        >>> from surpyval.datasets import load_rossi_static
        >>> df = load_rossi_static()
        >>> x, c = df["week"].values, 1 - df["arrest"].values
        >>> model = ProportionalOdds.fit(x, df[["fin", "prio"]].values, c=c)
        >>> same = model.with_params(model._estimates())
        >>> bool(same.sf(52, [1, 2]) == model.sf(52, [1, 2]))
        True
        >>> model.with_params([0.5, -0.1]).sf(52, [1, 2]).round(4)
        np.float64(0.8045)
        """
        values = checked_params(params, self.covariance_names)
        fitted = np.asarray(self.beta, dtype=float)
        values[np.isnan(fitted)] = np.nan
        if np.array_equal(values, fitted, equal_nan=True):
            # The profile baseline at the estimate is the fitted one; a
            # model without its data still refuses, as at any other.
            if self._fit_data is None:
                self._profile_baseline(values)
            g0 = np.array(self.g0, dtype=float)
        else:
            g0 = self._profile_baseline(values)
        out = rebuilt(self, self._FIT_STATE)
        out.beta = values
        out.params = values.copy()
        out.g0 = g0
        out.G0 = np.cumsum(g0)
        out._covariance = None
        out._se = np.full(values.shape, np.nan)
        out.p_values = np.full(values.shape, np.nan)
        out.maximum = "not applicable"
        return out

    def random(
        self,
        size: int,
        Z: npt.ArrayLike | pd.DataFrame,
        random_state: Any = None,
    ) -> tuple[npt.NDArray, npt.NDArray]:
        """
        Draw ``size`` lifetimes for each covariate row of ``Z``, by
        inverting :meth:`qf` on the step survival curve: a uniform ``U``,
        the survival the draw is to have, gives ``qf(1 - U, Z)``, as every
        regression's ``random`` draws. The curve stops at the last
        observed time; a draw it never reaches is ``inf`` (the unit
        outlives the data), as often as ``sf`` at the last time says.
        ``random_state`` seeds the draw: ``None`` (the default) draws from
        numpy's global generator; an int or a ``numpy.random.Generator``
        gives a stream of its own.

        Returns the draws and a 2-D array of the covariate row each was
        drawn at, row by row.

        Examples
        --------
        >>> from surpyval import ProportionalOdds
        >>> from surpyval.datasets import load_rossi_static
        >>> df = load_rossi_static()
        >>> x, c = df["week"].values, 1 - df["arrest"].values
        >>> model = ProportionalOdds.fit(x, df[["fin", "prio"]].values, c=c)
        >>> draws, rows = model.random(4, [[0, 10]], random_state=1)
        >>> draws
        array([52.,  8., inf,  8.])
        """
        rows = covariate_rows(
            self._prepare_Z(Z), np.asarray(self.beta).shape[0]
        )
        return draws_by_quantile(self, size, rows, random_state)

    #: The places in ``params`` of the coefficients found running off.
    _ran_off: frozenset = frozenset()

    def _ways_without_wald(self, name: str, given: dict) -> str:
        """The likelihood-ratio bound, where the model has its data."""
        kept = getattr(self, "_fit_data", None) is not None
        return "method='lr'" if kept else ""

    def _wald_that_stays(self, name: str, given: dict) -> bool:
        """Of a fit with no finite maximum, the coefficients that did not
        run off (``utils.wald_maximum``; ``regression._ran_off`` has the
        argument)."""
        names = list(self.parameter_names)
        if name != "param_cb" or not self._ran_off:
            return False
        if given["name"] not in names:
            return False
        if names.index(given["name"]) in self._ran_off:
            return False
        data = getattr(self, "_fit_data", None)
        return at_its_limit(self, self._ran_off, data)

    @wald_needs_a_maximum
    def param_cb(
        self,
        name: str,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "wald",
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> npt.NDArray:
        """
        Confidence bound(s) on a coefficient.

        Four methods, as for the parametric regression models; ``"wald"``
        is the default:

        - ``"wald"`` -- from the profile likelihood's information (see
          :meth:`covariance`).
        - ``"lr"`` -- the profile-likelihood interval (#617): the values
          of the coefficient whose deviance of the profile likelihood
          :math:`p\\ell(\\beta) = \\max_g \\ell(\\beta, g)`, the other
          coefficients re-fitted, stays below the :math:`\\chi^2_1`
          critical value (aliases ``"likelihood"``,
          ``"likelihood-ratio"``, ``"profile"``). The profile likelihood
          ratio is asymptotically :math:`\\chi^2` in this model, the
          baseline being profiled out (Murphy and van der Vaart 2000). A
          side that cannot be found is ``nan``, with a warning. It needs
          the data the model was fitted to, which a model restored from a
          dict does not keep.
        - ``"bootstrap"`` and ``"bca"`` -- the percentile and BCa intervals
          of the case bootstrap (Efron 1981; Davison and Hinkley 1997,
          section 3.5): the units drawn with replacement, each with its
          time, censoring, entry and covariates, and the model refitted to
          each (``n_boot`` refits, seeded by ``random_state``).

        Parameters
        ----------
        name : str
            The coefficient, one of :attr:`parameter_names`.
        alpha_ci : float, optional
            Total tail probability of the bound(s). Default 0.05.
        bound : {'two-sided', 'lower', 'upper'}, optional
            Two-sided bounds are returned as ``[lower, upper]``.
        method : {'wald', 'lr', 'bootstrap', 'bca'}, optional
            As above. Default ``'wald'``.
        n_boot : int, optional
            The number of bootstrap refits. Default 1000.
        random_state : int or numpy Generator, optional
            The seed of the bootstrap's resamples.

        Examples
        --------
        >>> from surpyval import ProportionalOdds
        >>> from surpyval.datasets import load_rossi_static
        >>> df = load_rossi_static()
        >>> x, c = df["week"].values, 1 - df["arrest"].values
        >>> model = ProportionalOdds.fit(x, df[["fin", "prio"]].values, c=c)
        >>> model.param_cb("coef_0").round(4)
        array([-0.0017,  0.8567])
        >>> model.param_cb("coef_1").round(4)
        array([-0.1853, -0.0559])
        >>> model.param_cb("coef_1", method="lr").round(4)
        array([-0.1849, -0.0548])
        """
        check_alpha_ci(alpha_ci)
        from .._likelihood_ratio import profile_bounds

        # No bound of any kind on a penalised estimate.
        self._refuse_if_penalised()
        from .._inference import offered_without_data

        offered, reasons = offered_without_data(
            self, "param_cb", ("wald", "lr", "bootstrap", "bca")
        )
        method = check_bound_method(
            self, "param_cb", method, offered, **reasons
        )
        names = self.parameter_names
        if name not in names:
            raise ValueError(
                "Unknown parameter {!r}; expected one of {}".format(
                    name, names
                )
            )
        check_option("bound", bound, BOUNDS)
        warn_past_tested(alpha_ci, method)
        aliased = aliased_bound(
            self,
            name,
            bound,
            lambda: self._check_param_cb(method, n_boot, random_state),
        )
        if aliased is not None:
            return aliased
        if method == "lr":
            return profile_bounds(self._lr_region(), name, alpha_ci, bound)
        idx = names.index(name)
        if method != "wald":
            return self._bootstrap_param_cb(
                idx, method, alpha_ci, bound, n_boot, random_state
            )
        lower, upper = self._parameter_bounds()[idx]
        return wald_bound_on_support(
            float(self.params[idx]),
            float(self.covariance()[idx, idx]),
            lower,
            upper,
            alpha_ci,
            bound,
            name=name,
        )

    def _lr_region(self) -> Any:
        """The likelihood-ratio searches over the profile likelihood of
        the coefficients (``LikelihoodRegion``), kept while they are as
        they are: each value is the likelihood maximised over the
        baseline (:func:`_inner`, from the baseline at the estimate). An
        aliased coefficient is held (its bound is ``nan``)."""
        from .._likelihood_ratio import LikelihoodRegion

        data = self._fit_data
        if data is None:
            raise ValueError(
                "Likelihood-ratio bounds need the data the model was fitted "
                "to, which a model restored from a dict, or built with "
                "with_params, does not keep; use method='wald' (on a model "
                "with a covariance)."
            )
        # (an aliased coefficient, nan, is held at 0)
        params = np.nan_to_num(np.asarray(self.params, dtype=float), nan=0.0)
        point = params.tobytes()
        search = self._lr_search
        if search is not None and search.point == point:
            return search
        x, c, n, tl, Z = (data[k] for k in ("x", "c", "n", "tl", "Z"))
        aliased = np.flatnonzero(np.isnan(np.asarray(self.beta, dtype=float)))
        kept = np.setdiff1d(np.arange(params.size), aliased)
        # As the fit: on the covariates centred at their means, which the
        # baseline absorbs (the profile likelihood is the same).
        Zc = (Z - covariate_center(Z, n))[:, kept]
        lik = _POLikelihood(x, c, n, tl, Zc)
        tol = 1e-12
        with np.errstate(all="ignore"):
            u_hat, _ = _inner(lik, -params[kept], lik.start(x, n, tl), tol)

        def neg_ll(beta: npt.NDArray) -> float:
            with np.errstate(all="ignore"):
                _, der = _inner(lik, -beta[kept], u_hat, tol)
            return -float(der["value"])

        search = LikelihoodRegion(
            neg_ll,
            params,
            self.parameter_names,
            self._parameter_bounds(),
            set(aliased.tolist()),
            self._covariance,
            point,
        )
        self._lr_search = search
        return search

    def _check_param_cb(
        self, method: str, n_boot: Any, random_state: Any
    ) -> None:
        """Refuse what ``method`` refuses of a coefficient's bound, with
        nothing refitted: :meth:`param_cb` answers an aliased coefficient
        with ``nan`` after it."""
        if method == "wald":
            self.covariance()
        elif method != "lr":
            self._case_bootstrap().check(n_boot, random_state)

    # The hooks of the curves' bounds (_resampled_curves.py)
    _CURVE_ALTERNATIVE = "WeibullPO.fit(x, Z), whose bounds need no refits"
    _CURVE_NO_WALD = (
        "the covariance of the baseline, one parameter for each event time, "
        "is not kept with the coefficients'",
        "method='bootstrap'",
    )
    _CURVE_NO_LR = (
        "a search over the baseline, one parameter for each event time, is "
        "not built",
        "method='bootstrap'",
    )

    def _curve_method(self, name: str, method: Any) -> str:
        self._refuse_if_penalised()
        return super()._curve_method(name, method)

    def _curve_refits(self) -> Any:
        return self._case_bootstrap()

    def _curve_steps(self, row: npt.NDArray) -> npt.NDArray:
        return np.asarray(self.x, dtype=float)

    def _curve_known(self, x: npt.NDArray, rows: npt.NDArray) -> npt.NDArray:
        """:meth:`sf`, ``nan`` at a time with no unit of the data at
        risk."""
        data = self._fit_data
        assert data is not None
        out = np.array(self.sf(x, rows), dtype=float)
        out[x > np.max(data["x"])] = np.nan
        if data["tl"] is not None:
            out[x < np.min(data["tl"])] = np.nan
        return out

    def _case_bootstrap(self) -> Any:
        """The case bootstrap's refits, kept while the coefficients are as
        they are, or a refusal saying what to do."""
        from surpyval._bootstrap import Resample, Resampling
        from surpyval.univariate._refit_bounds import RefitBounds

        data = self._fit_data
        if data is None:
            raise ValueError(
                "Bootstrap bounds need the data the model was fitted to, "
                "which a model restored from a dict, or built with "
                "with_params, does not keep; use method='wald' (on a model "
                "with a covariance)."
            )
        point = np.nan_to_num(np.asarray(self.params, dtype=float))
        rb = self.__dict__.get("_refit_bounds")
        if rb is None or rb.point != point.tobytes():

            def resampling() -> Resampling:
                x, c, n, tl, Z = (data[k] for k in ("x", "c", "n", "tl", "Z"))

                estimated = ~np.isnan(np.asarray(self.params, dtype=float))

                def refit(resample: Resample) -> ProportionalOddsModel:
                    keep = resample.counts > 0
                    fit = ProportionalOdds.fit(
                        x[keep],
                        Z[keep],
                        c=c[keep],
                        n=resample.counts[keep],
                        tl=None if tl is None else np.asarray(tl)[keep],
                        tol=data.get("tol", 1e-9),
                        center=bool(data.get("center", False)),
                    )
                    own = ~np.isnan(np.asarray(fit.params, dtype=float))
                    lost = estimated & ~own
                    if np.any(own & ~estimated) or np.any(
                        lost & ~np.all(np.asarray(Z)[keep] == 0, axis=0)
                    ):
                        # A covariate the fit estimates is constant but
                        # not 0 in this resample: it cannot be fitted, and
                        # is left out and counted. An all-0 column (no unit
                        # at its level) leaves its coefficient out of the
                        # likelihood: the refit is kept for the others
                        # (parent, 11 Dec 2026).
                        raise ValueError(
                            "the resample cannot estimate the fit's "
                            "coefficients"
                        )
                    return fit

                return Resampling(n, refit)

            rb = RefitBounds(resampling, point, alternative="method='lr'")
            self.__dict__["_refit_bounds"] = rb
        return rb

    def _bootstrap_param_cb(
        self,
        idx: int,
        kind: str,
        alpha_ci: float,
        bound: str,
        n_boot: Any,
        random_state: Any,
    ) -> npt.NDArray:
        """``param_cb(method=kind)``: the ``kind`` interval of the case
        bootstrap's refitted coefficient ``idx``."""
        from surpyval.univariate._refit_bounds import warn_absent

        rb = self._case_bootstrap()
        fits = rb.refits(n_boot, random_state)
        fits.warn(
            advice="treat the bounds as rough, and compare them with "
            "method='lr', which needs no refits"
        )
        absent = sum(
            bool(np.isnan(np.asarray(f.params, dtype=float)[idx]))
            for f in fits.fits
        ) - len(fits.fits) * bool(np.isnan(float(self.params[idx])))
        warn_absent(
            {self.parameter_names[idx]: absent}, len(fits.fits), rb.alternative
        )

        def value(m: Any) -> Any:
            return [np.asarray(m.params, dtype=float)[idx]]

        cb = rb.interval(
            kind,
            value,
            value(self),
            alpha_ci,
            bound,
            n_boot,
            random_state,
            fits,
            names=[self.parameter_names[idx]],
        )
        return np.atleast_1d(cb[0])

    def __getstate__(self) -> dict:
        # The searches' and refits' caches are rebuilt where they are
        # needed (#617).
        state = dict(self.__dict__)
        state.pop("_lr_search", None)
        state.pop("_refit_bounds", None)
        return state

    def _parameter_bounds(self) -> list[tuple[None, None]]:
        """The support of each parameter: the coefficients are
        unbounded, so their bounds are on the natural scale."""
        return [(None, None)] * len(self.params)

    def summary(self, alpha_ci: float = 0.05) -> pd.DataFrame:
        """
        The coefficient table: one row per covariate (named by
        ``feature_names`` for a model fitted with ``fit_from_df``), with
        the coefficient, the survival odds ratio ``exp(coef)``, the
        standard error, two-sided ``1 - alpha_ci`` Wald intervals for
        both, the Wald statistic ``z`` and its two-sided p-value. An
        aliased coefficient is ``nan`` throughout.

        Examples
        --------
        >>> from surpyval import ProportionalOdds
        >>> from surpyval.datasets import load_rossi_static
        >>> df = load_rossi_static()
        >>> df["censored"] = 1 - df["arrest"]  # arrest is 1 for an arrest
        >>> model = ProportionalOdds.fit_from_df(
        ...     df, x_col="week", c_col="censored", Z_cols=["fin", "age"]
        ... )
        >>> model.summary()[["coef", "exp(coef)", "se(coef)", "p"]].round(4)
                     coef  exp(coef)  se(coef)       p
        covariate
        fin        0.3896     1.4764    0.2191  0.0754
        age        0.0751     1.0780    0.0227  0.0009
        """
        check_alpha_ci(alpha_ci)
        beta = np.asarray(self.beta, dtype=float)
        names = coefficient_names(self, beta.size)
        se = np.asarray(self._se, dtype=float)
        return coefficient_table(names, beta, se, alpha_ci, p=self.p_values)

    def _data_repr(self) -> str:
        data = self._fit_data
        if not isinstance(data, dict):
            return self._data_summary or ""
        tl = data["tl"]
        if not np.isfinite(tl).any():
            return data_summary(data["c"], data["n"], x=data["x"])
        return data_summary(
            data["c"], data["n"], tl=tl, lower=-np.inf, x=data["x"]
        )

    def __repr__(self) -> str:
        out = (
            "Semi-Parametric Regression SurPyval Model"
            + "\n========================================="
            + "\nType                : Proportional Odds"
            + "\nKind                : NPMLE (Murphy, Rossini & van der "
            "Vaart)" + "\nParameterization    : Semi-Parametric"
        )
        data_line = self._data_repr()
        if data_line:
            out += "\nData                : " + data_line
        if np.any(self._center()):
            out += (
                "\nBaseline at         : the covariate means, Z = {}".format(
                    np.array2string(self._center(), separator=", ")
                )
            )
        out += self._penalty_printout()
        out += (
            "\nCoefficients        : exp(coef) is the survival odds ratio; "
            + (
                "no intervals\n"
                if self.penalty is not None
                else "Wald 95% intervals\n"
            )
        )
        return out + coefficient_repr(self.summary()) + "\n"

    # -- serialisation ---------------------------------------------------

    def to_dict(self) -> dict:
        """
        Serialise the fitted model to a plain, JSON-serialisable dict: the
        coefficients with their covariance and p-values, and the baseline
        step arrays (the times ``x``, events ``d``, jumps ``g0`` and
        cumulative baseline odds ``G0``), with ``center`` where the
        baseline is at the covariate means. Every prediction round-trips
        exactly; the fitted rows are not stored.

        Examples
        --------
        >>> from surpyval import ProportionalOdds
        >>> from surpyval.univariate.regression import ProportionalOddsModel
        >>> from surpyval.datasets import load_rossi_static
        >>> df = load_rossi_static()
        >>> x, c = df["week"].values, 1 - df["arrest"].values
        >>> model = ProportionalOdds.fit(x, df[["fin", "prio"]].values, c=c)
        >>> restored = ProportionalOddsModel.from_dict(model.to_dict())
        >>> bool(restored.sf(52, [1, 2]) == model.sf(52, [1, 2]))
        True
        """
        out: dict[str, Any] = {
            "model": "ProportionalOddsModel",
            "beta": np.asarray(self.beta, dtype=float).tolist(),
            "params": np.asarray(self.params, dtype=float).tolist(),
            "se": np.asarray(self._se, dtype=float).tolist(),
            # The key every model's dict stores it under (#605).
            "covariance": (
                np.full((self.beta.size, self.beta.size), np.nan)
                if self._covariance is None
                else np.asarray(self._covariance, dtype=float)
            ).tolist(),
            "p_values": np.asarray(self.p_values, dtype=float).tolist(),
            "x": np.asarray(self.x, dtype=float).tolist(),
            "d": np.asarray(self.d, dtype=float).tolist(),
            "g0": np.asarray(self.g0, dtype=float).tolist(),
            "G0": np.asarray(self.G0, dtype=float).tolist(),
            # The key every model's dict stores it under (#605).
            "_neg_ll": float(getattr(self, "_neg_ll", np.nan)),
            "ic_n": float(self._ic_sample_size()),
            "n_iter": int(self.n_iter),
            **maximum_entry(self.maximum, self.maximum_gap),
        }
        if np.any(self._center()):
            out["center"] = self._center().tolist()
        if self._data_repr():
            out["data_summary"] = self._data_repr()
        out.update(self._penalty_entry())
        serialise_covariate_meta(self, out)
        return stamp_schema(out)

    @classmethod
    def from_dict(cls, model_dict: dict) -> ProportionalOddsModel:
        """
        Rebuild a model from a :meth:`to_dict` dictionary.

        Examples
        --------
        >>> from surpyval import ProportionalOdds
        >>> from surpyval.univariate.regression import ProportionalOddsModel
        >>> model = ProportionalOdds.fit([1, 2, 3, 4], [0, 1, 0, 1])
        >>> ProportionalOddsModel.from_dict(model.to_dict()).beta.round(4)
        array([1.1744])
        """
        require_model_tag(
            model_dict,
            "ProportionalOddsModel",
            "a semi-parametric proportional odds model",
        )
        out = cls()
        for key in ("beta", "params", "p_values", "x", "d", "g0"):
            setattr(out, key, np.array(model_dict[key], dtype=float))
        out._se = np.array(model_dict["se"], dtype=float)
        out.G0 = np.array(model_dict["G0"], dtype=float)
        # "cov" is the key of a dict written before v0.23.
        cov = model_dict.get("covariance", model_dict.get("cov"))
        out._covariance = np.array(cov, dtype=float).reshape(
            out.beta.size, out.beta.size
        )
        out.center = np.array(
            model_dict.get("center", np.zeros(out.beta.size)), dtype=float
        )
        if "_neg_ll" in model_dict:
            out._neg_ll = float(model_dict["_neg_ll"])
        else:
            # A dict written before v0.23 stored the log-likelihood.
            out.log_likelihood = model_dict.get("log_likelihood", np.nan)
        out._ic_n = cls._restored_ic_n(model_dict)
        out.n_iter = int(model_dict.get("n_iter", 0))
        out.maximum = restored_maximum(model_dict)
        out.maximum_gap = restored_gap(model_dict)
        out._data_summary = model_dict.get("data_summary")
        out._restore_penalty(model_dict)
        restore_covariate_meta(out, model_dict)
        return out


@refuses_fit_bayes(
    "ProportionalOdds",
    NO_FINITE_BASELINE,
    "Use WeibullPO.fit_bayes (or another baseline's, or "
    "RoystonParmarPO.fit_bayes, a spline baseline), whose "
    "coefficients are log odds ratios as these are.",
)
class ProportionalOdds_(FitterRepr):
    """
    The semi-parametric proportional odds model: the covariates multiply
    the survival odds of a baseline left to the data,

    .. math::
        \\frac{S(x \\mid Z)}{F(x \\mid Z)} = e^{\\beta' Z}\\,
        \\frac{S_0(x)}{F_0(x)},

    the proportional-odds counterpart of ``CoxPH``, fitted by
    nonparametric maximum likelihood (Murphy, Rossini and van der Vaart
    1997). A positive coefficient raises the odds of survival, as in the
    parametric proportional odds models (``LogisticPO``, ``PO(...)``);
    R's ``timereg::prop.odds`` and ``mets::logitSurv`` model the odds of
    failure, so their coefficients have the opposite sign.
    ``ProportionalOdds`` is an instance of this class; its ``fit``
    returns a :class:`ProportionalOddsModel`.
    """

    #: The ``repr`` (#614)
    fitter_kind = "semi-parametric proportional odds fitter"

    @penalty_argument("_fit_penalised")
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
        tol: float = 1e-9,
        center: bool = False,
    ) -> ProportionalOddsModel:
        """
        Fit the semi-parametric proportional odds model.

        The coefficients maximise the profile likelihood, the likelihood
        maximised over the baseline odds at each ``beta`` (see the module
        notes), and their standard errors are the profile likelihood's
        (the inverse of its negative Hessian at the maximum), as Murphy,
        Rossini and van der Vaart (1997) justify. The rows are fitted
        sorted by every column (time, censoring, entry time,
        covariates, count), so the fit is the same to the last digit whatever
        order they are given in.

        Parameters
        ----------
        x : array_like
            The observed times. Only their order matters. Tied event times
            share one jump of the baseline, each event contributing its
            full term (Breslow's convention for Cox, which R's ``coxph``
            with ``ties = "breslow"`` and a unit gamma frailty matches);
            under heavy ties the coefficients are attenuated a little
            towards 0, as Breslow's are (by about 5% with 100 events on 30
            distinct times).
        Z : array_like
            The covariates, one row per observation (a 1-D array is one
            covariate). Rows with a missing or infinite covariate are
            dropped, with a warning. A constant column (the baseline odds
            absorb it) or a linear combination of the others is aliased,
            as in ``CoxPH``: its coefficient is ``nan`` and one warning
            names it.
        c : array_like, optional
            The censoring flags: 0 observed, 1 right censored. Defaults to
            all observed. Left (-1) and interval (2) censored rows raise a
            ``ValueError``; fit those with a parametric proportional odds
            model (``PO(LogLogistic)``, ``WeibullPO``, ...).
        n : array_like, optional
            The count of each row. Defaults to 1.
        tl : array_like, optional
            Left-truncation (delayed entry) times: a row is in the risk
            sets only after its entry time, and its likelihood is
            conditional on surviving to it.
        tol : float, optional
            The convergence tolerance: Newton-Raphson on the profile
            likelihood stops once a step is at most ``tol`` standard errors
            long (measured by the profile information).
        center : bool, optional
            ``False`` (the default) reports the baseline (``g0``, ``G0``)
            at ``Z = 0``; ``True`` reports it at the covariate means,
            stored as ``model.center``. The fit runs on centred covariates
            either way, so the coefficients and predictions are the same;
            the default refuses, with a ``ValueError``, covariates so far
            from 0 that the baseline there over- or underflows.

        Returns
        -------
        ProportionalOddsModel
            The fitted model.

        Raises
        ------
        NoFiniteMaximumError
            If a covariate, or a combination of them, separates the events
            from the survivors (a level with no events, say): the
            likelihood then rises for ever, and no coefficient is the best
            one. A ``ValueError``; the message names the covariates and what
            to do. With late entry only some such data can be told
            beforehand, and the fit warns "No finite maximum" where a
            coefficient has run off.

        Examples
        --------
        >>> from surpyval import ProportionalOdds
        >>> from surpyval.datasets import load_rossi_static
        >>> df = load_rossi_static()
        >>> x, c = df["week"].values, 1 - df["arrest"].values
        >>> Z = df[["fin", "age", "prio"]].values
        >>> model = ProportionalOdds.fit(x, Z, c=c)
        >>> model.beta.round(4)
        array([ 0.391 ,  0.0701, -0.1116])
        >>> model.standard_errors().round(4)
        array([0.2206, 0.0227, 0.0331])
        """
        x, c, n, tl, Z = _validate(x, Z, c, n, tl)
        p = Z.shape[1]
        mean = covariate_center(Z, n)
        Zc = Z - mean
        inner_tol = min(tol, 1e-10) * 1e-2
        lik = _POLikelihood(x, c, n, tl, Zc)
        rows = lik.informative
        aliased, scale = _po_aliased(Z[rows], n[rows], float(lik.d.sum()))
        kept = np.setdiff1d(np.arange(p), aliased)
        if aliased.size:
            warn_aliased(
                aliased,
                "the likelihood does not depend on them beyond a "
                "combination of the other columns (a constant column, "
                "which the baseline odds absorb, or a linear combination "
                "of the others)",
            )
            lik = _POLikelihood(x, c, n, tl, Zc[:, kept])
        _refuse_runoff((x, Z, c, n, tl), kept, PO_WAYS)
        gamma = np.zeros(kept.size)
        converged, n_iter = True, 0
        S = np.zeros((0, 0))
        with np.errstate(all="ignore"):
            # The baseline at beta = 0 is the start.
            u, der = _inner(lik, gamma, lik.start(x, n, tl), inner_tol)
            if kept.size:
                gamma, u, der, S, converged, n_iter = _profile_fit(
                    lik, u, gamma, tol, _OUTER_MAX_ITER
                )
        gap = shortfall(lik, u, gamma)
        maximum = reached(True, proven=gap is not None)
        if kept.size and gap is None:
            unit = np.sqrt(scale[kept] * float(n.sum() / lik.d.sum()))
            deviation = unit / np.sqrt(n.sum())

            def rise(step: npt.NDArray) -> float:
                # (of minus the profile likelihood per row)
                with np.errstate(all="ignore"):
                    there = _inner(lik, gamma + step / deviation, u, inner_tol)
                value = float(der["value"]) - float(there[1]["value"])
                return value / float(n.sum())

            maximum = _check_maximum(
                S,
                scale[kept],
                kept,
                converged,
                n_iter,
                curves_at_a_peak(
                    S / np.outer(unit, unit),
                    der["grad_gamma"] / (unit * np.sqrt(n.sum())),
                    np.ones(kept.size, dtype=bool),
                    rise=rise,
                ),
                lambda: odds_exist(x, c, n, tl, Z[:, kept]) is True,
            )

        cov_k = _inverse_information(S)
        with np.errstate(invalid="ignore", divide="ignore"):
            se_k = np.sqrt(np.diag(cov_k))
            p_k = 2.0 * norm.sf(np.abs(-gamma / se_k))
        beta = expand(-gamma, kept, p)
        cov = np.full((p, p), np.nan)
        cov[np.ix_(kept, kept)] = cov_k

        gamma_full = np.zeros(p)
        gamma_full[kept] = gamma
        times, g0, d, model_center = _placed_baseline(
            x, lik, u, gamma_full, mean, Z, center
        )

        model = ProportionalOddsModel()
        model.beta = beta
        model.params = copy(beta)
        model._se = expand(se_k, kept, p)
        model._covariance = cov
        model.p_values = expand(p_k, kept, p)
        model.x = times
        model.d = d
        model.g0 = g0
        model.G0 = np.cumsum(g0)
        model.center = model_center
        model.log_likelihood = float(der["value"])
        model.n_iter = int(n_iter)
        model.maximum = maximum
        model.maximum_gap = gap
        if maximum == "no finite maximum":
            off = kept[_collapsed(S, scale[kept])]
            model._ran_off = frozenset(int(j) for j in off)
        model._fit_data = {
            "x": x,
            "c": c,
            "n": n,
            "Z": Z,
            "tl": tl,
            # the fit's options, for the bootstrap's refits
            "center": center,
            "tol": tol,
        }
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
        tol: float = 1e-9,
        center: bool = False,
        w: npt.ArrayLike | float | None = None,
    ) -> ProportionalOddsModel:
        """
        Fit the semi-parametric proportional odds model with a ridge,
        lasso or elastic-net penalty on the coefficients: for many
        covariates, or correlated ones.

        The fit minimises the negative *profile* log-likelihood of
        :meth:`fit`, :math:`-p\\ell(\\beta) = -\\max_g \\ell(\\beta, g)`
        (the baseline odds maximised out at each ``beta``), divided by
        the number of units ``N`` (the sum of ``n``), plus

        .. math::
            \\sum_j \\lambda_j \\left( \\frac{1 - a}{2} b_j^2
            + a |b_j| \\right),

        with :math:`\\lambda_j` the ``penalizer``, :math:`a` the
        ``l1_ratio`` and :math:`b_j` the coefficient of covariate ``j``
        divided by its standard deviation (``standardise=True``), as every
        penalised fit in SurPyval (see ``CoxPH.fit_penalised``). The
        profile's gradient and Hessian are exact (the gradient at the
        solved baseline, and the Schur complement of the observed
        information), so the solver's Newton polish and its check of the
        optimality conditions are those of the other penalised fits. The
        baseline is the one that maximises the likelihood at the
        penalised coefficients. With no penalty it is the fit of
        :meth:`fit`.

        The model predicts as the fit's does, but has no covariance,
        standard errors, bounds or p-values: penalised estimates are
        biased towards 0 by design, and intervals from them would not have
        their stated coverage; those calls raise an error that says so
        (``summary()`` shows them as ``nan``). Its ``aic`` and ``bic``
        count the effective degrees of freedom.

        Parameters
        ----------
        x, Z, c, n, tl, center
            As for :meth:`fit`.
        penalizer : float or array_like, optional
            :math:`\\lambda`: one value, or one per column of ``Z`` (0
            leaves a coefficient unpenalised). Default 0.1.
        l1_ratio : float, optional
            :math:`a`, from 0 (ridge, the default) to 1 (lasso).
        standardise : bool, optional
            ``True`` (the default) penalises the coefficients of the
            covariates divided by their standard deviations (count-
            weighted, divisor ``N``, as glmnet), so the penalty does not
            depend on their units; the coefficients are reported on the
            covariates' own scale either way.
        tol : float, optional
            The optimality tolerance on the gradient of the objective.
        w : None
            Weights are refused: :meth:`fit` takes none either.

        Returns
        -------
        ProportionalOddsModel
            The fitted model, with ``penalty`` (the ``penalizer`` per
            column, ``l1_ratio``, ``standardise``, the columns' ``scale``
            and the effective degrees of freedom).

        Examples
        --------
        >>> from surpyval import ProportionalOdds
        >>> from surpyval.datasets import load_rossi_static
        >>> df = load_rossi_static()
        >>> cols = ["fin", "age", "race", "wexp", "mar", "paro", "prio"]
        >>> model = ProportionalOdds.fit(
        ...     df["week"], df[cols], c=1 - df["arrest"], penalizer=0.02,
        ...     l1_ratio=1,
        ... )
        >>> model.beta.round(3)
        array([ 0.209,  0.038, -0.06 ,  0.215,  0.219,  0.   , -0.079])
        """
        from .._penalised import (
            PenalisedFit,
            PenalisedObjective,
            penalised_fit,
            refuse_weights,
        )

        refuse_weights(w)
        x, c, n, tl, Z = _validate(x, Z, c, n, tl)
        p = Z.shape[1]
        free = unpenalised(penalizer, p)
        if free.size:
            # The penalty does not hold these back
            _refuse_runoff((x, Z, c, n, tl), free, PENALISE_IT)
        mean = covariate_center(Z, n)
        Zc = Z - mean
        inner_tol = min(tol, 1e-10) * 1e-2

        baseline: list[Callable] = []
        # where the search starts, and the baseline there
        begin = [(np.zeros(p), _POLikelihood(x, c, n, tl, Zc).start(x, n, tl))]

        def build(scale: npt.NDArray, N: float) -> PenalisedObjective:
            # The profile likelihood of the covariates divided by their
            # scale, over N; each baseline solved from the last one.
            lik = _POLikelihood(x, c, n, tl, Zc / scale)
            last: dict[str, Any] = {"b": None}
            # The baselines at the points whose curvature was asked for, the
            # answer among them, and at the last point: after a look far away
            # the search goes on from the nearest, not from where it looked
            marks = list(begin)
            recent = list(marks)

            def nearest(b: npt.NDArray) -> npt.NDArray:
                away = [np.max(np.abs(b - at)) for at, _ in marks]
                if np.max(np.abs(b - recent[0][0])) <= max(1.0, min(away)):
                    return recent[0][1]
                return marks[int(np.argmin(away))][1]

            baseline.append(nearest)

            def solved(b: npt.NDArray) -> dict:
                b = np.asarray(b, dtype=float)
                if last["b"] is None or not np.array_equal(b, last["b"]):
                    with np.errstate(all="ignore"):
                        u, der = _inner(lik, -b, nearest(b), inner_tol)
                    if np.all(np.isfinite(u)):
                        recent[0] = (b.copy(), u)
                    last.update(b=b.copy(), der=der, S=None)
                return last

            def hessian(b: npt.NDArray) -> npt.NDArray:
                state = solved(b)
                if state["S"] is None:
                    state["S"] = _safe_schur(lik, state["der"])
                    if np.array_equal(recent[0][0], state["b"]):
                        marks.append(recent[0])
                return state["S"] / N

            # The coefficients are beta = -gamma: the gradient of -pl/N in
            # beta is the profile's gradient in gamma over N, and its
            # Hessian the profile information (the Schur complement) over
            # N.
            return PenalisedObjective(
                lambda b: -float(solved(b)["der"]["value"]) / N,
                lambda b: np.asarray(solved(b)["der"]["grad_gamma"]) / N,
                hessian,
                begin[0][0],
            )

        lik = _POLikelihood(x, c, n, tl, Zc)
        usual = begin[0][1]

        def search() -> tuple[PenalisedFit, npt.NDArray, dict, float]:
            # The fit, the best baseline at its coefficients with its
            # derivatives, and how much higher it is than the search's own
            fit = penalised_fit(
                build,
                Z,
                n,
                np.arange(p),
                penalizer,
                l1_ratio,
                standardise,
                tol,
            )
            at = -fit.coefficients
            beside = baseline[-1](np.asarray(fit.result.x, dtype=float))
            with np.errstate(all="ignore"):
                # Far out the usual start can end short of the best one:
                # that of the search, or one led there from coefficients of 0
                near = _inner(lik, at, beside, inner_tol)
                u, der = _inner(lik, at, usual, inner_tol)
                for found in (
                    near,
                    _walked(lik, np.zeros(p), at, usual, inner_tol),
                ):
                    value = float(np.nan_to_num(der["value"], nan=-np.inf))
                    slack = 1e-9 * max(1.0, abs(value))
                    if found[1]["value"] > value + slack:
                        u, der = found
            return fit, u, der, float(der["value"] - near[1]["value"])

        def agree(short: float, der: dict) -> bool:
            # (false where either is not a number)
            return short <= _SHORT * max(1.0, abs(float(der["value"])))

        fit, u, der, short = search()
        for _ in range(_MOST_SEARCHES):
            if agree(short, der) or not np.all(np.isfinite(u)):
                break
            # The search ran on a baseline that is not the best, and what it
            # found is no peak of the profile: it goes on from the best one
            begin[0] = (np.array(fit.result.x, dtype=float), u)
            true = fit.result.fun - short / fit.N
            again = search()
            if not again[0].result.fun - max(again[3], 0.0) / fit.N <= true:
                break
            fit, u, der, short = again
        res = fit.result
        if not agree(short, der):
            res = res._replace(verified=False)
        if not res.verified:
            warn_unverified("The penalised ProportionalOdds fit")
        beta = fit.coefficients
        times, g0, d, model_center = _placed_baseline(
            x, lik, u, -beta, mean, Z, center
        )

        model = ProportionalOddsModel()
        model.beta = beta.copy()
        model.params = beta.copy()
        model._se = np.full(p, np.nan)
        model._covariance = None
        model.p_values = np.full(p, np.nan)
        model.x = times
        model.d = d
        model.g0 = g0
        model.G0 = np.cumsum(g0)
        model.center = model_center
        model.log_likelihood = float(der["value"])
        model.maximum = reached(res.verified)
        model.penalty = fit.penalty
        model._fit_data = {
            "x": x,
            "c": c,
            "n": n,
            "Z": Z,
            "tl": tl,
            # the fit's options, for the bootstrap's refits
            "center": center,
            "tol": tol,
        }
        return model

    @penalty_from_df
    @takes_unit
    def fit_from_df(
        self,
        df: pd.DataFrame,
        x_col: str,
        Z_cols: str | list[str] | None = None,
        c_col: str | None = None,
        n_col: str | None = None,
        formula: str | None = None,
        tl_col: str | None = None,
        tol: float = 1e-9,
        center: bool = False,
    ) -> ProportionalOddsModel:
        """
        Fit the semi-parametric proportional odds model from a pandas
        DataFrame, keeping the covariate names for prediction and the
        coefficient table; see :meth:`fit` for the model.

        Parameters
        ----------
        df : pandas.DataFrame
            The data.
        x_col : str
            The column of the observed times.
        Z_cols : str or list of str, optional
            The covariate column(s). Give this or ``formula``.
        c_col, n_col, tl_col : str, optional
            The columns of the censoring flags, counts and entry times.
        formula : str, optional
            A ``formulaic`` formula for the covariates (``"age + C(site)"``)
            instead of ``Z_cols``.
        tol, center
            As for :meth:`fit`.

        Examples
        --------
        >>> from surpyval import ProportionalOdds
        >>> from surpyval.datasets import load_rossi_static
        >>> df = load_rossi_static()
        >>> df["censored"] = 1 - df["arrest"]
        >>> model = ProportionalOdds.fit_from_df(
        ...     df, x_col="week", c_col="censored", formula="fin + prio"
        ... )
        >>> model.beta.round(4)
        array([ 0.4275, -0.1206])
        """
        return fit_from_columns(self, locals(), design=True)


def _placed_baseline(
    x: npt.NDArray,
    lik: _POLikelihood,
    u: npt.NDArray,
    gamma: npt.NDArray,
    mean: npt.NDArray,
    Z: npt.NDArray,
    center: bool,
) -> tuple[npt.NDArray, npt.NDArray, npt.NDArray, npt.NDArray]:
    """The model's baseline from the log jumps ``u`` fitted at the
    covariate means at the failure-odds coefficients ``gamma`` (one per
    column, 0 where aliased): ``(times, g0, d, center)``, moved to ``Z =
    0`` unless ``center``, then laid on every distinct observed time (0
    where there is no event), as CoxPH's baseline is."""
    p = Z.shape[1]
    log_g = u
    if center:
        model_center = mean
    else:
        log_g = _baseline_at_origin(u, -float(gamma @ mean), Z @ gamma, mean)
        model_center = np.zeros(p)
    times = np.unique(x)
    at = np.searchsorted(times, lik.t)
    g0 = np.zeros(times.size)
    g0[at] = np.exp(log_g)
    d = np.zeros(times.size)
    d[at] = lik.d
    return times, g0, d, model_center


#: The ways out of data on which a covariate separates the failures.
PO_WAYS = (
    f"{LEAVE_OUT}; or keep it with ProportionalOdds.fit(..., penalizer=0.1), "
    "whose penalty keeps the coefficient finite."
)


def _refuse_runoff(rows: tuple, kept: npt.NDArray, ways: str) -> None:
    """Refuse the ``rows`` ``(x, Z, c, n, tl)`` where the coefficients of
    the columns ``kept`` are proven to run off with the baseline
    (:mod:`.._baseline_runoff`, with its proof), as units that failed at a
    known time or were running at one. With late entry, only where the
    failures are level and no unit that entered before a failure and was
    running at it lies above them."""
    x, Z, c, n, tl = rows
    if not kept.size:
        return
    times = np.unique(x[c == 0])
    step = np.searchsorted(times, x, side="right")
    entered = np.searchsorted(times, tl, side="right")
    said = (n > 0) & (step > entered)
    if np.any(entered[said] > 0):
        step = np.ones_like(step)
    # (any unit apart from a failure raises the likelihood here)
    refuse_if_separated(
        curve_rows(
            np.where((c == 0) & said, step, 0),
            np.where(said, step, 0),
            Z,
        )[0],
        ways,
        "kp",
        kept,
        what="the likelihood",
        among="the units at risk",
        lengthens=True,
    )


def _inverse_information(S: npt.NDArray) -> npt.NDArray:
    """The covariance from the profile information ``S``; the
    pseudo-inverse where the inverse has a non-positive variance (a
    likelihood with no finite maximum), and ``nan`` where that does
    too."""
    k = S.shape[0]
    if k == 0:
        return np.zeros((0, 0))
    if not np.all(np.isfinite(S)):
        return np.full((k, k), np.nan)
    try:
        cov = np.linalg.inv(S)
    except np.linalg.LinAlgError:
        cov = finite_pinv(S)
    if np.any(np.diag(cov) <= 0):
        cov = finite_pinv(S)
    bad = ~(np.diag(cov) > 0)
    cov[bad, :] = np.nan
    cov[:, bad] = np.nan
    return cov


def _collapsed(S: npt.NDArray, scale: npt.NDArray) -> npt.NDArray:
    """The positions of the coefficients that have run away
    (:func:`_check_maximum`)."""
    d = np.diag(np.atleast_2d(S)) if S.size else np.zeros(0)
    d0 = np.asarray(scale, dtype=float)
    return np.flatnonzero((d0 > 0) & ~(np.nan_to_num(d, nan=0.0) > 1e-8 * d0))


def _check_maximum(
    S: npt.NDArray,
    scale: npt.NDArray,
    kept: npt.NDArray,
    converged: bool,
    n_iter: int,
    curved: bool,
    exists: Callable[[], bool] = lambda: False,
) -> str:
    """One warning when the profile likelihood has no finite maximum or
    the iteration did not converge, and the model's ``maximum``: ``"no
    finite maximum"``, ``"unverified"`` or, for an iteration that converged
    -- a Newton step from a positive-definite profile information ``S``
    shorter than ``tol`` standard errors (:func:`_profile_fit`) --
    ``"not proven"``.

    The criterion is Cox's (``_warn_if_monotone``): where a covariate
    separates the events from the survivors, the likelihood keeps
    increasing as that coefficient grows, and the information for it
    collapses (the survival odds of the separated rows go to 0 or
    infinity, and the likelihood flattens in that direction). A
    coefficient whose profile information ``S`` has fallen below ``1e-8``
    of ``scale``, the number of events times the covariate's variance (of
    the order of the information about it, which on an ordinary fit is a
    fraction of that), is taken to have run away, unless ``exists``, asked
    then, proves from the data that there is a maximum. Coefficients that
    run away together can each keep their information: the iteration then
    ends where the likelihood is level to rounding, which is no maximum
    either (``curved`` false, :func:`~.._penalised.curves_at_a_peak`)."""
    collapsed = _collapsed(S, scale)
    if collapsed.size and not exists():
        warn_no_maximum(
            "the profile likelihood keeps increasing as coefficient(s) {} "
            "of Z grow without bound, so the estimate is infinite (the "
            "covariate separates the events from the survivors, as a "
            "level with no events does)".format(kept[collapsed].tolist()),
            "The reported value, its standard error and its p-value are "
            "meaningless",
            "consider removing or coarsening the covariate",
        )
        return "no finite maximum"
    if not converged:
        warn_unverified(
            "The ProportionalOdds fit",
            "the profile likelihood's Newton-Raphson iteration stopped after "
            "{} step(s) without reaching its tolerance".format(n_iter),
            "check the covariates for extreme values, or rescale them",
        )
        return "unverified"
    if not curved:
        warn_unverified(
            "The ProportionalOdds fit",
            "the profile likelihood is level where the search stopped, as "
            "where coefficients run away together, or two covariates are "
            "nearly the same",
            "check whether a combination of the covariates separates the "
            "events from the survivors, or hardly varies, or fit with a "
            "penalty (penalizer=0.1)",
        )
        return "unverified"
    return reached(True)


ProportionalOdds = ProportionalOdds_()
