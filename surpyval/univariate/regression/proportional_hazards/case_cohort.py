"""Cox fits to case-cohort and nested case-control samples.

Both designs measure the covariates on only part of a cohort, because
measuring everyone costs too much: every case (unit with the event) and
a sample of the others.

* **Case-cohort** (Prentice 1986): a random *subcohort* is drawn from the
  whole cohort at the start, and the covariates are measured on it and on
  every case outside it. The risk set at an event time is then known
  only for the subcohort, so the partial likelihood is replaced by a
  pseudo-likelihood that compares each case with the subcohort members
  at risk, and the variance gains a second term for the sampling of the
  subcohort ("phase two").
* **Nested case-control** (Thomas 1977): at each event time a few
  controls are drawn from the units then at risk. Each case's matched set
  (the case or cases with their controls) is a small risk set, and the
  fit is the conditional logistic likelihood: a Cox model stratified by
  set, at one time.

The case-cohort estimators are those of R's ``survival::cch`` (Therneau
and Li 1999) and Barlow's (1994) weighting; see
:func:`fit_case_cohort` for each one's estimating equation and variance.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import numpy.typing as npt

from surpyval.serialisation import (
    checked_from_dict,
    require_model_tag,
    stamp_schema,
)
from surpyval.utils.data_json import label, label_back
from surpyval.utils.no_maximum import (
    quiet_maximum_warnings,
    reached,
    warn_unverified,
)
from surpyval.utils.shapes import numeric_array
from surpyval.utils.validation import check_bound_method
from surpyval.utils.warnings import caller_stacklevel
from surpyval.utils.ways_out import who_takes

from .._no_maximum import refusal_wanted
from ..semi_parametric_regression_model import SemiParametricRegressionModel
from ._case_cohort_exists import runoff_of_the_sum
from ._sampled_curves import (
    case_cohort_parts,
    nested_case_control_parts,
    parts_from_dict,
    parts_to_dict,
)
from ._weighted_cox import WeightedCox, newton, robust_covariance
from .cox_separation import (
    FAR,
    LEAVE_OUT,
    Runoff,
    refuse_if_separated,
    refuse_runoff,
    refused_as,
)

#: The case-cohort estimators, by their names here (R's ``cch`` names in
#: the docstring of :func:`fit_case_cohort`).
CASE_COHORT_METHODS = (
    "prentice",
    "self-prentice",
    "lin-ying",
    "barlow",
    "borgan-i",
    "borgan-ii",
)
_STRATIFIED = ("borgan-i", "borgan-ii")


class _Sample:
    """The checked case-cohort sample: one row per unit sampled."""

    def __init__(
        self,
        x: Any,
        Z: Any,
        c: Any,
        tl: Any,
        subcohort: Any,
        cohort_size: Any,
        sampling_strata: Any,
        stratified: bool,
    ) -> None:
        x = numeric_array(x, "x")
        if x.ndim != 1:
            raise ValueError(
                "x must be one time per unit sampled: a case-cohort fit "
                "takes exact and right-censored times only (no intervals). "
                + who_takes("range", "sampled")
            )
        k = x.shape[0]
        if k == 0:
            raise ValueError(
                "x is empty: give one time per unit sampled, the subcohort "
                "and every case."
            )
        Z = np.asarray(Z, dtype=float)
        Z = Z.reshape(-1, 1) if Z.ndim == 1 else Z
        if Z.shape[0] != k:
            raise ValueError(
                f"Z has {Z.shape[0]} rows for {k} values of x: give one row "
                "of covariates per unit sampled."
            )
        c = np.zeros(k, dtype=int) if c is None else np.asarray(c)
        if c.shape != (k,) or not np.all(np.isin(c, (0, 1))):
            raise ValueError(
                "c must be 0 (the event) or 1 (right censored), one per "
                "value of x: a case-cohort fit has no term for left- or "
                "interval-censored rows. " + who_takes("inspected", "sampled")
            )
        tl = np.zeros(k) if tl is None else numeric_array(tl, "tl")
        tl = np.broadcast_to(tl, (k,)).astype(float)
        tl = np.where(np.isneginf(tl), 0.0, tl)  # (no late entry, as None)
        for name, arr in (("x", x), ("Z", Z), ("tl", tl)):
            if not np.all(np.isfinite(arr)):
                raise ValueError(
                    f"{name} has missing or infinite values: a case-cohort "
                    "fit needs complete rows (drop the incomplete units, "
                    "or impute them, before fitting)."
                )
        if np.any(tl >= x):
            bad = int(np.sum(tl >= x))
            raise ValueError(
                f"{bad} unit(s) enter (tl) at or after their time x: each "
                "entry must come before its exit."
            )
        if subcohort is None:
            raise ValueError(
                "subcohort is required: True for each unit drawn into the "
                "subcohort, False for a case from outside it."
            )
        sub = np.asarray(subcohort)
        if sub.shape != (k,) or not np.all(np.isin(sub, (0, 1))):
            raise ValueError(
                "subcohort must be True/False (or 1/0), one per value of x."
            )
        sub = sub.astype(bool)
        outside_censored = int(np.sum(~sub & (c == 1)))
        if outside_censored:
            raise ValueError(
                f"{outside_censored} censored unit(s) are outside the "
                "subcohort: a case-cohort sample is the subcohort plus the "
                "cases, so a unit outside the subcohort must be a case "
                "(c = 0). Check subcohort and c."
            )
        if not np.any(c == 0):
            raise ValueError("The sample has no event: nothing to fit.")
        self.x, self.Z, self.c, self.tl, self.sub = x, Z, c, tl, sub
        self.case = c == 0
        if stratified:
            if sampling_strata is None:
                raise ValueError(
                    "The Borgan estimators need sampling_strata: the "
                    "stratum each unit's subcohort was drawn from, with "
                    "cohort_size a dict of each stratum's size in the "
                    "cohort."
                )
            labels = np.asarray(sampling_strata)
            if labels.shape != (k,):
                raise ValueError(
                    "sampling_strata must give one label per value of x."
                )
            levels, code = np.unique(labels, return_inverse=True)
            if not isinstance(cohort_size, dict):
                raise ValueError(
                    "cohort_size must be a dict {stratum: size in the "
                    "cohort} for the Borgan estimators."
                )
            missing = [v for v in levels.tolist() if v not in cohort_size]
            if missing:
                raise ValueError(
                    f"cohort_size has no size for the strata {missing}: "
                    "give every stratum's size in the cohort."
                )
            N = np.array([float(cohort_size[v]) for v in levels.tolist()])
        else:
            if sampling_strata is not None:
                raise ValueError(
                    "sampling_strata is for method='borgan-i' or "
                    "'borgan-ii' (a subcohort drawn within strata); the "
                    "other methods take a simple random subcohort. Drop "
                    "sampling_strata, or choose a Borgan method."
                )
            if isinstance(cohort_size, dict) or np.ndim(cohort_size) != 0:
                raise ValueError(
                    "cohort_size must be one number, the size of the "
                    "cohort the subcohort was drawn from (a dict of sizes "
                    "is for the Borgan estimators)."
                )
            levels = np.array([0])
            code = np.zeros(k, dtype=int)
            N = np.array([float(cohort_size)])
        self.levels, self.code, self.N = levels, code, N
        self.n_sub = np.bincount(code[sub], minlength=levels.size)
        self.n_sub_cases = np.bincount(
            code[sub & self.case], minlength=levels.size
        )
        self.n_cases = np.bincount(code[self.case], minlength=levels.size)
        if np.any(self.n_sub < 2):
            raise ValueError(
                "Each (sampling) stratum needs at least two subcohort "
                f"members; the counts are {self.n_sub.tolist()}."
            )
        if np.any(N < self.n_sub + self.n_cases - self.n_sub_cases):
            raise ValueError(
                "cohort_size is smaller than the sample drawn from it "
                f"({N.tolist()} for {self.n_sub.tolist()} subcohort "
                "members and the cases outside it): give the size of the "
                "whole cohort."
            )
        # Just before each unit's time: a case from outside the subcohort
        # enters then, so that it is in its own risk set and no other. The
        # next number below, and not (as cch) half the smallest gap
        # between event times: that gap can be lost to rounding, as for
        # 0.1 * 3 and 0.3, and the cases then left their own risk sets.
        self.before = np.nextafter(x, -np.inf)


def _refuse_degenerate(s: _Sample, method: str) -> None:
    """Refuse a sample the estimator cannot use: Lin-Ying's and Borgan
    II's weights need non-cases in the subcohort (in every sampling
    stratum) to stand for the cohort's; Self-Prentice's risk sets (also
    the source of Prentice's variance, and Borgan I's) need a subcohort
    member at risk at every case's time."""
    if method in ("lin-ying", "borgan-ii"):
        non_cases = s.n_sub - s.n_sub_cases
        if np.any(non_cases < 2):
            where = (
                ""
                if method == "lin-ying"
                else " in each sampling stratum (the counts are "
                f"{dict(zip(s.levels.tolist(), non_cases.tolist()))})"
            )
            raise ValueError(
                f"method={method!r} needs at least two subcohort members "
                f"who are not cases{where}: they stand for the cohort's "
                "non-cases, and their spread gives the sampling variance. "
                "Use method='prentice' or 'self-prentice' (or 'borgan-i' "
                "for a stratified subcohort), which weight the subcohort "
                "as a whole."
            )
    if method in ("prentice", "self-prentice", "borgan-i"):
        times = s.x[s.case]
        exits = np.sort(s.x[s.sub])
        entries = np.sort(s.tl[s.sub])
        # Subcohort members with tl < t <= x at each case's time t
        at_risk = (exits.size - np.searchsorted(exits, times, "left")) - (
            entries.size - np.searchsorted(entries, times, "left")
        )
        empty = int(np.sum(at_risk < 1))
        if empty:
            raise ValueError(
                f"At {empty} case time(s) no subcohort member is at risk, "
                f"so method={method!r} (whose risk sets, and variance, are "
                "the subcohort's at risk) has nothing to compare the case "
                "with. Use method='barlow' or 'lin-ying', whose risk sets "
                "hold the cases too, or check subcohort and tl."
            )


def _rows(sample: _Sample, kind: str) -> dict:
    """The rows each estimator fits, as a Cox model with weights ``w``
    (in the deaths and the risk sets) and risk-only multipliers ``rho``.

    * ``"self-prentice"``: each case once as a death that is in no risk
      set (``rho = 0``), and each subcohort member once as at risk
      (never a death), as cch's Self-Prentice; ``"borgan-i"`` the same
      with the subcohort member weighted ``N_s / n_s``.
    * ``"prentice"``: each unit once; a case outside the subcohort enters
      just before its event.
    * ``"lin-ying"``: each unit once, a non-case of the subcohort at risk
      ``(N - D) / (n - d)`` times over (``rho``), as cch's offset;
      ``"borgan-ii"`` the same by stratum, as a weight.
    * ``"barlow"``: a subcohort member at weight ``N / n`` until it fails
      or leaves, and each case at weight 1 from just before its event
      (Therneau and Li 1999).
    """
    s = sample
    unit = np.arange(s.x.shape[0])
    case, sub = s.case, s.sub
    if kind in ("self-prentice", "borgan-i"):
        wt = (s.N / s.n_sub)[s.code] if kind == "borgan-i" else 1.0
        w_sub = np.broadcast_to(wt, unit.shape)[sub]
        return {
            "x": np.concatenate([s.x[case], s.x[sub]]),
            "c": np.concatenate(
                [np.zeros(case.sum(), int), np.ones(sub.sum(), int)]
            ),
            "tl": np.concatenate([s.tl[case], s.tl[sub]]),
            "Z": np.vstack([s.Z[case], s.Z[sub]]),
            "w": np.concatenate([np.ones(case.sum()), w_sub]),
            "rho": np.concatenate([np.zeros(case.sum()), np.ones(sub.sum())]),
            "unit": np.concatenate([unit[case], unit[sub]]),
            "at_risk": np.concatenate(
                [np.zeros(case.sum(), bool), np.ones(sub.sum(), bool)]
            ),
        }
    if kind == "prentice":
        tl = np.where(sub, s.tl, np.maximum(s.tl, s.before))
        ones = np.ones(unit.shape)
        return {
            "x": s.x,
            "c": s.c,
            "tl": tl,
            "Z": s.Z,
            "w": ones,
            "rho": ones,
            "unit": unit,
            "at_risk": ~case,
        }
    if kind in ("lin-ying", "borgan-ii"):
        # The non-cases of the subcohort stand for the cohort's non-cases
        non_case_weight = (s.N - s.n_cases) / (s.n_sub - s.n_sub_cases)
        weight = np.where(case, 1.0, non_case_weight[s.code])
        ones = np.ones(unit.shape)
        lin_ying = kind == "lin-ying"
        return {
            "x": s.x,
            "c": s.c,
            "tl": s.tl,
            "Z": s.Z,
            "w": ones if lin_ying else weight,
            "rho": weight if lin_ying else ones,
            "unit": unit,
            "at_risk": ~case,
        }
    if kind == "barlow":
        # Weighted by the inverse of each one's chance of being sampled:
        # a subcohort member N / n (per stratum for Borgan I's baseline)
        # until its event, a case 1 at its event.
        wt = (s.N / s.n_sub)[s.code]
        stop = np.where(case, s.before, s.x)
        keep = sub & (stop > s.tl)
        enter = np.maximum(s.tl[case], s.before[case])
        k = int(case.sum())
        return {
            "x": np.concatenate([stop[keep], s.x[case]]),
            "c": np.concatenate([np.ones(keep.sum(), int), np.zeros(k, int)]),
            "tl": np.concatenate([s.tl[keep], enter]),
            "Z": np.vstack([s.Z[keep], s.Z[case]]),
            "w": np.concatenate([wt[keep], np.ones(k)]),
            "rho": np.ones(int(keep.sum()) + k),
            "unit": np.concatenate([unit[keep], unit[case]]),
            "at_risk": np.concatenate(
                [np.ones(keep.sum(), bool), np.zeros(k, bool)]
            ),
        }
    raise AssertionError(kind)  # pragma: no cover


def _likelihood(rows: dict, mean: npt.NDArray, tie_method: str) -> WeightedCox:
    return WeightedCox(
        rows["x"],
        rows["c"],
        np.ones(rows["x"].shape[0]),
        rows["w"],
        rows["tl"],
        rows["Z"] - mean,
        tie_method,
        rho=rows["rho"],
    )


def _refuse_separated(rows: dict) -> None:
    """Refuse ``rows`` whose estimating equation has no finite root, a
    covariate separating the cases from the subcohort at risk. A case that
    is in no risk set (``rho = 0``) is compared with those at risk at its
    time alone, and the cases at a time with none of each other."""
    outside = rows["rho"] == 0
    refuse_if_separated(
        (
            rows["x"],
            rows["Z"],
            rows["c"],
            rows["w"],
            np.where(
                outside,
                np.maximum(rows["tl"], np.nextafter(rows["x"], -np.inf)),
                rows["tl"],
            ),
            None,
        ),
        f"{LEAVE_OUT}.",
        "kp" if outside.any() else "breslow",
        what="the pseudo-likelihood",
        event="every case",
        among="the units it is compared with",
    )


def _refuse_without_a_best_answer(
    rows: dict, beta: npt.NDArray, gap: "float | None"
) -> None:
    """Refuse ``rows`` that compare the cases with the subcohort alone (a
    case's own row has ``rho = 0``) where the pseudo-likelihood is proven to
    rise for ever, some cases gaining what others lose
    (:mod:`._case_cohort_exists`): :func:`_refuse_separated` sees only the
    data in which no case loses. They are asked where the
    answer ``beta`` is not proven to be the best (``gap``), or is so far out
    that a proof can be rounding."""
    if not np.any(rows["rho"] == 0) or not refusal_wanted():
        return
    if gap is not None and np.ptp(rows["Z"] @ beta) <= FAR:
        return
    found = runoff_of_the_sum(rows)
    if found is not None:
        refuse_runoff(
            Runoff(
                *found,
                what="the pseudo-likelihood",
                why="this method leaves a case from outside the subcohort "
                "out of its own risk set, and what such cases gain by it is "
                "at least what the others lose",
            ),
            f"{LEAVE_OUT}; or use method='barlow' or 'lin-ying', in which "
            "every case is in its own risk set.",
        )


def _solve(
    lik: WeightedCox, tol: float, what: str, rows: "dict | None" = None
) -> tuple:
    """``(beta, information, its inverse, converged, gap)``: ``gap`` the
    most that the log-likelihood can be below its maximum, where that is
    proven, and ``None`` where it is not
    (:meth:`~surpyval.univariate.regression.proportional_hazards._weighted_cox.WeightedCox.prove`).

    Refused where the ``rows``, if given, are proven to have no best answer, and where
    the information there is singular."""  # noqa: E501
    beta, converged, iters = newton(lik, lik.Z.shape[1], tol)
    _, score, info = lik.derivatives(beta)
    gap = None
    if np.all(np.isfinite(beta)):
        beta, _, info, gap = lik.prove(beta, score, info)
        converged = bool(converged) or gap is not None
    if rows is not None:
        _refuse_without_a_best_answer(rows, beta, gap)
    try:
        bread = np.linalg.inv(info)
    except np.linalg.LinAlgError:
        raise _why_singular(lik, beta, what) from None
    if not converged or not np.all(np.isfinite(beta)):
        warn_unverified(
            what,
            f"Newton-Raphson stopped after {iters} steps without converging",
            "a covariate may separate the cases from the subcohort; check "
            "the coefficients, or drop the covariate",
        )
    return beta, info, bread, bool(converged), gap


def _where_the_variance_is(rows: dict, lik: WeightedCox, tol: float) -> tuple:
    """Self-Prentice's estimate and the inverse of its information, where
    Prentice's variance is taken. For some data there is none though
    Prentice's own estimate exists: a case is in no risk set of its own
    there, and the pseudo-likelihood can rise for ever. Both are ``nan``
    then, with a warning that says so."""
    try:
        _refuse_separated(rows)
        with quiet_maximum_warnings():
            beta, _, bread, converged, gap = _solve(
                lik, tol, "Self-Prentice", rows
            )
        _refuse_without_a_best_answer(rows, beta, gap)
        if converged:
            return beta, bread
    except ValueError:
        pass
    warnings.warn(
        "The case-cohort fit (method='prentice') has an estimate and no "
        "standard error: its variance is taken at the Self-Prentice "
        "estimate, and none was found for these data (there a case is not "
        "in its own risk set, and the pseudo-likelihood can rise for ever). "
        "covariance(), standard_errors() and p_values are nan. For a "
        "standard error use method='barlow' or 'lin-ying', whose variance "
        "is taken at their own estimate.",
        UserWarning,
        stacklevel=caller_stacklevel(),
    )
    p = lik.Z.shape[1]
    return np.full(p, np.nan), np.full((p, p), np.nan)


def _scaled(lik: WeightedCox) -> npt.NDArray:
    """The information at 0, each covariate in its own unit (0 for one
    that has none)."""
    at_0 = lik.derivatives(np.zeros(lik.Z.shape[1]))[2]
    size = np.sqrt(np.clip(np.diag(at_0), 0.0, None))
    unit = np.where(size > 0, size, np.inf)
    return at_0 / np.outer(unit, unit)


def _why_singular(
    lik: WeightedCox, beta: npt.NDArray, what: str
) -> ValueError:
    """The refusal that says why the information at ``beta``, where the
    search stopped, has no inverse: it had none at 0 either, or the
    coefficients have run off to where nothing is left of it."""
    if np.linalg.matrix_rank(_scaled(lik)) < beta.size:
        return ValueError(
            f"{what}: the information is singular, so a covariate column "
            "is constant or a combination of the others in the sample. "
            "Drop it and fit again."
        )
    apart = float(np.ptp(lik.Z @ beta))
    own = (
        ", or use method='barlow' or 'lin-ying', in which every case is in "
        "its own risk set"
        if np.any(lik.rho == 0)
        else ""
    )
    return ValueError(
        f"{what} has no estimate that can be computed: at coefficients of "
        f"{np.array2string(beta, precision=3)}, which put two units a "
        f"hazard ratio of e^{apart:.0f} apart, its pseudo-likelihood is "
        "level to rounding, and may have its maximum further out or "
        "nowhere. The covariates all but separate the cases from the units "
        f"they are compared with. Leave out or coarsen the covariate{own}."
    )


def _phase_two_borgan(
    sample: _Sample,
    rows: dict,
    resid: npt.NDArray,
    weight: npt.NDArray,
    size: npt.NDArray,
    sampled: npt.NDArray,
) -> npt.NDArray:
    """Borgan et al.'s (2000) phase-two term ``Delta``: in each stratum
    the sample covariance (divisor ``m_s - 1``) of the score residuals of
    the rows standing for others, times ``(wt_s - 1) * size_s``."""
    p = resid.shape[1]
    delta = np.zeros((p, p))
    stratum = sample.code[rows["unit"]]
    for j in range(sample.levels.size):
        mask = rows["at_risk"] & (stratum == j)
        L = resid[mask]
        L = L - L.mean(axis=0)
        m = sampled[j]
        delta += (weight[j] - 1) * size[j] * (L.T @ L) / (m - 1)
    return delta


def _sampling(s: _Sample, method: str) -> list[tuple[npt.NDArray, float]]:
    """For each sampling stratum, the units who stand for others (the
    subcohort, or its non-cases) and the factor of their squares about the
    mean in the sampling variance, ``1 - m / M``, with Borgan's ``m / (m -
    1)``, as in the coefficients' covariance."""
    non_cases = method in ("lin-ying", "borgan-ii")
    stands = s.sub & ~s.case if non_cases else s.sub
    out = []
    for j in range(s.levels.size):
        units = np.flatnonzero(stands & (s.code == j))
        size = s.N[j] - s.n_cases[j] if non_cases else s.N[j]
        factor = 1 - units.size / size
        if method in _STRATIFIED:
            factor *= units.size / (units.size - 1)
        out.append((units, float(factor)))
    return out


def fit_case_cohort(
    x: Any,
    Z: Any,
    subcohort: Any,
    cohort_size: Any,
    c: Any = None,
    tl: Any = None,
    method: str = "prentice",
    sampling_strata: Any = None,
    robust: bool = False,
    tie_method: str = "efron",
    tol: float = 1e-10,
) -> CaseCohortModel:
    r"""
    A Cox model fitted to a case-cohort sample.

    In a case-cohort study a random *subcohort* is drawn from the whole
    cohort at the start, and the covariates are measured only on it and
    on the cases (units with the event) from outside it. The other units
    of the cohort are never measured. At each event time the case is
    compared with the subcohort members still at risk, who stand for
    everyone at risk; the estimators differ in which units they put in
    those risk sets and how they weight them. Every one estimates the
    same hazard ratios as a Cox fit to the whole cohort would, and they
    agree closely in practice. The standard errors are larger than the
    model-based ones of an ordinary fit, because the subcohort is a
    sample: each variance is the inverse information plus a term for
    that sampling.

    Notation: :math:`N` the cohort's size, :math:`n` the subcohort's,
    :math:`D` the cases, :math:`d` the cases in the subcohort,
    :math:`\alpha = n / N` the sampling fraction; :math:`S_0, S_1` the
    (weighted) sums of :math:`e^{\beta' Z}` and :math:`Z e^{\beta' Z}`
    over the risk set at an event time and :math:`\bar Z = S_1 / S_0`;
    :math:`V` the inverse of the information of the estimating equation
    at the estimate, and :math:`L_i` unit :math:`i`'s score residual
    (its derivative of the score, R's ``residuals(type = "score")``)
    with :math:`D_i = L_i V` its dfbeta.

    * ``"prentice"`` (Prentice 1986; R's ``cch`` default): the risk set
      at a case's time is the subcohort at risk plus the case itself if
      it is from outside the subcohort,
      :math:`U(\beta) = \sum_{\text{cases}} (Z_i - \bar Z_{S \cup i})`,
      solved as a Cox fit in which a case from outside the subcohort
      enters just before its event (after any earlier event time, however
      close; ties by ``tie_method``). Its variance is Self-Prentice's
      below: the two have the same asymptotic variance (Self and
      Prentice 1988), and R's ``cch`` takes it, with its information and
      dfbetas, at the Self-Prentice estimate, as here. Where those data
      give no Self-Prentice estimate the standard errors are ``nan``, with
      a warning; the estimate itself stands.
    * ``"self-prentice"`` (Self and Prentice 1988): the risk set is the
      subcohort at risk alone,
      :math:`U(\beta) = \sum_{\text{cases}} (Z_i - \bar Z_S)`. Variance
      (Therneau and Li 1999, eq. 6; R's ``cch``):
      :math:`V + (1 - \alpha) \sum_{i \in S} D_i' D_i`, the dfbetas of
      the subcohort members as members of the risk sets.
    * ``"lin-ying"`` (Lin and Ying 1993): every case at risk while under
      follow-up, and each non-case of the subcohort counting
      :math:`w = (N - D) / (n - d)` times in the risk sums (the cohort's
      non-cases over the subcohort's). Variance (R's ``cch``):
      :math:`V + \big(1 - \tfrac{n - d}{N - D}\big) \sum_{i}
      (D_i - \bar D)'(D_i - \bar D)`, the sum over the subcohort's
      non-cases about their mean. With ``robust=True`` the first term is
      the design-based :math:`\sum_i D_i' D_i / w_i` over every unit
      (``cch(..., robust = TRUE)``).
    * ``"barlow"`` (Barlow 1994): a weighted Cox fit in which a subcohort
      member counts :math:`1 / \alpha` until its event, and every case
      counts 1 from just before its event (Therneau and Li 1999), with
      the robust (sandwich) variance summed over each unit's rows,
      :math:`\sum_{\text{units}} \big(\sum_{\text{rows}} w_r D_r\big)'
      \big(\sum_{\text{rows}} w_r D_r\big)`, R's ``coxph(..., weights,
      cluster = id)``.
    * ``"borgan-i"`` and ``"borgan-ii"`` (Borgan et al. 2000), for a
      subcohort drawn separately within strata (``sampling_strata``,
      with each stratum's size in ``cohort_size``): Self-Prentice and
      Lin-Ying with each stratum's own weights, :math:`N_s / n_s` for
      the subcohort (I) or :math:`(N_s - D_s) / (n_s - d_s)` for its
      non-cases (II). Variance :math:`V + V \Delta V`,
      :math:`\Delta = \sum_s (w_s - 1)\, M_s\, \widehat{\mathrm{Cov}}_s(L)`,
      :math:`\widehat{\mathrm{Cov}}_s(L)` the sample covariance
      (divisor :math:`m_s - 1`) of the unweighted score residuals of the
      :math:`m_s` units standing for others in stratum :math:`s` (the
      subcohort, I; its non-cases, II), and :math:`M_s` the units they
      stand for (:math:`N_s`; :math:`N_s - D_s`), as R's ``cch``. The
      model is not stratified: one baseline, the strata only in the
      sampling.

    With the whole cohort as the subcohort (:math:`\alpha = 1`) the
    sampling terms vanish and each is the ordinary Cox fit: Prentice's,
    Lin-Ying's and Barlow's coefficients are ``CoxPH.fit``'s with
    ``tie_method``, Self-Prentice's are its Breslow fit (its risk sets
    leave a tied case out, so ties are Breslow's), and the standard
    errors are the model-based ones, with two exceptions: Barlow's are
    the robust ones, and Prentice's are those of the Self-Prentice
    (Breslow) fit at its own estimate (``cch``'s convention above), not
    those of ``CoxPH.fit`` with Efron ties where there are ties.

    Parameters
    ----------
    x : array-like
        Each sampled unit's time: its event for a case, else when its
        follow-up ended.
    Z : array-like or DataFrame
        The covariates, one row per sampled unit (no missing values).
    subcohort : array-like of bool
        True for a unit drawn into the subcohort (a case or not), False
        for a case from outside it.
    cohort_size : int or dict
        The size of the cohort the subcohort was drawn from; for the
        Borgan methods a dict of each sampling stratum's size.
    c : array-like, optional
        0 for a case, 1 for right censored. Default all cases. A unit
        outside the subcohort must be a case.
    tl : array-like, optional
        Delayed entry times (left truncation), default 0.
    method : str, optional
        One of ``"prentice"`` (default), ``"self-prentice"``,
        ``"lin-ying"``, ``"barlow"``, ``"borgan-i"``, ``"borgan-ii"``.
    sampling_strata : array-like, optional
        For the Borgan methods, the stratum each unit's subcohort was
        drawn within.
    robust : bool, optional
        ``"lin-ying"`` only: the design-based first term (above).
    tie_method : str, optional
        ``"efron"`` (default, as R's ``cch``) or ``"breslow"``, for the
        estimators whose risk sets hold a tied case (Prentice, Lin-Ying,
        Barlow, Borgan II).
    tol : float, optional
        Newton-Raphson's tolerance, in standard errors of a step.

    Returns
    -------
    CaseCohortModel
        A Cox model: ``params`` the log hazard ratios, ``covariance()``
        the design-based covariance above (``naive_covariance`` the
        inverse information alone), ``summary()`` Wald intervals on it.
        Its baseline is Breslow's, each risk set weighted to stand for
        the cohort (a subcohort member :math:`1 / \alpha`, within its
        stratum for Borgan I, a case 1 at its own event; for Lin-Ying and
        Borgan II their own weights), so ``sf``, ``Hf`` and the other
        curves are offered, with their pointwise Wald bounds ``cb`` (see
        :class:`CaseCohortModel` for their variance). The likelihood-based
        quantities, residuals and diagnostics refuse, saying why.
    """
    if method not in CASE_COHORT_METHODS:
        raise ValueError(
            f"method={method!r} is not a case-cohort estimator: use one of "
            f"{', '.join(repr(m) for m in CASE_COHORT_METHODS)}."
        )
    if tie_method not in ("efron", "breslow"):
        raise ValueError(
            f"tie_method={tie_method!r}: a case-cohort fit takes 'efron' "
            "(the default) or 'breslow'."
        )
    if robust and method != "lin-ying":
        raise ValueError(
            "robust=True is Lin-Ying's design-based variance; the other "
            "methods' variances are already design-based. Drop robust, "
            "or use method='lin-ying'."
        )
    s = _Sample(
        x,
        Z,
        c,
        tl,
        subcohort,
        cohort_size,
        sampling_strata,
        method in _STRATIFIED,
    )
    _refuse_degenerate(s, method)
    p = s.Z.shape[1]
    _refuse_separated(_rows(s, method))
    mean = s.Z.mean(axis=0)
    what = f"The case-cohort fit (method={method!r})"
    # For the curves' variance: each unit's weighted dfbeta as one who
    # stands for others, and, for a robust variance, its whole one with
    # what its square is divided by
    standing = np.zeros_like(s.Z)
    whole = None

    if method in ("self-prentice", "prentice"):
        sp_rows = _rows(s, "self-prentice")
        sp = _likelihood(sp_rows, mean, tie_method)
        if method == "prentice":
            rows = _rows(s, "prentice")
            p_lik = _likelihood(rows, mean, tie_method)
            beta, _, _, converged, gap = _solve(p_lik, tol, what, rows)
            beta_sp, V = _where_the_variance_is(sp_rows, sp, tol)
        else:
            beta_sp, _, V, converged, gap = _solve(sp, tol, what, sp_rows)
            beta = beta_sp
        dfbeta = sp.score_residuals(beta_sp) @ V
        sub_rows = sp_rows["at_risk"]
        standing[sp_rows["unit"][sub_rows]] = dfbeta[sub_rows]
        alpha = s.n_sub[0] / s.N[0]
        phase2 = (1 - alpha) * dfbeta[sub_rows].T @ dfbeta[sub_rows]
        cov = V + phase2
        naive = V
    elif method == "lin-ying":
        rows = _rows(s, "lin-ying")
        lik = _likelihood(rows, mean, tie_method)
        beta, _, V, converged, gap = _solve(lik, tol, what, rows)
        dfbeta = lik.score_residuals(beta) @ V
        non_case = rows["at_risk"]
        D0 = dfbeta[non_case] - dfbeta[non_case].mean(axis=0)
        fraction = (s.n_sub[0] - s.n_sub_cases[0]) / (s.N[0] - s.n_cases[0])
        phase2 = (1 - fraction) * D0.T @ D0
        naive = V
        standing[non_case] = dfbeta[non_case]
        if robust:
            whole = (dfbeta, rows["rho"])
            cov = (dfbeta / rows["rho"][:, None]).T @ dfbeta + phase2
        else:
            cov = V + phase2
    elif method == "barlow":
        rows = _rows(s, "barlow")
        lik = _likelihood(rows, mean, tie_method)
        beta, _, V, converged, gap = _solve(lik, tol, what, rows)
        cov = robust_covariance(lik, beta, V, rows["unit"])
        naive = V
        dfbeta = lik.omega[:, None] * (lik.score_residuals(beta) @ V)
        member = rows["at_risk"]
        standing[rows["unit"][member]] = dfbeta[member]
        total = np.zeros_like(standing)
        np.add.at(total, rows["unit"], dfbeta)
        whole = (total, np.ones(s.x.shape[0]))
    else:  # the Borgan estimators
        kind = "self-prentice" if method == "borgan-i" else "lin-ying"
        rows = _rows(s, "borgan-i" if method == "borgan-i" else "borgan-ii")
        lik = _likelihood(rows, mean, tie_method)
        beta, _, V, converged, gap = _solve(lik, tol, what, rows)
        resid = lik.score_residuals(beta)
        if kind == "self-prentice":
            sampled = s.n_sub
            size = s.N
        else:
            sampled = s.n_sub - s.n_sub_cases
            size = s.N - s.n_cases
        weight = size / sampled
        delta = _phase_two_borgan(s, rows, resid, weight, size, sampled)
        cov = V + V @ delta @ V
        naive = V
        member = rows["at_risk"]
        standing[rows["unit"][member]] = (
            rows["w"][member, None] * resid[member] @ V
        )

    # The baseline: Breslow's, on risk sets weighted to stand for the
    # cohort (see Returns).
    base_kind = method if method in ("lin-ying", "borgan-ii") else "barlow"
    base_rows = _rows(s, base_kind)
    if method == "lin-ying":
        # As a weight, not a risk-only multiplier: the same risk sums,
        # and a case's weight is 1 either way
        base_rows = {**base_rows, "w": base_rows["rho"]}
        base_rows["rho"] = np.ones_like(base_rows["w"])
    base = _likelihood(base_rows, mean, "breslow")
    times, r, d, h0 = base.baseline(beta)
    shift = float(np.exp(-beta @ mean))
    model = CaseCohortModel("Cox", "Semi-Parametric")
    model._sampled_parts = case_cohort_parts(
        base_rows,
        np.asarray(beta, dtype=float),
        mean,
        _sampling(s, method),
        standing,
        whole,
        naive=naive if method == "barlow" else None,
    )
    model.design = "case-cohort"
    model.method = method
    model.cohort_size = (
        dict(zip(s.levels.tolist(), s.N.tolist()))
        if method in _STRATIFIED
        else float(s.N[0])
    )
    model.subcohort_size = int(s.n_sub.sum())
    model.cases = int(s.n_cases.sum())
    model.tie_method = tie_method
    model.baseline_method = "breslow"
    model.beta = np.asarray(beta, dtype=float).copy()
    model.params = model.beta.copy()
    model._covariance = cov
    model.naive_covariance = naive
    se = np.sqrt(np.diag(cov))
    model._se = se
    from scipy.stats import norm

    model.p_values = 2 * norm.sf(np.abs(model.beta / se))
    model.maximum = reached(converged, proven=gap is not None)
    model.maximum_gap = gap
    model.center = np.zeros(p)
    model._fit_center = mean
    model.x = times
    # The risk sums and the baseline of a unit at Z = 0
    model.r = r / shift
    model.d = d
    model.h0 = h0 * shift
    model.H0 = np.cumsum(model.h0)
    model.tl = s.tl
    model._fit_data = {
        "x": s.x,
        "c": s.c,
        "n": np.ones_like(s.x),
        "Z": s.Z,
        "tl": s.tl,
    }
    model.res = None
    return model


class _DesignRefusals:
    """What a fit to a sampled cohort cannot give, refused with why and
    what to use instead."""

    design: str = ""
    method: str = ""
    #: The running sums of the variance of the predicted cumulative
    #: hazard (``_sampled_curves``), which ``cb`` reads and ``to_dict``
    #: stores; ``None`` for a fit with no baseline.
    _sampled_parts: Any = None

    def _curve_parts(self, stratum: Any) -> dict:
        self._baseline_arrays(stratum)  # type: ignore[attr-defined]
        return self._sampled_parts

    def _check_cb_method(self, method: Any, name: str = "cb") -> str:
        return check_bound_method(
            self,
            name,
            method,
            ("wald",),
            lr="the baseline has no likelihood of its own to profile (the "
            "partial likelihood does not hold it)",
            bootstrap=(
                "a resample of the cohort needs the units that were not "
                "sampled, which the data do not hold",
                "method='wald' (the default), which has the variance due "
                "to the sampling",
            ),
        )

    def _check_param_method(self, method: Any) -> str:
        """``param_cb``'s ``method``: the Wald bound, on the design's
        variance."""
        return check_bound_method(
            self,
            "param_cb",
            method,
            ("wald",),
            lr=(
                "the units at risk are a sample, so the likelihood it would "
                "profile is not the cohort's, and its ratio is not held to "
                "the chi-squared law here",
                "method='wald' (the default), which has the variance due "
                "to the sampling",
            ),
            bootstrap=(
                "a resample of the cohort needs the units that were not "
                "sampled, which the data do not hold",
                "method='wald' (the default), which has the variance due "
                "to the sampling",
            ),
        )

    def _design_refusal(self, what: str, why: str, instead: str) -> None:
        raise ValueError(
            f"{what} is not available for a Cox fit to a {self.design} "
            f"sample: {why}. {instead}"
        )

    def compute_residuals(self, kind: str = "martingale") -> Any:
        self._design_refusal(
            "compute_residuals",
            "the sample is not the cohort, so the residuals of its rows "
            "do not describe the cohort's units",
            "Check the model on the full cohort's covariates if they can "
            "be had; the coefficients' covariance() is design-based.",
        )

    def diagnose(self, *args: Any, **kwargs: Any) -> Any:
        self._design_refusal(
            "diagnose",
            "its tests assume the rows are the whole risk sets",
            "Test proportional hazards by adding a covariate's "
            "interaction with time (time_interaction) to a fit of the "
            "full cohort, where one is available.",
        )

    def robust_covariance(self, cluster: Any = None) -> Any:
        self._design_refusal(
            "robust_covariance",
            "covariance() is already the design-based variance of the "
            "sampling",
            "Use covariance() (and naive_covariance for its first term).",
        )

    def robust_summary(self, cluster: Any = None) -> Any:
        self._design_refusal(
            "robust_summary",
            "summary() is already on the design-based variance",
            "Use summary().",
        )

    def concordance(self, *args: Any, **kwargs: Any) -> Any:
        self._design_refusal(
            "concordance",
            "a sample over-represents the cases, so its pairs are not "
            "the cohort's",
            "Compute the concordance on a random sample of the cohort, "
            "such as the subcohort.",
        )

    def _extra(self) -> dict[str, Any]:
        """The design's own fields of ``to_dict``."""
        raise NotImplementedError

    def _restore_extra(self, stored: dict) -> None:
        raise NotImplementedError

    def to_dict(self) -> dict:
        """This model as a plain, JSON-serialisable dict: a Cox model's
        coefficients, covariance and baseline, the design, and the running
        sums that ``cb`` needs, so the restored model gives the same
        curves and bounds. The data are not stored."""
        out = super().to_dict()  # type: ignore[misc]
        out["model"] = type(self).__name__
        out["design"] = self._extra()
        if self._sampled_parts is not None:
            out["curve_variance"] = parts_to_dict(self._sampled_parts)
        return stamp_schema(out)

    @classmethod
    @checked_from_dict
    def from_dict(cls, model_dict: dict) -> Any:
        """Rebuild a model from its :meth:`to_dict` dictionary."""
        require_model_tag(model_dict, cls.__name__, "a Cox model")
        out = super().from_dict(  # type: ignore[misc]
            {**model_dict, "model": "SemiParametricRegressionModel"}
        )
        if model_dict.get("curve_variance") is not None:
            out._sampled_parts = parts_from_dict(
                model_dict["curve_variance"], out.beta.shape[0]
            )
        out._restore_extra(model_dict["design"])
        return out


class CaseCohortModel(_DesignRefusals, SemiParametricRegressionModel):
    r"""A Cox model fitted to a case-cohort sample by
    ``CoxPH.fit_case_cohort``: a
    :class:`~surpyval.univariate.regression.semi_parametric_regression_model.SemiParametricRegressionModel`
    whose covariance is the design-based one of its ``method``
    (``naive_covariance`` the inverse information alone), whose baseline
    is Breslow's on risk sets weighted to stand for the cohort, and which
    refuses what a pseudo-likelihood cannot give: the information
    criteria, the likelihood-ratio test, the residuals and diagnostics.

    **The bounds of the curves** (``cb``, Wald, on ``sf``, ``ff`` and
    ``Hf``) allow for the sampling of the subcohort. The cumulative hazard
    :math:`\hat H(t \mid z) = e^{\hat\beta' z} \hat\Lambda(t)` has the
    variance :math:`e^{2 \hat\beta' z}` times

    .. math::
        \sum_{s \le t} \frac{d(s)}{S_0(s)^2} + q' V q +
        \sum_{\text{strata}} \Big(1 - \frac{m}{M}\Big)
        \sum_{i} (v_i - \bar v)^2 ,
        \qquad v_i = q' D_i - w_i e^{\hat\beta' Z_i}
        \sum_{s \le t,\ i \text{ at risk at } s} \frac{d(s)}{S_0(s)^2},

    :math:`q = z \hat\Lambda(t) - \int_0^t \bar Z\, d\hat\Lambda`. The
    first two terms are those of a fit to the whole cohort (``V`` the
    inverse information, :math:`d` the deaths at a time, :math:`S_0` the
    weighted risk sum). The last is the variance from sampling :math:`m` of
    the :math:`M` units that the sampled ones stand for, the subcohort or
    (Lin-Ying, Borgan II) its non-cases: :math:`v_i` is what unit
    :math:`i` moves the estimate by, through the coefficients (:math:`D_i`
    its weighted dfbeta, as in ``covariance()``) and through the baseline
    (:math:`w_i` its weight). One stratum but for Borgan's methods, whose
    terms have the factor :math:`m / (m - 1)` of their covariance.
    Barlow's is the sum over the units of their whole influence squared,
    as its robust covariance, less the part of the mean of the baseline's
    influences (held to at least the first two terms, which in a very
    small sample it could go below). Lin-Ying's with ``robust=True`` has
    such a sum in place of the first two terms. With delayed entry a unit
    counts in its own risk sets only. The baseline is Breslow's whatever
    ``tie_method``, so with the whole cohort sampled the bounds are
    ``CoxPH.fit``'s with ``tie_method="breslow"`` (or without ties).

    **What is published and what is SurPyval's own.** The estimators, the
    coefficients' covariances and the weighted baseline are the published
    ones, as R's ``cch`` has them. The variance of the curve is not taken
    from a paper: it is SurPyval's own derivation, by the same influence
    functions as those covariances. Its own are the influence of a member
    on the baseline, the mean taken off (:math:`\bar v`), without which
    the variance is up to 1.7 times too large at ``Z = 0``, and Barlow's
    correction with its floor.

    From the first death on at which nobody who stands for others is at
    risk, only the cases themselves (the one dying may be the subcohort's
    last), or (Borgan's) after all of one stratum's have left, the variance
    cannot be estimated: the bounds are ``nan`` there, with a warning that
    says from when. ``method="bootstrap"`` is refused,
    as it needs the units of the cohort that were not sampled.

    In simulations (a cohort of 800, a 15% subcohort, about 145 cases,
    400 samples; with and without delayed entry and heavy ties) 95%
    intervals held the mean of the estimates 93 to 97% of the time. The
    exception is Borgan I at a covariate row far from the mean (1.5
    standard deviations, in the smaller stratum), 92.2 to 94.2%: its
    bounds are somewhat narrow there.
    """

    design = "case-cohort"
    #: The estimator, one of ``CASE_COHORT_METHODS``.
    method = "prentice"
    #: The cohort's size (a dict by stratum for the Borgan methods).
    cohort_size: Any = None
    subcohort_size: int = 0
    cases: int = 0
    #: The inverse information of the estimating equation: the variance
    #: before the term for the subcohort's sampling.
    naive_covariance: Any = None

    def neg_ll(self) -> float:
        self._design_refusal(
            "The log-likelihood",
            "the estimating equation is a pseudo-likelihood, whose value "
            "is not that of the data, and its information criteria and "
            "likelihood-ratio tests are not chi-squared",
            "Compare models by the Wald tests of summary().",
        )
        return 0.0  # pragma: no cover

    def _refuse_ic(self, name: str) -> None:
        self.neg_ll()

    def likelihood_ratio_test(self) -> dict:
        self.neg_ll()
        return {}  # pragma: no cover

    def _ic_sample_size_or_none(self) -> None:
        return None  # it has no information criteria

    def _extra(self) -> dict[str, Any]:
        size = self.cohort_size
        if isinstance(size, dict):
            size = [[label(k), float(v)] for k, v in size.items()]
        return {
            "method": self.method,
            "cohort_size": size,
            "subcohort_size": self.subcohort_size,
            "cases": self.cases,
            "naive_covariance": np.asarray(self.naive_covariance).tolist(),
        }

    def _restore_extra(self, stored: dict) -> None:
        size = stored["cohort_size"]
        if isinstance(size, list):
            size = {label_back(k): float(v) for k, v in size}
        self.cohort_size = size
        self.method = stored["method"]
        self.subcohort_size = int(stored["subcohort_size"])
        self.cases = int(stored["cases"])
        self.naive_covariance = np.array(
            stored["naive_covariance"], dtype=float
        )

    def __repr__(self) -> str:
        text = super().__repr__()
        size = self.cohort_size
        cohort = (
            f"{sum(size.values()):g}"
            if isinstance(size, dict)
            else f"{size:g}"
        )
        line = (
            f"\nDesign              : case-cohort, method {self.method!r}: "
            f"subcohort {self.subcohort_size} of a cohort of {cohort}, "
            f"{self.cases} cases; design-based covariance"
        )
        head, sep, tail = text.partition("\nCoefficients")
        return head + line + sep + tail


class NestedCaseControlModel(_DesignRefusals, SemiParametricRegressionModel):
    r"""A Cox model fitted to a nested case-control sample by
    ``CoxPH.fit_nested_case_control``: the conditional logistic fit,
    a Cox model stratified by matched set at one time. It gives the
    hazard ratios with their model-based covariance (R's ``clogit``) and
    the log-likelihood (a true conditional likelihood, so the
    likelihood-ratio test and information criteria compare such fits to
    the same sets).

    A set says who was sampled, not how many were at risk, so a baseline
    hazard needs the cohort's risk-set sizes. Fitted with ``x`` (each
    set's event time) and ``at_risk`` (how many of the cohort were at risk
    then) it has one, and ``sf``, ``Hf`` and the other curves, with their
    Wald bounds ``cb``; fitted without them it refuses every curve.

    The baseline is Borgan, Goldstein and Langholz's (1995): a set of
    :math:`m` with one case, from :math:`n` at risk, adds :math:`1 / S_0`,
    :math:`S_0 = \frac{n}{m} \sum_{\text{set}} e^{\hat\beta' Z}`. The
    variance of :math:`\hat H(t \mid z)` is :math:`e^{2 \hat\beta' z}
    (\sum 1 / S_0^2 + q' \Sigma q)`, :math:`q = z \hat\Lambda(t) - \int
    \bar Z\, d\hat\Lambda` (Langholz and Borgan 1997), with nothing more
    for the sampling, whose controls are drawn afresh at each time.

    **Several cases in one set** (tied event times) are not in those
    papers, and :math:`n / m` there makes the hazard too low (the curve by
    11 to 13% in simulations with heavy ties, two controls a case), as
    the set holds more cases than its share. SurPyval's own extension is
    used instead: in a set with :math:`d` cases each case :math:`i` adds
    :math:`1 / S_{0i}`,

    .. math::
        S_{0i} = \sum_{\text{other cases } j} e^{\hat\beta' Z_j} +
        \frac{n - d + 1}{m - d + 1} \Big( e^{\hat\beta' Z_i} +
        \sum_{\text{controls}} e^{\hat\beta' Z} \Big),

    the other cases standing for themselves. It is the published estimator
    for one case a set, and Breslow's where the set is everyone at risk;
    in the same simulations it was within 1.5% of the whole cohort's
    curve. The variance then has two terms more, also SurPyval's own: the
    :math:`d` cases share their controls, so the error of the risk sum
    enters :math:`d` times at once, and the hazard goes with the
    coefficients, both depending on which of the set's units are its
    cases. In 700 simulated
    cohorts of 600 with 6 to 7 cases a set, 95% bounds held the true curve
    93 to 96% of the time with two controls a case, 92 to 95% with two a
    set (at three times and three covariate rows), and 96 to 99% with one
    control a set: too wide. With 17 cases a set coverage falls to 82
    to 96%, as that of the whole cohort's own Cox fit does there (80 to
    97%): times that coarse bias the Cox model itself.
    """

    design = "nested case-control"
    #: The number of matched sets fitted.
    sets: int = 0

    def _need_baseline(self, what: str) -> None:
        if self._sampled_parts is None:
            self._design_refusal(
                what,
                "it was fitted without the number of units at risk at each "
                "event time, so there is no baseline hazard",
                "Fit it with x (each set's event time) and at_risk (how "
                "many of the cohort were at risk then); the hazard ratios "
                "exp(params) and summary() need neither.",
            )

    def _baseline_arrays(self, stratum: Any) -> Any:
        self._need_baseline("A curve (sf, ff, Hf, hf, df, qf, random, cb)")
        return super()._baseline_arrays(stratum)

    def at(self, Z: Any, stratum: Any = None) -> Any:
        """The life of a unit with the covariates ``Z``, as a plain life
        model (see
        :meth:`~surpyval.univariate.regression.semi_parametric_regression_model.SemiParametricRegressionModel.at`).
        """  # noqa: E501
        self._need_baseline("at")
        return super().at(Z, stratum)

    def _partial_effects_refusal(self) -> str | None:
        try:
            self._need_baseline("plot_partial_effects")
        except ValueError as error:
            return str(error)
        return super()._partial_effects_refusal()

    def _partial_effects_times(self) -> npt.NDArray:
        return np.asarray(self.x, dtype=float)

    def _extra(self) -> dict[str, Any]:
        return {"sets": self.sets}

    def _restore_extra(self, stored: dict) -> None:
        self.sets = int(stored["sets"])

    def __repr__(self) -> str:
        text = super().__repr__()
        line = (
            f"\nDesign              : nested case-control, {self.sets} "
            "matched sets; conditional logistic likelihood"
        )
        line += (
            "; no baseline (no at_risk)"
            if self._sampled_parts is None
            else "; baseline from the cohort's risk-set sizes"
        )
        head, sep, tail = text.partition("\nCoefficients")
        return head + line + sep + tail


def _set_values(
    values: Any, name: str, code: npt.NDArray, sets: int
) -> npt.NDArray:
    """``values`` (one per row, the same within each set) as one per set."""
    arr = numeric_array(values, name)
    if arr.shape != code.shape:
        raise ValueError(
            f"{name} has shape {arr.shape} for {code.shape[0]} rows: give "
            "one value per row, the same in every row of a set."
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError(
            f"{name} has missing or infinite values: give every row its "
            "set's value."
        )
    low, high = np.full(sets, np.inf), np.full(sets, -np.inf)
    np.minimum.at(low, code, arr)
    np.maximum.at(high, code, arr)
    mixed = int(np.sum(low != high))
    if mixed:
        raise ValueError(
            f"{name} differs within {mixed} matched set(s): it is the "
            "set's own value (the case's event time, and the number of the "
            "cohort at risk then), the same in every row of the set, its "
            "controls included."
        )
    return low


def _check_risk_sets(
    x: Any, at_risk: Any, code: npt.NDArray, size: npt.NDArray
) -> "tuple[npt.NDArray, npt.NDArray] | None":
    """Each set's event time and risk-set size, checked; ``None`` where
    neither was given."""
    if x is None and at_risk is None:
        return None
    if x is None or at_risk is None:
        given, missing = ("x", "at_risk")[:: 1 if at_risk is None else -1]
        raise ValueError(
            f"{given} was given without {missing}: the baseline hazard needs "
            "both, each set's event time (x) and how many of the cohort "
            "were at risk then (at_risk). Give both, or neither for the "
            "hazard ratios alone."
        )
    times = _set_values(x, "x", code, size.size)
    n = _set_values(at_risk, "at_risk", code, size.size)
    small = int(np.sum(n < size))
    if small:
        raise ValueError(
            f"at_risk is smaller than the set itself in {small} matched "
            "set(s): it is the number of units of the whole cohort at risk "
            "at the set's event time, the case and its controls included."
        )
    distinct, at = np.unique(times, return_inverse=True)
    low = np.full(distinct.size, np.inf)
    high = np.zeros(distinct.size)
    np.minimum.at(low, at, n)
    np.maximum.at(high, at, n)
    mixed = np.flatnonzero(low != high)
    if mixed.size:
        raise ValueError(
            f"at_risk differs between sets at the same time, at {mixed.size} "
            f"time(s) (the first x = {distinct[mixed[0]]:g}): it is the whole "
            "cohort's risk set, one number at a time. Where the controls "
            "were matched on something else as well (sex, a centre), a "
            "baseline would be needed for each group, which is not built: "
            "leave x and at_risk out for the hazard ratios alone."
        )
    return times, n


def fit_nested_case_control(
    fitter: Any,
    Z: Any,
    case: Any,
    sets: Any,
    tie_method: str = "exact",
    tol: float = 1e-10,
    x: Any = None,
    at_risk: Any = None,
) -> NestedCaseControlModel:
    r"""
    A Cox model fitted to a nested case-control sample.

    In a nested case-control study, each time a unit of the cohort has
    the event, a few controls are drawn at random from the units still
    at risk then; the covariates are measured only on the cases and
    their controls. Each matched set (the case, or the cases tied at
    that time, and its controls) is a small sample of that risk set, so
    the hazard ratios are estimated by comparing each case with its own
    set: the conditional logistic likelihood,

    .. math::
        L(\beta) = \prod_{\text{sets } k}
        \frac{\exp(\beta' \sum_{i \in D_k} Z_i)}
             {\sum_{s \subseteq R_k,\, |s| = d_k}
              \exp(\beta' \sum_{i \in s} Z_i)},

    :math:`D_k` the :math:`d_k` cases of set :math:`k` and :math:`R_k` the
    whole set (Breslow et al. 1978; Goldstein and Langholz 1992). With
    one case per set it is :math:`\exp(\beta' Z_{\text{case}}) /
    \sum_{i \in R_k} \exp(\beta' Z_i)`, Cox's partial likelihood on the
    sampled risk set. It is fitted as a Cox model stratified by set with
    every unit at one time (``tie_method="exact"``, the default, the
    exact conditional likelihood above, R's ``clogit``; ``"efron"`` and
    ``"breslow"`` its approximations, which differ from it only for sets
    with more than one case).

    Parameters
    ----------
    Z : array-like or DataFrame
        The covariates, one row per sampled unit.
    case : array-like of bool
        True (1) for a case, False (0) for a control.
    sets : array-like
        The matched set of each row.
    tie_method : str, optional
        ``"exact"`` (default), ``"efron"`` or ``"breslow"``.
    tol : float, optional
        The convergence tolerance.
    x : array-like, optional
        With ``at_risk``, for the baseline hazard and the curves: the
        event time of each row's set (the same in every row of the set,
        its controls included).
    at_risk : array-like, optional
        How many units of the whole cohort were at risk at the set's
        event time (entered before it, and neither failed nor censored
        before it), the case included, one value per row, as ``x``. With
        delayed entry it counts only those who had entered; nothing else
        changes. Every case of the cohort must be in the sample, and the
        controls must have been drawn at random from everyone at risk
        (not matched on anything but time): neither can be seen in the
        data, and the baseline is wrong without it.

    Returns
    -------
    NestedCaseControlModel
        ``params`` the log hazard ratios, ``covariance()`` the inverse
        information, ``summary()``, ``log_likelihood`` and
        ``likelihood_ratio_test()``; with ``x`` and ``at_risk`` also the
        curves and their Wald bounds ``cb`` (see
        :class:`NestedCaseControlModel` for the estimator), which refuse
        without them.
    """
    names = {"exact": "kalbfleisch-prentice", "efron": "efron"}
    names["breslow"] = "breslow"
    if tie_method not in names:
        raise ValueError(
            f"tie_method={tie_method!r}: use 'exact' (the conditional "
            "likelihood, the default), 'efron' or 'breslow'."
        )
    case = np.asarray(case)
    if case.ndim != 1 or not np.all(np.isin(case, (0, 1))):
        raise ValueError("case must be True/False (or 1/0), one per row.")
    case = case.astype(bool)
    if case.size == 0:
        raise ValueError(
            "case is empty: give one row per sampled unit, each case and "
            "its controls."
        )
    labels = np.asarray(sets)
    if labels.shape != case.shape:
        raise ValueError(
            f"sets has {labels.size} label(s) and case {case.size} "
            "value(s): give one of each per row, the matched set and "
            "whether the unit is its case."
        )
    _, code = np.unique(labels, return_inverse=True)
    n_sets = int(code.max()) + 1
    cases_in = np.bincount(code, weights=case, minlength=n_sets)
    size = np.bincount(code, minlength=n_sets)
    risk_sets = _check_risk_sets(x, at_risk, code, size)
    idle = int(np.sum((cases_in == 0) | (cases_in == size)))
    if idle:
        warnings.warn(
            f"{idle} of {n_sets} matched sets have no case or no control, "
            "so they say nothing about the hazard ratios and are left "
            "out"
            + (
                ""
                if risk_sets is None
                else " of their fit (a case with no control still counts in "
                "the baseline)"
            )
            + ". Check case and sets if that is unexpected.",
            UserWarning,
            stacklevel=caller_stacklevel(),
        )
    keep = ((cases_in > 0) & (cases_in < size))[code]
    if not np.any(keep):
        raise ValueError(
            "No matched set has both a case and a control: nothing to fit."
        )
    Z_arr = np.asarray(Z, dtype=float)
    Z_arr = Z_arr.reshape(-1, 1) if Z_arr.ndim == 1 else Z_arr
    if Z_arr.shape[0] != case.shape[0]:
        raise ValueError(
            f"Z has {Z_arr.shape[0]} rows for {case.shape[0]} values of "
            "case: give one row of covariates per sampled unit."
        )
    if not np.all(np.isfinite(Z_arr)):
        bad = int(np.sum(~np.all(np.isfinite(Z_arr), axis=1)))
        raise ValueError(
            f"Z has missing or infinite values in {bad} row(s): dropping a "
            "row could leave its matched set without its case or its only "
            "control, so a nested case-control fit needs complete rows. "
            "Drop those sets, or impute the values, before fitting."
        )
    rows = int(keep.sum())
    ways = (
        f"{LEAVE_OUT}; or keep it with Firth's fit of the matched sets, "
        "CoxPH.fit(numpy.ones(len(case)), Z, c=1 - case, strata=sets, "
        "firth=True), whose estimates are finite, with profile-likelihood "
        "intervals and a likelihood-ratio test of each covariate (p_values)."
    )
    with refused_as(
        ways, event="every case", among="the units of its matched set"
    ):
        model = fitter.fit(
            np.ones(rows),
            Z_arr[keep],
            c=np.where(case[keep], 0, 1),
            strata=code[keep],
            tie_method=names[tie_method],
            tol=tol,
        )
    out = NestedCaseControlModel("Cox", "Semi-Parametric")
    out.__dict__.update(model.__dict__)
    out.sets = n_sets - idle
    out.tie_method = tie_method
    # (the sets are strata of the fit, not of the curves)
    out.is_stratified = False
    out.strata_labels = out.strata_baselines = None
    out.x = out.r = out.d = out.h0 = out.H0 = np.zeros(0)
    if risk_sets is not None:
        # Every set with a case, one with no control included
        rows_used = (cases_in > 0)[code]
        used, inverse = np.unique(code[rows_used], return_inverse=True)
        beta = np.asarray(out._coef(), dtype=float)
        parts, deaths, risk = nested_case_control_parts(
            risk_sets[0][used],
            risk_sets[1][used],
            case[rows_used],
            inverse,
            Z_arr[rows_used],
            beta,
            Z_arr[rows_used].mean(axis=0),
            np.asarray(out.covariance(), dtype=float),
        )
        out._sampled_parts = parts
        out.x, out.d, out.r = parts["times"], deaths, risk
        out.H0 = parts["A"]
        out.h0 = deaths / risk
    return out
