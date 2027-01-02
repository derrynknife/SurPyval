"""The Cox proportional hazards model with weights ``w``.

The weighted partial likelihood, with each row's risk-set and death terms
multiplied by ``n w``, and ties handled as R's ``coxph`` handles them with
weights: Breslow's denominator, or Efron's, in which each of the ``m``
tied deaths (``m`` the units, their counts) is taken at their mean weight,

    l = sum_j [ sum_{i in D_j} n_i w_i eta_i
                - wbar_j sum_{k < m_j} log(S0_j - (k / m_j) D0_j) ],

``S0_j`` the weighted sum of ``exp(eta)`` over the risk set at the event
time ``t_j``, ``D0_j`` over its deaths and ``wbar_j`` the deaths' mean
weight. The covariance is the robust (Lin and Wei, 1989) sandwich, with
each unit's score residual ``L_i``, its dfbeta ``D_i = L_i I^-1`` and
``V = sum_i n_i w_i^2 D_i' D_i``, or the sums of ``n_i w_i D_i`` over the
clusters given (R's ``coxph(..., weights = w, robust = TRUE)``). It is the
only covariance a weighted fit offers.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

from surpyval.utils.linalg import finite_pinv
from surpyval.utils.warnings import caller_stacklevel
from surpyval.utils.window_sums import WindowSums

#: The widest spread of the linear predictor over the rows at which the
#: risks, taken over the largest, are all normal numbers with some to
#: spare.
_SPREAD = 600.0

#: The most that a step of :func:`newton` moves the linear predictors of two
#: rows apart: a hazard ratio of e^50.
_REACH = 50.0


class WeightedCox:
    """The weighted partial likelihood of right censored, left truncated
    rows (``x``, ``c``, ``n``, ``w``, ``tl``, ``Z``) and its derivatives."""

    def __init__(
        self,
        x: npt.NDArray,
        c: npt.NDArray,
        n: npt.NDArray,
        w: npt.NDArray,
        tl: npt.NDArray,
        Z: npt.NDArray,
        tie_method: str,
        rho: npt.NDArray | None = None,
    ) -> None:
        self.x = np.asarray(x, dtype=float)
        self.c = np.asarray(c)
        self.n = np.asarray(n, dtype=float)
        self.w = np.asarray(w, dtype=float)
        self.tl = np.asarray(tl, dtype=float)
        self.Z = np.asarray(Z, dtype=float)
        self.omega = self.n * self.w
        # A row's multiplier in the risk sums only, exp(offset) in R's
        # coxph(... + offset(log(rho))): 1 but in the case-cohort fits,
        # whose rows can be in a risk set at a weight other than their
        # own (or, at 0, count as a death and never be at risk).
        self.rho = (
            np.ones_like(self.omega)
            if rho is None
            else np.asarray(rho, dtype=float)
        )
        self.efron = tie_method == "efron"
        died = self.c == 0
        self.died = died
        self.times = np.unique(self.x[died])
        k = self.times.size
        # Each event time's deaths: their weighted count, their number of
        # units and the index of each row's own event time.
        self.event_index = np.searchsorted(self.times, self.x)
        on_time = died & (self.event_index < k)
        idx = self.event_index[on_time]
        self.m = np.bincount(idx, weights=self.n[on_time], minlength=k)
        self.d_w = np.bincount(idx, weights=self.omega[on_time], minlength=k)
        self.wbar = self.d_w / self.m
        # Where each row leaves and enters, on the event-time axis: at
        # risk at t_j for tl < t_j <= x.
        self.last = np.searchsorted(self.times, self.x, side="right")
        self.first = np.searchsorted(self.times, self.tl, side="right")
        # With late entries the sums are taken over each risk set itself,
        # never as a difference of two larger ones
        self.windows = (
            WindowSums(self.first, self.last, k) if self.first.any() else None
        )

    def _risk_sums(self, values: npt.NDArray) -> npt.NDArray:
        """``sum`` of ``values`` (one row per data row, any trailing
        shape) over the risk set at each event time."""
        if self.windows is not None:
            return self.windows.by_time(values)
        out = np.zeros((self.times.size + 1,) + values.shape[1:])
        np.add.at(out, self.last, values)
        return np.cumsum(out[::-1], axis=0)[::-1][1:]  # x >= t_j

    def _death_sums(self, values: npt.NDArray) -> npt.NDArray:
        k = self.times.size
        out = np.zeros((k,) + values.shape[1:])
        rows = self.died
        np.add.at(out, self.event_index[rows], values[rows])
        return out

    def _ladders(self, j: int) -> npt.NDArray:
        """The Efron fractions ``k / m`` of event time ``j`` (zeros under
        Breslow)."""
        m = int(round(self.m[j]))
        if not self.efron or m <= 1:
            return np.zeros(max(m, 1))
        return np.arange(m) / m

    def _shifted_risks(
        self, beta: npt.NDArray
    ) -> tuple[npt.NDArray, npt.NDArray, float]:
        """``(eta, exp(eta - shift), shift)`` at ``beta``, ``shift`` the
        largest finite ``eta`` (0 without one).

        Every sum over a risk set or its deaths is taken of ``exp(eta -
        shift)``, which cannot overflow: the score and information are
        ratios of such sums, in which the shift cancels, and the
        log-likelihood adds it back. ``exp(eta)`` itself overflowed where
        the coefficients run off to infinity (a covariate that separates
        the events from the survivors), and numpy's overflow and invalid
        value warnings reached the caller beside the fit's own "No finite
        maximum" warning."""
        with np.errstate(invalid="ignore", over="ignore"):
            eta = self.Z @ beta
        finite = eta[np.isfinite(eta)]
        shift = float(finite.max()) if finite.size else 0.0
        with np.errstate(invalid="ignore", over="ignore", under="ignore"):
            risk = np.exp(eta - shift)
        return eta, risk, shift

    def derivatives(
        self, beta: npt.NDArray
    ) -> tuple[float, npt.NDArray, npt.NDArray]:
        """``(log-likelihood, score, information)`` at ``beta``.

        A risk set whose ``exp(eta - shift)`` all underflow (the
        coefficients far out, along a direction with no finite maximum)
        has a log-likelihood of ``-inf`` here, which the search's step
        halving refuses, rather than a numpy warning."""
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            return self._derivatives(beta)

    def _derivatives(
        self, beta: npt.NDArray
    ) -> tuple[float, npt.NDArray, npt.NDArray]:
        Z = self.Z
        eta, risk, shift = self._shifted_risks(beta)
        r = self.omega * self.rho * risk
        S0 = self._risk_sums(r)
        S1 = self._risk_sums(r[:, None] * Z)
        S2 = self._risk_sums(r[:, None, None] * Z[:, :, None] * Z[:, None, :])
        D0 = self._death_sums(r)
        D1 = self._death_sums(r[:, None] * Z)
        D2 = self._death_sums(r[:, None, None] * Z[:, :, None] * Z[:, None, :])
        died = self.died
        ll = float(np.sum(self.omega[died] * eta[died]))
        score = (self.omega[died][:, None] * Z[died]).sum(axis=0)
        p = Z.shape[1]
        info = np.zeros((p, p))
        for j in range(self.times.size):
            f = self._ladders(j)
            den = S0[j] - f * D0[j]
            num = S1[j][None, :] - f[:, None] * D1[j][None, :]
            sq = S2[j][None] - f[:, None, None] * D2[j][None]
            wbar = self.wbar[j]
            ll -= wbar * (float(np.sum(np.log(den))) + f.size * shift)
            score -= wbar * (num / den[:, None]).sum(axis=0)
            mean = num / den[:, None]
            info += wbar * (
                (sq / den[:, None, None]).sum(axis=0)
                - (mean[:, :, None] * mean[:, None, :]).sum(axis=0)
            )
        return ll, score, info

    def prove(
        self,
        beta: npt.NDArray,
        score: npt.NDArray,
        info: npt.NDArray,
        weight: float = 1.0,
    ) -> "tuple[npt.NDArray, npt.NDArray, npt.NDArray, float | None]":
        """``(beta, score, information, gap)``: the maximum near where the
        search stopped, and the most that the log-likelihood can be below
        its maximum there, where that is proven (``gap`` is ``None``, and
        the rest as given, where it is not). The weights, none negative,
        are fixed, so the partial likelihood is concave, as the unweighted
        one (:func:`~surpyval.univariate.regression.proportional_hazards.cox_ph.prove_partial_maximum`).
        There is no proof where the risks are so far apart that those of a
        risk set can be below the least normal number. ``weight`` is the
        mean of the sampling weights, whose size decides nothing."""  # noqa: E501
        from .cox_ph import prove_partial_maximum

        def negative(b: npt.NDArray) -> tuple[npt.NDArray, npt.NDArray]:
            with np.errstate(invalid="ignore", over="ignore"):
                eta = self.Z @ b
                if not np.ptp(eta) <= _SPREAD:
                    return np.full_like(score, np.nan), np.full_like(
                        info, np.nan
                    )
            _, slope, curvature = self.derivatives(b)
            return -slope, curvature

        with np.errstate(invalid="ignore", over="ignore"):
            if not np.ptp(self.Z @ beta) <= _SPREAD:
                return beta, score, info, None
        found, slope, curvature, gap = prove_partial_maximum(
            negative,
            (beta, -score, info),
            self.Z,
            ("efron" if self.efron else "breslow", 1.0),
            float(self.d_w.sum()),
            weight,
        )
        return found, -slope, curvature, gap

    def neg_ll(self, beta: npt.ArrayLike) -> float:
        """The negative weighted partial log-likelihood at ``beta``."""
        return -self.derivatives(np.asarray(beta, dtype=float))[0]

    def score_residuals(self, beta: npt.NDArray) -> npt.NDArray:
        """Each row's score residual for one unit of it, ``L_i``: its
        derivative of the partial likelihood's score in its weight (R's
        ``residuals(fit, type = "score")``). Taken with ``exp(eta -
        shift)`` (``_shifted_risks``): each term is a risk times a sum of
        hazard increments, in which the shift cancels."""
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            return self._score_residuals(beta)

    def _score_residuals(self, beta: npt.NDArray) -> npt.NDArray:
        Z = self.Z
        _, risk, _ = self._shifted_risks(beta)
        r = self.omega * self.rho * risk
        S0 = self._risk_sums(r)
        S1 = self._risk_sums(r[:, None] * Z)
        D0 = self._death_sums(r)
        D1 = self._death_sums(r[:, None] * Z)
        k, p = self.times.size, Z.shape[1]
        # Per event time: the hazard increments and their means, for the
        # units at risk that do not die there (c0, c1) and those that do
        # (e0, e1, the Efron share 1 - k/m), and the deaths' mean
        # covariate (zbar).
        c0, e0 = np.zeros(k), np.zeros(k)
        c1, e1, zbar = np.zeros((k, p)), np.zeros((k, p)), np.zeros((k, p))
        for j in range(k):
            f = self._ladders(j)
            den = S0[j] - f * D0[j]
            mean = (S1[j][None, :] - f[:, None] * D1[j][None, :]) / den[
                :, None
            ]
            h = self.wbar[j] / den
            c0[j] = h.sum()
            c1[j] = (h[:, None] * mean).sum(axis=0)
            e0[j] = ((1 - f) * h).sum()
            e1[j] = (((1 - f) * h)[:, None] * mean).sum(axis=0)
            zbar[j] = mean.mean(axis=0)
        # Event times strictly before each row's exit, from its entry
        own = (self.event_index < k) & (
            self.times[np.minimum(self.event_index, k - 1)] == self.x
        )
        before = np.where(own, self.event_index, self.last)
        start = self.first
        before = np.maximum(before, start)
        if self.windows is None:
            H0 = np.concatenate([[0.0], np.cumsum(c0)])[before]
            H1 = np.vstack([np.zeros((1, p)), np.cumsum(c1, axis=0)])[before]
        else:
            held = WindowSums(start, before, k)
            H0, H1 = held.by_row(c0), held.by_row(c1)
        # The row's own event time, if it is at risk there
        j_own = np.minimum(self.event_index, k - 1)
        at_own = own & (start <= self.event_index)
        died = self.died
        own0 = np.where(died, e0[j_own], c0[j_own]) * at_own
        own1 = np.where(died[:, None], e1[j_own], c1[j_own]) * at_own[:, None]
        resid = -(self.rho * risk)[:, None] * (
            Z * (H0 + own0)[:, None] - (H1 + own1)
        )
        resid[died] += Z[died] - zbar[self.event_index[died]]
        return resid

    def columns(self, kept: npt.NDArray) -> WeightedCox:
        """The same rows with only the covariate columns ``kept``."""
        tie_method = "efron" if self.efron else "breslow"
        return WeightedCox(
            self.x,
            self.c,
            self.n,
            self.w,
            self.tl,
            self.Z[:, kept],
            tie_method,
            self.rho,
        )

    def baseline(
        self, beta: npt.NDArray
    ) -> tuple[npt.NDArray, npt.NDArray, npt.NDArray, npt.NDArray]:
        """``(times, risk weights, deaths, hazard increments)`` of the
        baseline of a unit at ``Z = 0`` (the rows' ``Z`` as given):
        Breslow's increments ``d / S0``, or Efron's ``sum_k wbar / (S0 -
        (k/m) D0)``, with the weighted deaths ``d`` and the risk weights
        ``S0``, the sums of ``n w exp(beta'Z)`` over the risk sets (the
        ``r`` of the unweighted fit, which is ``n exp(beta'Z)``)."""
        _, risk, shift = self._shifted_risks(beta)
        r = self.omega * self.rho * risk
        S0 = self._risk_sums(r)
        D0 = self._death_sums(r)
        h0 = np.zeros(self.times.size)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            for j in range(self.times.size):
                f = self._ladders(j)
                h0[j] = np.sum(self.wbar[j] / (S0[j] - f * D0[j]))
            # Back on the scale of exp(eta): where the coefficients run
            # off these are 0 or inf, as they are.
            scale = np.exp(shift)
            return self.times, S0 * scale, self.d_w, h0 / scale


def newton(
    lik: WeightedCox, p: int, tol: float, max_iter: int = 100
) -> tuple[npt.NDArray, bool, int]:
    """Newton-Raphson with step halving on the weighted partial likelihood,
    from 0, stopping when a step is at most ``tol`` standard errors long
    (as the unweighted fit): ``(beta, converged, iterations)``. No step
    moves the rows' linear predictors apart by more than ``_REACH``: far out
    the likelihood is a straight line, and a step made there from what is
    left of its information went to where there is none. Where that is only
    rounding, and the step would go down, it is up the slope."""
    beta = np.zeros(p)
    ll, score, info = lik.derivatives(beta)
    for it in range(1, max_iter + 1):
        try:
            step = np.linalg.solve(info, score)
        except np.linalg.LinAlgError:
            return beta, False, it
        length = float(np.sqrt(abs(step @ info @ step)))
        with np.errstate(invalid="ignore", over="ignore"):
            if step @ score < 0:
                step, length = score * _REACH, np.inf
            reach = float(np.ptp(lik.Z @ step))
        if reach > _REACH:
            step = step * (_REACH / reach)
        trial = beta + step
        for _ in range(30):
            ll_t, score_t, info_t = lik.derivatives(trial)
            if np.isfinite(ll_t) and ll_t >= ll - 1e-12 * abs(ll):
                break
            step = step / 2
            trial = beta + step
        beta, ll, score, info = trial, ll_t, score_t, info_t
        if length <= tol:
            return beta, True, it
    return beta, False, max_iter


def robust_covariance(
    lik: WeightedCox,
    beta: npt.NDArray,
    bread: npt.NDArray,
    cluster: npt.ArrayLike | None = None,
    dfbeta: npt.NDArray | None = None,
) -> npt.NDArray:
    """The robust (sandwich) covariance of a weighted Cox fit; ``bread``
    the inverse of its information. With ``cluster`` (one label per row)
    the dfbetas are summed within each cluster first. ``dfbeta`` is that of
    one unit of each row, where it is known already."""
    if dfbeta is None:
        dfbeta = lik.score_residuals(beta) @ bread
    if cluster is None:
        factor = lik.n * lik.w**2
        return (dfbeta * factor[:, None]).T @ dfbeta
    labels = np.asarray(cluster)
    if labels.shape[0] != dfbeta.shape[0]:
        raise ValueError(
            f"cluster has {labels.shape[0]} labels for {dfbeta.shape[0]} "
            "rows: give one label per row of the data fitted."
        )
    _, group = np.unique(labels, return_inverse=True)
    summed = np.zeros((group.max() + 1, dfbeta.shape[1]))
    np.add.at(summed, group, lik.omega[:, None] * dfbeta)
    return summed.T @ summed


def weighted_rows(
    x: Any, Z: Any, w: Any, tie_method: str
) -> tuple[npt.NDArray, npt.NDArray]:
    """The checked weights ``w`` (one per value of ``x``) and ``Z`` as
    rows, for a weighted Cox fit (plain or penalised) with ``tie_method``:
    refuses the exact tie methods, which have no weighted form here, and a
    ``Z`` with a different number of rows."""
    from surpyval.utils.weights import check_weights, refuse_weighted

    if tie_method not in ("efron", "breslow"):
        raise refuse_weighted(
            f"tie_method={tie_method!r}",
            "the exact partial likelihoods have no weighted form here",
            "Use tie_method='efron' (the default) or 'breslow'.",
        )
    x_arr = np.atleast_1d(np.asarray(x, dtype=float))
    w_arr = check_weights(w, x_arr.shape[0])
    Z_in = np.asarray(Z, dtype=float)
    Z_rows = Z_in.reshape(-1, 1) if Z_in.ndim <= 1 else Z_in
    if Z_rows.shape[0] != w_arr.shape[0]:
        raise ValueError(
            f"Z has {Z_rows.shape[0]} rows for {w_arr.shape[0]} values of "
            "x: give one row of covariates per value."
        )
    return w_arr, Z_rows


def fit_weighted_cox(
    x: Any,
    Z: Any,
    c: Any,
    n: Any,
    tl: Any,
    w: Any,
    tie_method: str,
    tol: float,
    center: bool,
    cluster: Any = None,
) -> Any:
    """``CoxPH.fit(..., w=w)``: the weighted fit and its model. With
    ``cluster``, one label per row as given (a time-varying fit's
    subjects), the covariance sums the weighted dfbetas within each
    cluster, and ``robust_covariance()`` does so by default."""
    from surpyval.utils.weights import (
        effective_sample_size,
        mean_weight,
        warn_if_few_effective,
    )

    from .._aliasing import expand, warn_aliased
    from ..semi_parametric_regression_model import (
        SemiParametricRegressionModel,
    )
    from .cox_likelihood import baselines_at_origin
    from .cox_ph import (
        ALIASED_HOW,
        PENALISED_ADVICE,
        _baseline_method,
        _cox_aliased,
        _diverged_columns,
        _require_an_event,
        validate_coxph,
        warn_monotone,
    )
    from .cox_separation import (
        FAR,
        LEAVE_OUT,
        information_collapsed,
        refuse_if_separated,
        runoff_direction,
    )

    w_arr, Z_rows = weighted_rows(x, Z, w, tie_method)
    # The weights travel as a last column of Z, and the rows' places
    # before it, so that the rows the validation drops (a missing
    # covariate, with its warning) or reorders take their weights (and
    # their cluster labels) with them.
    places = np.arange(w_arr.shape[0], dtype=float)
    x, c, n, tl, Z_aug = validate_coxph(
        x, c, n, np.column_stack([Z_rows, places, w_arr]), tl, tie_method
    )
    Z, w_arr = Z_aug[:, :-2], Z_aug[:, -1]
    labels = None
    if cluster is not None:
        labels = np.asarray(cluster)[Z_aug[:, -2].astype(int)]
    _require_an_event(c, n)
    n = np.asarray(n, dtype=float)
    warn_if_few_effective(n, w_arr)
    Z = np.asarray(Z, dtype=float)
    omega = n * w_arr
    mean = (omega[:, None] * Z).sum(axis=0) / omega.sum()
    Zc = Z - mean
    p = Z.shape[1]
    lik = WeightedCox(x, c, n, w_arr, tl, Zc, tie_method)
    # Columns the weighted partial likelihood cannot determine (constant,
    # or a combination of the others) are aliased as the unweighted fit
    # aliases them (nan, as R's NA), judged on the weighted information
    # at 0 with the weighted counts n w.
    info_at_start = lik.derivatives(np.zeros(p))[2]
    aliased = _cox_aliased(
        info_at_start, Z, omega, float(omega[np.asarray(c) == 0].sum())
    )
    kept = np.setdiff1d(np.arange(p), aliased)
    full = lik
    if aliased.size:
        warn_aliased(aliased, ALIASED_HOW)
        lik = lik.columns(kept)
    # The columns running off to infinity, where the partial likelihood
    # has no finite maximum (empty where it has one)
    off = np.zeros(0, dtype=int)
    gap: "float | None" = 0.0
    if kept.size:
        beta_k, converged, iters = newton(lik, kept.size, tol)
        ll, score, info = lik.derivatives(beta_k)
        proven, _, _, gap = lik.prove(
            beta_k, score, info, mean_weight(n, w_arr)
        )
        if gap is not None and not np.array_equal(proven, beta_k):
            beta_k = proven
            ll, score, info = lik.derivatives(beta_k)
        # The search can stop on a step that is short in standard errors
        # while the coefficients run off, as the information collapses
        # with them: the data then say whether the likelihood has a
        # finite maximum, as for the unweighted fit (the weights, all
        # positive, change neither the risk sets nor who fails in them,
        # so not whether a direction runs off either).
        with np.errstate(over="ignore", invalid="ignore"):
            far = not np.all(np.abs(lik.Z @ beta_k) <= FAR)
        info_kept = info_at_start[np.ix_(kept, kept)]
        if (
            not converged
            or gap is None
            or far
            or information_collapsed(info, info_kept)
            or _diverged_columns(info, info_kept).size
        ):
            refuse_if_separated(
                (x, Z, c, n, tl, None),
                f"{LEAVE_OUT}; or keep it with a penalty, penalizer=0.1, "
                "which takes the weights too.",
                tie_method,
                kept,
            )
            found = runoff_direction(x, Z[:, kept], c, n, tl, None, tie_method)
            if found is not None:
                direction, alone = found
                off = np.flatnonzero(direction)
                which = str(kept[off].tolist())
                if alone:
                    warn_monotone(which, advice=PENALISED_ADVICE)
                else:
                    warn_monotone(
                        which, direction[off], advice=PENALISED_ADVICE
                    )
        try:
            bread = np.linalg.inv(info)
        except np.linalg.LinAlgError:
            if not off.size:
                raise ValueError(
                    "The weighted partial likelihood's information is "
                    "singular: a covariate column is constant or a "
                    "combination of the others. Drop it and fit again."
                ) from None
            bread = finite_pinv(info)
    else:
        # Nothing estimated: every column aliased
        beta_k, converged, iters = np.zeros(0), True, 0
        ll = lik.derivatives(np.zeros(0))[0]
        bread = np.zeros((0, 0))
    if off.size:
        # Said by the warning above; and a runaway coefficient has no
        # standard error (as the unweighted fit's)
        converged, gap = False, None
    elif gap is None:
        converged = False
        import warnings

        warnings.warn(
            f"The weighted Cox fit did not converge in {iters} Newton "
            "steps: a covariate may separate the events from the "
            "survivors, so the likelihood has no finite maximum. The "
            "coefficients and their standard errors are not reliable.",
            UserWarning,
            stacklevel=caller_stacklevel(),
        )
    dfbeta = lik.score_residuals(beta_k) @ bread
    cov_k = robust_covariance(lik, beta_k, bread, labels, dfbeta)
    if off.size:
        cov_k[off, :] = np.nan
        cov_k[:, off] = np.nan
    from scipy.stats import norm

    with np.errstate(all="ignore"):
        p_k = 2 * norm.sf(np.abs(beta_k / np.sqrt(np.diag(cov_k))))
    # The coefficients the predictions use: 0 at an aliased column
    beta_used = np.zeros(p)
    beta_used[kept] = beta_k
    beta = beta_used.copy()
    beta[aliased] = np.nan
    cov = np.full((p, p), np.nan)
    cov[np.ix_(kept, kept)] = cov_k
    se = np.sqrt(np.diag(cov))
    p_values = expand(p_k, kept, p)

    model = SemiParametricRegressionModel("Cox", "Semi-Parametric")
    model._neg_ll = -ll
    model.p_values = p_values
    model._se = se
    model._covariance = cov
    model.tie_method = tie_method
    model.baseline_method = _baseline_method(tie_method)
    model.maximum = (
        "no finite maximum"
        if off.size
        else ("verified" if gap is not None else "unverified")
    )
    model.maximum_gap = gap
    model.beta = beta.copy()
    model.params = beta.copy()
    model._fit_data = {
        "x": np.asarray(x, dtype=float),
        "c": np.asarray(c, dtype=int),
        "n": n,
        "Z": Z,
        "tl": np.asarray(tl, dtype=float),
        "w": w_arr,
    }
    # The likelihood of every column (``neg_ll_of`` takes all the
    # coefficients) and the columns estimated, for robust_covariance().
    model._weighted_cox = full
    model._weighted_kept = kept
    model._weighted_cluster = labels
    # Each row's influence on the coefficients, for the curves' bounds (none
    # on one that is aliased, or that runs off and has no covariance)
    model._weighted_dfbeta = np.zeros((lik.x.size, p))
    model._weighted_dfbeta[:, kept] = w_arr[:, None] * dfbeta
    model._weighted_dfbeta[:, kept[off]] = 0.0
    model.neg_ll_of = full.neg_ll
    model._ic_n = float(np.sum(n[np.asarray(c) == 0]))
    times, r, d, h0 = lik.baseline(beta_k)
    moved = False
    if not center:
        # From the centre to Z = 0, as the unweighted fit: refused where
        # the move over- or underflows (covariates far from 0), or, with
        # no finite maximum, kept at the centre with a warning.
        [(r, h0)], moved = baselines_at_origin(
            beta_used, mean, Z, [(r, h0)], model.maximum
        )
    model.center = np.zeros_like(mean) if moved else mean
    model._fit_center = mean
    model.x = times
    model.r = r
    model.d = d
    model.tl = np.asarray(tl, dtype=float)
    model.h0 = h0
    model.H0 = np.cumsum(h0)
    model.weighted = True
    model.effective_n = effective_sample_size(n, w_arr)
    model.res = None
    return model
