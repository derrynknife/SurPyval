r"""The bounds of Lin and Ying's (1994) additive hazards model: on its
coefficients (``param_cb``), the curve it predicts (``cb``) and the curve's
quantiles (``quantile_cb``), by Wald and by the case bootstrap.

The predicted cumulative hazard is

.. math::
    \hat H(t \mid z) = \sum_{t_i \le t} \frac{d_i}{S_0(t_i)}
        + \hat\beta' q(t), \qquad
    q(t) = \int_0^t (z - \bar Z(s))\,ds,

with :math:`S_0` the number at risk and :math:`\bar Z` the covariates' mean
over them. Its error is a sum over the events of independent terms to first
order (Lin and Ying 1994, section 3), so its variance is estimated by the
sum over the events :math:`i` of the squares of

.. math::
    \frac{1\{t_i \le t\}}{S_0(t_i)}
        + q(t)' A^{-1} (Z_i - \bar Z(t_i)),

:math:`A` the matrix of the estimating equations. At :math:`q = 0` this is
the Nelson-Aalen estimate's variance, and the second part alone gives the
coefficients' own (:meth:`covariance`)."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.stats import norm

from surpyval._bootstrap import Resample, Resampling
from surpyval.univariate._refit_bounds import RefitBounds
from surpyval.utils.quantile_bounds import NO_BCA_QUANTILE
from surpyval.utils.shapes import check_paired_rows, keeps_query_shape
from surpyval.utils.validation import (
    BOUNDS,
    check_alpha_ci,
    check_bound_method,
    check_option,
    refuse_unused_bootstrap_options,
    warn_past_tested,
)
from surpyval.utils.warnings import caller_stacklevel

from .._prediction import paired_probabilities, unique_rows
from .._resampled_curves import (
    CURVES,
    CurveHooks,
    curve_cb,
    curve_quantile_cb,
    on_curve,
    swapped,
    warn_past_the_end,
)
from ..proportional_hazards._coefficient_bounds import pseudo_likelihood_bound
from ..proportional_hazards._curve_variance import survival_bounds

_NO_LR = (
    "Lin and Ying's estimator solves linear estimating equations and has no "
    "likelihood",
    "method='wald' (the default)",
)
_BOUND_TYPES = ("log-log", "log", "plain")


class LinYingBoundsMixin(CurveHooks):
    """``param_cb``, ``cb`` and ``quantile_cb`` of ``AdditiveHazards``."""

    _CURVE_ALTERNATIVE = "method='wald'"

    def __getstate__(self) -> dict:
        # (the refits and the sums are found again where they are needed)
        state = dict(self.__dict__)
        for name in ("_refit_bounds", "_coefficient_refits", "_curve_sums"):
            state.pop(name, None)
        return state

    def _curve_method(self: Any, name: str, method: Any) -> str:
        """The kind of bound asked of ``name``, or its refusal."""
        self._refuse_if_penalised()
        reasons: dict = {"lr": _NO_LR}
        kinds: tuple = ("wald", "bootstrap", "bca")
        if name == "quantile_cb":
            kinds, reasons["bca"] = ("wald", "bootstrap"), NO_BCA_QUANTILE
        if self._fit_data is None:
            use = "a refit of the model to its data"
            why = "it needs the data the model was fitted to"
            if name == "param_cb":
                kinds, use = ("wald",), "method='wald' (the default)"
                reasons["bootstrap"] = reasons["bca"] = (why, use)
            else:
                raise ValueError(
                    f"AdditiveHazards.{name} needs the data the model was "
                    "fitted to, which this model does not keep (it was "
                    "restored with from_dict, or built with with_params). "
                    "Refit the model to its data."
                )
        return check_bound_method(self, name, method, kinds, **reasons)

    # -- the bootstrap ----------------------------------------------------

    def _case_resampling(self: Any) -> Resampling:
        from .additive_hazards import AdditiveHazards

        x, c, n, Z = self._fit_data

        def refit(resample: Resample) -> Any:
            keep = resample.counts > 0
            return AdditiveHazards.fit(
                x[keep], Z[keep], c=c[keep], n=resample.counts[keep]
            )

        return Resampling(n, refit)

    def _curve_refits(self: Any) -> RefitBounds:
        point = np.nan_to_num(np.asarray(self.beta, dtype=float))
        kept = self.__dict__.get("_refit_bounds")
        if kept is None or kept.point != point.tobytes():
            kept = RefitBounds(self._case_resampling, point)
            self.__dict__["_refit_bounds"] = kept
        return kept

    def _curve_known(
        self: Any, x: npt.NDArray, rows: npt.NDArray
    ) -> npt.NDArray:
        """:meth:`sf`, ``nan`` past the last observed time."""
        out = np.array(self.sf(x, rows), dtype=float) * np.ones(x.shape)
        out[x > self.x[-1]] = np.nan
        return out

    def _curve_quantiles(
        self: Any, p: npt.NDArray, row: npt.NDArray
    ) -> npt.NDArray:
        """:meth:`qf` (the curve rises between the event times too),
        ``inf`` where the curve stops short of ``p``."""
        out = np.asarray(self.qf(p, row), dtype=float) * np.ones(p.shape)
        return np.where(np.isnan(out) & (p >= 0) & (p <= 1), np.inf, out)

    # -- Wald ---------------------------------------------------------------

    def _curve_parts(self: Any) -> tuple:
        """The sums over the events that the curve's variance is of, on the
        grid of exit times: ``(kept, S0's inverse squares, the cross sums,
        G, Zbar, the inverse of A, the coefficients' covariance)``."""
        parts = self.__dict__.get("_curve_sums")
        if parts is not None:
            return parts
        from .additive_hazards import estimating_equations

        x, c, n, Z = self._fit_data
        sums = estimating_equations(x, c, n, Z)
        kept = np.flatnonzero(~np.isnan(np.asarray(self.beta, dtype=float)))
        Zbar = sums.Zbar[:, kept]
        with np.errstate(divide="ignore", invalid="ignore"):
            each = np.where(sums.S0 > 0, 1.0 / sums.S0, 0.0)
        at = sums.bucket
        moved = (sums.w_event * each[at])[:, None] * (Z[:, kept] - Zbar[at])
        cross = np.zeros((sums.unique_x.size, kept.size))
        np.add.at(cross, at, moved)
        parts = (
            kept,
            np.cumsum(sums.d_at * each**2),
            np.cumsum(cross, axis=0),
            np.cumsum(Zbar * sums.widths[:, None], axis=0),
            Zbar,
            np.linalg.inv(sums.A[np.ix_(kept, kept)]),
            np.asarray(self.covariance(), dtype=float)[np.ix_(kept, kept)],
        )
        self.__dict__["_curve_sums"] = parts
        return parts

    def _hazard_se(
        self: Any, t: npt.NDArray, rows: npt.NDArray, before: npt.NDArray
    ) -> npt.NDArray:
        """The standard error of the estimate ``H(t | z)`` (before it is held
        at its running maximum) at the times ``t``; just before them where
        ``before``."""
        kept, own, cross, G, Zbar, A_inv, cov = self._curve_parts()
        side = np.where(
            before,
            np.searchsorted(self.x, t, side="left"),
            np.searchsorted(self.x, t, side="right"),
        )
        last = self.x.size - 1
        done = np.clip(side - 1, 0, last)
        none = side == 0
        since = t - np.where(none, 0.0, self.x[done])
        mean = np.where(none[:, None], 0.0, G[done])
        mean = mean + since[:, None] * Zbar[np.clip(side, 0, last)]
        q = t[:, None] * rows[:, kept] - mean
        var = np.where(none, 0.0, own[done])
        both = np.where(none[:, None], 0.0, cross[done])
        var = var + 2 * np.einsum("ij,jk,ik->i", q, A_inv, both)
        var = var + np.einsum("ij,jk,ik->i", q, cov, q)
        return np.sqrt(np.maximum(var, 0.0))

    def _hazard_with_se(
        self: Any, t: npt.NDArray, rows: npt.NDArray
    ) -> tuple[npt.NDArray, npt.NDArray]:
        """``Hf`` and its standard error at each time and covariate row:
        where the estimate is held at an earlier maximum, that of the
        maximum."""
        H_star, H = self._cumulative_hazard(t, rows)
        at, before = t.copy(), np.zeros(t.shape, dtype=bool)
        held = np.flatnonzero(H < H_star - 1e-12 * np.abs(H_star))
        if held.size:
            grid = self.x
            start = np.concatenate([[0.0], grid[:-1]])
            left = self._baseline_H(start) - (grid - start) * self.drift
            slope = rows @ self._coef()
            for k in held:
                upto = np.searchsorted(grid, t[k], side="right")
                right = self.H0[:upto] + grid[:upto] * slope[k]
                less = left[:upto] + grid[:upto] * slope[k]
                top = np.maximum(right, less)
                if not upto or top.max() < H_star[k] - 1e-9 * H_star[k]:
                    continue
                j = int(np.argmax(top))
                at[k], before[k] = grid[j], less[j] > right[j]
        return H_star, self._hazard_se(at, rows, before)

    def _wald_sf(
        self: Any,
        t: npt.NDArray,
        rows: npt.NDArray,
        alpha_ci: float,
        bound: str,
        bound_type: str,
    ) -> npt.NDArray:
        """The Wald bounds of the survival at ``t``, ``nan`` past the last
        observed time and where the estimated hazard is still 0."""
        H, se = self._hazard_with_se(t, rows)
        z = norm.isf(alpha_ci / 2 if bound == "two-sided" else alpha_ci)
        lo, hi = survival_bounds(H, se, z, bound_type)
        unknown = (t > self.x[-1]) | ((H <= 0) & (t > 0) & (se > 0))
        ends = {"lower": np.exp(-hi), "upper": np.exp(-lo)}
        ends = {k: np.where(unknown, np.nan, v) for k, v in ends.items()}
        if bound == "two-sided":
            return np.stack([ends["lower"], ends["upper"]], axis=-1)
        return ends[bound]

    # -- the bounds -----------------------------------------------------------

    def param_cb(
        self: Any,
        name: str,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "wald",
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> npt.NDArray:
        """
        Confidence bound(s) on a coefficient, by its ``name`` in
        :attr:`parameter_names`: an excess hazard for a unit of its
        covariate.

        ``method="wald"`` (the default) is from Lin and Ying's robust
        standard error (:meth:`covariance`), the intervals of
        :meth:`summary`. ``"bootstrap"`` and ``"bca"`` are the percentile and
        BCa intervals of the case bootstrap: the units are drawn with
        replacement ``n_boot`` times (from the seed ``random_state``) and the
        model refitted. There is no likelihood-ratio bound: the estimator has
        no likelihood.

        Examples
        --------
        >>> from surpyval import AdditiveHazards
        >>> from surpyval.datasets import load_rossi_static
        >>> df = load_rossi_static()
        >>> model = AdditiveHazards.fit(
        ...     df["week"], df[["fin", "prio"]], c=1 - df["arrest"]
        ... )
        >>> model.param_cb("prio").round(5)
        array([0.00023, 0.0013 ])
        """
        check_alpha_ci(alpha_ci)
        check_option("bound", bound, BOUNDS)
        method = self._curve_method("param_cb", method)
        warn_past_tested(alpha_ci, method)
        return pseudo_likelihood_bound(
            self,
            name,
            alpha_ci,
            bound,
            method,
            n_boot,
            random_state,
            self._case_resampling,
        )

    @keeps_query_shape
    def cb(
        self: Any,
        x: npt.ArrayLike,
        Z: Any,
        on: str = "sf",
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        bound_type: str = "log-log",
        method: str = "wald",
        n_boot: "int | None" = None,
        random_state: Any = None,
    ) -> npt.NDArray:
        """
        Pointwise confidence bounds on the predicted survival ``sf``,
        failure probability ``ff`` or cumulative hazard ``Hf``.

        ``method="wald"`` (the default) is from the large-sample variance of
        the predicted cumulative hazard (Lin and Ying 1994, section 3), which
        carries the uncertainty of the baseline and of the coefficients, on
        the scale ``bound_type`` (as for ``CoxPH.cb``: ``"log-log"``, the
        default, bounds ``log H``). Where the estimate is held at an earlier
        maximum (see :meth:`Hf`), the bounds are the maximum's; where it is
        still 0 there is none, and they are ``nan``, with a warning.
        ``"bootstrap"`` and ``"bca"`` are the percentile and BCa intervals of
        the refits' curves, the units drawn with replacement; a refit has no
        value past its own last observed time, and is left out there. There
        is no likelihood-ratio bound: the estimator has no likelihood.

        Past the last observed time, where no unit is at risk, the bounds are
        ``nan``, with a warning.

        Parameters
        ----------
        x : array like or scalar
            The times.
        Z : array like or pandas.DataFrame
            The covariates: one row for every time, or a row per time.
        on : {'sf', 'ff', 'Hf'}, optional
            The curve to bound (``'R'`` and ``'F'`` are aliases of ``'sf'``
            and ``'ff'``). Default ``'sf'``.
        alpha_ci : float, optional
            The total tail probability. Default 0.05.
        bound : {'two-sided', 'lower', 'upper'}, optional
            Two-sided bounds put ``[lower, upper]`` on the last axis.
        bound_type : {'log-log', 'log', 'plain'}, optional
            The scale of the Wald bound.
        method : {'wald', 'bootstrap', 'bca'}, optional
            As above.
        n_boot, random_state : optional
            The number of bootstrap refits (1000 if left out) and their seed;
            refused with the Wald bound.

        Examples
        --------
        >>> from surpyval import AdditiveHazards
        >>> from surpyval.datasets import load_rossi_static
        >>> df = load_rossi_static()
        >>> model = AdditiveHazards.fit(
        ...     df["week"], df[["fin", "prio"]], c=1 - df["arrest"]
        ... )
        >>> model.sf([26, 52], [1, 3]).round(3)
        array([0.899, 0.775])
        >>> model.cb([26, 52], [1, 3]).round(3)
        array([[0.855, 0.931],
               [0.714, 0.824]])
        """
        check_alpha_ci(alpha_ci)
        check_option("bound_type", bound_type, _BOUND_TYPES)
        method = self._curve_method("cb", method)
        if method != "wald":
            n_boot = 1000 if n_boot is None else n_boot
            return curve_cb(
                self, x, Z, on, alpha_ci, bound, method, n_boot, random_state
            )
        refuse_unused_bootstrap_options(n_boot, random_state, method)
        check_alpha_ci(alpha_ci)
        check_option("on", on, CURVES)
        on = {"R": "sf", "F": "ff"}.get(on, on)
        check_option("bound", bound, BOUNDS)
        warn_past_tested(alpha_ci, method)
        t = np.asarray(x, dtype=float).reshape(-1)
        rows = self._curve_rows(Z)
        check_paired_rows(t.size, rows.shape[0], grid=False)
        size = max(t.size, rows.shape[0]) if t.size else 0
        t = np.broadcast_to(t, (size,)) if size else t
        rows = np.broadcast_to(rows, (size, rows.shape[1]))
        out = self._wald_sf(
            np.array(t), rows, alpha_ci, swapped(bound, on), bound_type
        )
        asked = ~np.isnan(t) & ~np.isnan(rows).any(axis=1)
        past = asked & (t > self.x[-1])
        warn_past_the_end(t, past)
        lost = np.isnan(out).reshape(size, -1).any(axis=1) if size else past
        self._warn_still_0(t, asked & lost & ~past)
        return on_curve(out, on, bound)

    def _warn_still_0(self: Any, t: npt.NDArray, at: npt.NDArray) -> None:
        if not at.any():
            return
        shown = ", ".join(f"{v:g}" for v in np.unique(t[at])[:5])
        warnings.warn(
            f"cb: the Wald bounds are nan at x = {shown}, where the "
            "estimated cumulative hazard is 0 (the additive effect takes it "
            "no higher), which its logarithm has no bound at. "
            "method='bootstrap' gives one.",
            UserWarning,
            stacklevel=caller_stacklevel(),
        )

    @keeps_query_shape
    def quantile_cb(
        self: Any,
        p: npt.ArrayLike,
        Z: Any,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        bound_type: str = "log-log",
        method: str = "wald",
        n_boot: "int | None" = None,
        random_state: Any = None,
    ) -> npt.NDArray:
        """
        Confidence bounds on the quantiles :meth:`qf` (the median life at
        ``p=0.5``).

        ``method="wald"`` (the default) reads them from the bounds of the
        survival curve, as Brookmeyer and Crowley (1982) do for the
        Kaplan-Meier: the times at which the interval of :meth:`cb` (on its
        ``bound_type``) holds ``1 - p``. ``"bootstrap"`` is the percentile
        interval of the refits' own quantiles. An end that the data do not
        reach, as censoring can leave the upper one, is ``nan``.

        Parameters
        ----------
        p : array like or scalar
            The probabilities of failure.
        Z : array like or pandas.DataFrame
            The covariates: one row for every ``p``, or a row for each.
        alpha_ci, bound, bound_type, method, n_boot, random_state
            As for :meth:`cb`.

        Examples
        --------
        >>> from surpyval import AdditiveHazards
        >>> from surpyval.datasets import load_rossi_static
        >>> df = load_rossi_static()
        >>> model = AdditiveHazards.fit(
        ...     df["week"], df[["fin", "prio"]], c=1 - df["arrest"]
        ... )
        >>> model.qf(0.1, [1, 3]).round(1)
        np.float64(26.0)
        >>> model.quantile_cb(0.1, [1, 3]).round(1)
        array([19., 36.])
        """
        check_alpha_ci(alpha_ci)
        check_option("bound_type", bound_type, _BOUND_TYPES)
        method = self._curve_method("quantile_cb", method)
        if method != "wald":
            n_boot = 1000 if n_boot is None else n_boot
            return curve_quantile_cb(
                self, p, Z, alpha_ci, bound, method, n_boot, random_state
            )
        refuse_unused_bootstrap_options(n_boot, random_state, method)
        check_alpha_ci(alpha_ci)
        check_option("bound", bound, BOUNDS)
        warn_past_tested(alpha_ci, method)
        u, rows, _ = paired_probabilities(p, self._curve_rows(Z))
        uniq, which = unique_rows(rows)
        two = bound == "two-sided"
        sides = ("lower", "upper") if two else (bound,)
        level = alpha_ci / 2 if two else alpha_ci
        out = np.full((u.size, len(sides)), np.nan)
        for j, side in enumerate(sides):
            for k in range(uniq.shape[0]):

                def at(t: npt.NDArray, k: int = k, side: str = side) -> Any:
                    row = np.broadcast_to(uniq[k], (t.size, uniq.shape[1]))
                    return self._wald_sf(t, row, level, side, bound_type)

                for i in np.flatnonzero(which == k):
                    out[i, j] = _first_time(at, self.x, float(1.0 - u[i]))
        return out if two else out[:, 0]


def _first_time(sf: Any, grid: npt.NDArray, target: float) -> float:
    """The first time at which ``sf``, continuous but for jumps down at the
    times ``grid``, is down to ``target``; ``nan`` where it never is."""
    if not 0.0 <= target <= 1.0:
        return np.nan
    down = sf(grid) <= target
    # (just before each time: the curve falls between the jumps too)
    earlier = np.nextafter(grid, 0.0)
    before = sf(earlier) <= target
    hits = np.flatnonzero(down | before)
    if not hits.size:
        return np.nan
    j = int(hits[0])
    if not before[j]:
        return float(grid[j])
    lo, hi = 0.0 if j == 0 else float(grid[j - 1]), float(earlier[j])
    for _ in range(100):
        middle = 0.5 * (lo + hi)
        if not lo < middle < hi:
            break
        if sf(np.array([middle]))[0] <= target:
            hi = middle
        else:
            lo = middle
    return hi
