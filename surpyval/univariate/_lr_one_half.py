"""The likelihood-ratio bound on a function at a one-sided level of one
half (``alpha_ci=0.5``).

The critical value there is 0, so the likelihood region is the fit itself
and the bound on a function is the function at the fit (#1998), as a
parameter's bound is its estimate (#1698). The shared search is not asked:
it moves in the box of the parameters' own intervals, each a single point
at this level, and a search with every variable held returns no answer.

A fit that is not the maximum (a simpler model the family tends to fits
better, ``_lr_reference_deviance`` above 0) is outside the region, here and
at every level whose critical value is below that deviance. The search took
the value at the fit in all the same, so that an end, or both, could be that
value with no warning. The bound is searched for from a member inside the
region there, where the family knows one (``_lr_inside``). Where it does
not, the value at the fit is left out (``_past_the_fit``): an end is what
the searches found elsewhere in the region, or the simpler model's own
(``_lr_widen``), or ``nan``. A warning says so.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt

from surpyval._likelihood_ratio.engine import LikelihoodRatioSearches
from surpyval._likelihood_ratio.search import (
    LimitFit,
    critical_value,
    signed_side,
)
from surpyval.utils.warnings import caller_stacklevel, ignoring_warnings

from ._lr_edge_start import EdgeStartSearch

#: The sides of a bound, in the order of its columns: -1 lower, 1 upper.
_SIDES = {"two-sided": (-1.0, 1.0), "lower": (-1.0,), "upper": (1.0,)}


def _past_the_fit(
    found: Any,
    at_fit: list[float],
    bound: str,
    unsettled: list[tuple[int, float]] | None,
) -> npt.NDArray:
    """The bounds ``found`` at a level that leaves the fit out, without the
    ends that are the function's value at the fit (``at_fit``): each becomes
    an empty range's (infinity for a lower end, minus infinity for an
    upper), which a limit's own replaces (``_lr_widen``), or ``nan``
    (``EstimateAtOneHalf._told``)."""
    out = np.array(found, dtype=float)
    ends = out.reshape(len(out), -1)
    for k, side in enumerate(_SIDES[bound]):
        there = np.isclose(ends[:, k], at_fit, rtol=1e-6, atol=0.0)
        ends[there, k] = -side * np.inf
        if unsettled:
            unsettled[:] = [
                (i, s) for i, s in unsettled if s != side or not there[i]
            ]
    return out


class EstimateAtOneHalf(LikelihoodRatioSearches):
    """``LikelihoodRatioSearches`` whose bound on a function is the
    function at the fit where the critical value is 0, and whose search
    starts elsewhere in the region where the function is at an edge of its
    range at the fit (``EdgeStartSearch``). The base of every family's
    searches."""

    _psi_search_class = EdgeStartSearch

    def _lr_leaves_fit_out(self, crit: float) -> bool:
        """Whether the fit itself is outside the region at ``crit``: a
        simpler model the family tends to fits better, by more than the
        level allows."""
        return self._lr_reference_deviance() > crit

    def _lr_inside(self, crit: float) -> EstimateAtOneHalf | None:
        """These searches as they are from a member inside the region at
        ``crit``, for a fit outside it, or ``None`` where the family knows
        no such member (``ParametricSearches``)."""
        return None

    def _lr_asked(self, alpha_ci: float, bound: str) -> EstimateAtOneHalf:
        """The searches that a bound on a function is asked of: these, or
        at a level that leaves the fit out those from a member inside the
        region (``_lr_inside``)."""
        if self._lr_extended() is not None:
            return self
        crit = critical_value(*signed_side(alpha_ci, bound))
        if not self._lr_leaves_fit_out(crit):
            return self
        return self._lr_inside(crit) or self

    def _lr_limit_deviance(self, fit: LimitFit, crit: float) -> float | None:
        """``LikelihoodRatioSearches._lr_limit_deviance``, but at a level
        that leaves the fit out for every limit whose deviance is below
        ``crit``: no piece of the region holds the estimate there, so none
        has to run from it to the limit."""
        if not self._lr_leaves_fit_out(crit):
            return super()._lr_limit_deviance(fit, crit)
        theirs = fit.model._lr_searches()._lr_reference_nll()
        deviance = 2.0 * (theirs - self._lr_reference_nll())
        return max(float(deviance), 0.0) if deviance < crit else None

    def _cb_lr_at(
        self,
        t: Any,
        on: str,
        crit: float,
        bound: str,
        unsettled: list[tuple[int, float]] | None = None,
    ) -> Any:
        """``LikelihoodRatioSearches._cb_lr_at``, but at a level that
        leaves the fit out, without the value there (``_past_the_fit``)."""
        if not self._lr_leaves_fit_out(crit):
            return super()._cb_lr_at(t, on, crit, bound, unsettled)
        with ignoring_warnings():  # (``_told`` says what was not found)
            found = super()._cb_lr_at(t, on, crit, bound, unsettled)
        g = self._cb_lr_on_func(on)
        theta = np.array(self.params, dtype=float)
        at_fit = [float(g(time, theta)) for time in np.atleast_1d(t)]
        return _past_the_fit(found, at_fit, bound, unsettled)

    def _summary_cb_lr_at(
        self,
        fns: list,
        crit: float,
        bound: str,
        what: str,
        scale: tuple | None = None,
        unsettled: list[tuple[int, float]] | None = None,
    ) -> npt.NDArray:
        """``LikelihoodRatioSearches._summary_cb_lr_at``, but at a level
        that leaves the fit out, without the value there
        (``_past_the_fit``)."""
        ask = (fns, crit, bound, what, scale, unsettled)
        if not self._lr_leaves_fit_out(crit):
            return super()._summary_cb_lr_at(*ask)
        with ignoring_warnings():  # (``_told`` says what was not found)
            found = super()._summary_cb_lr_at(*ask)
        theta = np.array(self.params, dtype=float)
        at_fit = [float(f(theta)) for f in fns]
        return _past_the_fit(found, at_fit, bound, unsettled)

    def _cb_lr(self, t: Any, on: str, alpha_ci: float, bound: str) -> Any:
        """``LikelihoodRatioSearches._cb_lr``, at a level that leaves the
        fit out from inside the region (``_lr_asked``) and with a warning
        (``_told``)."""
        self._ensure_surv_data()
        asked = self._lr_asked(alpha_ci, bound)
        if asked is self:
            out = super()._cb_lr(t, on, alpha_ci, bound)
        else:
            out = asked._cb_lr(t, on, alpha_ci, bound)
        return self._told(out, f"on {on}", alpha_ci, bound, asked)

    def _summary_cb_lr(
        self,
        fns: list,
        alpha_ci: float,
        bound: str,
        what: str,
        scale: tuple | None = None,
        limit_fns: Callable[[Any], list] | None = None,
    ) -> npt.NDArray:
        """``LikelihoodRatioSearches._summary_cb_lr``, at a level that
        leaves the fit out from inside the region (``_lr_asked``) and with
        a warning (``_told``)."""
        ask = (fns, alpha_ci, bound, what, scale, limit_fns)
        self._ensure_surv_data()
        asked = self._lr_asked(alpha_ci, bound)
        if asked is self:
            out = super()._summary_cb_lr(*ask)
        else:
            out = asked._summary_cb_lr(*ask)
        return self._told(out, f"on {what}", alpha_ci, bound, asked)

    def _told(
        self,
        out: Any,
        what: str,
        alpha_ci: float,
        bound: str,
        asked: EstimateAtOneHalf,
    ) -> Any:
        """The bounds ``out`` on a function, with a warning where the level
        leaves the fit out. Those that these searches gave themselves
        (``asked``) have ``nan`` for an end that neither they nor a limit
        of the family gave (``_past_the_fit``)."""
        if self._lr_extended() is not None:
            return out  # those searches have told
        alpha_ci, bound = signed_side(alpha_ci, bound)
        crit = critical_value(alpha_ci, bound)
        if not self._lr_leaves_fit_out(crit):
            return out
        if asked is self:
            out = np.array(out, dtype=float)
            ends = out.reshape(len(out), -1)
            for k, side in enumerate(_SIDES[bound]):
                ends[ends[:, k] == -side * np.inf, k] = np.nan
        over = (
            "over the parameters the level allows, near that model, and "
            "need not hold the value at the fit"
        )
        if asked is self:
            over += (
                ". The search for it starts at the fit, outside them, so it "
                "can be short, and it is nan where nothing was found"
            )
        warnings.warn(
            f"The likelihood-ratio bound {what} is at a level that rejects "
            "the fit itself: a simpler model the family tends to fits the "
            "data better (see the fit's warning), and the fit's deviance "
            f"from it, {self._lr_reference_deviance():.4g}, is above the "
            f"critical value {crit:.4g}. The bound is {over}. Fit the "
            "simpler model instead.",
            RuntimeWarning,
            stacklevel=caller_stacklevel(),
        )
        return out

    @staticmethod
    def _lr_crossing(
        excess: Callable[[npt.NDArray], float],
        u_hat: npt.NDArray,
        d: npt.NDArray,
        crit: float,
    ) -> float | None:
        """``LikelihoodRatioSearches._lr_crossing``, but ``None`` at a
        critical value of 0: the region is a point, so a ray from the fit
        has no boundary to meet. (The boundary is traced before
        ``_cb_lr_psi_bounds`` is asked, and looking for it raised "xtol
        too small (0 <= 0)" where rounding put the deviance at the fit,
        taken to the search's coordinates and back, a hair above 0.)"""
        if crit == 0:
            return None
        return LikelihoodRatioSearches._lr_crossing(excess, u_hat, d, crit)

    def _cb_lr_psi_bounds(
        self,
        psi_of: Callable[[npt.NDArray], float],
        free: list[int],
        crit: float,
        want_lower: bool,
        want_upper: bool,
        *region: Any,
        **options: Any,
    ) -> tuple[float, float]:
        """``LikelihoodRatioSearches._cb_lr_psi_bounds``, but at a
        critical value of 0 ``psi_of`` at the fit, on each side asked for
        (``nan`` on a side that is not, and on both where the fit is not
        the maximum)."""
        if crit == 0:
            if self._lr_reference_deviance() > 0:
                return np.nan, np.nan
            at_fit = float(psi_of(np.array(self.params, dtype=float)))
            return (
                at_fit if want_lower else np.nan,
                at_fit if want_upper else np.nan,
            )
        return super()._cb_lr_psi_bounds(
            psi_of, free, crit, want_lower, want_upper, *region, **options
        )
