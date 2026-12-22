"""The likelihood-ratio bound on a function at a one-sided level of one
half (``alpha_ci=0.5``).

The critical value there is 0, so the likelihood region is the fit itself
and the bound on a function is the function at the fit (#1998), as a
parameter's bound is its estimate (#1698). The shared search is not asked:
it moves in the box of the parameters' own intervals, each a single point
at this level, and a search with every variable held returns no answer.

A fit that is not the maximum (a simpler model the family tends to fits
better, ``_lr_reference_deviance`` above 0) is outside the region, here and
at every level whose critical value is below that deviance. It has no bound
there: ``nan``, with a warning that says why, as a parameter's bound is.
(The search is not asked there either: it returned the fit itself on one
side or both, with no warning.)
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt

from surpyval._likelihood_ratio.engine import LikelihoodRatioSearches
from surpyval.utils.warnings import caller_stacklevel

from ._lr_edge_start import EdgeStartSearch


class EstimateAtOneHalf(LikelihoodRatioSearches):
    """``LikelihoodRatioSearches`` whose bound on a function is the
    function at the fit where the critical value is 0, and whose search
    starts elsewhere in the region where the function is at an edge of its
    range at the fit (``EdgeStartSearch``). The base of every family's
    searches."""

    _psi_search_class = EdgeStartSearch

    def _lr_leaves_fit_out(self, what: str, crit: float) -> bool:
        """Whether the fit is outside the region at ``crit``, with the
        warning of it for a function's bound (``_lr_side_warnings`` gives a
        parameter's)."""
        deviance = self._lr_reference_deviance()
        if not deviance > crit:
            return False
        warnings.warn(
            f"The likelihood-ratio bound {what} could not be found: the fit "
            "is not the maximum of the likelihood, and is outside the region "
            f"at this level (its deviance from the best fit, {deviance:.4g}, "
            f"is above the critical value {crit:.4g}). A simpler model the "
            "family tends to fits the data better (see the fit's warning); "
            "fit it instead. nan is returned.",
            RuntimeWarning,
            stacklevel=caller_stacklevel(),
        )
        return True

    def _cb_lr_at(
        self,
        t: Any,
        on: str,
        crit: float,
        bound: str,
        unsettled: list[tuple[int, float]] | None = None,
    ) -> Any:
        """``LikelihoodRatioSearches._cb_lr_at``, but ``nan`` at a level
        that leaves the fit out."""
        if self._lr_leaves_fit_out(f"on {on}", crit):
            n = np.atleast_1d(t).size
            return np.full((n, 2) if bound == "two-sided" else n, np.nan)
        return super()._cb_lr_at(t, on, crit, bound, unsettled)

    def _summary_cb_lr_at(
        self,
        fns: list,
        crit: float,
        bound: str,
        what: str,
        scale: tuple | None = None,
        unsettled: list[tuple[int, float]] | None = None,
    ) -> npt.NDArray:
        """``LikelihoodRatioSearches._summary_cb_lr_at``, but ``nan`` at a
        level that leaves the fit out."""
        if self._lr_leaves_fit_out(f"on {what}", crit):
            n = len(fns)
            return np.full((n, 2) if bound == "two-sided" else n, np.nan)
        return super()._summary_cb_lr_at(
            fns, crit, bound, what, scale, unsettled
        )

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
