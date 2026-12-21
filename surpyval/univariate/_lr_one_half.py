"""The likelihood-ratio bound on a function at a one-sided level of one
half (``alpha_ci=0.5``).

The critical value there is 0, so the likelihood region is the fit itself
and the bound on a function is the function at the fit (#1998), as a
parameter's bound is its estimate (#1698). The shared search is not asked:
it moves in the box of the parameters' own intervals, each a single point
at this level, and a search with every variable held returns no answer.

A fit that is not the maximum (a simpler model the family tends to fits
better, ``_lr_reference_deviance`` above 0) is outside the region. It has
no bound at this level, and the search says so, as at every level that
excludes the fit.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt

from surpyval._likelihood_ratio.engine import LikelihoodRatioSearches


class EstimateAtOneHalf(LikelihoodRatioSearches):
    """``LikelihoodRatioSearches`` whose bound on a function is the
    function at the fit where the critical value is 0. The base of every
    family's searches."""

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
        (``nan`` on a side that is not), where the fit is the maximum."""
        if crit == 0 and self._lr_reference_deviance() == 0:
            at_fit = float(psi_of(np.array(self.params, dtype=float)))
            return (
                at_fit if want_lower else np.nan,
                at_fit if want_upper else np.nan,
            )
        return super()._cb_lr_psi_bounds(
            psi_of, free, crit, want_lower, want_upper, *region, **options
        )
