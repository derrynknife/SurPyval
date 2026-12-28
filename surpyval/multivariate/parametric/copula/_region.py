"""The region of the profile-likelihood bounds of a copula model."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as onp
import numpy.typing as npt

from surpyval.univariate.regression._likelihood_ratio import LikelihoodRegion

#: The logs of the sizes past which a parameter is next to a float's ends
_FAR_LOG = 690.0


class CopulaRegion(LikelihoodRegion):
    """The region of a copula model's likelihood.

    Beside an end of the copula's range the likelihood is a long level
    ridge, and a search's first step along it can put a parameter past the
    floats (a margin's scale of ``e^-900``). That says nothing about the
    likelihood, where an infinity at an ordinary point does: that a support
    ends there, which a gradient search cannot step past, so a search
    without gradients goes on from it. For a copula it took 4,000 steps after
    each of those overflows, 9 in 10 of a bound's time, from a point that a
    gradient search had already settled.
    """

    #: Whether the last point asked for was past the floats
    _past_floats = False

    def _lr_neg_ll(self, theta: npt.NDArray) -> float:
        with onp.errstate(all="ignore"):
            logs = onp.log(onp.abs(onp.asarray(theta, dtype=float)))
        # (a parameter at 0 is at its edge, or has underflowed to it; at the
        # edge the likelihood is finite)
        self._past_floats = not bool(onp.all(onp.abs(logs) < _FAR_LOG))
        return super()._lr_neg_ll(theta)

    def _lr_search_from(
        self,
        obj_z: Callable[[npt.NDArray], float],
        z0: npt.NDArray,
        cons: list[dict],
        jac: Any,
        exact_jac: Callable[[npt.NDArray], npt.NDArray],
        z_bounds: Any,
        met_zero: list[bool],
    ) -> Any:
        def asked(z: npt.NDArray) -> float:
            before = met_zero[0]
            value = obj_z(z)
            if value == onp.inf and self._past_floats:
                met_zero[0] = before
            return value

        return super()._lr_search_from(
            asked, z0, cons, jac, exact_jac, z_bounds, met_zero
        )
