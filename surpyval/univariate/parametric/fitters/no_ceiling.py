"""The fits whose likelihood has no upper limit, whatever the data: an
offset on a family whose density can grow without end at its origin, a
mixture of a family that can gather at one time, and a Beta4, whose support
is estimated, with a failure at a known age (but between a unit found failed
before the first and one running after the last: ``_beta4_maximum``).

The search finds a peak away from those spikes, and that peak is the usual
estimate, but it is not the highest point of the likelihood, which has
none. So the fit's ``maximum`` is ``"local maximum"``, its printout says so
in one line, and nothing warns: there is nothing for the user to do.
"""

from typing import Any

import numpy as np

from surpyval.univariate.parametric._beta4_maximum import unbounded
from surpyval.univariate.parametric._maximum_exists import failure_ranges
from surpyval.univariate.parametric.fitters.concave import family_of

#: The families whose likelihood grows without end as an offset closes on
#: an exact first failure, with the parameters that must not all be held
#: for it to. A density of the form ``x ** (k - 1)`` at its origin is
#: infinite there for a shape ``k`` below 1 (Smith 1985): the Weibull's,
#: the Gamma's, the LogLogistic's, and the ExpoWeibull's product of two.
#: The LogNormal's (Hill 1963) and the BirnbaumSaunders's is 0 there, but
#: as the spread grows and the offset closes in with it, the first
#: failure's density grows faster than the others' fall. The last two
#: families contain the LogNormal and the Weibull.
_WITH_AN_OFFSET: "dict[str, tuple[int, ...]]" = {
    "Weibull_": (1,),
    "Gamma_": (0,),
    "LogLogistic_": (1,),
    "LogNormal_": (1,),
    "BirnbaumSaunders_": (0,),
    "ExpoWeibull_": (1, 2),
}
#: (Not claimed where any parameter is held.)
_WITH_AN_OFFSET_FREE = ("GeneralizedGamma_", "GeneralizedF_")

#: Those for which it is proven with a unit known to have failed by the first
#: failure's own age (``docs/proofs/offsets_mixtures.rst``, Theorem 5)
_BY_THEN = ("Weibull_", "Gamma_", "LogLogistic_", "LogNormal_")

#: The families that can gather at any one time, so that one part of a
#: mixture can shrink onto a single failure. (Not an Exponential, a
#: Rayleigh or a Hypoexponential, whose spread goes with their mean, nor a
#: discrete family, whose probabilities stay below 1.)
_GATHER = frozenset(
    {
        "Weibull_",
        "Gamma_",
        "LogNormal_",
        "LogLogistic_",
        "ExpoWeibull_",
        "GeneralizedGamma_",
        "GeneralizedF_",
        "Normal_",
        "Logistic_",
        "Gumbel_",
        "GumbelLEV_",
        "Gompertz_",
        "Beta_",
        "Beta4_",
        "BirnbaumSaunders_",
        "InverseGaussian_",
        "Uniform_",
    }
)


def offset_has_no_ceiling(
    dist: Any, data: Any, fixed: "dict[str, float] | None", zi: bool
) -> bool:
    """Whether the likelihood of ``dist`` with an offset grows without end
    on ``data`` as the offset closes on the first failure: that is exact,
    and no unit is known to have failed before then (whose probability would
    fall to 0; that of one known to have by then falls more slowly than the
    first failure's density grows, for a shape near 0). The zeros of a
    zero-inflated fit (``zi``) are the zero share's, and do not hold the
    offset back.

    Examples
    --------
    >>> from surpyval import Exponential, SurpyvalData, Weibull
    >>> from surpyval.univariate.parametric.fitters.no_ceiling import (
    ...     offset_has_no_ceiling,
    ... )
    >>> data = SurpyvalData([11.0, 12.5, 14.0, 16.0], c=[0, 0, 1, 0])
    >>> offset_has_no_ceiling(Weibull, data, None, False)
    True
    >>> offset_has_no_ceiling(Weibull, data, {"beta": 2.0}, False)
    False
    >>> offset_has_no_ceiling(Exponential, data, None, False)
    False
    """
    fixed = fixed or {}
    if "gamma" in fixed:
        return False
    # (a share held at a value does not hold the offset back)
    held = {i for name, i in dist.param_map.items() if name in fixed}
    family = family_of(dist)
    shapes = _WITH_AN_OFFSET.get(family)
    if shapes is None and family not in _WITH_AN_OFFSET_FREE:
        return False
    if held if shapes is None else held.issuperset(shapes):
        return False
    failed = data.x_o[data.x_o != 0] if zi else data.x_o
    if not failed.size:
        return False
    known_by = np.concatenate([data.x_l, data.x_ir])
    if family in _BY_THEN:
        return bool(np.all(known_by >= failed.min()))
    return bool(np.all(known_by > failed.min()))


def support_has_no_ceiling(dist: Any, data: Any) -> bool:
    """Whether the likelihood of a ``dist`` whose support is estimated grows
    without end on ``data`` as an end of the support closes on a failure:
    shown for a Beta4 with every parameter free, on data without windows
    (``_beta4_maximum``, with the proof).

    Examples
    --------
    >>> from surpyval import Beta4, SurpyvalData, Weibull
    >>> from surpyval.univariate.parametric.fitters.no_ceiling import (
    ...     support_has_no_ceiling,
    ... )
    >>> data = SurpyvalData([3.0, 4.0, 6.0, 7.0], c=[0, 0, 0, 1])
    >>> support_has_no_ceiling(Beta4, data)
    True
    >>> support_has_no_ceiling(Weibull, data)
    False
    >>> data = SurpyvalData([2.0, 4.0, 6.0, 7.0], c=[-1, 0, 0, 1])
    >>> support_has_no_ceiling(Beta4, data)
    False
    """
    if family_of(dist) != "Beta4_" or np.any(np.isfinite(data.t)):
        return False
    rows = failure_ranges(dist, data)
    return unbounded(rows.start, rows.end) is not None


def mixture_has_no_ceiling(dist: Any, data: Any, m: int) -> bool:
    """Whether the likelihood of a mixture of ``m`` of ``dist`` grows
    without end on ``data``, as one part shrinks onto a single failure
    whose time is known while the others describe the rest.

    Examples
    --------
    >>> from surpyval import Exponential, SurpyvalData, Weibull
    >>> from surpyval.univariate.parametric.fitters.no_ceiling import (
    ...     mixture_has_no_ceiling,
    ... )
    >>> data = SurpyvalData([1.0, 1.2, 8.0, 9.0], c=[0, 0, 0, 1])
    >>> mixture_has_no_ceiling(Weibull, data, 2)
    True
    >>> mixture_has_no_ceiling(Exponential, data, 2)
    False
    """
    return m > 1 and data.x_o.size > 0 and family_of(dist) in _GATHER
