r"""The families whose log-likelihood stays concave with a known hazard ratio
``hr`` (``fit(..., hr=)``), and on which data, in the coordinates of
:mod:`.concave`.

With a hazard ratio ``h`` the survival function is ``S ** h``.

- *Weibull, Gumbel, Gompertz, DiscreteWeibull, Exponential, Rayleigh,
  Geometric.* The log hazard is moved by ``log h``. For the first four that is
  a shift of the first coordinate, for the last three a change of the unit of
  the rate. A concave function of shifted or stretched coordinates is concave:
  they are proven on the same data as without a ratio, windows included.
- *Normal, LogNormal, Logistic, LogLogistic, GumbelLEV, BirnbaumSaunders, any
  censoring.* ``z`` has the density ``h g S ** (h - 1)`` in place of ``g``. Its
  log is concave: for ``h >= 1`` it is a constant plus ``log g + (h - 1) log
  S``, and for ``h < 1`` a constant plus ``h log g + (1 - h) log(g / S)``.
  ``log g`` is concave, so ``log S`` is (Prekopa 1973), and the hazard ``g /
  S`` has a concave log: the normal's (Sampford 1953); the logistic's, which is
  its distribution function; and that of the largest extreme value law, ``w /
  (e^w - 1)`` at ``w = e^-z``, whose log has the slope ``w / (1 - e^-w) - 1``
  in ``z``, which falls as ``z`` rises. So the argument for the family without
  a ratio, which asks nothing else of ``g``, holds.
- *InverseGaussian, failures and running units.* A running unit adds ``h log
  S``, and an exact failure ``log f + (h - 1) log S``: concave for ``h >= 1``.
  Without failures it is, for any ratio.

Not covered: the windows of a Normal or LogNormal, with which ``z`` is no
longer of an exponential family; the InverseGaussian below a ratio of 1; the
Gamma and the Beta, for which ``log S`` is not concave in the coordinates in
which their failures are; and the Poisson.
"""

from __future__ import annotations

from typing import Any

from .concave import _ANY, Coordinates, coordinates, family_of, kinds_of_data

#: Those that a ratio only moves or stretches
_SHIFTED = frozenset(
    {
        "Weibull_",
        "Gumbel_",
        "Gompertz_",
        "DiscreteWeibull_",
        "Exponential_",
        "Rayleigh_",
        "Geometric_",
    }
)
#: Those of a fixed law of ``z`` whose hazard has a concave log
_FIXED_LAW = frozenset(
    {
        "Normal_",
        "LogNormal_",
        "Logistic_",
        "LogLogistic_",
        "GumbelLEV_",
        "BirnbaumSaunders_",
    }
)


def coordinates_with_ratio(
    dist: Any, data: Any, fixed: "dict[int, float]", hr: float
) -> "Coordinates | None":
    """:func:`~.concave.coordinates` for a fit of ``dist`` on ``data`` with
    the known hazard ratio ``hr``; ``None`` where none are known.

    Examples
    --------
    >>> from surpyval import Gamma, Logistic, SurpyvalData
    >>> from surpyval.univariate.parametric.fitters.hazard_ratio_proof import (
    ...     coordinates_with_ratio,
    ... )
    >>> data = SurpyvalData([3, 4, 5], c=[0, 1, 0])
    >>> coordinates_with_ratio(Logistic, data, {}, 0.5) is not None
    True
    >>> print(coordinates_with_ratio(Gamma, data, {}, 0.5))
    None
    """
    known = coordinates(dist, data, fixed)
    if hr == 1 or known is None:
        return known
    family = family_of(dist)
    kinds = kinds_of_data(data, dist.support)
    if family in _SHIFTED:
        return known
    if family in _FIXED_LAW:
        return known if kinds <= _ANY else None
    if family == "InverseGaussian_":
        return known if hr > 1 or "exact" not in kinds else None
    return None
