r"""The likelihood of a ``PromotionTime(Weibull)`` with its shape held, at
its highest over the scale and ``theta``, for the likelihood-ratio interval
on the shape.

On failures and units still running, with or without late entry, a unit adds
the log hazard at its age, if it failed, less the hazard :math:`\theta f_0`
summed over the ages it was watched. With the shape ``b`` held and the oldest
age ``m`` as the unit, let :math:`y = (x / m)^b`. The hazard is then
:math:`e^{K - Q y}` per unit of ``y``, and the unit's sum of it :math:`e^K`
times

.. math:: \int_{y_0}^{y} e^{-Q u} du,

from the ``y`` of its entry on. The best ``K`` is closed: with ``S(Q)`` for
the integrals added up and ``r`` failures, :math:`e^K = r / S`. What is left
is convex in ``Q``, since the log of a sum of exponentials is, with the slope

.. math:: \sum_{\text{failed}} y - r \, \bar{y}(Q),

:math:`\bar{y}` the mean of ``u`` under the weights :math:`e^{-Q u}` over
those integrals, which falls as ``Q`` grows. So there is one lowest point: at
the root of the slope, or at :math:`Q = 0` where the slope is above 0
throughout. That is a Weibull's law, which no member is and which the members
come as near to as one likes, ``theta`` and the scale growing without end.

A walk along the profile that holds the scale and ``theta`` as they are has a
level stretch there, and can stop on it though a member with a small ``theta``
is more likely.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.optimize import brentq
from scipy.special import gammainc

from .concave import _ENTRY, _WATCHED, family_of, kinds_of_data
from .promotion_time_proof import latency_of

#: The most that the rate ``Q`` is searched to, with the oldest age as 1.
_MOST = 1e12


def shape_profile(
    dist: Any, surv_data: Any
) -> "Callable[[float], tuple[float, npt.NDArray]] | None":
    """The least negative log-likelihood at a shape, and the parameters that
    have it (with an infinite scale and ``theta`` where it is only tended
    to), as a function of the shape; ``None`` for another F0 than the Weibull
    and for data with other rows than failures and running units.

    Examples
    --------
    >>> from surpyval import PromotionTime, SurpyvalData, Weibull
    >>> from surpyval.univariate.parametric.fitters import (
    ...     promotion_time_profile,
    ... )
    >>> law = PromotionTime(Weibull)
    >>> data = SurpyvalData([2.2, 3.0, 4.7, 6.0, 8.0, 21.6])
    >>> at = promotion_time_profile.shape_profile(law, data)
    >>> least, params = at(1.5)
    >>> round(least, 4), params.round(2).tolist()
    (17.6723, [20.92, 1.5, 5.04])
    """
    if family_of(latency_of(dist)) != "Weibull_":
        return None
    kinds = kinds_of_data(surv_data, dist.support)
    if not kinds <= _WATCHED | _ENTRY or "exact" not in kinds:
        return None
    x = np.asarray(surv_data.x, dtype=float)
    n = np.asarray(surv_data.n, dtype=float)
    if surv_data.likelihood_weights is not None:
        n = n * surv_data.likelihood_weights
    failed = np.asarray(surv_data.c) == 0
    entry = np.zeros(x.size)
    if surv_data.tl is not None:
        entry = np.maximum(np.asarray(surv_data.tl, dtype=float), 0.0)
    most = float(x.max())
    r = float(n[failed].sum())
    if not (r > 0 and np.all(x[failed] > 0)):
        return None
    log_x = float(n[failed] @ np.log(x[failed]))
    log_y = float(n[failed] @ np.log(x[failed] / most))

    def at(shape: float) -> tuple[float, npt.NDArray]:
        start = (entry / most) ** shape
        width = (x / most) ** shape - start
        sum_y = float(n[failed] @ (x[failed] / most) ** shape)

        def totals(rate: float) -> tuple[float, float]:
            """The integrals added up, and those of ``u e^{-Q u}``."""
            z = rate * width
            near = z < 1e-5
            safe = np.where(near, 1.0, z)
            # (over the width, and the width squared)
            none = np.where(near, 1.0 - z / 2.0, -np.expm1(-safe) / safe)
            one = np.where(near, 0.5 - z / 3.0, gammainc(2.0, safe) / safe**2)
            w = n * np.exp(-rate * start) * width
            return (
                float(w @ none),
                float(w @ (start * none + width * one)),
            )

        def slope(rate: float) -> float:
            total, first = totals(rate)
            return sum_y - r * first / total

        rate = 0.0
        if slope(0.0) < 0:
            high = 1.0
            while slope(high) < 0:
                high *= 4.0
                if not high < _MOST:
                    return np.nan, np.full(3, np.nan)
            rate = brentq(slope, 0.0, high, xtol=1e-14, rtol=1e-13)
        total = totals(rate)[0]
        log_likelihood = (
            r * (np.log(r / total) - 1.0 + np.log(shape))
            + shape * log_y
            - log_x
            - rate * sum_y
        )
        if not rate > 0:
            return -float(log_likelihood), np.array([np.inf, shape, np.inf])
        scale = most * rate ** (-1.0 / shape)
        return -float(log_likelihood), np.array(
            [scale, shape, r / total / rate]
        )

    return at
