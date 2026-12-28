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

from the ``y`` of its entry on. (In the code ``y`` is counted from the first
entry, which only changes what ``K`` stands for.) The best ``K`` is closed:
with ``S(Q)`` for the integrals added up and ``r`` failures, :math:`e^K = r /
S`. What is left is convex in ``Q``, since the log of a sum of exponentials
is, with the slope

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

#: The most that the rate ``Q`` is searched to, with the range of ``y`` watched
#: as 1.
_MOST = 1e100


def shape_profile(
    dist: Any, surv_data: Any
) -> "Callable[[float], tuple[float, npt.NDArray]] | None":
    """The least negative log-likelihood at a shape, and the parameters that
    have it (with an infinite scale and ``theta`` where it is only tended
    to), as a function of the shape (``nan`` where the ages to that power are
    too far apart for doubles); ``None`` for another F0 than the Weibull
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
    # (a unit that was watched for no time says nothing)
    entry = np.zeros(x.size)
    if surv_data.tl is not None:
        entry = np.maximum(np.asarray(surv_data.tl, dtype=float), 0.0)
    says = (n > 0) & (failed | (x > entry))
    x, n, failed, entry = x[says], n[says], failed[says], entry[says]
    most = float(x.max())
    r = float(n[failed].sum())
    if not (r > 0 and np.all(x[failed] > 0)):
        return None
    d = n * failed
    # The logs of the ages, with the oldest as the unit
    with np.errstate(divide="ignore"):
        old, new = np.log(x / most), np.log(entry / most)
    first = float(new.min())
    log_x = float(d[failed] @ np.log(x[failed]))
    log_y = float(d[failed] @ old[failed])

    @np.errstate(all="ignore")
    def at(shape: float) -> tuple[float, npt.NDArray]:
        def between(late: Any, early: Any) -> Any:
            """The ``y`` at a log age less that at an earlier one."""
            return np.exp(shape * late) * -np.expm1(shape * (early - late))

        # From the first entry on, in units of the ages watched from there
        # (with every entry at an old age, e^{-Q y} is 0 for all otherwise)
        span = float(between(0.0, first))
        width = between(old, new) / span
        start = np.zeros(x.size)
        later = new > first
        start[later] = between(new[later], first) / span
        sum_y = float(d[failed] @ (start + width)[failed])

        # (its log, for a y too small for a double)
        log_width = (
            shape * old + np.log(-np.expm1(shape * (new - old))) - np.log(span)
        )

        def totals(rate: float) -> tuple[float, float]:
            """The log of the integrals added up, and the mean of ``u`` over
            them."""
            z = rate * width
            near = z < 1e-5
            safe = np.where(near, 1.0, z)
            # (over the width, and the width squared)
            none = np.where(near, 1.0 - z / 2.0, -np.expm1(-safe) / safe)
            one = np.where(
                near, 0.5 - z / 3.0, gammainc(2.0, safe) / safe / safe
            )
            logs = np.log(n * none) - rate * start + log_width
            top = float(logs.max())
            w = np.exp(logs - top)
            total = float(w.sum())
            mean = float(w @ (start + width * one / none)) / total
            return top + float(np.log(total)), mean

        def slope(rate: float) -> float:
            return sum_y - r * totals(rate)[1]

        none_found = np.nan, np.full(3, np.nan)
        rate, at_none = 0.0, slope(0.0)
        if not (np.isfinite(at_none) and sum_y > 0):
            return none_found
        if at_none < 0:
            high = 1.0
            while slope(high) < 0:
                high *= 4.0
                if not high < _MOST:
                    return none_found
            rate = brentq(slope, 0.0, high, xtol=1e-14, rtol=1e-13)
        # (of the hazard per unit of y at the first entry)
        log_level = float(np.log(r / span)) - totals(rate)[0]
        log_likelihood = (
            r * (log_level - 1.0 + np.log(shape))
            + shape * log_y
            - log_x
            - rate * sum_y
        )
        if not rate > 0:
            return -float(log_likelihood), np.array([np.inf, shape, np.inf])
        q = rate / span
        scale = most * q ** (-1.0 / shape)
        theta = np.exp(log_level - np.log(q) + q * np.exp(shape * first))
        return -float(log_likelihood), np.array([scale, shape, theta])

    return at
