"""Whether a fit of a GeneralizedGamma or an ExpoWeibull stands on the way to
a law that its family tends to and does not reach.

Far enough out a member is all but such a law over the ages of the data, and
the likelihood all but level: a search stops there, and the checks of a peak
can pass on the last digits. How large a parameter is does not tell it. Where
the fit stands does: the limit law that touches it is no less likely than the
fit itself.

- ExpoWeibull, ``F = (1 - exp(-w))^mu`` with ``w = (x / alpha)^beta``. As
  ``beta`` falls to 0 and ``mu`` grows, ``log(-log F)`` becomes a line in the
  log age, a Frechet law: the one with its height and slope at the mean log age
  of the data. As ``beta`` grows and ``mu`` falls,
  ``F = (x / alpha)^(beta mu)`` up to ``alpha``, a power law.
- GeneralizedGamma, with ``k = 1 / Q^2``: as ``Q`` grows ``F`` is
  ``k^k (x / e^mu)^(1 / (sigma Q)) / Gamma(k + 1)`` until it is 1, a power law
  that stops; as ``Q`` falls ``1 - F`` is the same of ``1 / x``, a Pareto law.

The power and Pareto laws touch the member only far out, and are some way from
one that is not.
"""

from typing import Any, Callable

import numpy as np
import numpy.typing as npt
from scipy.special import gammaln

from ._maximum_exists import failure_ranges
from .fitters.concave import family_of

_Array = npt.NDArray
#: ``log F``, ``log (1 - F)`` and ``log f`` (of the log age) at log ages
_Law = Callable[[_Array], "tuple[_Array, _Array, _Array]"]


def _log1mexp(v: _Array) -> _Array:
    """``log(1 - exp(v))`` for ``v <= 0``."""
    near = v > -np.log(2.0)
    return np.where(near, np.log(-np.expm1(v)), np.log1p(-np.exp(v)))


def _frechet(level: float, slope: float, centre: float) -> _Law:
    """``log F = -level exp(-slope (y - centre))``."""

    def law(y: _Array) -> "tuple[_Array, _Array, _Array]":
        log_cdf = -level * np.exp(-slope * (y - centre))
        return (
            log_cdf,
            _log1mexp(log_cdf),
            log_cdf + np.log(slope * -log_cdf),
        )

    return law


def _power(cut: float, rate: float) -> _Law:
    """``F = exp(rate (y - cut))`` up to ``cut``, and 1 from there."""

    def law(y: _Array) -> "tuple[_Array, _Array, _Array]":
        log_cdf = np.where(y < cut, rate * (y - cut), 0.0)
        inside = np.log(rate) + log_cdf
        return log_cdf, _log1mexp(log_cdf), np.where(y <= cut, inside, -np.inf)

    return law


def _touching(family: str, params: Any, centre: float) -> "list[tuple]":
    """The limit laws that touch a member, each with whether it is of
    ``1 / x``, and the position of the parameter that grows on the way."""
    if family == "ExpoWeibull_":
        alpha, beta, mu = (float(v) for v in params)
        w = np.exp(beta * (centre - np.log(alpha)))
        level = -mu * np.log1p(-np.exp(-w))
        rise = mu * beta * w / np.expm1(w)
        return [
            (_frechet(level, rise / level, centre), False, 2),
            (_power(np.log(alpha), beta * mu), False, 1),
        ]
    mu, sigma, Q = (float(v) for v in params)
    if Q == 0:
        return []
    k = Q**-2.0
    rate = 1.0 / (sigma * abs(Q))
    # (F = 1 where rate (y -+ mu) = log(Gamma(k + 1) / k^k))
    cut = mu * np.sign(Q) + (gammaln(k + 1) - k * np.log(k)) / rate
    return [(_power(cut, rate), Q < 0, 2)]


def _log_likelihood(law: _Law, rows: Any, mirrored: bool) -> float:
    """That of ``law`` on ranges of ages (``Ranges``)."""
    exact = rows.start == rows.end
    # (a range open below starts at an age of 0)
    start, end = np.log(np.maximum(rows.start, 0.0)), np.log(rows.end)
    if mirrored:
        start, end = -end, -start
    (low, survives, density), (high, _, _) = law(start), law(end)
    known = np.where(np.isposinf(end), survives, high + _log1mexp(low - high))
    known = np.where(np.isneginf(start), high, known)
    # (a density of the age, not of its log)
    known = np.where(exact, density - np.log(rows.end), known)
    return float(np.sum(rows.weight * known))


def on_the_way(
    dist: Any, surv_data: Any, params: Any, reached: float
) -> "tuple[int, ...]":
    """The position of the parameter that runs off, where a limit law that
    touches the member of ``dist`` with ``params`` is no less likely on
    ``surv_data`` than the member, whose log-likelihood is ``reached``; empty
    where none is, for another family, and for data with windows.

    Examples
    --------
    Eight units, and an ExpoWeibull that is a Frechet law but for its last
    digits, and one that is not:

    >>> from surpyval import ExpoWeibull, SurpyvalData
    >>> from surpyval.univariate.parametric._limits_touched import on_the_way
    >>> x = [12.67, 5.55, 4.01, 17.22, 1.49, 1.67, 18.18, 14.03]
    >>> data = SurpyvalData(x, [-1, 1, 0, -1, -1, 1, 1, 1])
    >>> far, near = [3.148e-136, 0.011772, 2.354e17], [2.0, 0.5, 3.0]
    >>> for params in (far, near):
    ...     value = -ExpoWeibull._neg_ll_func(data, *params, 0, 0, 1)
    ...     print(on_the_way(ExpoWeibull, data, params, value))
    (2,)
    ()
    """
    family = family_of(getattr(dist, "dist", dist))
    windows = np.isfinite(np.asarray(surv_data.t, dtype=float))
    if family not in ("ExpoWeibull_", "GeneralizedGamma_") or np.any(windows):
        return ()
    rows = failure_ranges(dist, surv_data)
    # (to rounding: a real peak of 4,500 units is 7e-5 above its law)
    level = reached - 1e-12 * max(1.0, abs(reached))
    with np.errstate(all="ignore"):
        ends = np.concatenate([rows.start, rows.end])
        ages = np.log(ends[np.isfinite(ends) & (ends > 0)])
        if not len(ages):
            return ()
        for law, mirrored, grows in _touching(family, params, np.mean(ages)):
            if _log_likelihood(law, rows, mirrored) >= level:
                return (grows,)
    return ()
