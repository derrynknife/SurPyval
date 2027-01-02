"""Moments whose factors leave the range of the doubles where the moment
itself does not: a square of 1e160 is infinite, but not that of 1e160 next to
a scale of 1e-300 (#2043)."""

from __future__ import annotations

import functools
import math
from collections.abc import Callable
from math import comb
from typing import Any

import numpy as onp
from autograd.tracer import getval
from scipy.special import gamma, gammaln, zeta

import surpyval.utils.boxed_numpy as np

#: The smallest double with all its digits.
_TINY = float(onp.finfo(float).tiny)


def _raw(value: Any) -> Any:
    while value is not getval(value):
        value = getval(value)
    return value


def _whole(value: Any) -> Any:
    """Where ``value`` is a number with all its digits: neither infinite,
    ``nan``, 0 nor so small that some are lost."""
    size = onp.abs(_raw(value))
    return (size >= _TINY) & (size < onp.inf)


def power_product(
    factor: Any,
    *powers: tuple[Any, float],
    log_factor: Callable[[], Any] | None = None,
) -> Any:
    """``factor`` times each ``base ** power`` of ``powers``, by logs where
    a step of the product overflows or underflows. ``log_factor()`` is the
    log of ``factor``, needed where ``factor`` itself is infinite."""
    value, whole = factor, _whole(factor)
    with onp.errstate(all="ignore"):
        for base, power in powers:
            if power:
                step = base**power
                value = value * step
                whole = whole & _whole(step) & _whole(value)
            elif onp.ndim(_raw(base)):
                # (1 for each of them)
                value = value * onp.ones(onp.shape(_raw(base)))
    if onp.all(whole):
        return value
    with onp.errstate(all="ignore"):
        log_size = (
            np.log(np.abs(factor)) if log_factor is None else log_factor()
        )
        sign = np.sign(factor)
        for base, power in powers:
            if power:
                log_size = log_size + power * np.log(np.abs(base))
                if power % 2:
                    sign = sign * np.sign(base)
        # (a base of 0 has a sign of 0; so has the product, but for a
        # negative power)
        far = np.where(log_size == -np.inf, 0.0, sign * np.exp(log_size))
    return np.where(whole, value, far) if onp.ndim(whole) else far


def ratio(top: int, bottom: int = 1) -> tuple[float, Callable[[], float]]:
    """``top / bottom`` of two whole numbers above 0, infinite past the
    doubles, and its log: a factor and log factor of
    :func:`power_product`."""
    try:
        value = top / bottom
    except OverflowError:
        value = float("inf")
    return value, lambda: math.log(top) - math.log(bottom)


#: ``E[W^k] / k!`` of a standard variable ``W``, and its log.
Standard = Callable[[int], tuple[float, float]]


def _binomial_factor(
    m: int, k: int, standard: Standard
) -> tuple[float, Callable[[], float]]:
    """``comb(m, k) E[W^k]``, and its log."""
    ordered, log_ordered = ratio(math.perm(m, k))
    each, log_each = standard(k)
    return ordered * each, lambda: log_ordered() + log_each


def symmetric_moment(m: int, mu: Any, sigma: Any, standard: Standard) -> Any:
    r""":math:`E[(\mu + \sigma W)^m]` for :math:`W` symmetric about 0, by the
    binomial sum. Every term of it has the sign of :math:`\mu^m`, so nothing
    cancels, and each is taken by itself (:func:`power_product`)."""
    total: Any = onp.float64(0.0)
    for k in range(0, m + 1, 2):
        factor, log_factor = _binomial_factor(m, k, standard)
        total = total + power_product(
            factor, (mu, m - k), (sigma, k), log_factor=log_factor
        )
    return total


def normal_standard(k: int) -> tuple[float, float]:
    """The standard normal's, ``k`` even: ``1 / (2^(k/2) (k/2)!)``."""
    log = -k / 2 * math.log(2.0) - math.lgamma(k / 2 + 1)
    return ratio(1, 2 ** (k // 2) * math.factorial(k // 2))[0], log


def logistic_standard(k: int) -> tuple[float, float]:
    r"""The standard logistic's, ``k`` even: :math:`2\,(1 - 2^{1 - k})\,
    \zeta(k)`."""
    value = 2.0 * (1.0 - 2.0 ** (1 - k)) * float(zeta(k)) if k else 1.0
    return value, math.log(value)


@functools.lru_cache(maxsize=32)
def _gumbel_table(m: int) -> tuple[float, ...]:
    r""":math:`E[W^k] / k!`, ``k`` to ``m``, of the standard Gumbel for the
    largest value, from its cumulants :math:`\gamma` and :math:`(n - 1)!\,
    \zeta(n)`: every term of the recursion is positive."""
    cumulants = [onp.euler_gamma, *zeta(onp.arange(2, m + 1, dtype=float))]
    table = [1.0]
    for n in range(1, m + 1):
        table.append(float(onp.dot(cumulants[:n], table[::-1])) / n)
    return tuple(table)


#: The digits a sum may lose to its terms' signs, as their sizes' sum over
#: its own, before a moment is integrated instead.
_CANCELS = 100.0


def gumbel_moment(m: int, mu: Any, sigma: Any) -> Any:
    r""":math:`E[(\mu + \sigma W)^m]` for :math:`W` the standard Gumbel for
    the largest value (``sigma`` below 0 is the Gumbel for the smallest), by
    the binomial sum. It is taken over the larger of :math:`|\mu|` and
    :math:`|\sigma|`, whose power is put back last, so that no two of its
    terms are infinite with opposite signs. Where the terms cancel, or are
    themselves past the doubles, it is integrated
    (:func:`_gumbel_integral`)."""
    if m == 0:
        return onp.float64(1.0) + 0.0 * mu
    scale = onp.maximum(onp.abs(mu), onp.abs(sigma))
    a, b = mu / scale, sigma / scale
    table = _gumbel_table(m)
    with onp.errstate(all="ignore"):
        terms = [
            ratio(math.perm(m, k))[0] * table[k] * a ** (m - k) * b**k
            for k in range(m + 1)
        ]
        total = sum(terms)
        size = sum(map(onp.abs, terms))
        whole = onp.isfinite(size) & (size <= _CANCELS * onp.abs(total))
        out = power_product(total, (scale, m))
        if onp.all(whole):
            return out
        sign, log_size = _gumbel_integral(m, a, b)
        other = sign * onp.exp(log_size + m * onp.log(scale))
        return onp.where(whole, out, other)[()]


@functools.partial(onp.vectorize, otypes=[float, float])
def _gumbel_integral(m: int, a: float, b: float) -> tuple[float, float]:
    """The sign of ``E[(a + b W)^m]`` and the log of its size, by
    Gauss-Legendre's rule on pieces of the density, relative to the
    integrand's peak, split where ``a + b W`` is 0."""
    ends = onp.arange(-5.0, 4.0 * m + 60.0, 0.5)
    if b != 0:
        ends = onp.union1d(ends, onp.clip(-a / b, ends[0], ends[-1]))
    x, w = onp.polynomial.legendre.leggauss(20)
    half = onp.diff(ends)[:, None] / 2
    at = ends[:-1, None] + half * (x + 1)
    value = a + b * at
    height = m * onp.log(onp.abs(value)) - at - onp.exp(-at)
    top = onp.max(height)
    total = onp.sum(half * w * onp.sign(value) ** m * onp.exp(height - top))
    return onp.sign(total), top + onp.log(onp.abs(total))


def shifted_moment(gamma: Any, moments: list[float]) -> Any:
    r""":math:`E[(\gamma + X)^n]` from ``moments``, :math:`E[X^k]` for ``k``
    from 0 to ``n``: the binomial sum, over the size of :math:`\gamma` where
    its terms overflow."""
    n = len(moments) - 1
    if gamma == 0 or onp.isinf(moments[n]):
        return moments[n]
    gamma = onp.float64(gamma)
    with onp.errstate(all="ignore"):
        total = sum(
            comb(n, k) * gamma ** (n - k) * moments[k] for k in range(n + 1)
        )
        if onp.isfinite(total):
            return total
        size = abs(gamma)
        over = [moments[k] / size**k for k in range(n + 1)]
        total = sum(
            comb(n, k) * onp.sign(gamma) ** (n - k) * over[k]
            for k in range(n + 1)
        )
        return power_product(total, (size, n))


# -- variances -------------------------------------------------------------
#
# ``E[X^2] - E[X]^2`` loses as many digits as the square of the mean is
# larger than the variance: a Normal of mean 1e8 and spread 1 had a variance
# of 0, and others one below 0. Each family gives its own (``_var``), in a
# form in which nothing cancels.

#: The share of the second moment from which their difference is the
#: variance to 13 digits, for a family without a closed form.
_WIDE = 1e-3


def gamma_variance(scale: Any, e: Any) -> Any:
    r"""The variance of :math:`c\,Y^e` for :math:`Y` a standard exponential:
    :math:`c^2 (\Gamma(1 + 2e) - \Gamma(1 + e)^2)`, a Weibull's with
    :math:`e = 1/\beta`; infinite for :math:`e \le -1/2`. It is the second
    moment's share :math:`1 - e^{-D}`, :math:`D = \ln\Gamma(1 + 2e) -
    2\ln\Gamma(1 + e)`, from its series where that is small."""
    exists = onp.asarray(e) > -0.5
    e = onp.where(exists, e, 0.0)
    small = onp.abs(e) < 0.2
    es = onp.where(small, e, 0.0)
    series = 0.0
    for k in range(60, 1, -1):
        series = series * es + (-1) ** k * float(zeta(k)) * (2.0**k - 2) / k
    with onp.errstate(all="ignore"):
        D = onp.where(
            small,
            series * es * es,
            gammaln(1.0 + 2 * e) - 2 * gammaln(1.0 + e),
        )
        share = -onp.expm1(-D)
        out = power_product(
            gamma(1.0 + 2 * e) * share,
            (scale, 2),
            log_factor=lambda: gammaln(1.0 + 2 * e) + onp.log(share),
        )
    return onp.where(exists, out, onp.inf)[()]


def central_variance(dist: Any, params: tuple) -> Any:
    """The variance of ``dist`` at ``params``, for a family without a closed
    form: its second moment less its mean squared where that keeps 13 digits,
    and otherwise the mean squared distance from the mean."""
    mean, second = (dist._moment(k, *params) for k in (1, 2))
    if not onp.isfinite(second):
        return onp.float64(second)
    if not second - mean**2 < _WIDE * second:
        return second - mean**2
    return variance_about(
        lambda x: dist.sf(x, *params),
        lambda x: dist.ff(x, *params),
        lambda p: dist.qf(p, *params),
        lambda s: dist.isf(s, *params),
        (lambda k: dist.df(k, *params)) if dist.discrete else None,
    )


#: The probabilities, of either tail, at whose quantiles the range of
#: :func:`variance_about` is cut.
_CUTS = onp.array(
    [1e-20, 1e-17, 1e-14, 1e-11, 1e-8, 1e-6, 1e-4, 1e-3, 1e-2]
    + [0.03, 0.1, 0.2, 0.3, 0.4, 0.5]
)
#: The most counts a discrete distribution's variance is summed over.
_MOST_COUNTS = 2**20


def variance_about(
    sf: Callable[[Any], Any],
    ff: Callable[[Any], Any],
    qf: Callable[[Any], Any],
    isf: Callable[[Any], Any],
    pmf: Callable[[Any], Any] | None = None,
) -> float:
    r"""The variance of a narrow distribution from its distances to its
    median ``c``, which keep the digits that its times have in common:
    :math:`E[(X - c)^2] - E[X - c]^2`, with :math:`E[(X - c)^2] = 2
    \int_c^\infty (x - c) S\,dx + 2 \int_{-\infty}^c (c - x) F\,dx` and
    :math:`E[X - c] = \int_c^\infty S\,dx - \int_{-\infty}^c F\,dx`. By
    Gauss-Legendre's rule between quantiles, or summed over the counts of a
    discrete distribution (``pmf``)."""
    with onp.errstate(all="ignore"):
        ends = onp.concatenate(
            [onp.asarray(qf(_CUTS)), onp.asarray(isf(_CUTS))]
        )
        centre = float(qf(0.5))
    ends = onp.unique(onp.append(ends[onp.isfinite(ends)], centre))
    if pmf is not None and ends[-1] - ends[0] < _MOST_COUNTS:
        k = onp.arange(ends[0], ends[-1] + 1)
        p = onp.asarray(pmf(k))
        shift = onp.sum((k - centre) * p)
        return float(onp.sum((k - centre) ** 2 * p) - shift**2)
    x, w = onp.polynomial.legendre.leggauss(20)
    half = onp.diff(ends)[:, None] / 2
    away = (ends[:-1, None] - centre) + half * (x + 1)
    at = centre + away.ravel()
    with onp.errstate(all="ignore"):
        tail = onp.where(at > centre, sf(at), ff(at)).reshape(away.shape)
    shift = onp.sum(half * w * onp.sign(away) * tail)
    return float(2.0 * onp.sum(half * w * onp.abs(away) * tail) - shift**2)
