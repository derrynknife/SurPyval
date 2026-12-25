"""Moments whose factors leave the range of the doubles where the moment
itself does not: a square of 1e160 is infinite, but not that of 1e160 next to
a scale of 1e-300 (#2043)."""

from __future__ import annotations

import functools
import math
from collections.abc import Callable
from math import comb
from typing import Any

import autograd.numpy as np
import numpy as onp
from autograd.tracer import getval
from scipy.special import zeta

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
