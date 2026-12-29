"""
Numerically stable pieces the continuous distributions are built from.

A distribution's functions lose their accuracy in the tails when they are
formed from a probability that has already rounded to 1, to 0 or to inf:
``-log(sf)`` is -0.0 where ``sf`` rounds to 1, ``log(ff)`` is -inf once
``ff`` underflows, and ``df / sf`` is 0 / 0 once both do (#410, #442,
#443, #444). The helpers here compute the complements and logs directly
(principle 9).

Every ``np.where`` below evaluates each branch only on arguments that
branch is exact and finite on, so that neither the values nor autograd's
gradients of the branch not taken can be NaN: the fits differentiate
these functions.
"""

from collections.abc import Callable
from typing import Any

import numpy as onp
from autograd.extend import defjvp, defvjp, primitive
from autograd.numpy.numpy_vjps import unbroadcast_f
from autograd.tracer import getval, isbox
from scipy.special import erfcx as _sc_erfcx

import surpyval.utils.boxed_numpy as np
from surpyval.univariate.parametric.parametric_fitter import Boxable, Numeric
from surpyval.utils import normal as norm

# ln 2: log(1 - e^-r) is taken as log1p(-e^-r) above it and as
# log(-expm1(-r)) below it, each exact on its own side (Maechler, 2012).
_LN2 = float(np.log(2.0))
# Below this log r, log(1 - e^-r) = log r - r / 2 to double precision (the
# next term is r^2 / 24), and it stays finite after r itself underflows.
_LOG_SMALL = -20.0
# Above this z the normal hazard is its asymptotic series (normal_hazard).
_Z_MILLS = 100.0
_HUGE = float(np.finfo(float).max)
# A ratio below this is taken through the logs: the derivatives that
# autograd takes of its log divide by its square, and those of a density's
# power, beta - 1, by up to its cube, which is 0 to a floating-point number.
_SMALL_RATIO = 1e-100
# Above this z, z^2 e^z, of which the second derivatives of e^z are made, is
# next to the largest number (exp_without_end).
_STEEP = 690.0


def _value(x: Any) -> Any:
    """``x`` as an array of doubles, out of every trace of autograd."""
    while isbox(x):
        x = getval(x)
    return np.asarray(x, dtype=float)


def numpy_for(*values: Any) -> Any:
    """numpy itself where none of ``values`` is traced, and autograd's
    otherwise. They are the same functions; autograd's look for a trace in
    every call, which takes longer than the arithmetic on a few values."""
    for value in values:
        if isbox(value):
            return np
    return onp


def _squares(scale: Boxable) -> bool:
    """Whether the square of the square of ``scale`` is a normal double. The
    first derivative of ``x / scale`` that autograd takes divides by its
    square: at a scale of 1e-161 it has two digits, and the slope of a
    likelihood was -0.62 for 0.07. The second divides by the square of that:
    from a scale of 1e77 on a part of it was 0, and at a peak at an
    ``alpha`` of 1e90 (a covariate far from 0) the likelihood seemed to bend
    upwards (#2532)."""
    size = np.abs(_value(scale))
    return bool(np.all((size > 1e-75) & (size < 1e75)))


@primitive
def _over(x: Boxable, scale: Boxable) -> Boxable:
    """``x / scale``, whose derivatives of every order divide by ``scale``
    once at a time, and by none of its powers."""
    return np.true_divide(x, scale)


defvjp(
    _over,
    lambda ans, x, scale: unbroadcast_f(x, lambda g: _over(g, scale)),
    lambda ans, x, scale: unbroadcast_f(
        scale, lambda g: -_over(g * ans, scale)
    ),
)
defjvp(
    _over,
    lambda g, ans, x, scale: _over(g, scale),
    lambda g, ans, x, scale: -_over(g * ans, scale),
)


@primitive
def _log(scale: Boxable) -> Boxable:
    """The log, with derivatives by :func:`_over`."""
    return np.log(scale)


defvjp(_log, lambda ans, scale: lambda g: _over(g, scale))
defjvp(_log, lambda g, ans, scale: _over(g, scale))


def over(x: Boxable, scale: Boxable) -> Boxable:
    """``x / scale``, with its first two derivatives at any ``scale`` that a
    double holds (:func:`_squares`)."""
    return x / scale if _squares(scale) else _over(x, scale)


def log_scale_of(scale: Boxable) -> Boxable:
    """The log of ``scale``, the same way."""
    return np.log(scale) if _squares(scale) else _log(scale)


def ratio_power(x: Numeric, scale: Boxable, power: Boxable) -> Boxable:
    r"""
    :math:`(x / s)^p`, through the logs where the powers of :math:`s` cannot
    be held (:func:`_squares`) or the cube of :math:`x / s`, so that its
    derivatives have their digits, and so that it is not inf where only
    :math:`x / s` overflows.
    """
    if _squares(scale):
        age, size = _value(x), _value(scale)
        # (one comparison is enough for nearly every call)
        if age.size and age.min() > _SMALL_RATIO * size.max():
            return (x / scale) ** power
        with np.errstate(all="ignore"):
            ratio = age / size
        small = (ratio < _SMALL_RATIO) & (age > 0.0)
        if not np.any(small):
            return (x / scale) ** power
        x_in = np.where(small, scale + np.zeros_like(ratio), x)
        x_small = np.where(small, x, 1.0)
        return np.where(
            small,
            np.exp(power * (np.log(x_small) - np.log(scale))),
            (x_in / scale) ** power,
        )
    age = _value(x)
    after = age > 0.0
    if np.all(after):
        return np.exp(power * (np.log(x) - _log(scale)))
    # 0 to the power whatever the scale is, and nan for an age below 0
    x_in = np.where(after, x, 1.0)
    return np.where(
        after,
        np.exp(power * (np.log(x_in) - _log(scale))),
        np.where(age == 0.0, np.power(0.0, _value(power)), np.nan),
    )


def log_ratio(x: Numeric, scale: Boxable) -> Boxable:
    r"""
    :math:`\ln(x / s)` for :math:`x, s > 0`: the log of the rounded ratio
    where that is a normal double (one rounding, however close
    :math:`x` is to :math:`s`), and :math:`\ln x - \ln s` where the ratio
    overflows or is below ``_SMALL_RATIO``, or a power of :math:`s`
    under- or overflows (:func:`_squares`).
    """
    if not _squares(scale):
        return np.log(x) - _log(scale)
    with np.errstate(over="ignore", under="ignore"):
        ratio = x / scale
    normal = (ratio > _SMALL_RATIO) & (ratio < _HUGE)
    if np.all(normal):
        return np.log(ratio)
    # autograd's ``where`` does not unbroadcast its gradient, so the
    # parameter it selects must have the full shape
    x_in = np.where(normal, x, scale + np.zeros_like(ratio))
    x_out = np.where(normal, 1.0, x)
    return np.where(
        normal, np.log(x_in / scale), np.log(x_out) - np.log(scale)
    )


def exp_without_end(z: Boxable) -> Boxable:
    """``e^z``, whose slopes are 0 where they would pass the largest number.
    What is made of it there, ``exp(-e^z)``, is 0 with every slope 0, and
    came out as 0 times inf: a Gumbel's range to 1e4 on ages of 2 to 5, for
    no end, left its curvature nan (#2515)."""
    at = onp.asarray(getval(z), dtype=float)
    past = at > _STEEP
    if not onp.any(past):
        return np.exp(z)
    with onp.errstate(over="ignore"):
        there = onp.exp(at)
    return np.where(past, there, np.exp(np.where(past, 0.0, z)))[()]


def log1mexp(r: Boxable, log_r: Boxable) -> tuple[Boxable, Boxable]:
    r"""
    :math:`\log(1 - e^{-r})` for :math:`r \geq 0`, and
    :math:`\log((1 - e^{-r}) / r)`, from :math:`r` and :math:`\log r`.

    ``log_r`` carries :math:`r` where it underflows: a Weibull's
    :math:`\log F` at :math:`(x/\alpha)^{\beta} = 10^{-400}` is -921, not
    the -inf of ``log(-expm1(-r))``. At :math:`r = 0` (``log_r`` -inf)
    both are -inf and 0.
    """
    np = numpy_for(r, log_r)
    small = log_r < _LOG_SMALL
    if not np.any(small):
        # the common case, without the branches it does not need
        above = r > _LN2
        if np.all(above):
            mid = np.log1p(-np.exp(-r))
        elif not np.any(above):
            mid = np.log(-np.expm1(-r))
        else:
            mid = np.where(
                above,
                np.log1p(-np.exp(-np.where(above, r, 1.0))),
                np.log(-np.expm1(-np.where(above, 0.5, r))),
            )
        return mid, mid - log_r
    r_mid = np.where(small, 1.0, r)
    mid = np.where(
        r_mid > _LN2,
        np.log1p(-np.exp(-np.where(r_mid > _LN2, r_mid, 1.0))),
        np.log(-np.expm1(-np.where(r_mid > _LN2, 0.5, r_mid))),
    )
    log_r_mid = np.where(small, 0.0, log_r)
    log_r_small = np.where(small, log_r, _LOG_SMALL)
    half_r = np.exp(log_r_small) / 2.0
    value = np.where(small, log_r_small - half_r, mid)
    ratio = np.where(small, -half_r, mid - log_r_mid)
    return value, ratio


@primitive
def _logistic_times(g: Boxable, z: Boxable) -> Boxable:
    """``g`` times the logistic function of ``z``, step for step as autograd
    took it from the formula of :func:`softplus`, whose derivative it is: the
    searches of a GeneralizedF beside its limit, where the terms are 1e8
    times their sum, end elsewhere if its last bits change."""
    size = np.abs(z)
    e = np.exp(-size)
    whole = g * np.where(z > 0, 1.0, np.where(z == 0, 0.5, 0.0))
    # (z over its size, and not its sign, which rounds otherwise)
    return whole - g / (1.0 + e) * e * z / np.where(size > 0, size, 1.0)


def _logistic_slope(z: Boxable) -> Boxable:
    """The slope of the logistic function."""
    return _logistic_times(_logistic_times(1.0, z), -z)


defvjp(
    _logistic_times,
    lambda ans, g, z: lambda h: _logistic_times(h, z),
    lambda ans, g, z: lambda h: h * g * _logistic_slope(z),
)
defjvp(
    _logistic_times,
    lambda h, ans, g, z: _logistic_times(h, z),
    lambda h, ans, g, z: h * g * _logistic_slope(z),
)


@primitive
def softplus(z: Boxable) -> Boxable:
    r"""
    :math:`\log(1 + e^{z})`, without overflow for large :math:`z` and
    without rounding to 0 for very negative :math:`z` (where it is
    :math:`e^{z}`). ``-softplus(-z)`` is the log of the logistic function
    :math:`1 / (1 + e^{-z})`.

    Its derivative is that function, and is given to autograd: taken through
    the ``abs`` and the ``maximum`` of the formula the second derivative was
    0, not 1/4, at :math:`z = 0`, an age at the very middle of a logistic
    law, and lost its digits beside it (#2364).
    """
    # (a primitive's own values are never traced)
    return onp.maximum(z, 0.0) + onp.log1p(onp.exp(-onp.abs(z)))


# (forward mode too, which the bounds take their gradients by)
defvjp(softplus, lambda ans, z: lambda g: _logistic_times(g, z))
defjvp(softplus, lambda g, ans, z: _logistic_times(g, z))


@primitive
def _erfcx(v: Boxable) -> Boxable:
    """The scaled complementary error function, ``exp(v^2) erfc(v)``."""
    return _sc_erfcx(v)


defvjp(
    _erfcx,
    lambda ans, v: lambda g: g * (2.0 * v * ans - 2.0 / np.sqrt(np.pi)),
)

#: Above this z the normal hazard is ``sqrt(2 / pi) / erfcx(z / sqrt 2)``.
_Z_ERFCX = 1.0


def normal_hazard(z: Boxable) -> Boxable:
    r"""
    The standard normal hazard :math:`\phi(z) / (1 - \Phi(z))`.

    The quotient of the density and survival function is 0 / 0 once both
    underflow (#444), and the difference of their logs loses
    :math:`z^2 \epsilon` to cancellation, so above :math:`z = 100` it is
    the asymptotic series of the inverse Mills ratio,
    :math:`z / (1 - z^{-2} + 3 z^{-4} - 15 z^{-6} + 105 z^{-8})`,
    whose next term (:math:`945 z^{-10}`) is below double precision
    there. Between :math:`z = 1` and 100 it is :math:`\sqrt{2 / \pi} /
    \operatorname{erfcx}(z / \sqrt 2)`, which has no cancellation: the
    difference of logs lost 1e-13 of it at z = 43.
    """
    big = z > _Z_MILLS
    mid = (z > _Z_ERFCX) & ~big
    z_small = np.where(big | mid, 0.0, z)
    z_mid = np.where(mid, z, 2.0)
    z_big = np.where(big, z, _Z_MILLS)
    small = np.exp(norm.logpdf(z_small) - norm.logsf(z_small))
    small = np.where(
        mid, np.sqrt(2.0 / np.pi) / _erfcx(z_mid / np.sqrt(2.0)), small
    )
    w = (1.0 / z_big) ** 2
    series = 1.0 - w * (1.0 - 3.0 * w * (1.0 - 5.0 * w * (1.0 - 7.0 * w)))
    return np.where(big, z_big / series, small)


def on_support(
    x: Numeric,
    inside: Boxable,
    at_edge: Boxable | Callable[[], Boxable],
    edge: float = 0.0,
) -> Boxable:
    """
    ``inside`` for x above ``edge``, ``at_edge`` at the edge itself, and
    NaN below it and for a NaN x. ``at_edge`` may be a function of no
    arguments, called only when some x is at or below the edge.

    ``inside`` must be computed with the points at and below the edge
    replaced by a point inside, so that no branch sees, say, a log of 0.
    The public functions are guarded below the support already
    (``parametric_fitter._support_guarded``); the NaN here only keeps an
    internal call honest.
    """
    out: Any
    if np.all(x > edge):
        out = inside
    else:
        # autograd's ``where`` does not unbroadcast its gradient, so a
        # parameter-dependent ``at_edge`` must have the full shape.
        if callable(at_edge):
            at_edge = at_edge()
        at_edge = at_edge + np.zeros_like(inside)
        out = np.where(x > edge, inside, np.where(x == edge, at_edge, np.nan))
    # a scalar in, a scalar out (a 0-d where is an array)
    return out[()] if hasattr(out, "shape") else out


def positive_or_one(x: Numeric) -> Numeric:
    """``x`` with the points at or below 0 (and NaN) replaced by 1, a
    stand-in inside the support for ``on_support`` to overwrite."""
    if np.all(x > 0):
        return x
    return np.where(x > 0, x, 1.0)


def power_at_zero(power: Boxable, scale: Boxable) -> tuple[Boxable, Boxable]:
    r"""
    The limit at :math:`x = 0` of :math:`c\,x^{p}` and of its log, for a
    density or hazard that behaves like that there: :math:`(\infty,
    \infty)` for :math:`p < 0`, :math:`(c, \ln c)` for :math:`p = 0` and
    :math:`(0, -\infty)` for :math:`p > 0`. ``scale`` is :math:`\ln c`.

    The formulas themselves are :math:`0 \cdot \log 0` = NaN there at
    :math:`p = 0` (a Weibull with shape 1, #444).
    """
    log_value = np.where(
        power < 0, np.inf, np.where(power == 0, scale, -np.inf)
    )
    value = np.where(
        power < 0,
        np.inf,
        np.where(power == 0, np.exp(np.where(power == 0, scale, 0.0)), 0.0),
    )
    return value, log_value
