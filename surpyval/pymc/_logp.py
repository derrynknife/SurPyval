"""The log density, log survival and log CDF of each supported family
as pytensor expressions, in SurPyval's parameterisation.

Each family is a ``Family`` of three functions ``f(pt, x, *params)``
taking the ``pytensor.tensor`` module, the times (a numpy array, never
traced) and the parameters (tensors, broadcastable against ``x``). They
are written in the stable forms SurPyval's own ``log_df``, ``log_sf`` and
``log_ff`` use: ``log1mexp`` for ``log(1 - exp(-H))``, ``softplus`` for
the logistic families and the scaled complementary error function for the
normal tails. Where a formula has two branches, each branch is evaluated
only at arguments it is finite on (a stand-in elsewhere), so that the
branch ``switch`` discards cannot put a NaN into a gradient.

pytensor is imported by the caller, never here.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

_LOG2 = math.log(2.0)
_HALF_LOG_2PI = 0.5 * math.log(2.0 * math.pi)
_SQRT2 = math.sqrt(2.0)


@dataclass(frozen=True)
class Family:
    """The three log functions of one family, each ``f(pt, x, *params)``,
    and ``centre(pt, *params)``: a point inside the support where ``F``
    and ``S`` are both strictly between 0 and 1 (and their logs have
    finite derivatives) for any parameters, the stand-in at which a
    window's bound is evaluated where the bound itself must not be.
    ``large``: whether the graphs of ``F`` and ``S`` are so large that they
    are better worked out for several ages at once.
    ``log_tails(pt, x, *params)``: ``(log S, log F)`` together, of a family
    whose logs, and density, are right however far out ``x`` is
    (``_exact``); ``None`` of the others."""

    log_df: Callable[..., Any]
    log_sf: Callable[..., Any]
    log_ff: Callable[..., Any]
    centre: Callable[..., Any]
    large: bool = False
    log_tails: Callable[..., Any] | None = None


def negated(pt: Any, truth: Any) -> Any:
    """Whether ``truth`` is false. Not ``~truth``: where pytensor 2 finds no
    C compiler it may work that out on Python's own ``True``, to -2, which
    counts as true."""
    return pt.eq(truth, np.array(False))


def log1mexp(pt: Any, d: Any) -> Any:
    """``log(1 - exp(d))`` for ``d <= 0``, exact at both ends (Maechler,
    2012): ``log(-expm1(d))`` above ``-log 2`` and ``log1p(-exp(d))``
    below it, each fed only the arguments of its own branch."""
    near = d > -_LOG2
    # (next to 0 by the first terms of its series: pytensor makes an op of its
    # own of log(-expm1(d)), whose slope there is NaN where JAX takes it)
    tiny = d > -1e-6
    d_near = pt.switch(pt.and_(near, negated(pt, tiny)), d, -0.5)
    d_far = pt.switch(near, -1.0, d)
    d_tiny = pt.switch(tiny, d, -1e-6)
    by_series = pt.log(-d_tiny) + d_tiny / 2.0
    return pt.switch(
        tiny,
        by_series,
        pt.switch(near, pt.log(-pt.expm1(d_near)), pt.log1p(-pt.exp(d_far))),
    )


def _log_ndtr(pt: Any, z: Any) -> Any:
    """``log Phi(z)``, the standard normal log CDF, accurate in both
    tails: through ``erfcx`` below -1 (where ``Phi`` underflows) and
    ``log1p(-erfc(z / sqrt 2) / 2)`` above it."""
    low = z < -1.0
    z_low = pt.switch(low, z, -1.0)
    z_high = pt.switch(low, 0.0, z)
    lower = pt.log(pt.erfcx(-z_low / _SQRT2) / 2.0) - z_low**2 / 2.0
    upper = pt.log1p(-pt.erfc(z_high / _SQRT2) / 2.0)
    return pt.switch(low, lower, upper)


def _normal_log_pdf(pt: Any, z: Any, sigma: Any) -> Any:
    return -(z**2) / 2.0 - pt.log(sigma) - _HALF_LOG_2PI


# Weibull: alpha (scale), beta (shape); H = (x / alpha) ** beta
def _weibull_h(pt: Any, x: Any, alpha: Any, beta: Any) -> Any:
    return pt.exp(beta * (pt.log(x) - pt.log(alpha)))


WEIBULL = Family(
    log_df=lambda pt, x, alpha, beta: (
        pt.log(beta)
        - pt.log(alpha)
        + (beta - 1.0) * (pt.log(x) - pt.log(alpha))
        - _weibull_h(pt, x, alpha, beta)
    ),
    log_sf=lambda pt, x, alpha, beta: -_weibull_h(pt, x, alpha, beta),
    log_ff=lambda pt, x, alpha, beta: log1mexp(
        pt, -_weibull_h(pt, x, alpha, beta)
    ),
    centre=lambda pt, alpha, beta: alpha,
)

# Exponential: failure_rate
EXPONENTIAL = Family(
    log_df=lambda pt, x, rate: pt.log(rate) - rate * x,
    log_sf=lambda pt, x, rate: -rate * x,
    log_ff=lambda pt, x, rate: log1mexp(pt, -rate * x),
    centre=lambda pt, rate: 1.0 / rate,
)


# Gompertz: shape a, rate b; H = (b / a) expm1(a x), and b x times the
# series of expm1(y) / y below |a x| = 1e-3, so that it is exact through
# a = 0 (as surpyval's own)
def _gompertz_h(pt: Any, x: Any, a: Any, b: Any) -> Any:
    y = a * x
    small = pt.abs(y) < 1e-3
    # (stand-ins that are not 0, for the reason given at ``_gg_stirlerr``)
    ys = pt.switch(small, y, 5e-4)
    series = 1.0 + ys * (
        1.0 / 2 + ys * (1.0 / 6 + ys * (1.0 / 24 + ys * (1.0 / 120)))
    )
    a_l = pt.switch(small, 1.0, a)
    x_l = pt.switch(small, 1.0, x)
    return pt.switch(small, b * x * series, b / a_l * pt.expm1(a_l * x_l))


def _gompertz_centre(pt: Any, a: Any, b: Any) -> Any:
    """Where ``H`` is ``log 2``, the median: ``H(1 / b)`` overflows for a
    steep hazard. A hazard that falls so fast that there may be no median
    has ``H`` below ``log 2``, and above 0, at the exponential's."""
    y = _LOG2 * a / b
    curved = (y > 1e-6) | ((y < -1e-6) & (y > -0.5))
    y_c = pt.switch(curved, y, 1.0)
    return _LOG2 / b * pt.switch(curved, pt.log1p(y_c) / y_c, 1.0)


GOMPERTZ = Family(
    log_df=lambda pt, x, a, b: pt.log(b) + a * x - _gompertz_h(pt, x, a, b),
    log_sf=lambda pt, x, a, b: -_gompertz_h(pt, x, a, b),
    log_ff=lambda pt, x, a, b: log1mexp(pt, -_gompertz_h(pt, x, a, b)),
    centre=_gompertz_centre,
)


# InverseGaussian: mu (mean), lam (shape); a, b = sqrt(lam / x) (x / mu -+ 1).
# F = Phi(a) + e^{2 lam / mu} Phi(-b), added in logs; above the mean
# S = phi(a) (M(a) - M(b)), M Mills' ratio, as surpyval's own
def _ig_ab(pt: Any, x: Any, mu: Any, lam: Any) -> Any:
    # x = inf, where both are +inf, from a stand-in (0 * inf is NaN)
    top = pt.isinf(x)
    x_in = pt.switch(top, 1.0, x)
    r = pt.sqrt(lam / x_in)
    a = pt.switch(top, math.inf, r * (x_in / mu - 1.0))
    return a, pt.switch(top, math.inf, r * (x_in / mu + 1.0))


def _ig_log_ff(pt: Any, x: Any, mu: Any, lam: Any) -> Any:
    a, b = _ig_ab(pt, x, mu, lam)
    # (the first term is the larger. Not logaddexp, whose slopes in the
    # pytensor of PyMC 5 are 0 / 0 where both terms are below exp(-745))
    first = _log_ndtr(pt, a)
    second = 2.0 * lam / mu + _log_ndtr(pt, -b)
    return first + pt.softplus(second - first)


def _ig_log_sf(pt: Any, x: Any, mu: Any, lam: Any) -> Any:
    a, b = _ig_ab(pt, x, mu, lam)
    above = a > 0
    a_up = pt.switch(above, a, 1.0)
    b_up = pt.switch(above, b, 2.0)
    mills = math.sqrt(math.pi / 2.0)
    up = (
        -(a_up**2) / 2.0
        - _HALF_LOG_2PI
        + pt.log(
            mills * pt.erfcx(a_up / _SQRT2) - mills * pt.erfcx(b_up / _SQRT2)
        )
    )
    x_dn = pt.switch(above, 0.5 * mu + 0.0 * x, x)
    down = log1mexp(pt, _ig_log_ff(pt, x_dn, mu, lam))
    return pt.switch(above, up, down)


INVERSE_GAUSSIAN = Family(
    log_df=lambda pt, x, mu, lam: (
        0.5 * (pt.log(lam) - math.log(2.0 * math.pi))
        - 1.5 * pt.log(x)
        - lam * (x - mu) ** 2 / (2.0 * mu**2 * x)
    ),
    log_sf=_ig_log_sf,
    log_ff=_ig_log_ff,
    centre=lambda pt, mu, lam: mu,
    log_tails=lambda pt, x, mu, lam: (
        _ig_log_sf(pt, x, mu, lam),
        _ig_log_ff(pt, x, mu, lam),
    ),
)


# BirnbaumSaunders: alpha (shape), beta (scale, the median); F = Phi(xi),
# xi = (x - beta) / (alpha sqrt(x) sqrt(beta)), as surpyval's own; at
# x = inf, where that is inf / inf, from a stand-in
def _bs_xi(pt: Any, x: Any, a: Any, b: Any) -> Any:
    top = pt.isinf(x)
    x_in = pt.switch(top, 1.0, x)
    xi = (x_in - b) / (a * pt.sqrt(x_in) * pt.sqrt(b))
    return pt.switch(top, math.inf, xi)


BIRNBAUM_SAUNDERS = Family(
    log_df=lambda pt, x, a, b: (
        -(_bs_xi(pt, x, a, b) ** 2) / 2.0
        - _HALF_LOG_2PI
        + pt.log(x + b)
        - pt.log(2.0 * a)
        - 0.5 * pt.log(b)
        - 1.5 * pt.log(x)
    ),
    log_sf=lambda pt, x, a, b: _log_ndtr(pt, -_bs_xi(pt, x, a, b)),
    log_ff=lambda pt, x, a, b: _log_ndtr(pt, _bs_xi(pt, x, a, b)),
    centre=lambda pt, a, b: b,
)

# Rayleigh: sigma; H = x ** 2 / (2 sigma ** 2)
RAYLEIGH = Family(
    log_df=lambda pt, x, sigma: (
        pt.log(x) - 2.0 * pt.log(sigma) - x**2 / (2.0 * sigma**2)
    ),
    log_sf=lambda pt, x, sigma: -(x**2) / (2.0 * sigma**2),
    log_ff=lambda pt, x, sigma: log1mexp(pt, -(x**2) / (2.0 * sigma**2)),
    centre=lambda pt, sigma: sigma,
)

# Normal: mu, sigma
NORMAL = Family(
    log_df=lambda pt, x, mu, sigma: _normal_log_pdf(
        pt, (x - mu) / sigma, sigma
    ),
    log_sf=lambda pt, x, mu, sigma: _log_ndtr(pt, -(x - mu) / sigma),
    log_ff=lambda pt, x, mu, sigma: _log_ndtr(pt, (x - mu) / sigma),
    centre=lambda pt, mu, sigma: mu,
)

# LogNormal: mu, sigma of log(x)
LOGNORMAL = Family(
    log_df=lambda pt, x, mu, sigma: (
        _normal_log_pdf(pt, (pt.log(x) - mu) / sigma, sigma) - pt.log(x)
    ),
    log_sf=lambda pt, x, mu, sigma: _log_ndtr(pt, -(pt.log(x) - mu) / sigma),
    log_ff=lambda pt, x, mu, sigma: _log_ndtr(pt, (pt.log(x) - mu) / sigma),
    centre=lambda pt, mu, sigma: pt.exp(mu),
)


# Gamma: alpha (shape), beta (rate)
def _still() -> Any:
    """What keeps a value and takes its slopes away: pytensor's
    ``disconnected_grad``, or our own on the pytensor of PyMC 5, where it does
    not last (``_still.py``)."""
    from importlib import import_module

    if not old_pytensor():
        return import_module("pytensor.gradient").disconnected_grad
    return import_module("surpyval.pymc._still").still


def old_pytensor() -> bool:
    """Whether this is the pytensor of PyMC 5."""
    from importlib import import_module

    return int(import_module("pytensor").__version__.split(".")[0]) < 3


def _fixed(value: Any) -> bool:
    """Whether a tensor is worked out from numbers alone."""
    from importlib import import_module

    constant = import_module("pytensor.graph.basic").Constant
    left, seen = [value], set()
    while left:
        v = left.pop()
        if v in seen or isinstance(v, constant):
            continue
        seen.add(v)
        if getattr(v, "owner", None) is None:
            return False
        left.extend(v.owner.inputs)
    return True


def _with_slopes(pt: Any, *of: Any) -> Any:
    """0, with the ``slope`` given in each ``(less, slope)``, ``less`` a
    variable less its own value.

    The second derivatives are not given: they would be 0, and wrong without
    a word. So there is a term beside it that is 0 with slopes of 0, and that
    has no second derivative, in one of the variables or in two: pytensor has
    none of ``gammainc`` in the shape, and says so. With PyMC 5 it is NaN (the
    term is lighter there; numba, which runs PyMC 6, takes NaN for a number
    that cannot be)."""
    out = sum(slope * less for less, slope in of)
    less = sum(less for less, _ in of)
    if old_pytensor():
        return out + pt.abs(less) ** 1.5
    refuses = pt.gammainc(1.0 + less, 1.0)
    return out + less * (refuses - _still()(refuses))


def _gamma_pq(pt: Any, a: Any, y: Any, fixed: bool = False) -> Any:
    """The regularised incomplete gamma functions ``(P(a, y), Q(a, y))``.

    Q has its value from ``gammaincc`` (exact in the upper tail) and its
    derivative from ``-P(a, y)``'s: pytensor's derivative of ``gammaincc`` in
    ``a`` was off by about 0.2% where ``P`` is near 1, that of ``gammainc``
    was not, and ``dQ = -dP``.

    The pytensor of PyMC 5 has the slope of both in ``a`` wrong in the tails,
    and NaN from a shape of a few hundred (pytensor's issue 2579, mended
    since). There the slope is a difference of the fourth order of the smaller
    of the two, good to 1e-8.

    At a ``fixed`` shape the slopes in ``y`` are all there is, and pytensor
    has those right, and their derivatives."""
    from importlib import import_module

    if fixed:
        return pt.gammainc(a, y), pt.gammaincc(a, y)
    still = _still()
    if hasattr(import_module("pytensor.scalar.math"), "_gammainc_grad_series"):
        p = pt.gammainc(a, y)
        return p, still(pt.gammaincc(a, y)) + still(p) - p
    # (given as it is, and not as an op with a gradient of its own: PyMC
    # puts what is inside such an op in its place before it differentiates)
    a_, y_ = still(a), still(y)
    safe = pt.switch(y_ > 0, y_, 1.0)
    # a step of 0.3% of the scale on which log P changes
    apart = pt.switch(y_ > 0, pt.abs(pt.log(safe) - pt.log(a_)), 0.0)
    step = 0.003 / (1.0 / a_ + 1.0 / pt.sqrt(a_) + apart)
    # (the other of the two is asked for at 0, where it costs nothing)
    upper = y_ > a_
    y_p, y_q = pt.switch(upper, 0.0, y_), pt.switch(upper, y_, 0.0)
    p, q = 0.0, 0.0
    for k, weight in ((1, 8.0), (2, -1.0)):
        up, down = a_ + k * step, a_ - k * step
        p = p + weight * (pt.gammainc(up, y_p) - pt.gammainc(down, y_p))
        q = q + weight * (pt.gammaincc(down, y_q) - pt.gammaincc(up, y_q))
    by_a = pt.switch(upper, q, p) / (12.0 * step)
    by_y = pt.switch(
        y_ > 0, pt.exp((a_ - 1.0) * pt.log(safe) - y_ - pt.gammaln(a_)), 0.0
    )
    change = _with_slopes(pt, (a - a_, still(by_a)), (y - y_, still(by_y)))
    return (
        still(pt.gammainc(a_, y_)) + change,
        still(pt.gammaincc(a_, y_)) - change,
    )


#: How far below 1 the bound ``exp(-_FAR)`` on a tail's probability is where
#: its log is worked out as one. (A double is 0 below ``exp(-745)``, but the
#: slopes of ``gammainc`` in the shape are wrong long before that in the
#: pytensor of PyMC 5. The nodes have the log and its slopes to 1e-12 here.)
_FAR = 30.0
_LAGUERRE = 10
_NEXT_TO_0 = 1e-250


def _put_back(pt: Any, like: Any, at: Any, values: Any) -> Any:
    """0 in the shape of ``like``, with the ``values`` at the places ``at`` of
    it flattened."""
    out = pt.set_subtensor(
        pt.zeros_like(like, dtype=float).flatten()[at], values
    )
    return out if like.ndim == 1 else out.reshape(like.shape, ndim=like.ndim)


def _log_gamma_tails(pt: Any, a: Any, y: Any, log_y: Any, shape: Any) -> Any:
    """``(log P(a, y), log Q(a, y))``; ``y`` may round to 0, its log
    not. Where the parameter ``shape`` that ``a`` is made of is a number, the
    second derivatives are right too.

    Far from the mode the smaller of the two rounds to 0, and its slopes are
    lost sooner. There (where the bound ``exp(a - y + a log(y / a))`` on it is
    below ``exp(-_FAR)``) its log is that of the density at ``y`` plus the log
    of the integral, away from the mode, of the density over that at ``y``. In
    the log of the variable it falls nearly as an exponential, so a few nodes
    of Gauss and Laguerre have it to rounding."""
    from importlib import import_module

    from numpy.polynomial.laguerre import laggauss

    still = _still()
    fixed = _fixed(shape)
    a = still(a) if fixed else a

    def held_still(value: Any) -> Any:
        """(At a fixed shape pytensor differentiates it all itself.)"""
        return value if fixed else still(value)

    a, y = a + pt.zeros_like(y), y + pt.zeros_like(a)
    log_y = log_y + pt.zeros_like(a)
    a_, y_, log_y_ = still(a), still(y), still(log_y)
    # (next to 0 the density over that at y is 1 there, and the form exact)
    far = pt.or_(y_ - a_ - a_ * (log_y_ - pt.log(a_)) > _FAR, y_ < _NEXT_TO_0)
    # by the incomplete gamma functions (at (1, 1) on the other rows)
    a_n, y_n = pt.switch(far, 1.0, a), pt.switch(far, 1.0, y)
    p, q = _gamma_pq(pt, a_n, y_n, fixed)
    log_p, log_q = pt.log(p), pt.log(q)
    # The rows that are far out, as a rule none (under JAX all of them, the
    # others at Q(1, 600), and dropped)
    where = far.flatten()
    at = import_module("surpyval.pymc._rows").rows_first(where)
    held = where[at]
    a_r, log_r = a.flatten()[at], log_y.flatten()[at]
    a_f = pt.switch(held, still(a_r), 1.0)
    y_f = pt.switch(held, held_still(y.flatten()[at]), 600.0)
    log_f = pt.switch(held, held_still(log_r), math.log(600.0))
    above = y_f > a_f
    t, weight = laggauss(_LAGUERRE)
    # log s = log y +- t / gap
    gap = pt.abs(y_f - a_f)
    u = pt.shape_padright(pt.switch(above, 1.0, -1.0) / gap) * t
    part = pt.exp(-pt.shape_padright(y_f) * (pt.expm1(u) - u))
    whole = pt.dot(part, weight)
    tail = a_f * log_f - y_f - pt.gammaln(a_f) - pt.log(gap) + pt.log(whole)
    if not fixed:
        # Its slopes: the mean of log s beyond y less digamma(a), and in log
        # y the density times y over the probability. (Given as they are:
        # pytensor takes minutes over what it makes of them.)
        by_a = log_f + pt.dot(part * u, weight) / whole - pt.psi(a_f)
        by_y = pt.switch(above, -1.0, 1.0) * gap / whole
        tail = still(tail) + _with_slopes(
            pt,
            (a_r - still(a_r), still(by_a)),
            (log_r - still(log_r), still(by_y)),
        )
    rest = pt.log1p(-pt.exp(tail))

    return (
        pt.switch(
            far, _put_back(pt, far, at, pt.switch(above, rest, tail)), log_p
        ),
        pt.switch(
            far, _put_back(pt, far, at, pt.switch(above, tail, rest)), log_q
        ),
    )


def _gamma_log_tails(pt: Any, x: Any, alpha: Any, beta: Any) -> Any:
    log_p, log_q = _log_gamma_tails(
        pt, alpha, beta * x, pt.log(beta) + pt.log(x), alpha
    )
    return log_q, log_p


GAMMA = Family(
    log_df=lambda pt, x, alpha, beta: (
        alpha * pt.log(beta)
        + (alpha - 1.0) * pt.log(x)
        - beta * x
        - pt.gammaln(alpha)
    ),
    log_sf=lambda pt, x, alpha, beta: _gamma_log_tails(pt, x, alpha, beta)[0],
    log_ff=lambda pt, x, alpha, beta: _gamma_log_tails(pt, x, alpha, beta)[1],
    centre=lambda pt, alpha, beta: alpha / beta,
    log_tails=_gamma_log_tails,
)


# LogLogistic: alpha (scale), beta (shape); z = beta * log(x / alpha)
def _loglogistic_z(pt: Any, x: Any, alpha: Any, beta: Any) -> Any:
    return beta * (pt.log(x) - pt.log(alpha))


LOGLOGISTIC = Family(
    log_df=lambda pt, x, alpha, beta: (
        pt.log(beta)
        - pt.log(x)
        - pt.softplus(_loglogistic_z(pt, x, alpha, beta))
        - pt.softplus(-_loglogistic_z(pt, x, alpha, beta))
    ),
    log_sf=lambda pt, x, alpha, beta: -pt.softplus(
        _loglogistic_z(pt, x, alpha, beta)
    ),
    log_ff=lambda pt, x, alpha, beta: -pt.softplus(
        -_loglogistic_z(pt, x, alpha, beta)
    ),
    centre=lambda pt, alpha, beta: alpha,
)

# Gumbel (smallest extreme value): mu, sigma; H = exp((x - mu) / sigma)
GUMBEL = Family(
    log_df=lambda pt, x, mu, sigma: (
        (x - mu) / sigma - pt.exp((x - mu) / sigma) - pt.log(sigma)
    ),
    log_sf=lambda pt, x, mu, sigma: -pt.exp((x - mu) / sigma),
    log_ff=lambda pt, x, mu, sigma: log1mexp(pt, -pt.exp((x - mu) / sigma)),
    centre=lambda pt, mu, sigma: mu,
)

# Logistic: mu, sigma
LOGISTIC = Family(
    log_df=lambda pt, x, mu, sigma: (
        -pt.log(sigma)
        - pt.softplus((x - mu) / sigma)
        - pt.softplus(-(x - mu) / sigma)
    ),
    log_sf=lambda pt, x, mu, sigma: -pt.softplus((x - mu) / sigma),
    log_ff=lambda pt, x, mu, sigma: -pt.softplus(-(x - mu) / sigma),
    centre=lambda pt, mu, sigma: mu,
)

# GeneralizedGamma: mu, sigma (of the log time) and Q, Prentice's form;
# w = (ln x - mu) / sigma, q = 1 / Q^2 and the gamma variable u = q e^{Qw}.
# As surpyval's own (``generalized_gamma.py``): near the lognormal (|Q| <
# 0.1, |eta| <= 1) the tails from Temme's uniform expansion, written in
# (w, Q) so it is exact through Q = 0, where the library's incomplete
# gamma functions at shapes of 1e4 and more lose their digits; elsewhere
# (shapes of 100 and less) from the incomplete gamma at shape q, as the
# Gamma family's.
_STIRLING = (
    1.0 / 12.0,
    -1.0 / 360.0,
    1.0 / 1260.0,
    -1.0 / 1680.0,
    1.0 / 1188.0,
    -691.0 / 360360.0,
    1.0 / 156.0,
)
_H_SERIES = tuple(1.0 / math.factorial(n + 2) for n in range(10))


# The stand-ins below (the values a branch sees on the points it does not
# own) are never 0: pytensor's rewrite ``local_mul_switch_sink`` moves
# every product with a ``switch`` that has a zero branch inside it, and
# on these nested sums that took minutes to compile.
def _gg_stirlerr(pt: Any, z: Any) -> Any:
    """``ln Gamma(q) - (q - 1/2) ln q + q - ln sqrt(2 pi)`` at ``q = 1/z``,
    0 at ``z = 0``: Stirling's series for ``q >= 10``."""
    small = z <= 0.1
    zs = pt.switch(small, z, 0.05)
    z2 = zs * zs
    series = _polynomials(pt, z2, np.array(_STIRLING)[:, None])[..., 0]
    q = 1.0 / pt.switch(small, 1.0, z)
    direct = pt.gammaln(q) - (q - 0.5) * pt.log(q) + q - _HALF_LOG_2PI
    return pt.switch(small, series * zs, direct)


def _gg_h(pt: Any, y: Any, chain: bool = False) -> Any:
    """``(e^y - 1 - y) / y^2``, 1/2 at 0. (Its series by a ``chain`` of
    products is faster to run; for the density, whose graph is small.)"""
    small = pt.abs(y) < 0.1
    ys = pt.switch(small, y, 0.05)
    yl = pt.switch(small, 1.0, y)
    if chain:
        series: Any = _H_SERIES[-1]
        for c in reversed(_H_SERIES[:-1]):
            series = series * ys + c
    else:
        series = _polynomials(pt, ys, np.array(_H_SERIES)[:, None])[..., 0]
    return pt.switch(small, series, (pt.expm1(yl) - yl) / yl**2)


def _gg_w(pt: Any, x: Any, mu: Any, sigma: Any) -> Any:
    return (pt.log(x) - mu) / sigma


def _gg_log_df(pt: Any, x: Any, mu: Any, sigma: Any, Q: Any) -> Any:
    w = _gg_w(pt, x, mu, sigma)
    return (
        -_HALF_LOG_2PI
        - _gg_stirlerr(pt, Q * Q)
        - (w * w) * _gg_h(pt, Q * w, chain=True)
        - pt.log(sigma)
        - pt.log(x)
    )


def _polynomials(pt: Any, x: Any, table: np.ndarray) -> Any:
    """The polynomials in ``x`` whose coefficients, from the constant on, are
    the columns of ``table``, along a last axis. (The constant apart: the
    slope of ``x^0`` at 0 is not a number.)"""
    powers = pt.shape_padright(x) ** np.arange(1.0, len(table))
    return table[0] + pt.dot(powers, table[1:])


def _gg_temme_sum(pt: Any, eta: Any, Q: Any) -> Any:
    """``sum_k c_k(eta) Q^(2k)``, as two products with the table of
    coefficients rather than nested Horner sums or chains of powers (a graph
    of a few nodes, and slopes of a few more, instead of thousands)."""
    from surpyval.univariate.parametric.distributions._temme import TEMME

    table = np.array(TEMME, dtype=float)
    ck = _polynomials(pt, eta, table.T)
    q2 = pt.shape_padright(Q * Q) ** np.arange(1.0, len(table))
    return ck[..., 0] + pt.sum(ck[..., 1:] * q2, axis=-1)


#: The log of the most that the GeneralizedGamma's gamma variable is
_LOG_MOST = 680.0


def _gg_tails(pt: Any, x: Any, mu: Any, sigma: Any, Q: Any) -> Any:
    """``(ln S, ln F)``."""
    from importlib import import_module

    from surpyval.univariate.parametric.distributions._temme import (
        ETA_MAX,
        Q_MAX,
    )

    still = _still()
    w = _gg_w(pt, x, mu, sigma)
    held_Q = still(Q)
    y = held_Q * still(w)
    eta = y * pt.sqrt(_gg_h(pt, y, chain=True)) * _SQRT2
    temme = (pt.abs(held_Q) < Q_MAX) & (pt.abs(eta) <= ETA_MAX)
    # Temme's expansion, for the rows that it serves (under JAX for all of
    # them, the others at (1, 0.05), and dropped)
    where = temme.flatten()
    at = import_module("surpyval.pymc._rows").rows_first(where)
    w_t = pt.switch(where[at], (w + pt.zeros_like(y)).flatten()[at], 1.0)
    Q_t = pt.switch(where[at], (Q + pt.zeros_like(y)).flatten()[at], 0.05)
    y_t = Q_t * w_t
    h_t = _gg_h(pt, y_t)
    r_t = pt.sqrt(h_t)
    zeta = w_t * r_t
    upper = zeta >= 0
    sign = pt.switch(upper, 1.0, -1.0)
    # (not ``abs``, whose slope is 0 at an age of exactly ``exp(mu)``)
    bracket = 0.5 * pt.erfcx(sign * zeta) + sign * Q_t * _gg_temme_sum(
        pt, y_t * r_t * _SQRT2, Q_t
    ) / math.sqrt(2.0 * math.pi)
    small_t = -(w_t * w_t) * h_t + pt.log(bracket)
    big_t = log1mexp(pt, small_t)
    s_t = _put_back(pt, temme, at, pt.switch(upper, small_t, big_t))
    f_t = _put_back(pt, temme, at, pt.switch(upper, big_t, small_t))
    # the incomplete gamma at shape q elsewhere, as the Gamma family's
    Q_c = pt.switch(temme, 0.5, Q)
    w_c = pt.switch(temme, 1.0, w)
    q = 1.0 / (Q_c * Q_c)
    # (past the largest double u goes on in a straight line: there S is 0 to
    # any likelihood, but has a log that falls)
    log_u = pt.log(q) + Q_c * w_c
    beyond = pt.maximum(log_u - _LOG_MOST, 0.0)
    u = pt.exp(pt.minimum(log_u, _LOG_MOST)) * (1.0 + beyond)
    log_p, log_q = _log_gamma_tails(pt, q, u, log_u, Q)
    positive = Q_c > 0
    s_c = pt.switch(positive, log_q, log_p)
    f_c = pt.switch(positive, log_p, log_q)
    return pt.switch(temme, s_t, s_c), pt.switch(temme, f_t, f_c)


GENERALIZED_GAMMA = Family(
    log_df=_gg_log_df,
    log_sf=lambda pt, x, mu, sigma, Q: _gg_tails(pt, x, mu, sigma, Q)[0],
    log_ff=lambda pt, x, mu, sigma, Q: _gg_tails(pt, x, mu, sigma, Q)[1],
    centre=lambda pt, mu, sigma, Q: pt.exp(mu),
    large=True,
    log_tails=_gg_tails,
)

# By SurPyval's distribution name (``dist.name``).
FAMILIES: dict[str, Family] = {
    "Weibull": WEIBULL,
    "Exponential": EXPONENTIAL,
    "LogNormal": LOGNORMAL,
    "Gamma": GAMMA,
    "LogLogistic": LOGLOGISTIC,
    "Normal": NORMAL,
    "Gumbel": GUMBEL,
    "Logistic": LOGISTIC,
    "Rayleigh": RAYLEIGH,
    "Gompertz": GOMPERTZ,
    "InverseGaussian": INVERSE_GAUSSIAN,
    "GeneralizedGamma": GENERALIZED_GAMMA,
    "BirnbaumSaunders": BIRNBAUM_SAUNDERS,
}
