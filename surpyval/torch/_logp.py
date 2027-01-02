"""The log density, log survival and log CDF of each supported family
in torch, in SurPyval's parameterisation.

Each family is a ``Family`` of three functions ``f(torch, x, *params)``
taking the ``torch`` module, the times and the parameters (tensors that
broadcast against each other). They mirror ``surpyval/pymc/_logp.py``
term by term (see DECISIONS.md for why the two are not one), in the
stable forms SurPyval's own ``log_df``, ``log_sf`` and ``log_ff`` use:
``log1mexp`` for ``log(1 - exp(-H))``, ``softplus`` for the logistic
families and the scaled complementary error function for the normal
tails. Where a formula has two branches, each branch is evaluated only
at arguments it is finite on (a stand-in elsewhere), so that the branch
``where`` discards cannot put a NaN into a gradient.

torch is imported by the caller, never here.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from typing import Any

_LOG2 = math.log(2.0)
_HALF_LOG_2PI = 0.5 * math.log(2.0 * math.pi)
_SQRT2 = math.sqrt(2.0)


@dataclass(frozen=True)
class Family:
    """The three log functions of one family, each
    ``f(torch, x, *params)``."""

    log_df: Callable[..., Any]
    log_sf: Callable[..., Any]
    log_ff: Callable[..., Any]


def log1mexp(torch: Any, d: Any) -> Any:
    """``log(1 - exp(d))`` for ``d <= 0``, exact at both ends (Maechler,
    2012): ``log(-expm1(d))`` above ``-log 2`` and ``log1p(-exp(d))``
    below it, each fed only the arguments of its own branch."""
    near = d > -_LOG2
    d_near = torch.where(near, d, -1.0)
    d_far = torch.where(near, -1.0, d)
    return torch.where(
        near, torch.log(-torch.expm1(d_near)), torch.log1p(-torch.exp(d_far))
    )


def softplus(torch: Any, z: Any) -> Any:
    """``log(1 + exp(z))``, exact in both tails (``-logsigmoid(-z)``;
    ``torch.nn.functional.softplus`` returns ``z`` itself above 20, which
    is 2e-9 off there)."""
    return -torch.nn.functional.logsigmoid(-z)


def _log_ndtr(torch: Any, z: Any) -> Any:
    """``log Phi(z)``, the standard normal log CDF, accurate in both
    tails: through ``erfcx`` below -1 (where ``Phi`` underflows) and
    ``log1p(-erfc(z / sqrt 2) / 2)`` above it."""
    low = z < -1.0
    z_low = torch.where(low, z, -1.0)
    z_high = torch.where(low, 0.0, z)
    lower = torch.log(torch.special.erfcx(-z_low / _SQRT2) / 2.0) - (
        z_low**2 / 2.0
    )
    upper = torch.log1p(-torch.special.erfc(z_high / _SQRT2) / 2.0)
    return torch.where(low, lower, upper)


def _normal_log_pdf(torch: Any, z: Any, sigma: Any) -> Any:
    return -(z**2) / 2.0 - torch.log(sigma) - _HALF_LOG_2PI


# Weibull: alpha (scale), beta (shape); H = (x / alpha) ** beta
def _weibull_h(torch: Any, x: Any, alpha: Any, beta: Any) -> Any:
    return torch.exp(beta * (torch.log(x) - torch.log(alpha)))


WEIBULL = Family(
    log_df=lambda torch, x, alpha, beta: (
        torch.log(beta)
        - torch.log(alpha)
        + (beta - 1.0) * (torch.log(x) - torch.log(alpha))
        - _weibull_h(torch, x, alpha, beta)
    ),
    log_sf=lambda torch, x, alpha, beta: -_weibull_h(torch, x, alpha, beta),
    log_ff=lambda torch, x, alpha, beta: log1mexp(
        torch, -_weibull_h(torch, x, alpha, beta)
    ),
)

# Exponential: failure_rate
EXPONENTIAL = Family(
    log_df=lambda torch, x, rate: torch.log(rate) - rate * x,
    log_sf=lambda torch, x, rate: -rate * x,
    log_ff=lambda torch, x, rate: log1mexp(torch, -rate * x),
)


# Gompertz: shape a, rate b; H = (b / a) expm1(a x), and b x times the
# series of expm1(y) / y below |a x| = 1e-3 (as surpyval's own)
def _gompertz_h(torch: Any, x: Any, a: Any, b: Any) -> Any:
    y = a * x
    small = torch.abs(y) < 1e-3
    ys = torch.where(small, y, 0.0)
    series = 1.0 + ys * (
        1.0 / 2 + ys * (1.0 / 6 + ys * (1.0 / 24 + ys * (1.0 / 120)))
    )
    a_l = torch.where(small, 1.0, a)
    x_l = torch.where(small, 0.0, x)
    return torch.where(small, b * x * series, b / a_l * torch.expm1(a_l * x_l))


GOMPERTZ = Family(
    log_df=lambda torch, x, a, b: (
        torch.log(b) + a * x - _gompertz_h(torch, x, a, b)
    ),
    log_sf=lambda torch, x, a, b: -_gompertz_h(torch, x, a, b),
    log_ff=lambda torch, x, a, b: log1mexp(
        torch, -_gompertz_h(torch, x, a, b)
    ),
)


# InverseGaussian: mu (mean), lam (shape); a, b = sqrt(lam / x) (x / mu -+ 1).
# F = Phi(a) + e^{2 lam / mu} Phi(-b), added in logs; above the mean
# S = phi(a) (M(a) - M(b)), M Mills' ratio, as surpyval's own
def _ig_ab(torch: Any, x: Any, mu: Any, lam: Any) -> Any:
    # x = inf, where both are +inf, from a stand-in (0 * inf is NaN)
    top = torch.isinf(x)
    x_in = torch.where(top, 1.0, x)
    r = torch.sqrt(lam / x_in)
    a = torch.where(top, math.inf, r * (x_in / mu - 1.0))
    return a, torch.where(top, math.inf, r * (x_in / mu + 1.0))


def _ig_log_ff(torch: Any, x: Any, mu: Any, lam: Any) -> Any:
    a, b = _ig_ab(torch, x, mu, lam)
    return torch.logaddexp(
        _log_ndtr(torch, a), 2.0 * lam / mu + _log_ndtr(torch, -b)
    )


def _ig_log_sf(torch: Any, x: Any, mu: Any, lam: Any) -> Any:
    a, b = _ig_ab(torch, x, mu, lam)
    above = a > 0
    a_up = torch.where(above, a, 1.0)
    b_up = torch.where(above, b, 2.0)
    mills = math.sqrt(math.pi / 2.0)
    up = (
        -(a_up**2) / 2.0
        - _HALF_LOG_2PI
        + torch.log(
            mills * torch.special.erfcx(a_up / _SQRT2)
            - mills * torch.special.erfcx(b_up / _SQRT2)
        )
    )
    x_dn = torch.where(above, 0.5 * mu + 0.0 * x, x)
    down = log1mexp(torch, _ig_log_ff(torch, x_dn, mu, lam))
    return torch.where(above, up, down)


INVERSE_GAUSSIAN = Family(
    log_df=lambda torch, x, mu, lam: (
        0.5 * (torch.log(lam) - math.log(2.0 * math.pi))
        - 1.5 * torch.log(x)
        - lam * (x - mu) ** 2 / (2.0 * mu**2 * x)
    ),
    log_sf=_ig_log_sf,
    log_ff=_ig_log_ff,
)


# BirnbaumSaunders: alpha (shape), beta (scale, the median); F = Phi(xi),
# xi = (x - beta) / (alpha sqrt(x) sqrt(beta)), as surpyval's own; at
# x = inf, where that is inf / inf, from a stand-in
def _bs_xi(torch: Any, x: Any, a: Any, b: Any) -> Any:
    top = torch.isinf(x)
    x_in = torch.where(top, 1.0, x)
    xi = (x_in - b) / (a * torch.sqrt(x_in) * torch.sqrt(b))
    return torch.where(top, math.inf, xi)


BIRNBAUM_SAUNDERS = Family(
    log_df=lambda torch, x, a, b: (
        -(_bs_xi(torch, x, a, b) ** 2) / 2.0
        - _HALF_LOG_2PI
        + torch.log(x + b)
        - torch.log(2.0 * a)
        - 0.5 * torch.log(b)
        - 1.5 * torch.log(x)
    ),
    log_sf=lambda torch, x, a, b: _log_ndtr(torch, -_bs_xi(torch, x, a, b)),
    log_ff=lambda torch, x, a, b: _log_ndtr(torch, _bs_xi(torch, x, a, b)),
)

# Rayleigh: sigma; H = x ** 2 / (2 sigma ** 2)
RAYLEIGH = Family(
    log_df=lambda torch, x, sigma: (
        torch.log(x) - 2.0 * torch.log(sigma) - x**2 / (2.0 * sigma**2)
    ),
    log_sf=lambda torch, x, sigma: -(x**2) / (2.0 * sigma**2),
    log_ff=lambda torch, x, sigma: log1mexp(torch, -(x**2) / (2.0 * sigma**2)),
)

# Normal: mu, sigma
NORMAL = Family(
    log_df=lambda torch, x, mu, sigma: _normal_log_pdf(
        torch, (x - mu) / sigma, sigma
    ),
    log_sf=lambda torch, x, mu, sigma: _log_ndtr(torch, -(x - mu) / sigma),
    log_ff=lambda torch, x, mu, sigma: _log_ndtr(torch, (x - mu) / sigma),
)

# LogNormal: mu, sigma of log(x)
LOGNORMAL = Family(
    log_df=lambda torch, x, mu, sigma: (
        _normal_log_pdf(torch, (torch.log(x) - mu) / sigma, sigma)
        - torch.log(x)
    ),
    log_sf=lambda torch, x, mu, sigma: _log_ndtr(
        torch, -(torch.log(x) - mu) / sigma
    ),
    log_ff=lambda torch, x, mu, sigma: _log_ndtr(
        torch, (torch.log(x) - mu) / sigma
    ),
)


# Gamma: alpha (shape), beta (rate)
#
# torch's regularised incomplete gamma functions have no derivative in
# the shape, and for a shape above 20 with y within 0.3 of it (relative)
# they are accurate to about 1e-9 only (measured against mpmath with
# torch 2.15: their uniform asymptotic expansion). So P and Q come from
# torch outside that region, with the shape's derivative from a
# difference (``_d_shape``), and from a quadrature of the density inside
# it (``_near_mode``), which autograd differentiates.
_NEAR = (19.5, 0.33)  # the region, a little wider than torch's (20, 0.3)
_NODES = 96
_DROP = 38.0  # the density falls by exp(-38) over the range integrated


def _d_shape(torch: Any, a: Any, y: Any, p: Any, q: Any) -> Any:
    """``dP(a, y) / da`` by differences. ``P`` is smooth in ``a``, so a
    central difference of the log of the smaller of ``P`` and ``Q``
    (which keeps its relative accuracy in that tail), at three steps with
    Richardson's extrapolation (error of order ``h ** 6``), gives it to
    about 1e-11 relative. Where the smaller of the two underflows to 0,
    so does its derivative."""
    lower = p <= q
    # The step: 1% of the scale P varies on, a for a small shape and
    # sqrt(a) for a large one.
    h = 0.01 * a / torch.sqrt(1.0 + a)

    def slope(step: Any) -> Any:
        up = torch.where(
            lower,
            torch.special.gammainc(a + step, y),
            torch.special.gammaincc(a + step, y),
        )
        down = torch.where(
            lower,
            torch.special.gammainc(a - step, y),
            torch.special.gammaincc(a - step, y),
        )
        return (torch.log(up) - torch.log(down)) / (2.0 * step)

    d1, d2, d4 = slope(h), slope(h / 2.0), slope(h / 4.0)
    r1, r2 = (4.0 * d2 - d1) / 3.0, (4.0 * d4 - d2) / 3.0
    d_log = (16.0 * r2 - r1) / 15.0
    small = torch.where(lower, p, q)
    d_small = torch.where(small > 0, small * d_log, 0.0)
    return torch.where(lower, d_small, -d_small)


@cache
def _incomplete_gamma(torch: Any) -> Any:
    """The autograd function ``(a, y) -> (P(a, y), Q(a, y))``: each
    value from torch's own function (exact in its tail), and both
    derivatives from ``P``'s (``dQ = -dP``): the density in ``y``,
    :func:`_d_shape` in ``a``."""

    class IncompleteGamma(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, a: Any, y: Any) -> Any:
            p = torch.special.gammainc(a, y)
            q = torch.special.gammaincc(a, y)
            ctx.save_for_backward(a, y, p, q)
            return p, q

        @staticmethod
        @torch.autograd.function.once_differentiable
        def backward(ctx: Any, grad_p: Any, grad_q: Any) -> Any:
            a, y, p, q = ctx.saved_tensors
            grad = grad_p - grad_q
            grad_a = grad_y = None
            if ctx.needs_input_grad[0]:
                grad_a = grad * _d_shape(torch, a, y, p, q)
            if ctx.needs_input_grad[1]:
                grad_y = grad * torch.exp(
                    (a - 1.0) * torch.log(y) - y - torch.lgamma(a)
                )
            return grad_a, grad_y

    return IncompleteGamma


@cache
def _gauss_legendre() -> tuple:
    from numpy.polynomial.legendre import leggauss

    return leggauss(_NODES)


def _near_mode(torch: Any, a: Any, y: Any) -> Any:
    """``(P, Q)`` for a shape above 19.5 and ``y`` within a third of it:
    the smaller of the two as the integral of the density from ``y``
    away from the mode, over the range on which the density falls by
    ``exp(-_DROP)`` (bounded from its log-concavity), by Gauss-Legendre
    quadrature. The density is written about ``t = a``, with Stirling's
    series for ``log Gamma(a)``, so that nothing of the size of ``a``
    cancels."""
    above = y >= a
    k = 2.0 * _DROP / (a - 1.0)
    # log g(y + s) - log g(y) <= -rate * s - (a - 1) u^2 / (2 (1 + u))
    # above the mode (u = s / y), and <= -rate * s - (a - 1) u^2 / 2
    # below it: the range is the shorter of the two each bound gives.
    rate = torch.abs(1.0 - (a - 1.0) / y)
    # (0 at the mode itself, where the other bound serves: an infinite
    # range there would put a NaN into the gradient)
    rate = torch.where(rate > 0, rate, 1e-3 * torch.sqrt(1.0 / a))
    u = torch.where(above, (k + torch.sqrt(k * k + 4.0 * k)) / 2.0, k.sqrt())
    span = torch.minimum(_DROP / rate, u * y)
    span = torch.where(above, span, torch.minimum(span, y))
    nodes, weights = (
        torch.as_tensor(v, dtype=a.dtype, device=a.device)
        for v in _gauss_legendre()
    )
    half = (span / 2.0).unsqueeze(-1)
    middle = torch.where(above, y + span / 2.0, y - span / 2.0).unsqueeze(-1)
    a_ = a.unsqueeze(-1)
    d = middle + half * nodes - a_  # t - a at each node
    inv = 1.0 / a
    stirling = inv * (
        1.0 / 12.0
        - inv**2 * (1.0 / 360.0 - inv**2 * (1.0 / 1260.0 - inv**2 / 1680.0))
    )
    log_g = (
        (a_ - 1.0) * torch.log1p(d / a_)
        - d
        - (0.5 * torch.log(a) + _HALF_LOG_2PI + stirling).unsqueeze(-1)
    )
    tail = (half * weights * torch.exp(log_g)).sum(-1)
    return torch.where(above, 1.0 - tail, tail), torch.where(
        above, tail, 1.0 - tail
    )


def _gamma_pq(torch: Any, a: Any, y: Any) -> Any:
    """The regularised incomplete gamma functions ``(P(a, y), Q(a, y))``
    with their derivatives in both arguments."""
    a, y = torch.broadcast_tensors(a, y)
    near = (a > _NEAR[0]) & (torch.abs(y - a) < _NEAR[1] * a)
    if not bool(near.any()):
        return _incomplete_gamma(torch).apply(a, y)
    if bool(near.all()):
        return _near_mode(torch, a, y)
    # Each rule on its own rows.
    p_near, q_near = _near_mode(torch, a[near], y[near])
    p_far, q_far = _incomplete_gamma(torch).apply(a[~near], y[~near])
    p = torch.zeros_like(y).masked_scatter(near, p_near)
    q = torch.zeros_like(y).masked_scatter(near, q_near)
    return p.masked_scatter(~near, p_far), q.masked_scatter(~near, q_far)


def _log_far_tail(torch: Any, a: Any, y: Any) -> Any:
    """The log of the smaller of ``P(a, y)`` and ``Q(a, y)`` where that is
    next to nothing, so that ``y`` is far from the mode: the log density at
    ``y`` and the integral, away from the mode, of the density over that at
    ``y``. The integral is by the series for a small ``y / a``, and by
    Gauss-Legendre quadrature elsewhere, over the range on which its
    integrand falls by ``exp(-_DROP)``."""
    log_g = (a - 1.0) * torch.log(y) - y - torch.lgamma(a)
    series = y < 0.1 * a
    # P = y g(y) / a (1 + y / (a + 1) + y^2 / ((a + 1) (a + 2)) + ...)
    y_s = torch.where(series, y, 0.0)
    total = term = torch.ones_like(y)
    for n in range(1, 18):
        term = term * y_s / (a + n)
        total = total + term
    by_series = torch.log(y / a) + torch.log(total)
    # on [y, y + span] above the mode and [y - span, y] below it
    above = y >= a
    y_q = torch.where(series, a + 1.0, y)
    up = above | series
    slope = torch.abs(1.0 - (a - 1.0) / y_q)
    span = _DROP / torch.clamp(slope, max=1.0)
    span = torch.where(up, span, torch.minimum(span, y_q)).detach()
    nodes, weights = (
        torch.as_tensor(v, dtype=a.dtype, device=a.device)
        for v in _gauss_legendre()
    )
    half = (span / 2.0).unsqueeze(-1)
    move = torch.where(up, 1.0, -1.0).unsqueeze(-1) * half * (1.0 + nodes)
    y_ = y_q.unsqueeze(-1)
    fall = (a.unsqueeze(-1) - 1.0) * torch.log1p(move / y_) - move
    by_nodes = torch.log((half * weights * torch.exp(fall)).sum(-1))
    return log_g + torch.where(series, by_series, by_nodes)


def _log_gamma_tail(torch: Any, a: Any, y: Any, upper: Any) -> Any:
    """``log Q(a, y)`` where ``upper``, else ``log P(a, y)``, with their
    derivatives: the logs of :func:`_gamma_pq`, and :func:`_log_far_tail`
    where the one asked for is next to the least number of its type, or below
    it. (Where the other one is, this one is 1 and its log a plain 0: the
    far tail is not worked out, as its slope can be infinite.)"""
    a, y, upper = torch.broadcast_tensors(a, y, upper)
    with torch.no_grad():
        least = torch.finfo(y.dtype).tiny ** 0.8
        p = torch.special.gammainc(a, y)
        q = torch.special.gammaincc(a, y)
        # (a bound at 0 or infinity is no tail)
        inside = (y > 0) & torch.isfinite(y)
        far = inside & (torch.minimum(p, q) < least)
        wanted = far & (upper == (q < p))
    if not bool(far.any()):
        p, q = _gamma_pq(torch, a, y)
        return torch.where(upper, torch.log(q), torch.log(p))
    # (0, with slopes of 0)
    out = 0.0 * (a + torch.where(far, y, 0.0))
    if bool(wanted.any()):
        out = out.masked_scatter(
            wanted, _log_far_tail(torch, a[wanted], y[wanted])
        )
    if bool(far.all()):
        return out
    p, q = _gamma_pq(torch, a[~far], y[~far])
    return out.masked_scatter(
        ~far, torch.where(upper[~far], torch.log(q), torch.log(p))
    )


GAMMA = Family(
    log_df=lambda torch, x, alpha, beta: (
        alpha * torch.log(beta)
        + (alpha - 1.0) * torch.log(x)
        - beta * x
        - torch.lgamma(alpha)
    ),
    log_sf=lambda torch, x, alpha, beta: _log_gamma_tail(
        torch, alpha, beta * x, torch.as_tensor(True, device=x.device)
    ),
    log_ff=lambda torch, x, alpha, beta: _log_gamma_tail(
        torch, alpha, beta * x, torch.as_tensor(False, device=x.device)
    ),
)


# LogLogistic: alpha (scale), beta (shape); z = beta * log(x / alpha)
def _loglogistic_z(torch: Any, x: Any, alpha: Any, beta: Any) -> Any:
    return beta * (torch.log(x) - torch.log(alpha))


LOGLOGISTIC = Family(
    log_df=lambda torch, x, alpha, beta: (
        torch.log(beta)
        - torch.log(x)
        - softplus(torch, _loglogistic_z(torch, x, alpha, beta))
        - softplus(torch, -_loglogistic_z(torch, x, alpha, beta))
    ),
    log_sf=lambda torch, x, alpha, beta: -softplus(
        torch, _loglogistic_z(torch, x, alpha, beta)
    ),
    log_ff=lambda torch, x, alpha, beta: -softplus(
        torch, -_loglogistic_z(torch, x, alpha, beta)
    ),
)

# Gumbel (smallest extreme value): mu, sigma; H = exp((x - mu) / sigma)
GUMBEL = Family(
    log_df=lambda torch, x, mu, sigma: (
        (x - mu) / sigma - torch.exp((x - mu) / sigma) - torch.log(sigma)
    ),
    log_sf=lambda torch, x, mu, sigma: -torch.exp((x - mu) / sigma),
    log_ff=lambda torch, x, mu, sigma: log1mexp(
        torch, -torch.exp((x - mu) / sigma)
    ),
)

# Logistic: mu, sigma
LOGISTIC = Family(
    log_df=lambda torch, x, mu, sigma: (
        -torch.log(sigma)
        - softplus(torch, (x - mu) / sigma)
        - softplus(torch, -(x - mu) / sigma)
    ),
    log_sf=lambda torch, x, mu, sigma: -softplus(torch, (x - mu) / sigma),
    log_ff=lambda torch, x, mu, sigma: -softplus(torch, -(x - mu) / sigma),
)

# GeneralizedGamma: mu, sigma (of the log time) and Q, Prentice's form;
# w = (ln x - mu) / sigma, q = 1 / Q^2 and the gamma variable u = q e^{Qw}.
# As surpyval's own (``generalized_gamma.py``) and the PyMC family: near
# the lognormal (|Q| < 0.1, |eta| <= 1) the tails from Temme's uniform
# expansion, written in (w, Q) so that it is exact through Q = 0, where
# the incomplete gamma functions at shapes of 100 and more lose their
# digits; elsewhere from the incomplete gamma at shape q (``_gamma_pq``,
# with its derivatives in both arguments).
_STIRLING = (
    1.0 / 12.0,
    -1.0 / 360.0,
    1.0 / 1260.0,
    -1.0 / 1680.0,
    1.0 / 1188.0,
    -691.0 / 360360.0,
    1.0 / 156.0,
)
_H_SERIES = tuple(1.0 / math.factorial(n + 2) for n in range(14))


def _gg_stirlerr(torch: Any, z: Any) -> Any:
    """``ln Gamma(q) - (q - 1/2) ln q + q - ln sqrt(2 pi)`` at ``q = 1/z``,
    0 at ``z = 0``: Stirling's series for ``q >= 10``."""
    small = z <= 0.1
    zs = torch.where(small, z, 0.0)
    z2 = zs * zs
    series: Any = _STIRLING[-1]
    for c in reversed(_STIRLING[:-1]):
        series = series * z2 + c
    q = 1.0 / torch.where(small, 1.0, z)
    direct = torch.lgamma(q) - (q - 0.5) * torch.log(q) + q - _HALF_LOG_2PI
    return torch.where(small, series * zs, direct)


def _gg_h(torch: Any, y: Any) -> Any:
    """``(e^y - 1 - y) / y^2``, 1/2 at 0."""
    small = torch.abs(y) < 0.1
    ys = torch.where(small, y, 0.0)
    yl = torch.where(small, 1.0, y)
    series: Any = _H_SERIES[-1]
    for c in reversed(_H_SERIES[:-1]):
        series = series * ys + c
    return torch.where(small, series, (torch.expm1(yl) - yl) / yl**2)


def _gg_log_df(torch: Any, x: Any, mu: Any, sigma: Any, Q: Any) -> Any:
    w = (torch.log(x) - mu) / sigma
    return (
        -_HALF_LOG_2PI
        - _gg_stirlerr(torch, Q * Q)
        - (w * w) * _gg_h(torch, Q * w)
        - torch.log(sigma)
        - torch.log(x)
    )


def _gg_temme_sum(eta: Any, Q: Any) -> Any:
    from surpyval.univariate.parametric.distributions._temme import TEMME

    q2 = Q * Q
    total: Any = 0.0
    for row in reversed(TEMME):
        ck: Any = float(row[-1])
        for c in reversed(row[:-1]):
            ck = ck * eta + float(c)
        total = total * q2 + ck
    return total


def _gg_tail(
    torch: Any, x: Any, mu: Any, sigma: Any, Q: Any, survival: bool
) -> Any:
    """``ln S`` if ``survival``, else ``ln F``."""
    from surpyval.univariate.parametric.distributions._temme import (
        ETA_MAX,
        Q_MAX,
    )

    w = (torch.log(x) - mu) / sigma
    w, Q = torch.broadcast_tensors(w, Q)
    y = Q * w
    eta = y * torch.sqrt(_gg_h(torch, y)) * _SQRT2
    temme = (torch.abs(Q) < Q_MAX) & (torch.abs(eta) <= ETA_MAX)
    # Temme's expansion on its own points
    w_t = torch.where(temme, w, 0.0)
    Q_t = torch.where(temme, Q, 0.0)
    y_t = Q_t * w_t
    h_t = _gg_h(torch, y_t)
    r_t = torch.sqrt(h_t)
    zeta = w_t * r_t
    upper = zeta >= 0
    sign = torch.where(upper, 1.0, -1.0)
    # (the slope of abs at 0 is taken as 0: there it is zeta itself)
    size = torch.where(zeta == 0, zeta, torch.abs(zeta))
    bracket = 0.5 * torch.special.erfcx(size) + sign * Q_t * (
        _gg_temme_sum(y_t * r_t * _SQRT2, Q_t) / math.sqrt(2.0 * math.pi)
    )
    small_t = -(w_t * w_t) * h_t + torch.log(bracket)
    big_t = log1mexp(torch, small_t)
    by_temme = torch.where(upper == survival, small_t, big_t)
    # the incomplete gamma at shape q elsewhere
    Q_c = torch.where(temme, 0.5, Q)
    w_c = torch.where(temme, 0.0, w)
    q = 1.0 / (Q_c * Q_c)
    by_gamma = _log_gamma_tail(
        torch, q, q * torch.exp(Q_c * w_c), (Q_c > 0) == survival
    )
    return torch.where(temme, by_temme, by_gamma)


GENERALIZED_GAMMA = Family(
    log_df=_gg_log_df,
    log_sf=lambda torch, x, mu, sigma, Q: _gg_tail(
        torch, x, mu, sigma, Q, True
    ),
    log_ff=lambda torch, x, mu, sigma, Q: _gg_tail(
        torch, x, mu, sigma, Q, False
    ),
)

# By SurPyval's distribution name (``dist.name``), in the order of
# ``surpyval.pymc.SUPPORTED``.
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
