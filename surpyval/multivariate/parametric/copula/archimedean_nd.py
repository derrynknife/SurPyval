"""The Clayton, Gumbel, Frank and Joe copulas of three or more series.

``Clayton.fit``, ``Gumbel.fit``, ``Frank.fit`` and ``Joe.fit`` given data
with more than two axes (and their ``from_params`` given more than two
margins) use the family here: the exchangeable Archimedean copula

.. math::
    C(u_1, \\dots, u_D) = \\psi\\left(\\sum_j \\psi^{-1}(u_j)\\right),

with one parameter ``theta`` for every pair of series (its margin of any
two of them is the bivariate family's copula). ``u_j`` is the series'
*failure* probability ``F_j(x_j)``, as for the bivariate families.

**The likelihood.** With ``t_j = psi^-1(u_j)``, a left-censored series
(``U_j <= u_j``) puts ``t_j`` into the sum, an observed one
differentiates in it, and a right- or interval-censored one is the
difference of ``psi`` between two values of its ``t`` (0 is the ``t`` of
``u = 1``). So a row with ``k`` observed series is

.. math::
    \\prod_{obs} |(\\psi^{-1})'(u_j)| \\;
    \\sum_{S} (-1)^{|S|} \\, |\\psi^{(k)}|\\Big(T_0 + \\sum_{i \\in S}
    s_i\\Big),

the sum over the subsets of the right- and interval-censored series,
``s_i`` the width of each in ``t`` and ``T_0`` the ``t`` of the others.
Every generator here is a Laplace transform, so its derivatives alternate
in sign and the sum is the integral of a positive function over a box;
truncation divides by the same sum with ``k = 0``.

**The derivatives** come from power-series recurrences whose terms are
all of one sign (:func:`_derivatives`), so they keep their relative
accuracy at any order, ``theta`` and ``t`` (Hofert, Maechler and McNeil
2012 give the polynomials they expand to).

**The signed sum** loses digits where the mass is far below its terms (a
row right-censored far in the upper tail of weakly dependent series).
There (:func:`_refined`) it is evaluated from the derivatives at the
box's centre, a series of positive terms, halving the box as far as the
generator's singularity needs.
"""

from __future__ import annotations

import itertools
import warnings
from collections.abc import Callable
from typing import Any

import numpy as onp
import numpy.typing as npt
from scipy.special import gammaln, log_ndtr

from surpyval.utils.no_maximum import (
    NoFiniteMaximumError,
    fitted_anyway,
    no_maximum_refusal,
    warn_no_maximum,
)
from surpyval.utils.rng import as_generator
from surpyval.utils.units import takes_unit
from surpyval.utils.warnings import caller_stacklevel

from ._rows_in_logs import loglik
from ._scores import (
    _log1mexp_exp,
    _log_neg_log1mexp_exp,
    _log_softplus,
    _logexpm1_exp,
)
from .archimedean import (
    Clayton,
    Frank,
    Gumbel,
    Joe,
    _clayton_theta,
    _invert_tau,
    _log1mexp,
    _logexpm1,
)
from .copula import (
    _LOG_FLOOR,
    _U_CLIP,
    Copula,
    _check_margins,
    _perfect_dependence,
)

#: The families, by name.
_BASES: dict[str, Any] = {f.name: f for f in (Clayton, Gumbel, Frank, Joe)}
#: The most series: a row's likelihood is a sum of ``2 ** m`` terms for its
#: ``m`` right- or interval-censored series, and the functions are checked
#: against 60-digit arithmetic up to this many (``test_archimedean_nd.py``).
MAX_SERIES = 10
#: A signed sum this small beside its largest term is refined: at a tenth
#: of a millisecond a row for a few series, and only where the digits lost
#: could matter (about 1e-7 of the mass) for more.
_CANCELLED = 1e-5
_CANCELLED_MANY = 1e-8
_FEW = 4
#: A box is halved until its near corner is at least this share of its half
#: size from the generator's singularity.
_CLEAR = 0.18
#: The numbers of terms of a box's series, each for the boxes it serves to
#: a relative 1e-11.
_TERMS = (10, 20, 40, 77)
#: A series has converged when its last term is below this share of it (the
#: terms left are then at most 2.5 times that).
_LAST = 1e-11
#: A side of a box this many times longer than everything below it is
#: taken as two boxes without it (:func:`_expanded`).
_WIDE = 2.0**60


# -- the generators, in the logs of ``t`` ----------------------------------
def _log_t(name: str, u: Any, theta: float) -> Any:
    """``log psi^-1(u)`` for ``0 < u < 1``."""
    if name == "Clayton":
        # psi(t) = (1 + theta t)^(-1 / theta), exp(-t) at theta = 0
        return _logexpm1(-theta * onp.log(u)) - onp.log(theta)
    if name == "Gumbel":
        return theta * onp.log(-onp.log(u))
    if name == "Frank":
        # t = log((1 - e^-theta) / (1 - e^(-theta u))) as log1p of the
        # ratio less 1, a product of terms each accurate
        return _log_softplus(
            -theta * u + _log1mexp(theta * (1.0 - u)) - _log1mexp(theta * u)
        )
    return _log_neg_log1mexp_exp(onp.log(theta) + onp.log(-onp.log1p(-u)))


def _log_dt(name: str, u: Any, theta: float) -> Any:
    """``log |d psi^-1(u) / du|``."""
    if name == "Clayton":
        return -(theta + 1.0) * onp.log(u)
    if name == "Gumbel":
        log_u = onp.log(u)
        return onp.log(theta) + (theta - 1.0) * onp.log(-log_u) - log_u
    if name == "Frank":
        return onp.log(theta) - theta * u - _log1mexp(theta * u)
    log_ubar = onp.log1p(-u)
    return (
        onp.log(theta)
        + (theta - 1.0) * log_ubar
        - _log1mexp_exp(onp.log(theta) + onp.log(-log_ubar))
    )


def _log_neg_log(log_p: Any, log_q: Any) -> Any:
    """``log(-log p)`` from the logs of ``p`` and of ``q = 1 - p``, however
    near 0 or 1 it is."""
    return onp.where(
        log_q < onp.log(0.5), _log_neg_log1mp(log_q), onp.log(-log_p)
    )


def _log_t_of(name: str, log_u: Any, log_v: Any, theta: float) -> Any:
    """:func:`_log_t` from the logs of ``u`` and ``v = 1 - u``."""
    log_theta = onp.log(theta)
    if name == "Clayton":
        return (
            _logexpm1_exp(log_theta + _log_neg_log(log_u, log_v)) - log_theta
        )
    if name == "Gumbel":
        return theta * _log_neg_log(log_u, log_v)
    if name == "Frank":
        return _log_softplus(
            -theta * onp.exp(log_u)
            + _log1mexp_exp(log_theta + log_v)
            - _log1mexp_exp(log_theta + log_u)
        )
    return _log_neg_log1mexp_exp(log_theta + _log_neg_log(log_v, log_u))


def _log_dt_of(name: str, log_u: Any, log_v: Any, theta: float) -> Any:
    """:func:`_log_dt` from the logs of ``u`` and ``v = 1 - u``."""
    log_theta = onp.log(theta)
    if name == "Clayton":
        return -(theta + 1.0) * log_u
    if name == "Gumbel":
        return log_theta + (theta - 1.0) * _log_neg_log(log_u, log_v) - log_u
    if name == "Frank":
        return (
            log_theta
            - theta * onp.exp(log_u)
            - _log1mexp_exp(log_theta + log_u)
        )
    return (
        log_theta
        + (theta - 1.0) * log_v
        - _log1mexp_exp(log_theta + _log_neg_log(log_v, log_u))
    )


def _log_sides(
    name: str, low: Any, high: Any, chance: Any, theta: float
) -> tuple[npt.NDArray, npt.NDArray]:
    """``(log t(high), log (t(low) - t(high)))`` of ranges between the normal
    scores ``low`` and ``high``, ``chance`` the log of the probability between
    the two where neither is infinite: from that, as the two ends of a small
    range are one number (``-inf`` for no ``t`` at the end above, and for no
    difference where there is no end below)."""
    log_theta = onp.log(theta)
    at, above = log_ndtr(high), log_ndtr(-high)
    below, over = log_ndtr(low), log_ndtr(-low)
    near = _log_t_of(name, at, above, theta)
    near = onp.where(onp.isposinf(high), -onp.inf, near)
    if name in ("Clayton", "Gumbel"):
        # (the log of log(u_high / u_low))
        step = _log_softplus(chance - below)
        if name == "Clayton":
            width = -theta * at + _logexpm1_exp(log_theta + step) - log_theta
        else:
            width = near + _logexpm1_exp(
                log_theta + _log_softplus(step - _log_neg_log(at, above))
            )
    elif name == "Frank":
        width = _log_softplus(
            -theta * onp.exp(below)
            + _log1mexp_exp(log_theta + chance)
            - _log1mexp_exp(log_theta + below)
        )
    else:
        # (the same of the chances above: v_low / v_high)
        width = _log_softplus(
            theta * above
            + _logexpm1_exp(log_theta + _log_softplus(chance - above))
            - _log1mexp_exp(log_theta + _log_neg_log(over, below))
        )
    far = _log_t_of(name, below, over, theta)
    width = onp.where(onp.isposinf(high), far, width)
    return near, onp.where(onp.isneginf(low), -onp.inf, width)


def _log_shift(name: str, theta: float) -> float:
    """The log of how far below ``t = 0`` the generator's singularity
    is."""
    if name == "Clayton":
        return float(-onp.log(theta))
    if name == "Frank":
        # -log(1 - e^-theta)
        return float(_log_neg_log1mexp_exp(onp.log(theta)))
    return -onp.inf


def _log_psi(name: str, log_t: Any, theta: float) -> tuple:
    """``(log psi(t), log(1 - psi(t)))``, each accurate where it is
    small."""
    log_theta = onp.log(theta)
    if name in ("Clayton", "Gumbel"):
        # (the log of -log psi)
        log_neg = (
            _log_softplus(log_theta + log_t) - log_theta
            if name == "Clayton"
            else log_t / theta
        )
        return -onp.exp(log_neg), _log1mexp_exp(log_neg)
    if name == "Frank":
        log_r = onp.logaddexp(log_t, _log_shift(name, theta))
        return (
            _log_neg_log1mexp_exp(log_r) - log_theta,
            _log_softplus(_logexpm1(theta) + _log1mexp_exp(log_t)) - log_theta,
        )
    return (
        _log1mexp_exp(_log_neg_log1mexp_exp(log_t) - log_theta),
        _log1mexp_exp(log_t) / theta,
    )


def _derivatives(name: str, log_t: Any, theta: float, order: int) -> tuple:
    """``(base, scale, h)`` with :math:`t^n |\\psi^{(n)}(t)| / n! = e^{base
    + (n - 1) scale} h_n` for ``n = 1, ..., order`` (``h[0]`` is not used):
    the coefficients of ``psi(t (1 - w))`` in ``w``, all positive, each family
    by a recurrence of positive terms. ``scale`` is about the log of how much
    each is above or below the one before: they leave the range of a float
    next to ``t = 0`` and, for the exponential tails, where ``t`` is a few
    hundred."""
    log_t = onp.asarray(log_t, dtype=float)
    h = onp.zeros((order + 1,) + log_t.shape)
    alpha = 1.0 / theta
    beta = (theta - 1.0) / theta  # 1 - alpha
    if name == "Clayton":
        # ((1 / theta) rising n) / n! v^n, v = theta t / (1 + theta t)
        soft = onp.logaddexp(0.0, onp.log(theta) + log_t)
        first = log_t - soft
        more = max(theta, 1.0)
        h[1] = 1.0
        for n in range(2, order + 1):
            h[n] = h[n - 1] * ((1.0 + (n - 1.0) * theta) / more / n)
        return first - soft / theta, first + onp.log(more), h
    if name == "Gumbel":
        # exp(-t^alpha), -t^alpha having the coefficients x q_n:
        # n h_n = sum_j j x q_j h_(n - j), h_0 = 1, each here over x
        x = onp.exp(alpha * log_t)
        # (j q_j, j = 1, 2, ...)
        q = [alpha]
        for j in range(2, order + 1):
            q.append(q[-1] * ((j - 2.0) + beta) / (j - 1.0))
        scale = onp.maximum(alpha * log_t, 0.0)
        power = onp.arange(order).reshape((-1,) + (1,) * log_t.ndim)
        jq = onp.array(q).reshape(power.shape) * onp.exp(-power * scale)
        x_of = onp.exp(alpha * log_t - scale)
        for n in range(1, order + 1):
            parts: npt.NDArray = jq[: n - 1] * h[n - 1 : 0 : -1]
            h[n] = (jq[n - 1] + x_of * onp.sum(parts, axis=0)) / n
        return alpha * log_t - x, scale, h
    # Frank and Joe: -psi' is a multiple of e^(T w) (1 - Q(w))^(-b), with
    # Q_n = T^n / n! / (e^r - 1), r the distance to the singularity (b = 1
    # for the Frank, 1 - 1 / theta for the Joe)
    T = onp.exp(log_t)
    frank = name == "Frank"
    log_r = onp.logaddexp(log_t, _log_shift(name, theta)) if frank else log_t
    scale = log_t - onp.minimum(log_r, 0.0)
    # e_n = r^n / n!, and so the others, over r^n where r is above 1
    far = log_r > 0.0
    r = onp.exp(onp.minimum(log_r, 0.0))
    at = onp.arange(order + 1.0).reshape((-1,) + (1,) * log_t.ndim)
    log_em1 = _logexpm1_exp(log_r)
    e, Q = onp.ones_like(h), onp.zeros_like(h)
    Q[1:2] = onp.exp(onp.minimum(log_r, 0.0) - log_em1)
    for n in range(1, order + 1):
        e[n] = e[n - 1] * r / n
        if n > 1:
            Q[n] = Q[n - 1] * r / n
    # P_n of (1 - Q)^(-b): there over 1 / (e^r - 1), a factor of each but the
    # first, and next to nothing for an r of a few hundred
    over = onp.exp(onp.where(far, -log_em1, 0.0))
    b = 1.0 if frank else beta
    P = onp.zeros_like(h)
    for n in range(1, order):
        weight = (n - at[1:n]) + b * at[1:n]
        parts = onp.sum(weight * Q[1:n] * P[n - 1 : 0 : -1], axis=0)
        P[n] = (b * n * onp.where(far, e[n], Q[n]) + parts) / n
    if frank:
        # (e^(T w) / (1 - Q) = e^r (1 / (1 - Q)) in every term but the
        # first)
        rise = onp.where(far, -1.0 / onp.expm1(-onp.exp(log_r)), onp.exp(r))
        h[1] = 1.0
        h[2:] = P[1:order] / at[2:] * rise
        return log_t - log_em1 - onp.log(theta), scale, h
    for n in range(1, order + 1):
        parts = onp.sum(e[: n - 1] * P[n - 1 : 0 : -1], axis=0)
        h[n] = (e[n - 1] + over * parts) / n
    base = onp.log(alpha) - beta * _log1mexp_exp(log_t) - T + log_t
    return base, scale, h


def _log_derivative(name: str, log_t: Any, theta: float, k: int) -> Any:
    """``log |psi^(k)(t)|``, ``k >= 1``."""
    base, scale, h = _derivatives(name, log_t, theta, k)
    with onp.errstate(divide="ignore"):
        size = base + (k - 1.0) * scale + onp.log(h[k])
    return size + gammaln(k + 1.0) - k * log_t


# -- the mass of a box -------------------------------------------------------
def _signed_sum(sign: Any, logs: Any) -> tuple:
    """``(log |sum|, log of its largest term, sum / largest)`` of the rows
    of ``sign * exp(logs)``."""
    most = logs.max(axis=1)
    most = onp.where(onp.isfinite(most), most, 0.0)
    share = onp.sum(sign * onp.exp(logs - most[:, None]), axis=1)
    with onp.errstate(divide="ignore"):
        return most + onp.log(onp.abs(share)), most, share


def _direct(name: str, log_t0: Any, log_s: Any, k: int, theta: float) -> tuple:
    """The signed sum over the subsets of ``log_s``'s columns, as
    :func:`_signed_sum`."""
    sums = onp.asarray(log_t0, dtype=float)[:, None]
    sign = onp.ones(1)
    for i in range(log_s.shape[1]):
        sums = onp.hstack([sums, onp.logaddexp(sums, log_s[:, i : i + 1])])
        sign = onp.concatenate([sign, -sign])
    if k:
        return _signed_sum(sign, _log_derivative(name, sums, theta, k))
    psi, rest = _log_psi(name, sums, theta)
    out = _signed_sum(sign, psi)
    if log_s.shape[1]:
        # the same sum of 1 - psi, whose terms are the smaller ones near
        # the upper corner
        other = _signed_sum(-sign, rest)
        first = out[1] <= other[1]
        out = tuple(onp.where(first, a, b) for a, b in zip(out, other))
    return out


def _centred(
    name: str, log_t0: Any, log_s: Any, k: int, theta: float, terms: int
) -> tuple:
    """``(log mass, converged)``: the box's mass from the derivatives at its
    centre
    ``T``: the ``m`` differences are :math:`\\prod_i 2 \\sinh(s_i D / 2)`
    in the derivative ``D``, whose even powers alone remain, so with
    :math:`\\sigma_i = s_i / T` the mass is a sum of positive terms
    :math:`T^{-k} \\sum_n c_n T^{k + n} |\\psi^{(k + n)}(T)|`. It has
    converged when the last term is below ``_LAST`` of the sum: clear of the
    singularity the terms fall geometrically in the end, but where the
    generator falls as :math:`e^{-t}` they first rise with the box's
    length."""
    m = log_s.shape[1]
    centre = onp.logaddexp(
        log_t0, onp.logaddexp.reduce(log_s, axis=1) - onp.log(2.0)
    )
    sigma = onp.exp(log_s - centre[:, None])
    order = k + m + 2 * (terms - 1)
    base, scale, h = _derivatives(name, centre, theta, order)
    # (the coefficients are taken of a variable lam times larger, so that
    # neither they nor the factorials leave the range of a float)
    lam = onp.maximum(scale, onp.log(max(1.0, order / onp.e)))
    j = onp.arange(terms)
    c = onp.zeros((terms, sigma.shape[0]))
    c[0] = 1.0
    inverse = onp.exp(-gammaln(2.0 * j + 2.0))[:, None]
    for i in range(m):
        # 2 sinh(sigma z / 2) / (sigma z), in powers of z^2
        square = (0.5 * onp.exp(lam) * sigma[:, i]) ** 2
        each = square[None, :] ** j[:, None] * inverse
        c = onp.array(
            [onp.sum(c[: n + 1] * each[n::-1], axis=0) for n in range(terms)]
        )
    n = k + m + 2 * j
    weight = onp.exp(
        gammaln(n + 1.0)[:, None] + 2.0 * onp.outer(j, scale - lam)
    )
    each = weight * c * h[n]
    total = onp.sum(each, axis=0)
    with onp.errstate(divide="ignore"):
        mass = onp.log(total) + base + (k + m - 1.0) * scale
        mass = mass + onp.sum(log_s, axis=1) - (k + m) * centre
    # (too long a box for the range of a float is not done either)
    return mass, (each[-1] <= _LAST * total) & onp.isfinite(total)


def _split(row: Any, log_t0: Any, log_s: Any) -> tuple:
    """Each box as two, halved along its longest side."""
    log_s = log_s.copy()
    at = onp.arange(row.size)
    long = log_s.argmax(axis=1)
    log_s[at, long] -= onp.log(2.0)
    upper = onp.logaddexp(log_t0, log_s[at, long])
    return (
        onp.concatenate([row, row]),
        onp.concatenate([log_t0, upper]),
        onp.concatenate([log_s, log_s]),
    )


def _halved(log_t0: Any, log_s: Any, shift: float, levels: int) -> tuple:
    """The boxes halved along their longest side until each is clear of
    the generator's singularity (``_CLEAR``), at most ``levels`` times:
    ``(row, log T_0, log s, clear)`` of the pieces, ``row`` the box each
    is of."""
    m = log_s.shape[1]
    row = onp.arange(log_t0.size)
    done = []
    for level in range(levels + 1):
        half = onp.logaddexp.reduce(log_s, axis=1) - onp.log(2.0)
        with onp.errstate(over="ignore"):
            clear = onp.exp(onp.logaddexp(log_t0, shift) - half)
        out = (clear >= _CLEAR) | (level == levels)
        done.append((row[out], log_t0[out], log_s[out], clear[out]))
        row, log_t0, log_s = row[~out], log_t0[~out], log_s[~out]
        if not row.size:
            break
        row, log_t0, log_s = _split(row, log_t0, log_s)
    return (
        onp.concatenate([d[0] for d in done]),
        onp.concatenate([d[1] for d in done]),
        onp.concatenate([d[2] for d in done]).reshape(-1, m),
        onp.concatenate([d[3] for d in done]),
    )


def _refined(name: str, log_t0: Any, log_s: Any, k: int, theta: float) -> Any:
    """The log of each box's mass, where the signed sum has lost its
    digits. A box clear of the generator's singularity
    (:func:`_log_shift`) is a :func:`_centred` series; another is halved
    along its longest side. What is left at the singularity shrinks
    geometrically; it is taken by its signed sum once the rounding of
    that is below ``1e-11`` of the pieces before it, and dropped once it
    is a smaller share itself: the generator is a power ``1 / theta`` of
    ``t`` there, so a box ``lam`` times smaller holds at most about
    ``lam^(1 / theta)`` of the mass."""
    total = onp.full(log_t0.shape, -onp.inf)
    m = log_s.shape[1]
    shift = _log_shift(name, theta)
    row = onp.arange(log_t0.size)
    log_t0, log_s = log_t0.copy(), log_s.copy()
    smallest = log_s.min(axis=1)
    while row.size:
        of, t0, s, clear = _halved(log_t0, log_s, shift, 8 * m)
        row = row[of]
        done = clear >= _CLEAR
        needed = onp.log(1e-11) / (-2.0 * onp.log1p(clear))
        use = onp.asarray(_TERMS)[
            onp.minimum(onp.searchsorted(_TERMS, needed), len(_TERMS) - 1)
        ]
        for terms, more in zip(_TERMS, _TERMS[1:] + (0,)):
            these = onp.flatnonzero(done & (use == terms))
            if these.size:
                mass, ended = _centred(
                    name, t0[these], s[these], k, theta, terms
                )
                onp.logaddexp.at(total, row[these[ended]], mass[ended])
                use[these[~ended]] = more
        # (too long a box even for the most terms: its halves)
        long = done & (use == 0)
        again = _split(row[long], t0[long], s[long])
        row, log_t0, log_s = row[~done], t0[~done], s[~done]
        gone = onp.isneginf(log_t0) & (
            log_s.max(axis=1, initial=-onp.inf) - smallest[row]
            < theta * onp.log(1e-11)
        )
        row, log_t0, log_s = row[~gone], log_t0[~gone], log_s[~gone]
        if not row.size:
            row, log_t0, log_s = again
            continue
        mass, most, share = _direct(name, log_t0, log_s, k, theta)
        small = (share > 1e-5) | (
            most + onp.log(1e-15) < total[row] + onp.log(1e-11)
        )
        if small.any():
            mass = onp.where(share > 0, mass, -onp.inf)
            onp.logaddexp.at(total, row[small], mass[small])
        row = onp.concatenate([row[~small], again[0]])
        log_t0 = onp.concatenate([log_t0[~small], again[1]])
        log_s = onp.concatenate([log_s[~small], again[2]])
    return total


def _expanded(
    name: str, log_t0: Any, log_s: Any, k: int, theta: float
) -> tuple:
    """``(which, mass)``: the boxes with a side ``_WIDE`` times longer
    than all below it (the shorter sides, ``T_0`` and the distance to the
    singularity), and the logs of their masses, each the mass without that
    side less the mass beyond it. The second is far the smaller, as the
    derivatives fall away from the singularity, so nothing cancels."""
    order = onp.argsort(log_s, axis=1)
    ordered = onp.take_along_axis(log_s, order, axis=1)
    near = onp.logaddexp(log_t0, _log_shift(name, theta))[:, None]
    below = onp.logaddexp.accumulate(onp.hstack([near, ordered]), axis=1)
    wide = ordered - below[:, :-1] > onp.log(_WIDE)
    # (the shortest side is one of the box's scale if nothing is below it)
    wide[:, 0] &= onp.isfinite(near[:, 0])
    which = wide.any(axis=1)
    if log_s.shape[1] == 1 or not which.any():
        return onp.zeros(log_t0.size, dtype=bool), onp.empty(0)
    side = wide[which].argmax(axis=1)[:, None]
    ordered = ordered[which]
    keep = onp.arange(log_s.shape[1])[None, :] != side
    rest = ordered[keep].reshape(ordered.shape[0], -1)
    long = onp.take_along_axis(ordered, side, axis=1)[:, 0]
    whole = _log_mass(name, log_t0[which], rest, k, theta)
    beyond = _log_mass(
        name, onp.logaddexp(log_t0[which], long), rest, k, theta
    )
    return which, whole + onp.log1p(-onp.exp(beyond - whole))


def _log_mass(name: str, log_t0: Any, log_s: Any, k: int, theta: float) -> Any:
    """The log of the box's mass (see the module docstring) for each row:
    ``log_t0`` the log of ``T_0``, a column of ``log_s`` for each
    difference and ``k`` the number of derivatives."""
    if not log_s.shape[1]:
        if k:
            return _log_derivative(name, log_t0, theta, k)
        return _log_psi(name, log_t0, theta)[0]
    out, _, share = _direct(name, log_t0, log_s, k, theta)
    lost = ~(
        share > (_CANCELLED if log_s.shape[1] <= _FEW else _CANCELLED_MANY)
    )
    empty = onp.isneginf(log_s).any(axis=1)
    out[empty] = -onp.inf
    lost &= ~empty & ~onp.isnan(share)
    if lost.any():
        log_t0, log_s, mass = log_t0[lost], log_s[lost], onp.empty(lost.sum())
        wide, mass[wide] = _expanded(name, log_t0, log_s, k, theta)
        mass[~wide] = _refined(name, log_t0[~wide], log_s[~wide], k, theta)
        out[lost] = mass
    return out


def _log_difference(high: Any, low: Any) -> Any:
    """``log(e^high - e^low)`` for ``high >= low``."""
    with onp.errstate(divide="ignore", invalid="ignore"):
        gap = high - low
        return onp.where(
            gap > 0, low + _logexpm1(onp.maximum(gap, 0.0)), -onp.inf
        )


def _kept(logs: npt.NDArray, known: Any = None) -> npt.NDArray:
    """``logs``, with the floor's where there is no value (a probability of
    0, or one the arithmetic could not give); ``known`` is made False
    there."""
    good = onp.isfinite(logs)
    if known is not None:
        known &= good
    return onp.where(good, logs, onp.log(_LOG_FLOOR))


class ArchimedeanCopulaND(Copula):
    """The exchangeable Clayton, Gumbel, Frank or Joe copula of ``axes``
    series (three to ten), made by ``Clayton.fit``, ``Gumbel.fit``,
    ``Frank.fit`` and ``Joe.fit`` on data with that many axes, and by
    their ``from_params``.

    It has the bivariate family's one parameter ``theta``, shared by every
    pair of series: any two (or more) of the series have the same
    dependence. ``theta`` is above 0 for the Frank, whose negative values
    are a copula of two series only (or, very near 0, of a few).

    Examples
    --------
    >>> from surpyval import Weibull
    >>> from surpyval.multivariate import Clayton
    >>> margins = [Weibull.from_params([10 * (d + 1), 2]) for d in range(3)]
    >>> model = Clayton.from_params([2.0], margins)
    >>> model.copula
    Clayton copula of 3 series
    >>> model.sf([[5, 10, 15], [10, 20, 30]]).round(4)
    array([0.6816, 0.1766])
    >>> model.kendall_tau().round(3)
    array([[1. , 0.5, 0.5],
           [0.5, 1. , 0.5],
           [0.5, 0.5, 1. ]])
    """

    exchangeable = True
    # Nelder-Mead's default tolerances left theta about 1e-5 from the
    # maximum, inside what the verification accepts; its likelihood is
    # accurate enough to go on (as the elliptical copulas').
    _search_options = {"xatol": 1e-8, "fatol": 1e-10}

    def __init__(self, name: str, axes: int) -> None:
        self.pair = _BASES[name]
        self.name = name
        self.n_axes = int(axes)
        self.parameter_names = ["theta"]
        low = 1 if name in ("Gumbel", "Joe") else 0
        self.bounds = ((low, None),)
        self.closed_bounds = self.pair.closed_bounds
        self.independence_at = {"theta": float(low)}
        self.dependence_limits = {1: self.pair.dependence_limits[1]}

    def __repr__(self) -> str:
        return f"{self.name} copula of {self.n_axes} series"

    def _model_cls(self) -> Any:
        from ._nd_model import MultivariateCopulaModel

        return MultivariateCopulaModel

    def _saved(self) -> dict:
        """What a model's dictionary records of the family."""
        return {"copula": f"Multivariate{self.name}", "axes": self.n_axes}

    def _positive_only(self, values: npt.ArrayLike, what: str) -> None:
        value = onp.ravel(onp.asarray(values, dtype=float))
        if self.name in ("Frank", "Clayton") and (
            value.size == 1 and value[0] < 0
        ):
            raise ValueError(
                f"{what} = {value[0]:g}: a {self.name} copula of three or "
                "more series takes theta above 0 (a negative theta is not a "
                "copula of every number of series). For negatively "
                "dependent series use a Gaussian or Student-t copula."
            )

    def _check_params(self, params: npt.ArrayLike) -> npt.NDArray:
        self._positive_only(params, "theta")
        return super()._check_params(params)

    def _check_init(self, init: npt.ArrayLike) -> npt.NDArray:
        self._positive_only(init, "init for theta")
        return super()._check_init(init)

    def _theta(self, params: Any) -> float:
        theta = float(params[0])
        return float(_clayton_theta(theta)) if theta <= 0.0 else theta

    def _init_theta(self, dims: list) -> npt.NDArray:
        """The parameter whose Kendall's tau is the mean of the pairs'."""
        taus = [
            self._emp_tau([dims[i], dims[j]])
            for i in range(self.n_axes)
            for j in range(i + 1, self.n_axes)
        ]
        tau = float(onp.clip(onp.mean(taus), 1e-3, 0.95))
        low = float(self.bounds[0][0])
        return onp.asarray(
            [_invert_tau(self.pair, tau, low, 200.0, low + 1e-2)]
        )

    # -- the likelihood ----------------------------------------------------
    def _rows_loglik(self, params: Any, dims: list, known: Any = None) -> Any:
        """Each row's log-likelihood, its probability worked out in logs, so
        that one far below the smallest float is itself and not a floor.
        ``known`` (a mask) is made False where even that has no value: the
        row is then at the floor, which is no likelihood."""
        if any("place" in d for d in dims):
            return self._past_the_ends(params, dims, known)
        return loglik(self, params, dims, known)

    def _by_probabilities(
        self, params: Any, dims: list, known: Any = None
    ) -> Any:
        """:meth:`_rows_loglik` from the margins' probabilities."""
        theta = self._theta(params)
        codes = onp.column_stack([d["c"] for d in dims])
        U = onp.column_stack([d["u"] for d in dims])
        logf = onp.column_stack([d["logf"] for d in dims])
        seen, right, left = codes == 0, codes == 1, codes == -1
        inside = codes == 2
        with onp.errstate(all="ignore"):
            log_t = _log_t(self.name, U, theta)
            log_dt = _log_dt(self.name, U, theta)
            fixed = onp.where(seen | left, log_t, -onp.inf)
            width = onp.where(right, log_t, -onp.inf)
            if inside.any():
                lower = onp.column_stack([d["ulo"] for d in dims])[inside]
                upper = onp.column_stack([d["uhi"] for d in dims])[inside]
                near = _log_t(self.name, upper, theta)
                fixed[inside] = near
                width[inside] = _log_difference(
                    _log_t(self.name, lower, theta), near
                )
            ll = self._grouped(
                fixed, width, right | inside, seen.sum(axis=1), theta
            )
            ll = _kept(
                ll + onp.sum(onp.where(seen, log_dt, 0.0), axis=1), known
            )
        ll = ll + onp.sum(onp.where(seen, logf, 0.0), axis=1)
        if any(d["has_trunc"] for d in dims):
            ll = ll - _kept(self._truncation_logmass(theta, dims), known)
        return ll

    def _in_logs(
        self, params: Any, ends: dict, windowed: bool
    ) -> tuple[npt.NDArray, npt.NDArray]:
        """The log of the copula's factor of each row, over its window's where
        ``windowed``, from the margins' scores and log chances
        (``_rows_in_logs``), and whether it is known."""
        theta, name = self._theta(params), self.name
        seen = ends["seen"]

        def mass(low: Any, high: Any, chance: Any, orders: Any) -> Any:
            fixed, width = _log_sides(name, low, high, chance, theta)
            return self._grouped(
                fixed, width, ~onp.isneginf(low), orders, theta
            )

        z = ends["z"]
        # (a series seen adds the t of its own value, and nothing else)
        out = mass(
            onp.where(seen, -onp.inf, ends["low"]),
            onp.where(seen, z, ends["high"]),
            ends["chance"],
            seen.sum(axis=1),
        )
        slopes = _log_dt_of(name, log_ndtr(z), log_ndtr(-z), theta)
        out = out + onp.sum(onp.where(seen, slopes, 0.0), axis=1)
        if windowed:
            none = onp.zeros(out.shape, dtype=int)
            left, right, chance = ends["window"]
            out = out - mass(left, right, chance, none)
        return out, onp.isfinite(out)

    def _grouped(
        self, fixed: Any, width: Any, differ: Any, orders: Any, theta: float
    ) -> npt.NDArray:
        """:func:`_log_mass` of each row: ``fixed`` the logs of the ``t``
        that add to ``T_0`` (``-inf`` for none), ``width`` those of the
        series differenced (``differ``), and ``orders`` the row's number
        of derivatives. Rows with the same numbers of each are worked
        out together."""
        log_t0 = onp.logaddexp.reduce(fixed, axis=1)
        count = differ.sum(axis=1)
        first = onp.argsort(~differ, axis=1, kind="stable")
        out = onp.empty(count.size)
        for k, m in onp.unique(onp.column_stack([orders, count]), axis=0):
            rows = onp.flatnonzero((orders == k) & (count == m))
            log_s = onp.take_along_axis(width[rows], first[rows, :m], axis=1)
            out[rows] = _log_mass(
                self.name, log_t0[rows], log_s, int(k), theta
            )
        return out

    def _truncation_logmass(self, theta: float, dims: list) -> npt.NDArray:
        """Each row's log copula mass over its truncation window. A series
        with no truncation integrates out; one truncated on the right
        only puts the ``t`` of its limit into ``T_0``, and one truncated
        on the left is a difference."""
        ul = onp.column_stack([d["ul"] for d in dims])
        ur = onp.column_stack([d["ur"] for d in dims])
        with onp.errstate(all="ignore"):
            high = _log_t(self.name, onp.clip(ul, _U_CLIP, 1 - _U_CLIP), theta)
            low = _log_t(self.name, onp.clip(ur, _U_CLIP, 1 - _U_CLIP), theta)
            low = onp.where(ur < 1.0, low, -onp.inf)
            differ = ul > 0.0
            width = onp.where(ur < 1.0, _log_difference(high, low), high)
            return self._grouped(
                low, width, differ, onp.zeros(ul.shape[0], dtype=int), theta
            )

    # -- the copula's functions --------------------------------------------
    def _logs(self, U: Any, params: Any) -> tuple:
        U = onp.clip(onp.asarray(U, dtype=float), _U_CLIP, 1 - _U_CLIP)
        theta = self._theta(params)
        with onp.errstate(all="ignore"):
            return U, _log_t(self.name, U, theta), theta

    def cdf(self, U: Any, *params: Any) -> Any:
        """The copula at the points ``U`` (one row per point, a column
        per series)."""
        _, log_t, theta = self._logs(U, params)
        with onp.errstate(all="ignore"):
            total = onp.logaddexp.reduce(log_t, axis=1)
            return onp.exp(_log_psi(self.name, total, theta)[0])

    def _survival(self, U: Any, *params: Any) -> Any:
        """:math:`P(U_1 > u_1, \\dots, U_D > u_D)`."""
        _, log_t, theta = self._logs(U, params)
        start = onp.full(log_t.shape[0], -onp.inf)
        with onp.errstate(all="ignore"):
            return onp.exp(_log_mass(self.name, start, log_t, 0, theta))

    def pdf(self, U: Any, *params: Any) -> Any:
        """The copula's density at the points ``U``."""
        with onp.errstate(all="ignore"):
            return onp.exp(self._log_pdf(U, params))

    def _log_pdf(self, U: Any, params: Any) -> npt.NDArray:
        """The log of :meth:`pdf`, itself where that is too small for a
        float."""
        U, log_t, theta = self._logs(U, params)
        with onp.errstate(all="ignore"):
            total = onp.logaddexp.reduce(log_t, axis=1)
            return _log_derivative(
                self.name, total, theta, U.shape[1]
            ) + onp.sum(_log_dt(self.name, U, theta), axis=1)

    def conditional_cdf(
        self, U: Any, of: int, given: Any, params: Any
    ) -> npt.NDArray:
        """:math:`P(U_{of} \\le u_{of} \\mid U_j = u_j, j \\in given)`:
        the ratio of the generator's derivatives at the sums with and
        without ``of``."""
        _, log_t, theta = self._logs(U, params)
        given = list(given)
        with onp.errstate(all="ignore"):
            before = onp.logaddexp.reduce(log_t[:, given], axis=1)
            after = onp.logaddexp(before, log_t[:, of])
            k = len(given)
            return onp.exp(
                _log_derivative(self.name, after, theta, k)
                - _log_derivative(self.name, before, theta, k)
            )

    def sample(
        self, size: int, params: Any, random_state: Any = None
    ) -> npt.NDArray:
        """``size`` draws from the copula, one row per draw, by its frailty
        (Marshall and Olkin 1988): ``U_j = psi(E_j / V)``, with ``E_j``
        standard exponential and ``V`` the positive variable whose Laplace
        transform is the generator (:func:`_log_frailty`)."""
        theta = self._theta(params)
        rng = as_generator(random_state)
        with onp.errstate(all="ignore"):
            log_v = _log_frailty(self.name, theta, size, rng)
            log_e = onp.log(rng.standard_exponential((size, self.n_axes)))
            u = onp.exp(_log_psi(self.name, log_e - log_v[:, None], theta)[0])
        return onp.clip(u, _U_CLIP, 1 - _U_CLIP)

    # -- dependence measures (a matrix: an entry per pair) -------------------
    def _shared_measure(self, measure: str) -> Callable[..., float]:
        """The measure of any one pair of series, a function of
        ``theta``."""
        return getattr(self.pair, measure)

    def _pairwise(self, value: float) -> npt.NDArray:
        out = onp.full((self.n_axes, self.n_axes), float(value))
        onp.fill_diagonal(out, 1.0)
        return out

    def kendall_tau(self, *params: float) -> Any:
        """Kendall's tau of each pair of series, a matrix: the bivariate
        family's, the same for every pair."""
        return self._pairwise(self.pair.kendall_tau(*params))

    def spearman_rho(self, *params: float) -> Any:
        """Spearman's rho of each pair of series, a matrix (the bivariate
        family's)."""
        return self._pairwise(self.pair.spearman_rho(*params))

    def tail_dependence(self, *params: float) -> tuple:
        """``(lambda_L, lambda_U)``, each a matrix with the bivariate
        family's coefficient for every pair of series (the diagonal is
        1)."""
        lower, upper = self.pair.tail_dependence(*params)
        return self._pairwise(lower), self._pairwise(upper)

    # -- fitting -------------------------------------------------------------
    @takes_unit
    def fit(
        self,
        x: npt.ArrayLike | None = None,
        c: npt.ArrayLike | None = None,
        n: npt.ArrayLike | None = None,
        t: npt.ArrayLike | None = None,
        margins: Any = None,
        how: str = "IFM",
        xl: npt.ArrayLike | None = None,
        xr: npt.ArrayLike | None = None,
        init: npt.ArrayLike | None = None,
        rotation: int = 0,
    ) -> Any:
        """Fit the copula and its margins; see ``Clayton.fit``, which calls
        it for data with more than two axes.

        Examples
        --------
        >>> from surpyval import Weibull
        >>> from surpyval.multivariate import Clayton
        >>> margins = [
        ...     Weibull.from_params([10 * (d + 1), 2]) for d in range(3)
        ... ]
        >>> truth = Clayton.from_params([2.0], margins)
        >>> X = truth.random(300, random_state=0)
        >>> model = truth.copula.fit(X, margins=[Weibull] * 3)
        >>> model.params.round(2)
        array([1.72])
        """
        self._refuse_rotation(rotation)
        return Copula.fit(
            self,
            x,
            c=c,
            n=n,
            t=t,
            margins=margins,
            how=how,
            xl=xl,
            xr=xr,
            init=init,
        )

    @takes_unit
    def from_params(self, params: Any, margins: Any, rotation: int = 0) -> Any:
        """The model of a known parameter and margins; see
        ``Clayton.from_params``.

        Examples
        --------
        >>> from surpyval import Weibull
        >>> from surpyval.multivariate import Joe
        >>> margins = [
        ...     Weibull.from_params([10 * (d + 1), 2]) for d in range(3)
        ... ]
        >>> model = Joe.from_params([2.0], margins)
        >>> model.copula.from_params([3.0], margins).params
        array([3.])
        """
        self._refuse_rotation(rotation)
        params = self._check_params(params)
        margins = _check_margins(margins, self.n_axes, fitted_only=True)
        return self._model_cls()(self, params, margins, data=None, how="given")

    def _refuse_rotation(self, rotation: int) -> None:
        if rotation:
            raise ValueError(
                f"rotation={rotation!r}: a {self.name} copula of three or "
                "more series is not rotated (only the bivariate family is). "
                "Leave out rotation, choose the family by its tail (the "
                "Clayton has lower-tail dependence, the Gumbel and Joe "
                "upper), or join rotated pairs in a Vine."
            )

    def rotated(self, rotation: int) -> Copula:
        """A copula of three or more series is not rotated: ``rotated(0)``
        is itself, and any other rotation is refused.

        Examples
        --------
        >>> from surpyval.multivariate.parametric.copula import (
        ...     archimedean_nd,
        ... )
        >>> archimedean_nd.for_axes("Clayton", 3).rotated(0)
        Clayton copula of 3 series
        """
        self._refuse_rotation(rotation)
        return self

    def _proven(
        self, margin_models: list, data: Any, theta: npt.NDArray
    ) -> tuple[npt.NDArray, float | None]:
        """As the bivariate families', where no series is right or interval
        censored or truncated, and the proof takes a small part of the fit's
        time (``_proof_nd.prove``)."""
        from . import _proof_nd

        dims = self._prepared(margin_models, data)
        found = _proof_nd.prove(
            self, dims, data.n, float(theta[0]), times=_proof_nd.AT_A_FIT
        )
        return onp.array([found.theta]), found.short_by

    def _refuse_if_it_runs_off(self, margin_models: list, data: Any) -> None:
        """Refuse data on which, with these margins, the likelihood is proven
        to have no maximum (``_proof_nd.runs_off``, ``_powers``)."""
        from . import _powers, _proof_nd

        if fitted_anyway():
            return
        dims = self._prepared(margin_models, data)
        way = _proof_nd.runs_off(_proof_nd.groups_of(dims, data.n))
        if way is None and _powers.total(dims, data.n) > 0:
            way = "unbounded"
        if way is None:
            return
        if way == "unbounded":
            why = (
                "in each row observed in more than one series the margins "
                "give all of those the same probability, so the likelihood "
                f"grows without bound as {self.dependence_limits[1]}"
            )
        else:
            why = (
                "no row is observed in more than one series, and every row is "
                "likeliest where they are all in exactly the same order, "
                f"which no {self.name} copula has: the likelihood keeps "
                f"rising as {self.dependence_limits[1]}"
            )
        raise NoFiniteMaximumError(
            no_maximum_refusal(
                f"{self.name} copula",
                why,
                "Model the series as functions of one of them if they are; "
                "otherwise provide rows, observed in two or more of the "
                "series, that are not in that order",
            )
        )

    def _pair_views(self, data: Any) -> list:
        from .elliptical_nd import _pair_view

        return [
            _pair_view(data, i, j)
            for i in range(self.n_axes)
            for j in range(i + 1, self.n_axes)
        ]

    def _warn_if_in_one_order(
        self,
        margin_models: list,
        data: Any,
        theta: npt.NDArray,
        fitted: list,
    ) -> None:
        """As the bivariate families, where every pair of the series is in
        one order: one ``theta`` serves them all."""
        from ._perfect import in_one_order

        pairs = itertools.combinations(range(self.n_axes), 2)
        if all(in_one_order(1, data, i, j) for i, j in pairs):
            super()._warn_if_in_one_order(margin_models, data, theta, fitted)

    def _warn_if_perfectly_dependent(
        self,
        data: Any,
        theta: npt.NDArray,
        dims: list,
        margin_models: list,
        fitted: list,
        joint: bool,
    ) -> bool:
        """Warn when the likelihood grows without bound towards the perfect
        dependence of every pair of the series, which the family reaches only
        as ``theta`` grows without bound (see the bivariate families). One
        such pair among others that are not has a maximum: one ``theta``
        serves them all."""
        from ._perfect import runs_off

        views = self._pair_views(data)
        pairs = itertools.combinations(range(self.n_axes), 2)
        if not all(
            runs_off(1, self, dims, margin_models, fitted, joint, data, pair)
            for pair in pairs
        ):
            return False
        rows = [_perfect_dependence(view)[1] for view in views]
        warn_no_maximum(
            f"every pair of the {self.n_axes} series is perfectly "
            f"concordant (Kendall's tau = 1) in the rows that observe both "
            f"(at least {min(rows)}), the comonotone copula, which the "
            f"{self.name} family reaches only as "
            f"{self.dependence_limits[1]}, and the likelihood keeps "
            "increasing towards it",
            f"The reported theta = {float(theta[0]):.4g} and the dependence "
            "measures derived from it are meaningless",
            "the series are increasing functions of one another: model "
            "that relationship directly rather than with a copula",
        )
        return True

    def _warn_if_at_independence(self, data: Any, theta: npt.NDArray) -> None:
        """As the bivariate families' (#664): warn when the fit ends at the
        family's independence bound."""
        if not self._at_independence(theta).any():
            return
        from scipy.stats import kendalltau

        taus = []
        for view in self._pair_views(data):
            both = onp.all(view.c == 0, axis=1)
            if both.sum() >= 3:
                taus.append(kendalltau(*view.x[both].T).statistic)
        observed = (
            " (the mean Kendall's tau of the pairs of series, in the rows "
            f"that observe both, is {onp.mean(taus):.3g})"
            if taus
            else ""
        )
        warnings.warn(
            f"The {self.name} copula fit ended at theta = "
            f"{float(theta[0]):.4g}, the bound of the family's range where "
            f"it is the independence copula: the data's dependence{observed} "
            "is outside what the family can model. The estimate is the "
            "independence copula, with no standard error or Wald bound; a "
            "Gaussian or Student-t copula takes negative dependence, and a "
            "different one for each pair.",
            UserWarning,
            stacklevel=caller_stacklevel(),
        )


def _log_frailty(name: str, theta: float, size: int, rng: Any) -> npt.NDArray:
    """The logs of ``size`` draws of the frailty whose Laplace transform
    is the generator: a gamma (Clayton), a positive stable (Gumbel;
    Chambers, Mallows and Stuck 1976), a logarithmic (Frank; Kemp 1981)
    or a Sibuya variable (Joe; a geometric one of a
    ``Beta(1 / theta, 1 - 1 / theta)`` probability). In logs, as each
    leaves the range of a float under strong dependence."""
    alpha = 1.0 / theta

    def log_gamma(shape: float) -> npt.NDArray:
        # a Gamma(a) is a Gamma(a + 1) times U^(1 / a)
        return (
            onp.log(rng.standard_gamma(shape + 1.0, size))
            - rng.standard_exponential(size) / shape
        )

    if name == "Clayton":
        return onp.log(theta) + log_gamma(alpha)
    if name == "Gumbel":
        beta = (theta - 1.0) / theta
        angle = onp.pi * rng.uniform(size=size)
        log_w = onp.log(rng.standard_exponential(size))
        if beta == 0.0:
            return onp.zeros(size)
        # Kanter's form: S = sin(a A) / sin(A)^(1/a) (sin((1 - a) A) /
        # W)^((1 - a) / a)
        return (
            onp.log(onp.sin(alpha * angle))
            - theta * onp.log(onp.sin(angle))
            + beta * theta * (onp.log(onp.sin(beta * angle)) - log_w)
        )
    e = rng.standard_exponential(size)
    if name == "Frank":
        # a geometric variable of the probability e^(-theta U)
        log_p = -theta * rng.uniform(size=size)
    else:
        beta = (theta - 1.0) / theta
        if beta == 0.0:
            return onp.zeros(size)
        a, b = log_gamma(alpha), log_gamma(beta)
        log_p = a - onp.logaddexp(a, b)
    # floor(E / -log(1 - p)) + 1; where that is past 2^53, its log
    log_ratio = onp.log(e) - _log_neg_log1mp(log_p)
    whole = onp.log1p(onp.floor(onp.exp(onp.minimum(log_ratio, 40.0))))
    return onp.where(log_ratio > 36.0, log_ratio, whole)


def _log_neg_log1mp(log_p: Any) -> Any:
    """``log(-log(1 - p))`` from ``log p``."""
    return onp.where(
        log_p < -30.0,
        log_p,
        onp.log(-onp.log1p(-onp.exp(onp.minimum(log_p, 0.0)))),
    )


def for_axes(name: str, axes: int) -> ArchimedeanCopulaND:
    """The ``name`` copula (``"Clayton"``, ``"Gumbel"``, ``"Frank"`` or
    ``"Joe"``) of ``axes`` series."""
    if axes > MAX_SERIES:
        raise ValueError(
            f"A {name} copula takes up to {MAX_SERIES} series, got {axes}: "
            "a row's likelihood is a sum over the subsets of its censored "
            "series, which is checked up to that many. Fit it to "
            f"{MAX_SERIES} of the series at a time, or use a Gaussian "
            "copula with structure='exchangeable'."
        )
    return ArchimedeanCopulaND(name, axes)
