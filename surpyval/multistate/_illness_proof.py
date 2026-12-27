r"""Healthy, ill and dead without recovery, at constant intensities, seen at
visits: a ceiling on the likelihood over every value of them. (And healthy to
ill to dead, with no way past.)

With :math:`\lambda` the intensity of leaving the first state, :math:`p` the
share of those who leave it for the second, and :math:`\mu` the intensity of
leaving that, a unit seen in the first state is seen, a time :math:`t` later,

- there still: :math:`e^{-\lambda t}`;
- in the second: :math:`p E`, :math:`E = \lambda g`, :math:`g = \int_0^t
  e^{-\lambda u - \mu (t - u)} du`;
- in the last: :math:`A = 1 - e^{-\lambda t} - p E`, which is also :math:`(1
  - p) F(\lambda) + p G`, :math:`F` the chance of having left the first and
  :math:`G` that of having left both;
- entering the last at just that time: :math:`f = (1 - p) \lambda e^{-\lambda
  t} + p \lambda \mu g`;

and one seen in the second: there still :math:`e^{-\mu t}`, in the last
:math:`1 - e^{-\mu t}`, entering it then :math:`\mu e^{-\mu t}`.

**A box of finite values.** Let :math:`c` be its middle, :math:`r` its half
widths and :math:`\Delta` the way from the middle to a point of it. The
log-likelihood is, term by term, at most its value and slope at :math:`c` and
a remainder of the second order:

- :math:`-\lambda t`, :math:`-\mu t`, :math:`\log(1 - e^{-\mu t})`,
  :math:`\log \lambda`, :math:`\log \mu`, :math:`\log p`, :math:`\log(1 -
  p)` are concave: no remainder;
- :math:`\log g = -\mu t + \log \int_0^t e^{-(\lambda - \mu) u} du`, whose
  second derivative by :math:`\lambda - \mu` is the variance of an
  Exponential cut off at :math:`t`, at most :math:`t^2 / 12`: at most
  :math:`(r_\lambda + r_\mu)^2 t^2 / 24`. (With :math:`2 y = (\lambda - \mu)
  t` that variance is :math:`(1 / y^2 - 1 / \sinh^2 y) t^2 / 4`, and the
  bracket is :math:`\sum_{k \ge 1} 2 (k^2 \pi^2 - y^2) / (k^2 \pi^2 + y^2)^2
  \le \sum 2 / (k \pi)^2 = 1 / 3`, by the partial fractions of :math:`1 /
  \sinh^2`);
- :math:`\log A \le \log A_c + (A - A_c) / A_c`. In :math:`A`,
  :math:`-e^{-\lambda t}` is concave, and :math:`g`, an integral of
  exponentials, is convex, so it is no less than its tangent plane:
  :math:`-p_c \lambda g` is at most its linear part and :math:`p_c (|g_\lambda|
  r_\lambda^2 + |g_\mu| r_\lambda r_\mu)`; and :math:`-(p - p_c) (E - E_c)`
  at most :math:`r_p \max |E - E_c|`;
- :math:`\log f` likewise, with the second derivatives of :math:`f` in the box
  bounded one by one.

So a ceiling is the value at the middle, :math:`\sum_i |\nabla_i| r_i`, and
the remainders. It is above the highest value in the box by a multiple of
the square of its width, so that the boxes may grow in proportion to their
distance from the fit: some thousands cover everything but what is far out.

**Any box**, with ends at 0 or infinity among them: each chance has its
highest value at a corner. :math:`F` and :math:`G` rise with both intensities,
:math:`A` falls in :math:`p` (:math:`G \le F`), :math:`E \le \lambda_1
g(\lambda_0, \mu_0)`, and :math:`E = F - G \le F(\lambda_1) - G(\lambda_0,
\mu_0)`. The density of the sum of the two times at :math:`t` is
:math:`\lambda \mu g`; if :math:`\mu` has no end, it is, for any :math:`s < t`,
at most :math:`\max_{[t - s, t]} \lambda e^{-\lambda u} + \mu e^{-\mu s}` (the
second time is less than :math:`s`, or not), alike if :math:`\lambda` has
none, and at most :math:`\max(2 m, 4 m^2 t) e^{-m t}`, :math:`m` the lesser of
the two, if neither has (:math:`e^{-\mu t} - e^{-\lambda t}` over
:math:`\lambda - \mu`, with :math:`\lambda \ge 2 \mu` or less).

If the ceilings of all the boxes are at most 1e-6 above the fit's
log-likelihood, the fit is proven; and there is a maximum, as those of the
boxes without end are below it.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt

from surpyval.utils.maximum_proof import PROVEN_WITHIN

#: The most boxes looked at before the proof is given up, and how many at
#: once.
_MOST, _AT_ONCE = 400_000, 4096
#: What a difference of chances can be off by: next to nothing beside 1, and
#: not beside a small difference.
_OFF = 16.0 * float(np.finfo(float).eps)


class Seen(NamedTuple):
    """How many units of each kind there are for each gap ``t``: first state
    to first, second, last, and to the last at that time; second to second,
    last, and to the last at that time."""

    t: npt.NDArray
    aa: npt.NDArray
    ab: npt.NDArray
    ad: npt.NDArray
    ad_at: npt.NDArray
    bb: npt.NDArray
    bd: npt.NDArray
    bd_at: npt.NDArray


def _moments(
    lam: npt.NDArray, mu: npt.NDArray, t: npt.NDArray
) -> tuple[npt.NDArray, npt.NDArray]:
    """``g`` and the mean of ``u`` under it (the module docstring)."""
    y = (lam - mu) * t
    flip = y < 0
    a = np.abs(y)
    small = a < 1e-3
    a_ = np.where(small, 1.0, a)
    # int_0^1 e^(-a v) dv, and the mean of v
    whole = np.where(
        small,
        1 - a / 2 + a**2 / 6 - a**3 / 24 + a**4 / 120,
        -np.expm1(-a_) / a_,
    )
    mean = np.where(
        small,
        0.5 - a / 12.0 + a**3 / 720,
        1.0 / a_ - np.exp(-a_) / -np.expm1(-a_),
    )
    # (from the end at which the exponential is highest)
    g = t * np.exp(-np.minimum(lam, mu) * t) * whole
    return g, t * np.where(flip, 1.0 - mean, mean)


def _log(n: npt.NDArray, value: npt.NDArray) -> npt.NDArray:
    """``n log(value)``, 0 where ``n`` is."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(n > 0, n * np.log(value), 0.0)


def _at_middle(
    d: Seen, c: npt.NDArray, r: npt.NDArray
) -> tuple[npt.NDArray, npt.NDArray]:
    """The ceilings of boxes with the middles ``c`` and the half widths
    ``r``, each ``(boxes, 3)`` for the two intensities and the share; and
    what each of the three adds by its slope."""
    lam, mu, p = (c[:, k : k + 1] for k in range(3))
    r1, r2, r3 = (r[:, k : k + 1] for k in range(3))
    t = d.t[None, :]
    g, m = _moments(lam, mu, t)
    g_l, g_m = -g * m, -g * (t - m)
    E, E_l, E_m = lam * g, g + lam * g_l, lam * g_m
    stay = np.exp(-lam * t)
    # (the log of a chance is below its tangent at any number, so at this one
    # too, which rounding does not take to 0)
    A = np.maximum(-np.expm1(-lam * t) - p * E, _OFF)
    value = -(d.aa * lam * t) - (d.bb + d.bd_at) * mu * t
    value += _log(d.ab, p * E) + _log(d.ad, A)
    value += _log(d.bd, -np.expm1(-mu * t)) + _log(d.bd_at, mu)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        by_l = -d.aa * t + d.ab * (1.0 / lam - m)
        by_m = -(d.bb + d.bd_at) * t - d.ab * (t - m)
        by_m += np.where(d.bd > 0, d.bd * t / np.expm1(mu * t), 0.0)
        by_m += np.where(d.bd_at > 0, d.bd_at / mu, 0.0)
        by_p = np.where(d.ab > 0, d.ab / p, 0.0)
        each = np.where(d.ad > 0, d.ad / A, 0.0)
        by_l += each * (t * stay - p * E_l)
        by_m -= each * p * E_m
        by_p -= each * E
        # The remainders
        l0, m0 = lam - r1, mu - r2
        low, _ = _moments(l0, m0, t)
        high, _ = _moments(lam + r1, mu + r2, t)
        off = np.maximum((lam + r1) * low - E, E - l0 * high)
        bend = np.abs(g_l) * r1**2 + np.abs(g_m) * r1 * r2
        more = d.ab * t**2 * (r1 + r2) ** 2 / 24.0
        more += each * (p * bend + r3 * off + 2.0 * _OFF)
        if np.any(d.ad_at > 0):
            f2 = lam * mu * g
            f = (1 - p) * lam * stay + p * f2
            value += _log(d.ad_at, f)
            each = np.where(d.ad_at > 0, d.ad_at / f, 0.0)
            first = stay * (1 - lam * t)
            f2_l, f2_m = mu * (g + lam * g_l), lam * (g + mu * g_m)
            by_l += each * ((1 - p) * first + p * f2_l)
            by_m += each * p * f2_m
            by_p += each * (f2 - lam * stay)
            l1, m1 = lam + r1, mu + r2
            out = np.exp(-l0 * t)
            second = t * (2 + l1 * t) * out
            f2_ll = m1 * (2 * t + l1 * t**2) * low
            f2_mm = l1 * (2 * t + m1 * t**2) * low
            f2_lm = (1 + l1 * t) * (1 + m1 * t) * low
            rest = (1 - p + r3) * 0.5 * second * r1**2
            rest += (p + r3) * (
                0.5 * f2_ll * r1**2 + 0.5 * f2_mm * r2**2 + f2_lm * r1 * r2
            )
            # (what the share and an intensity change together)
            rest += r3 * r1 * (np.abs(first) + np.abs(f2_l))
            rest += r3 * r2 * np.abs(f2_m)
            more += each * rest
    # (the share's own terms of all the rows)
    slope = np.stack([by_l, by_m, by_p], axis=2).sum(axis=1)
    top = value.sum(axis=1) + np.sum(np.abs(slope) * r, axis=1)
    return np.asarray(top + more.sum(axis=1)), np.abs(slope) * r


def _at_corners(d: Seen, lo: npt.NDArray, hi: npt.NDArray) -> npt.NDArray:
    """The ceilings of boxes between ``lo`` and ``hi``, which may be 0 and
    infinite, by the highest value of each chance."""
    t = d.t[None, :]
    l0, m0, p0 = (lo[:, k : k + 1] for k in range(3))
    l1, m1, p1 = (hi[:, k : k + 1] for k in range(3))

    def left(rate: npt.NDArray) -> npt.NDArray:
        return -np.expm1(-rate * t)

    def both(lam: npt.NDArray, mu: npt.NDArray) -> npt.NDArray:
        """The chance of having left both states."""
        fast_l, fast_m = np.isinf(lam), np.isinf(mu)
        g, _ = _moments(
            np.where(fast_l, 1.0, lam), np.where(fast_m, 1.0, mu), t
        )
        # (1 less the chances of having left none, and the first alone)
        inside = left(np.where(fast_l, 1.0, lam)) - lam * g
        out = np.where(fast_l, left(mu), np.where(fast_m, left(lam), inside))
        return np.clip(out, 0.0, 1.0)

    with np.errstate(all="ignore"):
        g, _ = _moments(l0, m0, t)
        E = np.minimum(left(l1) - both(l0, m0) + _OFF, 1.0)
        E = np.where(np.isfinite(l1), np.minimum(E, l1 * g), E)
        A = (1 - p0) * left(l1) + p0 * (both(l1, m1) + _OFF)
        value = -(d.aa * l0 * t) + _log(d.ab, p1 * E) + _log(d.ad, A)
        value += -(d.bb * m0 * t) + _log(d.bd, left(m1))

        def peak(low: npt.NDArray, high: Any, at: Any) -> npt.NDArray:
            """The highest ``v exp(-v at)`` for ``v`` from ``low`` to
            ``high``."""
            best = np.clip(1.0 / at, low, high)
            return np.where(np.isinf(low), 0.0, best * np.exp(-best * at))

        value += _log(d.bd_at, peak(m0, m1, t))
        if np.any(d.ad_at > 0):
            f2 = np.full(np.broadcast_shapes(l0.shape, t.shape), np.inf)
            ended_l, ended_m = np.isfinite(l1), np.isfinite(m1)
            f2 = np.where(ended_l & ended_m, l1 * m1 * g, f2)
            for a0, a1, ended, b0 in (
                (l0, l1, ended_l, m0),
                (m0, m1, ended_m, l0),
            ):
                s = np.where(
                    b0 * t > 4,
                    np.minimum(3 * np.log(b0 * t) / b0, t / 2),
                    t / 2,
                )
                mixed = np.where(
                    np.isfinite(a1), a1 * np.exp(-a0 * (t - s)), np.inf
                ) + np.where(b0 * s > 1, b0 * np.exp(-b0 * s), np.inf)
                f2 = np.where(ended, np.minimum(f2, mixed), f2)
            least = np.minimum(l0, m0)
            f2 = np.where(
                least * t > 2,
                np.minimum(
                    f2,
                    np.maximum(2 * least, 4 * least**2 * t)
                    * np.exp(-least * t),
                ),
                f2,
            )
            value += _log(d.ad_at, (1 - p0) * peak(l0, l1, t) + p1 * f2)
    return np.asarray(value.sum(axis=1))


def log_likelihood(d: Seen, lam: float, mu: float, p: float) -> float:
    """The log-likelihood at one point."""
    c = np.array([[lam, mu, p]])
    lam_, mu_, p_ = (c[:, k : k + 1] for k in range(3))
    t = d.t[None, :]
    g, _ = _moments(lam_, mu_, t)
    E = lam_ * g
    value = -(d.aa * lam_ * t) - (d.bb + d.bd_at) * mu_ * t
    value = value + _log(d.ab, p_ * E)
    value += _log(d.ad, -np.expm1(-lam_ * t) - p_ * E)
    value += _log(d.bd, -np.expm1(-mu_ * t)) + _log(d.bd_at, mu_)
    value += _log(
        d.ad_at, (1 - p_) * lam_ * np.exp(-lam_ * t) + p_ * lam_ * mu_ * g
    )
    return float(value.sum())


def shortfall(
    d: Seen, lam: float, mu: float, p: float, past: bool = True
) -> "float | None":
    """The most that the log-likelihood can be above its value at the
    intensities ``lam`` and ``mu`` and the share ``p``, whatever they are;
    ``None`` where that is not proven to be within 1e-6 (``PROVEN_WITHIN``).
    Without ``past`` there is no way past the second state, and the share is
    1."""
    level = log_likelihood(d, lam, mu, p)
    if not np.isfinite(level):
        return None
    count = float(sum(np.sum(n) for n in d[1:]))
    rounding = 1e2 * np.finfo(float).eps * (1.0 + count + abs(level))
    # (the chance of being found in the last state is a difference)
    each = np.exp(-lam * d.t)
    dead = 1.0 - each - p * lam * _moments(lam + 0 * d.t, mu + 0 * d.t, d.t)[0]
    if np.any((d.ad > 0) & (dead <= _OFF)):
        return None
    with np.errstate(divide="ignore", invalid="ignore"):
        rounding += float(np.sum(np.where(d.ad > 0, d.ad * _OFF / dead, 0.0)))
    room = PROVEN_WITHIN - rounding
    far = np.exp(np.linspace(-6.0, 6.0, 7))
    ends = [
        np.concatenate([[0.0], at * far, [np.inf]])
        for at in (max(lam, 1e-3 / d.t.max()), max(mu, 1e-3 / d.t.max()))
    ]
    share = np.linspace(0.0, 1.0, 5) if past else np.array([1.0, 1.0])
    corners = np.meshgrid(*(np.arange(len(e) - 1) for e in (*ends, share)))
    at = [np.ravel(k) for k in corners]
    lo = np.column_stack([e[k] for e, k in zip((*ends, share), at)])
    hi = np.column_stack([e[k + 1] for e, k in zip((*ends, share), at)])
    worst, used = 0.0, 0
    fit = np.array([lam, mu, 1.0])
    while len(lo):
        used += len(lo)
        if used > _MOST:
            return None
        now_lo, now_hi = lo[-_AT_ONCE:], hi[-_AT_ONCE:]
        lo, hi = lo[:-_AT_ONCE], hi[:-_AT_ONCE]
        top = _at_corners(d, now_lo, now_hi)
        ended = np.all(np.isfinite(now_hi), axis=1)
        width = np.where(np.isfinite(now_hi), now_hi - now_lo, 0.0)
        by = np.where(
            np.isfinite(now_hi),
            width / np.maximum(now_lo, 1e-3 * fit + 1e-300),
            np.inf,
        )
        # (a share's width is measured against 1)
        by[:, 2] = width[:, 2]
        if np.any(ended):
            c = 0.5 * (now_lo + now_hi)[ended]
            sharper, each = _at_middle(d, c, 0.5 * width[ended])
            sharper = np.where(np.isfinite(sharper), sharper, np.inf)
            top[ended] = np.minimum(top[ended], sharper)
        above = top - level
        fine = above <= np.where(ended, room, -rounding)
        worst = max(worst, float(np.max(above[fine], initial=0.0)))
        a, b, by = now_lo[~fine], now_hi[~fine], by[~fine]
        if not len(a):
            continue
        k = np.argmax(by, axis=1)
        row = np.arange(len(a))
        left, right = a[row, k], b[row, k]
        if np.any(right - left < 1e-11 * fit[k]) or np.any(
            np.isinf(right) & (left > 1e12 * fit[k])
        ):
            return None
        middle = np.where(
            np.isinf(right),
            np.maximum(4.0 * left, 1e-3 * fit[k]),
            0.5 * (left + right),
        )
        upper, lower = b.copy(), a.copy()
        upper[row, k] = middle
        lower[row, k] = middle
        lo = np.concatenate([lo, a, lower])
        hi = np.concatenate([hi, upper, b])
    return worst + rounding


def seen_in(data: Any) -> "tuple[Seen, bool, tuple] | None":
    """The gaps between visits (``panel._PanelData``) of a healthy, an ill
    and a dead state without recovery, whether there is a way past the
    second, and the three states' positions; ``None`` where they are of
    another kind."""
    from surpyval.multistate._constant_rates import _single, lengths_of

    tm = data.tm
    moves = {(int(a), int(b)) for a, b in zip(tm.from_index(), tm.to_index())}
    ends = data.intervals()
    kind = data.kind[ends]
    if tm.n_states != 3 or len(data.cuts) or not _single(data):
        return None
    for a, b, last in (
        (0, 1, 2),
        (0, 2, 1),
        (1, 0, 2),
        (1, 2, 0),
        (2, 0, 1),
        (2, 1, 0),
    ):
        if moves in ({(a, b), (b, last)}, {(a, b), (a, last), (b, last)}):
            break
    else:
        return None
    state = np.argmax(data.obs, axis=1)
    frm, to = state[ends - 1], state[ends]
    # (a gap whose end was exact otherwise than by an entry to the last)
    if np.any(kind == 1) or np.any((kind == 2) & (to != last)):
        return None
    found = lengths_of(data)
    if found is None:
        return None
    t, which = found

    def count(one: int, other: int, at: int) -> npt.NDArray:
        rows = (frm == one) & (to == other) & (kind == at)
        return np.bincount(np.ravel(which)[rows], minlength=t.size).astype(
            float
        )

    seen = Seen(
        t,
        count(a, a, 0),
        count(a, b, 0),
        count(a, last, 0),
        count(a, last, 2),
        count(b, b, 0),
        count(b, last, 0),
        count(b, last, 2),
    )
    return seen, (a, last) in moves, (a, b, last)


def gap_of(data: Any, rates: npt.ArrayLike, log_lik: float) -> "float | None":
    """The most that the log-likelihood of such visits can be above its
    value at the intensities ``rates``, one for each transition,
    where it is ``log_lik`` by the model; ``None``
    where that is not proven, or the visits are of another kind."""
    from surpyval.multistate._constant_rates import agree

    found = seen_in(data)
    if found is None:
        return None
    seen, past, (a, b, last) = found
    of = {
        (int(f), int(t)): float(rate)
        for f, t, rate in zip(
            data.tm.from_index(), data.tm.to_index(), np.ravel(rates)
        )
    }
    leave = of[a, b] + of.get((a, last), 0.0)
    share = of[a, b] / leave if past and leave > 0 else 1.0
    own = log_likelihood(seen, leave, of[b, last], share)
    if not agree(own, log_lik):
        return None
    gap = shortfall(seen, leave, of[b, last], share, past)
    return None if gap is None else gap + abs(own - log_lik)
