"""The maximum-likelihood fit of a Gamma to units that failed at known ages
and units still running, worked out without a search.

Where every unit failed, the mean is that of the ages, and one equation is
left for the shape: ``log k - digamma(k)`` is the log of the mean less the
mean of the logs. Newton's steps in ``1 / k`` never pass its root and are
within 3e-17 of it, as a share, after five, for all data (Theorem 1 of
``docs/proofs/gamma_direct.rst``; the case is old, the number is not).

With units still running the log-likelihood is climbed in ``log k`` and the log
of the mean. It is not concave, but has one point with no slope at most
(Theorem 19 of ``gamma_beta_gompertz``), so a climb that gains enough at each
step ends at the best answer from any start (Theorem 2). How much higher the
log-likelihood can be than where it ended is shown from the last look at the
data (Theorem 3), with what the sums can be off by (Corollary 2). It is what is
reported, and where it does not say that the best is found the fit is searched
for as any other.
``fitters.direct_shape`` asks for the answer.
"""

from typing import NamedTuple

import numpy as np
import numpy.typing as npt
from scipy.special import gammaln, polygamma, psi

Array = npt.NDArray

#: From this shape on what is a small difference is taken from its series
_SERIES = 12.0
_BETA = (-1 / 12, 1 / 120, -1 / 252, 1 / 240, -1 / 132, 691 / 32760)
_SPREAD = (-1 / 6, 1 / 30, -1 / 42, 1 / 30, -5 / 66, 691 / 2730)
_SIZE = (-1 / 12, 1 / 360, -1 / 1260, 1 / 1680, -1 / 1188, 691 / 360360)
#: Newton's steps for units that all failed (Theorem 1: five are enough)
_ROOT_STEPS = 6

#: Places and weights on [0, 1] for a piece of the net
_PLACES, _WEIGHTS = np.polynomial.legendre.leggauss(12)
_PLACES, _WEIGHTS = 0.5 * (_PLACES + 1.0), 0.5 * _WEIGHTS
#: The net in ``sqrt(2 P)``, in which the law is a normal curve: how far it
#: goes; the longest piece; and the most that ``P`` changes over one
_REACH, _PIECE, _FALL = 11.0, 0.4, 1.5
_FAR_LEFT = -40.0 * 1.5 ** np.arange(80.0)
#: Sizes of the ellipses about a piece on which the terms are bounded, and the
#: largest share of the sums that they may be off by (gamma_direct, Lemma 3)
_ELLIPSES = np.geomspace(3.0, 64.0, 12)
_SURE = 1e-6
#: The share of them that is beyond the ends of the net
_PAST = 1e-20
#: Beyond this ``P`` a running unit has no chance that a double can hold
_MOST = 600.0

#: The least share of the information that a direction is taken to have
_LEAST = 1e-9
#: The most that an unknown moves in a step, and the share of the gain of a
#: straight line that a step has to have
_FAR, _ENOUGH = 2.0, 0.1
#: Newton's step, in standard errors, at which nothing is left to find; and
#: one from which a step that is not half as long as the last is one at the
#: rounding of the sums
_NEAR, _LEVEL = 1e-10, 1e-6
_STEPS, _HALVINGS = 100, 60
#: So many running units, and more, are first looked at in groups
_MANY, _GROUPS = 1000, 200


class Best(NamedTuple):
    """The best shape and rate, their covariance, the log-likelihood there,
    the most that it can be higher anywhere, and how many times the data were
    looked at."""

    params: Array
    covariance: Array
    log_likelihood: float
    gap: float
    looks: int


class _Units(NamedTuple):
    """The units, their ages taken from the mean of the failures: how many
    failed; the log of their mean age less the mean of the logs; and of those
    still running the log ages, rising, and how many there are at each."""

    failed: float
    spread: float
    running: Array
    n: Array


class _Look(NamedTuple):
    """At one place: the log-likelihood, without the logs of the ages; its
    slope, and minus its second slopes, in ``log k`` and the log of the mean;
    and the information of one unit seen to fail on each."""

    value: float
    slope: Array
    H: Array
    one: Array


def _fall(w: Array) -> Array:
    """``e^w - 1 - w``."""
    near = np.abs(w) < 0.3
    v = np.where(near, w, 0.0)
    series = np.ones_like(v)
    for j in range(16, 2, -1):
        series = 1.0 + v / j * series
    return np.where(near, 0.5 * v * v * series, np.expm1(w) - w)


def _less_its_log(d: Array) -> Array:
    """``d - log(1 + d)``."""
    near = np.abs(d) < 0.1
    v = np.where(near, d, 0.0)
    series = np.zeros_like(v)
    for j in range(20, 1, -1):
        series = 1.0 / j - v * series
    return np.where(near, v * v * series, d - np.log1p(d))


def _in_powers(k: float, terms: tuple) -> float:
    """``-(t0 / k + t1 / k^3 + t2 / k^5 + ...)``."""
    total, square = 0.0, k**-2.0
    for term in reversed(terms):
        total = term + square * total
    return -total / k


def _beta(k: float) -> float:
    """``k (log k - digamma(k))``, between 1/2 and 1."""
    if k < _SERIES:
        return float(k * (np.log(k) - psi(k)))
    return 0.5 + _in_powers(k, _BETA)


def _information(k: float) -> float:
    """``k^2 trigamma(k) - k``, between 1/2 and 1."""
    if k < _SERIES:
        return float(k * k * polygamma(1, k) - k)
    return 0.5 + _in_powers(k, _SPREAD)


def _log_size(k: float) -> float:
    """The log of the integral of ``e^(-P)`` over the whole line."""
    if k < _SERIES:
        return float(gammaln(k) + k - k * np.log(k))
    return float(0.5 * np.log(2.0 * np.pi / k)) + _in_powers(k, _SIZE)


def _net(k: float, most: float) -> Array:
    """Places on the line of ``w``, evenly spaced in ``sqrt(2 P)`` up to where
    ``P`` changes by more than 1.5 from one to the next, from there evenly in
    ``P``, at most 1 apart where ``e^w`` counts, and up to a ``P`` of 60.5
    more than ``most``."""
    turn, end = _FALL / _PIECE, np.sqrt(2.0 * most + _REACH**2)
    near = np.arange(0.0, turn, _PIECE)
    far = np.arange(turn**2, end**2 + 2.0 * _FALL, 2.0 * _FALL)
    right = np.concatenate([near, np.sqrt(far)])
    left = right[1 : np.searchsorted(right, _REACH) + 1][::-1] / np.sqrt(k)
    right = right / np.sqrt(k)
    net = np.concatenate(
        [-left * (1.0 + 0.5 * left), np.log1p(right * (1.0 + 0.5 * right))]
    )
    low, high = net[0], net[-1]
    if high - low > 1.0:
        more = [net, np.arange(np.ceil(max(-40.0, low)), high)]
        if low < -40.0:
            # (from there on in steps of half of what is behind)
            more.append(np.maximum(_FAR_LEFT, low))
        net = np.unique(np.concatenate(more))
    return net


def _off(k: float, net: Array) -> float:
    """The share of themselves, at most, that the sums over the pieces of
    ``net``, or over shorter ones, are off by (gamma_direct, Lemma 3)."""
    low, high = net[:-1, None], net[1:, None]
    half, middle = 0.5 * (high - low), 0.5 * (high + low)
    wide = 0.5 * half * (_ELLIPSES + 1.0 / _ELLIPSES)
    tall = 0.5 * half * (_ELLIPSES - 1.0 / _ELLIPSES)
    first, last = middle - wide, middle + wide
    nearest = np.where(first > 0, first, np.minimum(last, 0.0))
    size, up = np.hypot(np.maximum(-first, last), tall), np.exp(last)
    P = k * np.minimum(0.5 * size**2 * np.maximum(1.0, up), up + 1.0 + size)
    e = np.sqrt(k) * np.minimum(size * np.maximum(1.0, up), up + 1.0)
    most = np.maximum(1.0 + P, min(1.0, np.sqrt(k)) * e)
    grows = k * up * np.minimum(2.0, 0.5 * tall**2) - k * _fall(nearest)
    ends = k * _fall(net)
    # (0 is a place of the net)
    least = np.minimum(ends[1:], ends[:-1])[:, None]
    there = np.maximum(ends[1:], ends[:-1])[:, None]
    log_share = grows + there + most / 100.0 - 24.0 * np.log(_ELLIPSES)
    share = np.exp(log_share) * (most / (1.0 + least)) ** 3
    share *= 32.0 / 15.0 / (1.0 - _ELLIPSES**-2)
    return float(np.max(np.min(share, axis=1))) + _PAST


class _Cut(NamedTuple):
    """Of the law cut off at each of some places: the log of the chance beyond
    it; the means of the slopes ``beta - P`` and ``e``; and the second slopes
    of the log of the chance in ``log k``, in both unknowns over ``k``, and in
    the log of the mean over ``k``."""

    log_chance: Array
    in_k: Array
    in_theta: Array
    k_k: Array
    k_theta: Array
    theta_theta: Array


def _cut_off(k: float, w: Array, most: float) -> _Cut:
    """For the places ``w``, rising, with a ``P`` of ``most`` at the most
    above 0. Beyond a place that nearly all of the law is beyond, the means
    are those of the whole law, known and mostly 0, less the little that is
    before it."""
    beta, one = _beta(k), _information(k)
    net = _net(k, most)
    w = np.maximum(w, net[0])
    ends = np.concatenate([net, w])
    # (two rising runs)
    ends.sort(kind="stable")
    long = np.diff(ends)
    at = ends[:-1, None] + long[:, None] * _PLACES
    fall = _fall(at)
    e, P = fall + at, k * fall
    share = np.exp(-P) * (long[:, None] * _WEIGHTS)
    slope = beta - P
    by_slope, by_e = share * slope, share * e
    parts = (share, by_slope, by_e, by_slope * slope, by_slope * e, by_e * e)
    pieces = np.array([np.sum(part, axis=1) for part in parts])
    # (from either end on, where the terms are least)
    before = np.zeros((6, len(ends)))
    np.cumsum(pieces, axis=1, out=before[:, 1:])
    beyond = np.zeros((6, len(ends)))
    np.cumsum(pieces[:, ::-1], axis=1, out=beyond[:, 1:])
    here = np.searchsorted(ends, w)
    before, beyond = before[:, here], beyond[:, ::-1][:, here]
    whole = float(np.sum(pieces[0]))
    chance = beyond[0]
    early = before[0] < 0.5 * whole
    s, x = (np.where(early, -before[i], beyond[i]) / chance for i in (1, 2))
    ss = np.where(early, one * before[0] - before[3], beyond[3] - one * chance)
    sx = np.where(early, -before[4], beyond[4])
    xx = np.where(early, before[0] - k * before[5], k * beyond[5] - chance)
    return _Cut(
        np.where(
            early,
            np.log1p(-before[0] / whole),
            np.log(chance) - _log_size(k),
        ),
        s,
        x,
        s + ss / chance - s * s,
        x + sx / chance - s * x,
        xx / chance - x - k * x * x,
    )


def _look(units: _Units, at: Array) -> "_Look | None":
    """The data looked at from ``at``: ``log k``, and the log of the mean less
    that of the failures' mean (gamma_direct, Lemma 1). ``None`` where a unit
    still running has no chance."""
    k, theta = float(np.exp(at[0])), float(at[1])
    beta, one = _beta(k), _information(k)
    size = _log_size(k)
    failed = units.failed
    e = float(np.expm1(-theta))
    P = k * (units.spread + float(_fall(np.array(-theta))))
    value = failed * (-size - P)
    slope = failed * np.array([beta - P, k * e])
    cross = failed * k * e
    in_k, in_theta = failed * (beta - one - P), -failed * k * (1.0 + e)
    if len(units.running):
        w, n = units.running - theta, units.n
        most = k * float(_fall(w[-1:])[0]) if w[-1] > 0 else 0.0
        if not most < _MOST:
            return None
        cut = _cut_off(k, w, most)
        value += float(n @ cut.log_chance)
        slope += np.array([n @ cut.in_k, k * (n @ cut.in_theta)])
        in_k += float(n @ cut.k_k)
        cross += k * float(n @ cut.k_theta)
        in_theta += k * float(n @ cut.theta_theta)
    return _Look(
        float(value),
        slope,
        -np.array([[in_k, cross], [cross, in_theta]]),
        np.array([one, k]),
    )


def _start(units: _Units) -> Array:
    """The Gamma of all the ages, as if every unit had failed there, with its
    mean moved up by as much as that of an exponential law would be, and less
    for a law that is narrower."""
    n, y = units.n, units.running
    total = units.failed + float(np.sum(n))
    mean = 1.0 + float(n @ np.expm1(y)) / total
    logs = (float(n @ y) - units.failed * units.spread) / total
    spread = max(float(np.log(mean)) - logs, 1e-26)
    k = _shape(spread)[0]
    up = np.log(total / units.failed) / np.sqrt(max(1.0, k))
    return np.array([np.log(k), np.log(mean) + up])


def _shape(spread: float) -> "tuple[float, float]":
    """The shape at which ``log k - digamma(k)`` is ``spread``, and how much
    above it that still is there (gamma_direct, Theorem 1)."""
    u, over = 2.0 * spread, 0.0
    for _ in range(_ROOT_STEPS):
        over = u * _beta(1.0 / u) - spread
        u -= over / _information(1.0 / u)
    return 1.0 / u, abs(u * _beta(1.0 / u) - spread)


def _all_failed(units: _Units) -> "tuple[Array, _Look, float, int] | None":
    k, over = _shape(units.spread)
    if not 2.0 * over < 1.0 / k:
        return None
    at = np.array([np.log(k), 0.0])
    seen = _look(units, at)
    if seen is None:
        return None
    gap = 2.0 * units.failed * (over * k) ** 2 / (1.0 - 2.0 * over * k)
    return at, seen, gap, 1


def _short_by(units: _Units, at: Array, seen: _Look) -> "float | None":
    """How much higher the log-likelihood can be anywhere than at ``at``
    (gamma_direct, Theorem 3 with Corollary 2), ``None`` where the look does
    not say.
    """
    k, theta = float(np.exp(at[0])), float(at[1])
    P = k * (units.spread + float(_fall(np.array(-theta))))
    running, off = _of_the_running(k, units.running - theta, units.n)
    size = units.failed * (1.0 + P) + running
    scale = np.sqrt(seen.one)
    least = float(np.linalg.eigvalsh(seen.H / np.outer(scale, scale))[0])
    slope = float(np.linalg.norm(seen.slope / scale))
    q = max(1.0, 1.0 / np.sqrt(k))
    third = 1030.0 * q**3 * size
    # (how far off the sums can be, and the ends that they leave out)
    allowed = off * running + _PAST * float(np.sum(units.n))
    slope, least = slope + 75.0 * q * allowed, least - 900.0 * q**2 * allowed
    if not (off <= _SURE and least > 0 and np.isfinite(third)):
        return None
    if not 5.0 * slope / least <= min(1.0 / (500.0 * q), least / (2 * third)):
        return None
    return slope**2 / least


def _of_the_running(k: float, w: Array, n: Array) -> "tuple[float, float]":
    """A number not below the sum of ``n R`` (gamma_direct, Theorem 3) over the
    units still running at ``w``: in groups, each with the number of its last
    unit (Corollary 1). And the share that the sums over the net for these
    units can be off by."""
    first = np.linspace(0, len(w), min(len(w), _GROUPS) + 1).astype(int)
    last, count = w[first[1:] - 1], np.add.reduceat(n, first[:-1])
    top = max(float(last[-1]), 0.0)
    net = _net(k, k * float(_fall(np.array(top))))
    last = np.maximum(last, net[0])
    ends = np.sort(np.concatenate([net, last, [0.0]]))
    long = np.diff(ends)
    size = 1.0 + k * _fall(ends[:-1, None] + long[:, None] * _PLACES)
    share = np.exp(1.0 - size) * (long[:, None] * _WEIGHTS)
    third = size**3 * np.exp(size / 100.0)
    one, by_size, by_third = (
        np.append(0.0, np.cumsum(np.sum(part, axis=1)[::-1]))[::-1]
        for part in (share, share * size, share * third)
    )
    here, middle = np.searchsorted(ends, last), np.searchsorted(ends, 0.0)
    chance = one[here] / one[0]
    below = np.append(0.0, np.cumsum(np.sum(share * third, axis=1)))[here]
    second = np.exp(0.06 / chance) / chance**3 * below / one[0]
    whole = by_third[0] / one[middle]
    whole = whole * np.exp(by_size[0] / one[middle] / 100.0)
    beyond = by_third[here] / one[here]
    beyond = beyond * np.exp(by_size[here] / one[here] / 100.0)
    beyond = np.where(last > 0, np.maximum(beyond, whole), whole)
    # (and what of the law is before the net, with the rounding)
    size = 1.001 * (count @ (np.minimum(second, beyond) + 1e-15))
    with np.errstate(over="ignore", invalid="ignore"):
        return float(size), _off(k, net)


def _grouped(units: _Units) -> _Units:
    """The same with the running units in groups, each at its mean log age."""
    first = np.linspace(0, len(units.n), _GROUPS + 1).astype(int)[:-1]
    n = np.add.reduceat(units.n, first)
    return units._replace(
        running=np.add.reduceat(units.n * units.running, first) / n, n=n
    )


def _climb(
    units: _Units, at: Array, near: float
) -> "tuple[Array, _Look, int] | None":
    """The climb from ``at`` (gamma_direct, Theorem 2), to where a step is
    shorter than ``near``, in standard errors, or at the rounding."""
    total = units.failed + float(np.sum(units.n))
    seen, looks, last = _look(units, at), 1, np.inf
    for _ in range(_STEPS):
        if seen is None or not np.isfinite(seen.value):
            return None
        scale = np.sqrt(total * seen.one)
        if not np.all(np.isfinite(seen.H)):
            return None
        own, V = np.linalg.eigh(seen.H / np.outer(scale, scale))
        along = V.T @ (seen.slope / scale)
        move = along / np.maximum(np.abs(own), _LEAST)
        step = float(np.sqrt(along @ move))
        done = step <= near or (step <= _LEVEL and step > 0.5 * last)
        if done and own[0] > _LEAST:
            return at, seen, looks
        last = step
        move = V @ move / scale
        share = min(1.0, _FAR / max(float(np.max(np.abs(move))), 1e-300))
        rounding = 1e-13 * max(1.0, abs(seen.value), total)
        for _ in range(_HALVINGS):
            there = at + share * move
            after = _look(units, there)
            looks += 1
            if after is not None and (
                after.value
                >= seen.value + _ENOUGH * share * step**2 - rounding
            ):
                break
            share *= 0.5
        else:
            return None
        at, seen = there, after
    return None


def _units_of(x: Array, failed: Array, n: Array) -> "tuple[_Units, float]":
    count = float(np.sum(n[failed]))
    origin = float(n[failed] @ (x[failed] / x[failed].max())) / count
    origin *= float(x[failed].max())
    off = (x - origin) / origin
    # (ages close to one another differ by more than their logs can hold)
    y = np.where(
        np.abs(off) < 0.5,
        np.log1p(np.where(np.abs(off) < 0.5, off, 0.0)),
        np.log(x) - np.log(origin),
    )
    ends = np.where(np.abs(off) < 0.5, _less_its_log(off), off - y)
    # (the mean of ``off`` is 0 but for the rounding of ``origin``)
    spread = float(n[failed] @ ends[failed]) / count
    order = np.argsort(y[~failed], kind="stable")
    units = _Units(count, spread, y[~failed][order], n[~failed][order])
    return units, origin


def best_gamma(x: Array, failed: Array, n: Array) -> "Best | None":
    """The best shape and rate for units at the ages ``x`` above 0, those that
    are ``failed`` failures and the others still running, with the counts or
    weights ``n``. ``None`` where there is no best answer, or it was not shown
    to be the best.

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval.univariate.parametric.fitters.direct_gamma import (
    ...     best_gamma,
    ... )
    >>> x, failed = np.array([4.0, 7.0, 9.0, 12.0]), np.array([1, 1, 1, 0]) > 0
    >>> found = best_gamma(x, failed, np.ones(4))
    >>> found.params.round(4).tolist(), found.looks < 9
    ([4.4172, 0.5007], True)
    """
    if not (np.any(failed) and np.all(n > 0) and np.all(np.isfinite(x))):
        return None
    if not np.all(x > 0):
        return None
    first, last = np.min(x[failed]), np.max(x[failed])
    if not (first < last or np.max(x) > last):
        # (one age explains every row)
        return None
    with np.errstate(all="ignore"):
        return _best(x, failed, n)


def _best(x: Array, failed: Array, n: Array) -> "Best | None":
    units, origin = _units_of(x, failed, n)
    if not (np.isfinite(units.spread) and np.isfinite(origin)):
        return None
    if len(units.running):
        at, before = _start(units), 0
        if not np.all(np.isfinite(at)):
            return None
        if len(units.running) >= _MANY:
            near = _climb(_grouped(units), at, 1e-3)
            if near is not None:
                at, before = near[0], near[2]
        ended = _climb(units, at, _NEAR)
        if ended is None:
            return None
        at, seen, looks = ended
        gap, looks = _short_by(units, at, seen), looks + before
    else:
        known = _all_failed(units) if units.spread > 0 else None
        if known is None:
            return None
        at, seen, gap, looks = known
    if gap is None:
        return None
    k = float(np.exp(at[0]))
    # (the mean first: the shape can be 1e13)
    rate = k / origin * float(np.exp(-at[1]))
    moves = np.array([[k, 0.0], [rate, -rate]])
    scale = np.sqrt(np.diag(seen.H))
    inverse = np.linalg.inv(seen.H / np.outer(scale, scale))
    covariance = moves @ (inverse / np.outer(scale, scale)) @ moves.T
    level = seen.value - float(n[failed] @ np.log(x[failed]))
    return Best(
        np.array([k, rate]), covariance, float(level), float(gap), looks
    )
