"""The maximum-likelihood fit of a Weibull, worked out without a search.

With failures at known ages and units still running (no windows, no
intervals) the best scale at each shape ``b`` is a formula, and the best
shape is the one root of one equation. Let ``u`` be the log age less the mean
log age of the failures, and ``m`` the mean of ``u`` over the units of both
kinds, each with the weight ``n e^(b u)``. Then the best shape is where

    b m = 1.

``b m`` is below 1 at every shape below the best, and above 1 at every shape
above it, by at least as much as the shape itself is off, in parts of the
best. So each look at the data moves one of two ends between which the best
shape is, and says how far off the shape can be. The next shape is a product,
of this one and a factor that would be exact if ``log(b m)`` were a parabola
in ``log b``, nearly (Halley's); where that leaves the two ends, or gets no
nearer, it is their geometric mean. That ends for all data, after a number of
looks with a proven limit: ``docs/proofs/weibull_direct_looks.rst``, Theorem
7. Three to five looks do for ordinary data.

``docs/proofs/weibull_one_way.rst`` has another way to the same shape, with
steps that go one way. The tests hold the one to the other.

A Gumbel is a Weibull in the log age, and a GumbelLEV is a Gumbel looked at
from the other end, where a unit found failed is what a running one is here.
"""

from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt
from scipy.special import lambertw

from surpyval.univariate.parametric.fitters.concave import family_of
from surpyval.utils.maximum_proof import PROVEN_WITHIN, not_below_rounding

#: Nearer to 1 than this ``b m`` is not looked at again
_NEAR = 1e-14
#: Nor is it after the look that follows a factor this close to 1: what was
#: left was of the size of its cube
_LAST = 1e-5
#: Many more looks than any data need: 37 is the proven limit for a million
#: failures at different ages, and 12 the most seen
_LOOKS = 300

#: How a fit says that it was worked out this way (``model.optimizer``)
DIRECT = "direct"

#: This often a proposal is taken though the last look did not halve the range
_SPARED = 10

#: The families, with the code of the units that are not failures, whether the
#: ages are taken by their logs, and whether they are looked at from the other
#: end
_FAMILIES = {
    "Weibull_": (1, True, False),
    "Gumbel_": (1, False, False),
    "GumbelLEV_": (-1, False, True),
}


class Solved(NamedTuple):
    """The best parameters, their covariance (the inverse of the observed
    information), the log-likelihood there, the most that it can be higher
    anywhere, and how many times the data were looked at."""

    params: npt.NDArray
    covariance: npt.NDArray
    log_likelihood: float
    gap: float
    evaluations: int


class Shapes(NamedTuple):
    """For each row of counts: the best shape, ``nan`` where there is none;
    the log age at which its cumulative hazard is 1; the mean log age of the
    failures; the variance of the log age watched; how far below the highest
    the log-likelihood can be; and how many times the data were looked at."""

    shape: npt.NDArray
    place: npt.NDArray
    centre: npt.NDArray
    variance: npt.NDArray
    gap: npt.NDArray
    evaluations: npt.NDArray


class _Look(NamedTuple):
    """At a shape ``b``, of the log age over the time watched, each moment
    ``t`` with the weight ``e^(b t)``: the log of all the weight, ``b`` times
    it, over ``e^(b max u)``; the mean; the variance; and the third central
    moment."""

    log_size: npt.NDArray
    mean: npt.NDArray
    second: npt.NDArray
    third: npt.NDArray


def _look(u: npt.NDArray, n: npt.NDArray, top: Any, b: Any) -> _Look:
    """For units all watched from the start: a stretch from there to ``u``
    has the weight ``e^(b u) / b``, and ends an exponential time before
    ``u``."""
    w = n * np.exp(b[:, None] * (u - top[:, None]))
    size = np.sum(w, axis=1)
    mean = np.sum(w * u, axis=1) / size
    off = u - mean[:, None]
    w = w * off
    second = np.sum(w * off, axis=1) / size
    third = np.sum(w * off * off, axis=1) / size
    return _Look(
        np.log(size), mean - 1.0 / b, second + b**-2, third - 2.0 * b**-3
    )


#: The terms of a series for a stretch shorter than ``1 / b``
_TERMS = 18


def _stretches(v: npt.NDArray) -> list:
    """The integrals of ``s^k e^(-s)`` from 0 to ``v``, over ``v`` where it
    is below 1, for ``k`` from 0 to 3: by a series there, as the closed forms
    are small differences."""
    short = v < 1.0
    x = np.where(short, v, 0.0)
    far = np.where(short | np.isinf(v), 0.0, v)
    end = np.where(np.isinf(v), 0.0, np.exp(-far))
    closed = (
        1.0 - end,
        1.0 - end * (1.0 + far),
        2.0 - end * (2.0 + far * (2.0 + far)),
        6.0 - end * (6.0 + far * (6.0 + far * (3.0 + far))),
    )
    out = []
    for k, whole in enumerate(closed):
        total = np.zeros_like(x)
        for j in range(_TERMS, 0, -1):
            total = -x / j * (1.0 / (k + 1 + j) + total)
        out.append(
            np.where(short, x ** (k + 1) * (1.0 / (k + 1) + total), whole)
        )
    return out


def _look_late(
    u: npt.NDArray, n: npt.NDArray, top: Any, b: Any, long: npt.NDArray
) -> _Look:
    """For units watched over the last ``long`` of the log age up to ``u``,
    infinite from the start."""
    w = n * np.exp(b[:, None] * (u - top[:, None]))
    zero, one, two, three = _stretches(b[:, None] * long)
    # (``at`` is where a stretch ends, and s goes back from there)
    at = b[:, None] * u
    size = np.sum(w * zero, axis=1)
    mean = np.sum(w * (at * zero - one), axis=1) / size
    at = at - mean[:, None]
    second = at * at * zero - 2.0 * at * one + two
    third = at * (at * at * zero - 3.0 * at * one + 3.0 * two) - three
    return _Look(
        np.log(size),
        mean / b,
        np.sum(w * second, axis=1) / size * b**-2,
        np.sum(w * third, axis=1) / size * b**-3,
    )


def _highest(ratio: npt.NDArray, part: npt.NDArray) -> npt.NDArray:
    """``V`` with ``(V - 1) e^V - (part V - 1) e^(part V) = ratio``, not
    below it: the best shape times the greatest log age is not above that,
    where ``1 / ratio`` of the units are watched up to there from ``part`` of
    it."""
    simple = 1.0 + lambertw(ratio / np.e).real

    def rest(v: npt.NDArray) -> npt.NDArray:
        a = part * v
        return (v - 1.0) * np.exp(v) - (a - 1.0) * np.exp(a)

    low, high = np.zeros_like(simple), simple.copy()
    for _ in range(60):
        less = rest(high) < ratio
        if not less.any():
            break
        high = np.where(less, 1.5 * high, high)
    for _ in range(50):
        middle = 0.5 * (low + high)
        less = rest(middle) < ratio
        low, high = np.where(less, middle, low), np.where(less, high, middle)
    # (from the start the first is the answer, but for what is watched
    # before the mean of the failures)
    return high


def shapes_of(
    y: npt.NDArray,
    failed: npt.NDArray,
    n: npt.NDArray,
    long: "npt.NDArray | None" = None,
) -> Shapes:
    """The best shape for units at the log ages ``y``, those that are
    ``failed`` failures and the others still running, for each row of the
    counts or weights ``n`` (0 for a unit that is not in that sample). Those
    that entered late were watched over the last ``long`` of their log age,
    infinite for the others. There is none for a row where no unit is above
    the mean of its failures, or where all entered late and the failures come
    too early.

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval.univariate.parametric.fitters.direct_shape import (
    ...     shapes_of,
    ... )
    >>> y, failed = np.array([1.0, 2.0, 2.5]), np.array([True, True, False])
    >>> counts = np.array([[1, 1, 0], [1, 1, 3], [1, 0, 0]])
    >>> found = shapes_of(y, failed, counts)
    >>> found.shape.round(5)
    array([2.39936, 1.16872,     nan])
    >>> shapes_of(y, failed, counts, np.array([np.inf, 0.5, 1.0])).shape[:2]
    array([2.03008894, 1.75068706])
    """
    n = np.atleast_2d(np.asarray(n, dtype=float))
    out = Shapes(*(np.full(len(n), np.nan) for _ in Shapes._fields))
    if long is not None and np.all(np.isinf(long)):
        long = None
    with np.errstate(all="ignore"):
        there = n > 0
        failures, units = np.sum(n[:, failed], axis=1), np.sum(n, axis=1)
        # (counted from the last failure, so that the mean of failures that
        # are all at one age is that age, to the last digit)
        last = np.max(
            np.where(there[:, failed], y[failed], -np.inf),
            axis=1,
            initial=-np.inf,
        )
        since = np.where(there[:, failed], y[failed] - last[:, None], 0.0)
        centre = last + np.sum(n[:, failed] * since, axis=1) / failures
        # (a unit that is not there adds nothing wherever it is put)
        u = np.where(there, y - centre[:, None], 0.0)
        top = np.max(u, axis=1)
        first = np.min(np.where(there, u, np.inf), axis=1)
        oldest = there & (u == top[:, None])
        many = np.sum(np.where(oldest, n, 0.0), axis=1)
        whole = np.ones(len(n), dtype=bool)
        if long is None:
            # The two ends (weibull_direct_looks, Lemma 1)
            low = 1.0 / top
            high = (1.0 + lambertw((units - many) / (np.e * many)).real) / top
        else:
            # (weibull_direct_late, Lemma 2)
            late = np.isfinite(long)
            start = np.where(late, u - np.where(late, long, 0.0), -np.inf)
            first = np.minimum(
                first, np.min(np.where(there & late, start, np.inf), axis=1)
            )
            from_0 = np.sum(np.where(late, 0.0, n), axis=1)
            whole = from_0 > 0
            part = np.max(np.where(oldest, start, 0.0), axis=1, initial=0.0)
            high = _highest(units / many, part / top) / top
            lived = np.where(late, long, 0.0)
            middle = np.sum(n * lived * (u - 0.5 * lived), axis=1) / np.sum(
                n * lived, axis=1
            )
            low = np.where(
                whole,
                np.minimum(
                    1.0 / (top - first),
                    np.sqrt(2.0 * from_0 / (np.e * units)) / top,
                ),
                np.where(middle < 0, -4.0 * middle, np.nan)
                / (top - first) ** 2,
            )
        width = top - first
        # A guess: the shape with this spread of the logs, by all the units
        off = u - (np.sum(n * u, axis=1) / units)[:, None]
        spread = np.sqrt(np.sum(n * off**2, axis=1) / units)
        b = np.clip(np.pi / np.sqrt(6.0) / spread, low, high)

        # (the samples that are not done, by their rows)
        todo = np.flatnonzero((failures > 0) & (top > 0) & np.isfinite(b))
        nearest = np.full(len(n), np.inf)
        spared = np.zeros(len(n), dtype=int)
        settled = np.zeros(len(n), dtype=bool)
        for looks in range(1, _LOOKS + 1):
            if not len(todo):
                break
            now, given = b[todo], (u[todo], n[todo], top[todo])
            at = (
                _look(*given, now)
                if long is None
                else _look_late(*given, now, long)
            )
            from_start = whole[todo]
            scaled = now * at.mean
            # How far off (weibull_direct_late, Theorem 2)
            steep = width[todo] + np.where(from_start, 6.0 / now, 0.0)
            q = steep * np.abs(at.mean) / at.second
            off_by = np.where(q <= 0.5, -np.log1p(-q) / steep, np.inf)
            if long is None:
                # (weibull_one_way, Theorem 4)
                off_by = now * np.abs(scaled) / (1.0 + scaled)
            done = (from_start & (np.abs(scaled) <= _NEAR)) | (q <= _NEAR)
            done |= settled[todo] & np.isfinite(at.mean)
            ended = todo[done]
            out.shape[ended], out.centre[ended] = now[done], centre[ended]
            out.place[ended] = (
                top[ended]
                + (at.log_size[done] - np.log(failures[ended])) / now[done]
            )
            out.variance[ended] = at.second[done]
            # The log-likelihood is concave in the shape, and its slope is
            # -failures * mean
            out.gap[ended] = (failures[todo] * np.abs(at.mean) * off_by)[done]
            out.evaluations[ended] = looks

            # Where next (weibull_direct_late, Theorem 5)
            was = low[todo], high[todo]
            low[todo] = np.where(at.mean <= 0, now, was[0])
            high[todo] = np.where(at.mean <= 0, was[1], now)
            less, more = low[todo], high[todo]
            halved = np.where(
                from_start,
                (more / less) ** 2 <= was[1] / was[0],
                more - less <= 0.5 * (was[1] - was[0]),
            )
            after = _proposed(now, at, from_start)
            inside = (after > less) & (after < more)
            size = np.abs(np.where(from_start, scaled, at.mean))
            nearer = (size <= 0.5 * nearest[todo]) & (spared[todo] < _SPARED)
            take = inside & (halved | nearer | (q <= 0.25))
            nearest[todo] = np.where(take, size, nearest[todo])
            spared[todo] += take & ~halved & (q > 0.25)
            settled[todo] = take & (np.abs(after - now) <= _LAST * now)
            # (near enough, Newton's steps go there alone: Theorem 3)
            other = np.where(
                q <= 0.25,
                now - at.mean / at.second,
                np.where(
                    from_start, np.sqrt(less * more), 0.5 * (less + more)
                ),
            )
            b[todo] = np.where(take, after, other)
            todo = todo[~done]
    return out


def _proposed(
    b: npt.NDArray, at: _Look, from_start: npt.NDArray
) -> npt.NDArray:
    """Halley's step to where the mean is 0: in the log of ``b``, for
    ``log(1 + b mean)``, where some unit was watched from the start, and
    else, as that is 0 at ``b = 0`` for all data, in ``b`` itself."""
    product = 1.0 + b * at.mean
    h = np.log(product)
    g = (b * b * at.second - 1.0) / product
    bend = g + (b**3 * at.third + 2.0) / product - g * g
    slope = 1.0 + g
    factor = np.exp(-2.0 * h * slope / (2.0 * slope**2 - h * bend))
    under = 2.0 * at.second**2 - at.mean * at.third
    plain = b - 2.0 * at.mean * at.second / under
    # (nan where the logarithm is of a number below 0: the middle is next)
    return np.where(from_start, b * factor, np.where(under > 0, plain, np.nan))


class _Rows(NamedTuple):
    """The log ages, from the age ``origin``, or the ages from there; which
    are failures; over how much of it each unit was watched; which of the
    rows given these are; and the sign of an age among them, or 0 for a
    log."""

    y: npt.NDArray
    failed: npt.NDArray
    long: npt.NDArray
    kept: npt.NDArray
    origin: float
    sign: float


def _rows(
    dist: Any, x: npt.NDArray, c: npt.NDArray, t: npt.NDArray
) -> "_Rows | None":
    """The ages ``x`` with the codes ``c`` in the windows ``t`` as the shape
    is found from them; ``None`` where a family or a row is not covered."""
    known = _FAMILIES.get(family_of(dist))
    if known is None or x.ndim != 1:
        return None
    other, logs, mirrored = known
    failed = c == 0
    if not (failed.any() and np.all(failed | (c == other))):
        return None
    # (a GumbelLEV's window is looked at from its end)
    entry, end = (t[:, 1], t[:, 0]) if mirrored else (t[:, 0], t[:, 1])
    if np.any(np.isfinite(end)):
        return None
    kept = np.ones(len(x), dtype=bool)
    if logs:
        # (a unit still running at age 0 says nothing)
        kept = failed | (x > 0)
        x, entry, failed = x[kept], entry[kept], failed[kept]
        if not np.all(x > 0):
            return None
        entry = np.where(entry > 0, entry, -np.inf)
    if not np.all(np.isfinite(x)):
        return None
    origin = float(np.median(x[failed]))
    late = np.isfinite(entry)
    since = np.where(late, np.abs(x - np.where(late, entry, 0.0)), np.inf)
    with np.errstate(all="ignore"):
        if not logs:
            sign = -1.0 if mirrored else 1.0
            return _Rows(
                sign * (x - origin), failed, since, kept, origin, sign
            )
        # Ages close to one another differ by more than their logs can hold
        apart = (x - origin) / origin
        y = np.where(np.abs(apart) < 0.5, np.log1p(apart), np.log(x / origin))
        long = np.where(
            late, np.log1p(since / np.where(late, entry, 1.0)), since
        )
    return _Rows(y, failed, long, kept, origin, 0.0)


def _params(rows: _Rows, found: Shapes) -> npt.NDArray:
    """The parameters of each of the shapes ``found``, a row each."""
    place = found.centre + found.place
    if rows.sign:
        return np.column_stack(
            [rows.origin + rows.sign * place, 1.0 / found.shape]
        )
    return np.column_stack([rows.origin * np.exp(place), found.shape])


def solve(dist: Any, data: Any) -> "Solved | None":
    """The best parameters of ``dist``, one of the package's own Weibull,
    Gumbel and GumbelLEV, on ``data``, a ``SurpyvalData``: ``None`` for
    other laws and other data, and where there is no best one.

    Examples
    --------
    >>> from surpyval import SurpyvalData, Weibull
    >>> from surpyval.univariate.parametric.fitters.direct_shape import solve
    >>> found = solve(Weibull, SurpyvalData([3, 5, 8, 9], c=[0, 0, 0, 1]))
    >>> found.params.round(3).tolist(), found.evaluations < 12
    ([7.71, 2.263], True)
    """
    x, c, t = (np.asarray(v, dtype=float) for v in (data.x, data.c, data.t))
    if x.ndim == 2 and np.array_equal(x[:, 0], x[:, 1]):
        x = x[:, 0]
    rows = _rows(dist, x, c, t)
    if rows is None:
        return None
    n = np.asarray(data.n, dtype=float)[rows.kept]
    if not np.all(n > 0):
        return None
    found = shapes_of(rows.y, rows.failed, n, rows.long)
    b, place, _, variance, gap, looks = (float(v[0]) for v in found)
    if not np.isfinite(b):
        return None
    params = _params(rows, found)[0]
    failures = float(np.sum(n[rows.failed]))
    with np.errstate(all="ignore"):
        # The information on the log age at which the cumulative hazard is 1
        # and on the shape, inverted
        w = 1.0 / b - place
        covariance = np.array(
            [[(w * w + variance) / b**2, w / b], [w / b, 1.0]]
        ) / (failures * variance)
        level = failures * (np.log(b) - b * place - 1.0)
        if rows.sign:
            scale = np.array([rows.sign, -1.0 / b**2])
        else:
            level -= float(n[rows.failed] @ np.log(x[rows.kept][rows.failed]))
            scale = np.array([params[0], 1.0])
        covariance = covariance * np.outer(scale, scale)
    gap = not_below_rounding(gap, max(failures, abs(float(level))))
    finite = np.all(np.isfinite(params)) and np.all(np.isfinite(covariance))
    if not (finite and variance > 0 and gap <= PROVEN_WITHIN):
        return None
    return Solved(params, covariance, float(level), gap, int(looks))
