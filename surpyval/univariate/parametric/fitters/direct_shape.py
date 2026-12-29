"""The maximum-likelihood fit of a Weibull, a Gumbel, a GumbelLEV and a
Gompertz, worked out without a search. (Those of a Normal, a LogNormal and a
Gamma are asked for here too: ``fitters.direct_normal``,
``fitters.direct_windows`` and ``fitters.direct_gamma``.)

With failures at known ages and units still running, some or all of them
watched only from a later age on, the best shape is the one root of one
equation. It says: weight every moment of the time watched, on the scale of
the log age ``t``, by ``e^(b t)``; the best shape ``b`` is the one at which
the mean of ``t`` is the mean log age of the failures. The scale is then a
formula. For a Gumbel and a Gompertz it is the age in the place of its log; a
Gompertz is watched from the age 0 at the earliest, and its shape can be of
either sign. A GumbelLEV is a Gumbel looked at from the other end: a unit
found failed is there what a running one is here, and a window that ends is a
late entry. Zeros of a zero-inflated fit split off.

The mean rises with ``b``, so each look at the data moves one of two ends
between which the best shape is, and says how far off the shape can be. The
next shape is Halley's step from there; where that leaves the two ends, or
gets no nearer, it is the middle between them. (That one look gives a range
for the best shape of complete data, and that halving it leads there, is known
from Mao and Li, 2009, arXiv 0906.4823.) The number of looks
until the shape is near has a proven limit for all data. From there each step
gets nearer, by a factor that the page gives, for Newton's and for Halley's;
where some were watched from the start Halley's is taken only at a place where
that is so (``_SURE``), and else Newton's. The search is ended by the proven
bound on how far off the shape is, or where that is small and a look brings it
no lower. The bound is what is reported: ``docs/proofs/weibull_direct_late.rst``,
Theorems 1, 2, 5, 6 and 7. Three to five looks do for ordinary data.

``docs/proofs/weibull_one_way.rst`` has another way to the same shape where
nobody entered late, with steps that go one way. The tests hold the one to
the other.
"""

import contextlib
import contextvars
from collections.abc import Iterator
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt
from scipy.special import lambertw

from surpyval.univariate.parametric.fitters.concave import family_of
from surpyval.univariate.parametric.fitters.direct_gamma import best_gamma
from surpyval.univariate.parametric.fitters.direct_logistic import best_line
from surpyval.univariate.parametric.fitters.direct_normal import (
    Best,
    best_late,
    best_normal,
)
from surpyval.univariate.parametric.fitters.direct_windows import (
    best_in_windows,
)
from surpyval.univariate.parametric.fitters.one_peak import short_of_the_peak
from surpyval.utils.maximum_proof import PROVEN_WITHIN, not_below_rounding

#: A bound on how far off the shape is, as a share of it or of the data's
#: width, below which nothing is left to find; and one below which a look that
#: does not bring the shape twice as near is one at the rounding of the sums
_NEAR, _LEVEL = 1e-13, 1e-7
#: Many more looks than any data need: some 40 bring a million failures at
#: different ages near, by the proof, and 15 in all is the most seen
_LOOKS = 300

#: How a fit says that it was worked out this way (``model.optimizer``)
DIRECT = "direct"

#: Whether the fits are searched for all the same (:func:`by_a_search`)
_BY_A_SEARCH: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "surpyval_by_a_search", default=False
)

#: This often a proposal is taken though the last look did not halve the range
_SPARED = 10

#: Near the answer Halley's step in the log of the shape ``b`` counts where ``b``
#: times the mean is no further from 0 than this. From there it gets nearer
#: (``weibull_direct_late``, "Good proposals"); near -0.86 it can go anywhere
_SURE = 0.5

#: The families, with the code of the units that are not failures, and what is
#: taken of an age: its log, the age, the age from the other end, or the age
#: with 0 as the first there is
_LOG, _AGE, _BACK, _LIFE = "log", "age", "back", "life"
_FAMILIES = {
    "Weibull_": (1, _LOG),
    "Gumbel_": (1, _AGE),
    "GumbelLEV_": (-1, _BACK),
    "Gompertz_": (1, _LIFE),
}
#: Those with two unknowns to climb in (``fitters.direct_normal``)
_CLIMBED = {"Normal_": _AGE, "LogNormal_": _LOG}
#: Those whose log odds are a straight line (``fitters.direct_logistic``)
_LINES = {"Logistic_": _AGE, "LogLogistic_": _LOG}


@contextlib.contextmanager
def by_a_search() -> Iterator[None]:
    """Inside the block a fit is searched for though it has a direct solution.

    For the fit without covariates that a regression's search starts from. On
    data on which some of its parameters run off, where that search stops, and
    so what it can say of the data, hangs on the last digits of its start: one
    that is off by 1e-12 of itself can end in another verdict.

    Examples
    --------
    >>> from surpyval import Weibull
    >>> from surpyval.univariate.parametric.fitters.direct_shape import (
    ...     by_a_search,
    ... )
    >>> with by_a_search():
    ...     Weibull.fit([3, 5, 8]).optimizer == "direct"
    False
    """
    token = _BY_A_SEARCH.set(True)
    try:
        yield
    finally:
        _BY_A_SEARCH.reset(token)


#: Whether the start that is asked for is that of a fit that has a direct
#: solution itself (:func:`start_of`)
_PLAIN_START: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "surpyval_plain_start", default=False
)


@contextlib.contextmanager
def start_of(plain: bool) -> Iterator[None]:
    """Inside the block the start is worked out of a fit that is ``plain``:
    one by maximum likelihood on data without windows, with no parameter held,
    no offset and no limited share. Nothing hangs on the last digits of its
    start."""
    token = _PLAIN_START.set(plain)
    try:
        yield
    finally:
        _PLAIN_START.reset(token)


def for_a_start() -> "contextlib.AbstractContextManager[None]":
    """What a fit inside the start of another is made in: searched for, as in
    :func:`by_a_search`, unless the other is a plain one (:func:`start_of`)."""
    if _PLAIN_START.get():
        return contextlib.nullcontext()
    return by_a_search()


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
    """For each row of counts: the best shape ``b``, ``nan`` where there is
    none; the log of the integral of ``e^(b t)`` over the time watched, ``t``
    from the mean log age of the failures on; that mean; the variance of
    ``t``; how far below the highest the log-likelihood can be; and how many
    times the data were looked at."""

    shape: npt.NDArray
    log_total: npt.NDArray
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
    """The integrals of ``s^k e^(-s)`` from 0 to ``v``, for ``k`` from 0 to
    3: where ``v`` is below 1 by a series, as the closed forms are small
    differences there."""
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
    any_sign: bool = False,
) -> Shapes:
    """The best shape for units at the log ages ``y``, those that are
    ``failed`` failures and the others still running, for each row of the
    counts or weights ``n`` (0 for a unit that is not in that sample). Those
    that entered late were watched over the last ``long`` of their log age,
    infinite for the others. There is none for a row where no unit is above
    the mean of its failures, or where all entered late and the failures come
    too early: the best is then not above 0, and one below 0 is given with
    ``any_sign``. (One of exactly 0, where the failures' mean is that of the
    time watched, is left to the search.)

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
    array([1.81420659, 0.62544959])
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
        whole, sign = np.ones(len(n), dtype=bool), np.ones(len(n))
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
            lived = np.where(late, long, 0.0)
            middle = np.sum(n * lived * (u - 0.5 * lived), axis=1) / np.sum(
                n * lived, axis=1
            )
            wide = np.sum(
                n * lived * ((u - 0.5 * lived) ** 2 + lived**2 / 12.0), axis=1
            ) / np.sum(n * lived, axis=1)
            wide = wide - middle**2
            if any_sign:
                # (a best shape below 0 is one above 0 for the time looked at
                # from its other end)
                falls = ~whole & (middle > 0)
                sign = np.where(falls, -1.0, 1.0)
                u = np.where(falls[:, None] & there, -start, u)
                start = np.where(falls[:, None] & there, u - long, start)
                top, first = (
                    np.where(falls, -first, top),
                    np.where(falls, -top, first),
                )
                middle = -np.abs(middle)
            oldest = there & (u == top[:, None])
            many = np.sum(np.where(oldest, n, 0.0), axis=1)
            part = np.max(np.where(oldest, start, 0.0), axis=1, initial=0.0)
            high = _highest(units / many, part / top) / top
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
        guess = np.pi / np.sqrt(6.0) / spread
        if any_sign:
            # (Newton's step from 0, where all of the time counts alike; it is
            # too short where the hazard rises a great deal)
            step = -middle / wide
            steep_rise = (step * width > 3.0) & (sign > 0)
            guess = np.where(steep_rise, np.fmax(guess, step), step)
        b = np.clip(guess, low, high)

        # (the samples that are not done, by their rows)
        todo = np.flatnonzero((failures > 0) & (top > 0) & np.isfinite(b))
        nearest = np.full(len(n), np.inf)
        spared = np.zeros(len(n), dtype=int)
        last_size = np.full(len(n), np.inf)
        for looks in range(1, _LOOKS + 1):
            if not len(todo):
                break
            now, given = b[todo], (u[todo], n[todo], top[todo])
            from_start = whole[todo]
            # (nearly always one or the other for all the samples)
            some, all_late = from_start.any(), not from_start.all()
            at = (
                _look(*given, now)
                if long is None
                else _look_late(*given, now, long)
            )
            size = np.abs(at.mean)
            steep = width[todo] + (np.where(from_start, 6.0 / now, 0.0))
            q = steep * size / at.second
            if some:
                size = np.where(from_start, now * size, size)
            # Done where the bound is as small as the sums can tell: at the
            # last digits, or where another step brings it no lower
            share = size if long is None else q
            done = (share <= _NEAR) | (
                (share <= _LEVEL) & (size > 0.5 * last_size[todo])
            )
            last_size[todo] = size
            if done.any():
                ended, z = todo[done], now[done]
                out.shape[ended] = sign[ended] * z
                out.centre[ended] = centre[ended]
                out.log_total[ended] = (
                    z * top[ended] + at.log_size[done] - np.log(z)
                )
                out.variance[ended] = at.second[done]
                # How far off (weibull_direct_late, Theorem 2)
                off_by = -np.log1p(-np.minimum(q[done], 1.0)) / steep[done]
                if long is None:
                    # (weibull_one_way, Theorem 4)
                    off_by = z * size[done] / (1.0 + z * at.mean[done])
                # The log-likelihood is concave in the shape, and its slope is
                # -failures * mean
                out.gap[ended] = (
                    failures[ended] * np.abs(at.mean[done]) * off_by
                )
                out.evaluations[ended] = looks
                if len(ended) == len(todo):
                    break

            # Where next (weibull_direct_late, Theorem 5)
            was_low, was_high = low[todo], high[todo]
            up = at.mean <= 0
            less = np.where(up, now, was_low)
            more = np.where(up, was_high, now)
            low[todo], high[todo] = less, more
            if some:
                halved = (more / less) ** 2 <= was_high / was_low
                after = now * _factor(now, at)
            if all_late:
                by_half = more - less <= 0.5 * (was_high - was_low)
                step = now - _step(at)
                if some:
                    halved = np.where(from_start, halved, by_half)
                    after = np.where(from_start, after, step)
                else:
                    halved, after = by_half, step
            nearer = (size <= 0.5 * nearest[todo]) & (spared[todo] < _SPARED)
            take = (after > less) & (after < more)
            # (near enough every step counts, but the one in the log of the
            # shape only where it is sure to go nearer)
            near = q <= 0.25
            sure = ~from_start | (size <= _SURE)
            take &= np.where(near, sure, halved | nearer)
            if not take.all():
                # (near enough, Newton's steps go there alone: Theorem 3)
                middle = np.where(
                    from_start, np.sqrt(less * more), 0.5 * (less + more)
                )
                newton = now - at.mean / at.second
                after = np.where(
                    take, after, np.where(near, newton, middle)
                )
            nearest[todo] = np.where(take, size, nearest[todo])
            spared[todo] += take & ~halved & ~near
            b[todo] = after
            todo = todo[~done]
    return out


def _factor(b: npt.NDArray, at: _Look) -> npt.NDArray:
    """Halley's step to where the mean is 0, in the log of ``b`` and for
    ``log(1 + b mean)``: the factor to take ``b`` by, ``nan`` where that is
    the log of a number below 0."""
    product = 1.0 + b * at.mean
    h = np.log(product)
    g = (b * b * at.second - 1.0) / product
    slope = 1.0 + g
    bend = g + (b**3 * at.third + 2.0) / product - g * g
    return np.exp(-2.0 * h * slope / (2.0 * slope**2 - h * bend))


def _step(at: _Look) -> npt.NDArray:
    """Halley's step to where the mean is 0, in ``b`` itself: where all
    entered late ``1 + b mean`` is 1 at 0 whatever the data are."""
    under = 2.0 * at.second**2 - at.mean * at.third
    return np.where(under > 0, 2.0 * at.mean * at.second / under, np.nan)


class _Rows(NamedTuple):
    """The rows as :func:`shapes_of` takes them: the log ages from the age
    ``origin``, or the ages from there; which are failures; over how much of
    it each unit was watched; which of the rows given these are; and what was
    taken of the ages."""

    y: npt.NDArray
    failed: npt.NDArray
    long: npt.NDArray
    kept: npt.NDArray
    origin: float
    of: str


def rows_for(
    dist: Any, x: npt.NDArray, c: npt.NDArray, t: npt.NDArray
) -> "_Rows | None":
    """The ages ``x`` with the codes ``c`` in the windows ``t`` as the shape
    of ``dist`` is found from them; ``None`` where the family is not one of
    the package's own that are solved, or a row is not one that they take."""
    known = _FAMILIES.get(family_of(dist))
    if known is None or x.ndim != 1:
        return None
    other, of = known
    failed = c == 0
    if not (failed.any() and np.all(failed | (c == other))):
        return None
    # (a GumbelLEV's window is looked at from its end)
    entry, end = t[:, 0], t[:, 1]
    if of == _BACK:
        entry, end = end, entry
    if np.any(np.isfinite(end)):
        return None
    kept = np.ones(len(x), dtype=bool)
    if of in (_LOG, _LIFE):
        # (a unit still running at age 0 says nothing)
        kept = failed | (x > 0)
        x, entry, failed = x[kept], entry[kept], failed[kept]
        if not np.all(x > 0):
            return None
        first = -np.inf if of == _LOG else 0.0
        entry = np.where(entry > 0, entry, first)
    if not np.all(np.isfinite(x)):
        return None
    origin = float(np.median(x[failed]))
    late = np.isfinite(entry)
    since = np.where(late, np.abs(x - np.where(late, entry, 0.0)), np.inf)
    if not np.all(since > 0):
        return None
    if of != _LOG:
        y = origin - x if of == _BACK else x - origin
        return _Rows(y, failed, since, kept, origin, of)
    with np.errstate(all="ignore"):
        # (ages close to one another differ by more than their logs can hold)
        apart = (x - origin) / origin
        y = np.where(np.abs(apart) < 0.5, np.log1p(apart), np.log(x / origin))
        ratio = since / np.where(late, entry, 1.0)
        long = np.where(late, np.log1p(ratio), np.inf)
    return _Rows(y, failed, long, kept, origin, of)


def params_of(
    rows: _Rows, found: Shapes, failures: npt.NDArray
) -> npt.NDArray:
    """The parameters of each of the shapes ``found``, a row each, for as many
    ``failures``."""
    b, level = found.shape, np.log(failures) - found.log_total
    if rows.of == _LIFE:
        # (the log of the hazard at the mean age of the failures is ``level``)
        rate = np.exp(level - b * (found.centre + rows.origin))
        return np.column_stack([b, rate])
    # Where the cumulative hazard is 1
    place = found.centre + (np.log(b) - level) / b
    if rows.of == _LOG:
        return np.column_stack([rows.origin * np.exp(place), b])
    sign = -1.0 if rows.of == _BACK else 1.0
    return np.column_stack([rows.origin + sign * place, 1.0 / b])


def solve_many(
    dist: Any,
    x: npt.NDArray,
    c: npt.NDArray,
    n: npt.NDArray,
    t: npt.NDArray,
) -> npt.NDArray:
    """The best parameters of ``dist``, as :func:`solve` finds them, for each
    row of the counts ``n`` of units at the ages ``x`` with the codes ``c`` in
    the windows ``t``: a row each, ``nan`` where ``solve`` has to be asked, or
    there is no best one.

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval import Weibull
    >>> from surpyval.univariate.parametric.fitters.direct_shape import (
    ...     solve_many,
    ... )
    >>> x, c = np.array([3.0, 5.0, 8.0, 9.0]), np.array([0, 0, 0, 1])
    >>> t = np.tile([-np.inf, np.inf], (4, 1))
    >>> solve_many(Weibull, x, c, np.array([[1, 1, 1, 1], [4, 0, 0, 0]]), t)
    array([[7.71008757, 2.26270054],
           [       nan,        nan]])
    """
    n = np.asarray(n, dtype=float)
    out = np.full((len(n), 2), np.nan)
    rows = rows_for(dist, x, c, t)
    if rows is None:
        return out
    n = n[:, rows.kept]
    found = shapes_of(rows.y, rows.failed, n, rows.long, rows.of == _LIFE)
    failures = np.sum(n[:, rows.failed], axis=1)
    with np.errstate(all="ignore"):
        params = params_of(rows, found, failures)
        good = np.all(np.isfinite(params), axis=1) & (found.variance > 0)
        # (the scale of a Weibull, and the second of the others)
        good &= params[:, 0 if rows.of == _LOG else 1] > 0
        good &= found.gap <= PROVEN_WITHIN
    out[good] = params[good]
    return out


def _covariance(
    rows: _Rows, found: Shapes, failures: float, params: npt.NDArray
) -> npt.NDArray:
    """The inverse of the observed information. On the log of the hazard at
    the failures' mean and the shape it has nothing off its diagonal."""
    b, variance = float(found.shape[0]), float(found.variance[0])
    level = float(np.log(failures) - found.log_total[0])
    if rows.of == _LIFE:
        mean = float(found.centre[0]) + rows.origin
        slopes = np.array([[0.0, 1.0], [params[1], -params[1] * mean]])
    else:
        of_place = np.array([-1.0, (1.0 - np.log(b) + level) / b]) / b
        if rows.of == _LOG:
            slopes = np.array([params[0] * of_place, [0.0, 1.0]])
        else:
            sign = -1.0 if rows.of == _BACK else 1.0
            slopes = np.array([sign * of_place, [0.0, -1.0 / b**2]])
    spread = np.array([1.0, 1.0 / variance]) / failures
    return (slopes * spread) @ slopes.T


def solve(dist: Any, data: Any) -> "Solved | None":
    """The best parameters of ``dist``, one of the package's own Weibull,
    Gumbel, GumbelLEV, Gompertz, Normal, LogNormal and Gamma, on ``data``, a
    ``SurpyvalData``: ``None`` for other laws and other data, and where there
    is no best one.

    Examples
    --------
    >>> from surpyval import Gompertz, SurpyvalData, Weibull
    >>> from surpyval.univariate.parametric.fitters.direct_shape import solve
    >>> data = SurpyvalData([3, 5, 8, 9], c=[0, 0, 0, 1], tl=[0, 2, 0, 4])
    >>> found = solve(Weibull, data)
    >>> found.params.round(3).tolist(), found.evaluations < 12
    ([7.244, 1.927], True)
    >>> solve(Gompertz, data).params.round(3).tolist()
    [0.206, 0.059]
    """
    if _weighs_apart(data):
        return None
    return _solved(dist, *_given(data))


def searched_for(data: Any) -> bool:
    """Whether a fit to ``data`` is searched for whatever its family: inside
    :func:`by_a_search`, or as its units have weights of their own."""
    return _BY_A_SEARCH.get() or _weighs_apart(data)


def _weighs_apart(data: Any) -> bool:
    """Whether the units have weights ``w`` that are not all the same: such
    fits are searched for, as only the counts are looked at here."""
    w = getattr(data, "w", None)
    return w is not None and bool(np.ptp(np.asarray(w, dtype=float)) > 0)


def _given(data: Any) -> tuple:
    """The ages, codes, counts and windows of ``data``."""
    x, c, n, t = (
        np.asarray(v, dtype=float) for v in (data.x, data.c, data.n, data.t)
    )
    if x.ndim == 2 and np.array_equal(x[:, 0], x[:, 1]):
        x = x[:, 0]
    return x, c, n, t


def solve_with_zeros(dist: Any, data: Any) -> "Solved | None":
    """The best parameters of ``dist`` and share ``f0`` of units that had
    failed at the age 0, on ``data`` with some of these: the share among the
    units watched from 0, and the best law for the others
    (weibull_direct_late, Theorem 7). ``None`` as for :func:`solve`.

    Examples
    --------
    >>> from surpyval import SurpyvalData, Weibull
    >>> from surpyval.univariate.parametric.fitters.direct_shape import (
    ...     solve_with_zeros,
    ... )
    >>> data = SurpyvalData([0, 3, 5, 8, 9], c=[0, 0, 0, 0, 1])
    >>> solve_with_zeros(Weibull, data).params.round(3).tolist()
    [7.71, 2.263, 0.2]
    """
    if _weighs_apart(data):
        return None
    x, c, n, t = _given(data)
    name = family_of(dist)
    of = {**_CLIMBED, **_LINES}.get(name) or _FAMILIES.get(name, ("", ""))[1]
    if x.ndim != 1 or of not in (_LOG, _LIFE):
        return None
    if np.any((x <= 0) & (c != 0)) or not np.all((c == 0) | (c == 1)):
        # (a unit found failed by an age can have failed at 0)
        return None
    zero = (x == 0) & (c == 0)
    zeros = float(np.sum(n[zero]))
    others = float(np.sum(n[~zero & ~(t[:, 0] > 0)]))
    if not (zeros > 0 and others > 0 and np.all(x[~zero] > 0)):
        return None
    if np.any(np.isfinite(t[zero, 1])):
        return None
    if name in _CLIMBED and np.any(np.isfinite(t[:, 1])):
        # (in a window that ends the share does not split off)
        return None
    if name in _CLIMBED and np.any(c == 1) and np.any(t[:, 0] > 0):
        return None
    law = _solved(dist, x[~zero], c[~zero], n[~zero], t[~zero])
    if law is None:
        return None
    share = zeros / (zeros + others)
    covariance = np.zeros((3, 3))
    covariance[:2, :2] = law.covariance
    covariance[2, 2] = share * (1.0 - share) / (zeros + others)
    level = zeros * np.log(share) + others * np.log1p(-share)
    level = float(law.log_likelihood + level)
    return law._replace(
        params=np.append(law.params, share),
        covariance=covariance,
        log_likelihood=level,
        gap=not_below_rounding(law.gap, max(zeros + others, abs(level))),
    )


def _solved(
    dist: Any,
    x: npt.NDArray,
    c: npt.NDArray,
    n: npt.NDArray,
    t: npt.NDArray,
) -> "Solved | None":
    """:func:`solve` for the rows given."""
    if _BY_A_SEARCH.get():
        return None
    if family_of(dist) in _CLIMBED:
        return _climbed(_CLIMBED[family_of(dist)], x, c, n, t)
    if family_of(dist) in _LINES:
        return _by_a_line(_LINES[family_of(dist)], x, c, n, t)
    if family_of(dist) == "Gamma_":
        return _of_a_gamma(x, c, n, t)
    rows = rows_for(dist, x, c, t)
    if rows is None:
        return None
    n = n[rows.kept]
    if not np.all(n > 0):
        return None
    found = shapes_of(rows.y, rows.failed, n, rows.long, rows.of == _LIFE)
    if not np.isfinite(found.shape[0]):
        return None
    failures = float(np.sum(n[rows.failed]))
    with np.errstate(all="ignore"):
        params = params_of(rows, found, np.array([failures]))[0]
        covariance = _covariance(rows, found, failures, params)
        level = failures * (np.log(failures) - found.log_total[0] - 1.0)
        if rows.of == _LOG:
            level -= float(n[rows.failed] @ np.log(x[rows.kept][rows.failed]))
    level = float(level)
    gap = not_below_rounding(float(found.gap[0]), max(failures, abs(level)))
    finite = np.all(np.isfinite(params)) and np.all(np.isfinite(covariance))
    positive = np.all(np.diag(covariance) > 0)
    if not (finite and positive and gap <= PROVEN_WITHIN):
        return None
    return Solved(params, covariance, level, gap, int(found.evaluations[0]))


def _of_a_gamma(
    x: npt.NDArray, c: npt.NDArray, n: npt.NDArray, t: npt.NDArray
) -> "Solved | None":
    """:func:`solve` for a Gamma, on failures at known ages and units still
    running (``fitters.direct_gamma``)."""
    if x.ndim != 1 or not np.all((c == 0) | (c == 1)):
        return None
    if np.any(t[:, 0] > 0) or np.any(np.isfinite(t[:, 1])):
        return None
    # (a unit still running at age 0 says nothing)
    kept = (c == 0) | (x > 0)
    x, c, n = x[kept], c[kept], n[kept]
    found = best_gamma(x, c == 0, n)
    if found is None:
        return None
    level = found.log_likelihood
    gap = not_below_rounding(found.gap, max(float(np.sum(n)), abs(level)))
    covariance = found.covariance
    finite = np.all(np.isfinite(found.params)) and np.all(
        np.isfinite(covariance)
    )
    positive = np.all(np.diag(covariance) > 0) and np.all(found.params > 0)
    if not (finite and positive and gap <= PROVEN_WITHIN):
        return None
    return Solved(found.params, covariance, level, gap, found.looks)


def _climbed(
    of: str,
    x: npt.NDArray,
    c: npt.NDArray,
    n: npt.NDArray,
    t: npt.NDArray,
) -> "Solved | None":
    """:func:`solve` for a Normal, or a LogNormal, of which the logs of the
    ages are taken. Where every unit failed at a known age there is a
    formula, and no use for this."""
    if _any_window(of, t):
        return _in_windows(of, x if x.ndim == 1 else x[:, 0], c, n, t)
    if np.all(c == 0):
        return None
    ends = _ends(of, x, c, n)
    if ends is None:
        return None
    y, c, n, long, low, origin = ends
    return _as_solved(best_normal(y, c, n, long), of, origin, low, c, n)


def _by_a_line(
    of: str,
    x: npt.NDArray,
    c: npt.NDArray,
    n: npt.NDArray,
    t: npt.NDArray,
) -> "Solved | None":
    """:func:`solve` for a Logistic, or a LogLogistic, of which the logs of
    the ages are taken."""
    ends = None if _any_window(of, t) else _ends(of, x, c, n)
    if ends is None:
        return None
    y, c, n, long, low, origin = ends
    found = best_line(y, c, n, long)
    if found is None:
        return None
    b, a = found.params
    with np.errstate(all="ignore"):
        place, level = origin - a / b, found.log_likelihood
        in_place = np.array([a / b, -1.0]) / b
        if of == _LOG:
            level -= float(n[c == 0] @ np.log(low[c == 0]))
            params = np.array([np.exp(place), b])
            slopes = np.array([params[0] * in_place, [1.0, 0.0]])
        else:
            params = np.array([place, 1.0 / b])
            slopes = np.array([in_place, [-1.0 / b**2, 0.0]])
        covariance = slopes @ found.covariance @ slopes.T
    return _checked(params, covariance, level, found.gap, found.looks, n)


def _any_window(of: str, t: npt.NDArray) -> bool:
    first = 0.0 if of == _LOG else -np.inf
    return bool(np.any(t[:, 0] > first) or np.any(np.isfinite(t[:, 1])))


def _ends(
    of: str, x: npt.NDArray, c: npt.NDArray, n: npt.NDArray
) -> "tuple | None":
    """The ages, or their logs, counted from one among them, the codes, the
    counts, how much later the second age of a range is, the ages themselves,
    and the one counted from; ``None`` where a row has no such age."""
    low, high = (x[:, 0], x[:, 1]) if x.ndim == 2 else (x, x)
    # (of a unit found failed by an age, or still running, one end is known)
    low, high = np.where(c == -1, high, low), np.where(c == 1, low, high)
    if of == _LOG:
        # (a unit still running at age 0 says nothing,
        # and one that failed between 0 and an age had failed by it)
        from_0 = (c == 2) & (low <= 0)
        low, c = np.where(from_0, high, low), np.where(from_0, -1, c)
        kept = ~((c == 1) & (low <= 0))
        low, high, c, n = low[kept], high[kept], c[kept], n[kept]
        if np.any(low <= 0):
            return None
    if not (np.all(np.isfinite(low)) and np.all(np.isfinite(high))):
        return None
    with np.errstate(all="ignore"):
        failed = low[c == 0] if np.any(c == 0) else low
        origin = float(failed[np.argsort(failed)[len(failed) // 2]])
        y, long = low - origin, high - low
        if of == _LOG:
            # (ages close to one another differ by more than their logs hold)
            y = _log_apart(origin, y, low)
            long = np.where(
                long < 0.5 * low, np.log1p(long / low), np.log(high / low)
            )
            origin = float(np.log(origin))
    return y, c, n, long, low, origin


def _in_windows(
    of: str,
    x: npt.NDArray,
    c: npt.NDArray,
    n: npt.NDArray,
    t: npt.NDArray,
) -> "Solved | None":
    """:func:`_climbed` for failures at known ages in the windows ``t``, or
    for these and units still running where no window ends; ``None`` with
    other units beside them."""
    start, end = t[:, 0], t[:, 1]
    alone = bool(np.all(c == 0))
    late = np.all((c == 0) | (c == 1)) and not np.any(np.isfinite(end))
    if not ((alone or late) and np.all(np.isfinite(x))):
        return None
    if of == _LOG:
        if np.any(x <= 0):
            return None
        start = np.where(start > 0, start, -np.inf)
    with np.errstate(all="ignore"):
        origin = float(x[np.argsort(x)[len(x) // 2]])
        if not alone:
            return _after_late_entries(of, x, c, n, start, origin)
        y, before, after = x - origin, x - start, end - x
        if of == _LOG:
            # (as in :func:`_climbed`, each difference from the ages)
            y = _log_apart(origin, y, x)
            before = np.where(
                np.isfinite(start), _log_apart(start, before, x), np.inf
            )
            after = _log_apart(x, after, end)
            origin = float(np.log(origin))
    found = best_in_windows(y, n, before, after)
    return _as_solved(found, of, origin, x, c, n)


def _after_late_entries(
    of: str,
    x: npt.NDArray,
    c: npt.NDArray,
    n: npt.NDArray,
    start: npt.NDArray,
    origin: float,
) -> "Solved | None":
    """:func:`_in_windows` for failures and units still running, the ages
    counted from ``origin``."""
    y, first = x - origin, start - origin
    if of == _LOG:
        y = _log_apart(origin, y, x)
        entered = np.isfinite(start)
        first = np.where(
            entered,
            _log_apart(origin, first, np.where(entered, start, origin)),
            -np.inf,
        )
        origin = float(np.log(origin))
    found = best_late(
        y, c, n, first, lambda at: short_of_the_peak(y, c, n, first, at)
    )
    return _as_solved(found, of, origin, x, c, n)


def _log_apart(
    first: Any, apart: npt.NDArray, second: npt.NDArray
) -> npt.NDArray:
    """``log(second / first)``, ``apart`` their difference."""
    share = apart / first
    return np.where(
        np.abs(share) < 0.5,
        np.log1p(share),
        np.log(second) - np.log(first),
    )


def _as_solved(
    found: "Best | None",
    of: str,
    origin: float,
    low: npt.NDArray,
    c: npt.NDArray,
    n: npt.NDArray,
) -> "Solved | None":
    """What was ``found`` of the ages, or their logs, from ``origin``."""
    if found is None:
        return None
    params = found.params + np.array([origin, 0.0])
    level = found.log_likelihood
    if of == _LOG:
        level -= float(n[c == 0] @ np.log(low[c == 0]))
    return _checked(params, found.covariance, level, found.gap, found.looks, n)


def _checked(
    params: npt.NDArray,
    covariance: npt.NDArray,
    level: float,
    gap: float,
    looks: int,
    n: npt.NDArray,
) -> "Solved | None":
    """The answer, its ``gap`` not below the rounding, where all of it is
    finite and the gap a proof's."""
    gap = not_below_rounding(gap, max(float(np.sum(n)), abs(level)))
    finite = np.all(np.isfinite(params)) and np.all(np.isfinite(covariance))
    positive = np.all(np.diag(covariance) > 0) and params[1] > 0
    if not (finite and positive and gap <= PROVEN_WITHIN):
        return None
    return Solved(params, covariance, level, gap, looks)
