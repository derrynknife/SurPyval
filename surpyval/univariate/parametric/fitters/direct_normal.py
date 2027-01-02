"""The maximum-likelihood fit of a Normal and a LogNormal to units of which
some are censored, worked out by Newton's steps.

In ``b = 1 / sigma`` and ``a = mu / sigma`` minus the log-likelihood is convex
for units found failed at a known age, by an age or between two, and for units
still running (known since Olsen, 1978, Pratt, 1981, and Burridge, 1981). So
there is one best answer at most, and Newton's steps, halved while they do not
go down enough, end at it from any start. How far off it is where they end is
Theorem 3 of ``docs/proofs/normal_direct.rst``; it is what is reported, and
where it does not say that the best is found the fit is searched for as any
other. ``fitters.direct_shape`` asks for the answer.
"""

from collections.abc import Callable
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt
from scipy.linalg import solve_triangular
from scipy.special import erfcx, log_ndtr, ndtr

from surpyval.utils.newton_down import (
    Half,
    descend,
    gap_by,
    half_of,
    lengths,
)

Array = npt.NDArray
_ROOT_2 = np.sqrt(2.0)
_LOG_ROOT_2PI = 0.5 * np.log(2.0 * np.pi)
#: Places and weights on [0, 1] for the ranges that no formula keeps the
#: digits of
_PLACES, _WEIGHTS = np.polynomial.legendre.leggauss(24)
_PLACES, _WEIGHTS = 0.5 * (_PLACES + 1.0), 0.5 * _WEIGHTS
#: From here down the mean distance below a cut is taken from a series
_FAR = -30.0
#: Beyond this share of its density the law has nothing left: e^-40
_NOTHING = 40.0
#: Beyond this fall the second end of a range is none: less than e^-60 of the
#: chance beyond the first is beyond it
_FAR_END = 60.0


class Best(NamedTuple):
    """The best mean and spread, their covariance, the log-likelihood there,
    the most that it can be higher anywhere, and how many times the data were
    looked at."""

    params: Array
    covariance: Array
    log_likelihood: float
    gap: float
    looks: int


class _Units(NamedTuple):
    """The units by what is known of them, on a scale of the ages with a
    middle near 0 and a spread near 1. Of the failures at known ages only how
    many they are, their mean and their mean square about it. ``one`` are the
    rows ``y, -1`` of the units that failed by an age, and those of the units
    still running with the other sign. ``low`` are the rows of the first of
    the two ages that a unit failed between, and ``long`` is how much later
    the second is."""

    failed: float
    mean: float
    square: float
    one: Array
    n_one: Array
    low: Array
    long: Array
    n_low: Array


class _Between(NamedTuple):
    """Of a standard normal between two places: minus the log of its chance;
    its density at the first and at the second, over that chance; and how far
    its mean there is from the first and from the second; and by how much the
    log of the density falls from the end nearer to the middle of the law to
    the other."""

    value: Array
    p_1: Array
    p_2: Array
    e_1: Array
    e_2: Array
    fall: Array


class _Look(NamedTuple):
    """At one place: minus the log-likelihood, without what does not hang on
    the unknowns; of each unit with one end the slope and the second slope of
    its share, and the mean distance ``m`` below the cut; and what the units
    with two ends need."""

    value: float
    h: Array
    m: Array
    between: "_Between | None"


def _below(v: Array) -> "tuple[Array, Array]":
    """``phi / Phi`` at ``v``, and how far below ``v`` the mean of a standard
    normal is that is cut off there: their difference is ``v``."""
    h = np.sqrt(2.0 / np.pi) / erfcx(-v / _ROOT_2)
    far = v < _FAR
    if not far.any():
        return h, v + h
    x2 = np.where(far, v, _FAR) ** -2.0
    series = 1.0 - x2 * (
        2.0 - x2 * (10.0 - x2 * (74.0 - x2 * (706.0 - x2 * 8162.0)))
    )
    m = np.where(far, series / np.abs(np.where(far, v, 1.0)), v + h)
    return np.where(far, m - v, h), m


def _between(first: Array, long: Array) -> _Between:
    """For the places ``first`` and ``first + long`` (normal_direct,
    Lemma 2)."""
    second = first + long
    # Looked at from the end that is nearer to the middle of the law
    turned = first + second < 0
    near = np.where(turned, -second, first)
    far = np.where(turned, -first, second)
    fall = long * (near + 0.5 * long)
    ratio = np.exp(-fall)
    log_near = -0.5 * near**2 - _LOG_ROOT_2PI
    # (the middle of the law is in between)
    chance = ndtr(far) - ndtr(near)
    p_near = np.exp(log_near) / chance
    p_far = np.exp(-0.5 * far**2 - _LOG_ROOT_2PI) / chance
    e_near = p_near - p_far - near
    e_far = far - p_near + p_far
    value = -np.log(chance)
    # (or it is not, and the range is no short one)
    tail = near >= 0
    if tail.any():
        size = np.sqrt(0.5 * np.pi) * (
            erfcx(np.where(tail, near, 0.0) / _ROOT_2)
            - ratio * erfcx(np.where(tail, far, 0.0) / _ROOT_2)
        )
        over = 1.0 / size
        e = over * (1.0 - ratio) - near
        p_near = np.where(tail, over, p_near)
        p_far = np.where(tail, over * ratio, p_far)
        e_near = np.where(tail, e, e_near)
        e_far = np.where(tail, long - e, e_far)
        value = np.where(tail, -log_near - np.log(size), value)
    # (short, or far out: summed over some places, as far as there is any of
    # the law)
    summed = (long < 1.0) | (tail & ((fall < 1.0) | (near > 25.0)))
    if summed.any():
        s, w = near[summed], long[summed]
        reach = 2.0 * _NOTHING / (s + np.sqrt(s * s + 2.0 * _NOTHING))
        w = np.minimum(w, reach)
        at = w[:, None] * _PLACES
        share = np.exp(-at * (s[:, None] + 0.5 * at)) * _WEIGHTS
        size = np.sum(share, axis=1)
        mean = np.sum(share * at, axis=1) / size
        p_near[summed] = 1.0 / (w * size)
        p_far[summed] = ratio[summed] / (w * size)
        e_near[summed], e_far[summed] = mean, long[summed] - mean
        value[summed] = -log_near[summed] - np.log(w * size)
    return _Between(
        value,
        np.where(turned, p_far, p_near),
        np.where(turned, p_near, p_far),
        np.where(turned, e_far, e_near),
        np.where(turned, e_near, e_far),
        fall,
    )


def _look(units: _Units, at: Array) -> _Look:
    """The data looked at from ``at``."""
    b, a = at
    value, h, m, between = 0.0, units.n_one, units.n_one, None
    if units.failed:
        off = b * units.mean - a
        value = 0.5 * (off * off + b * b * units.square) - float(np.log(b))
        value *= units.failed
    if len(units.one):
        v = units.one @ at
        value -= float(units.n_one @ log_ndtr(v))
        h, m = _below(v)
    if len(units.low):
        between = _between(units.low @ at, b * units.long)
        value += float(units.n_low @ between.value)
    return _Look(value, h, m, between)


def _second_rows(units: _Units) -> Array:
    rows = units.low.copy()
    rows[:, 0] += units.long
    return rows


def _matrix_above(units: _Units, look: _Look, at: Array) -> Array:
    """The second slopes without the rows that have counts below 0: a sum of
    convex terms, and above the whole."""
    kept = np.maximum(units.n_one, 0.0)
    return _matrix(units._replace(n_one=kept), look, at)


def _slope(units: _Units, look: _Look, at: Array) -> Array:
    b, a = at
    off = b * units.mean - a
    out = units.failed * np.array(
        [off * units.mean + b * units.square - 1.0 / b, -off]
    )
    if len(units.one):
        out = out - units.one.T @ (units.n_one * look.h)
    between = look.between
    if between is not None:
        # (p_1 - p_2 is the mean between them, a small difference where the
        # range is short)
        first = units.low @ at
        n = units.n_low
        mean = np.where(
            between.e_1 <= between.e_2,
            first + between.e_1,
            first + b * units.long - between.e_2,
        )
        y = units.low[:, 0]
        out[0] += float(n @ (mean * y - between.p_2 * units.long))
        out[1] -= float(n @ mean)
    return out


def _matrix(units: _Units, look: _Look, at: Array) -> Array:
    """The second slopes (normal_direct, Lemmas 1 and 2)."""
    b, mean = at[0], units.mean
    out = units.failed * np.array(
        [[mean * mean + units.square + b**-2, -mean], [-mean, 1.0]]
    )
    if len(units.one):
        weight = units.n_one * look.h * look.m
        out += units.one.T @ (weight[:, None] * units.one)
    if look.between is not None:
        _, p_1, p_2, e_1, e_2, _ = look.between
        n, second = units.n_low, _second_rows(units)
        out += units.low.T @ ((n * p_1 * e_1)[:, None] * units.low)
        out += second.T @ ((n * p_2 * e_2)[:, None] * second)
        out[0, 0] += float(n @ (p_1 * units.long * p_2 * units.long))
    return out


def _short_by(
    units: _Units, look: _Look, at: Array, slope: Array, half: Half
) -> "float | None":
    """How far above the least the value there can be (normal_direct, Theorem
    3), ``None`` where the look does not say."""
    in_b = float(lengths(half, np.array([[1.0 / at[0], 0.0]]))[0])
    fastest = 2.0 * in_b
    if len(units.one):
        moves = lengths(half, units.one) * np.maximum(1.0, look.m + 0.5)
        fastest = max(fastest, float(np.max(moves)))
    if look.between is not None:
        _, p_1, p_2, e_1, e_2, fall = look.between
        by_1 = lengths(half, units.low)
        by_2 = lengths(half, _second_rows(units))
        wider = at[0] * units.long * in_b
        rates = np.max(
            [
                e_1 * by_1,
                e_2 * by_2,
                p_1 * wider,
                p_2 * wider,
                p_2 * e_2 / e_1 * wider,
                p_1 * e_1 / e_2 * wider,
            ],
            axis=0,
        )
        # (one whose other end is far out is a unit with one end)
        first = e_1 <= e_2
        alone = np.where(first, by_1, by_2) * np.maximum(
            1.0, np.where(first, e_1, e_2) + 0.5
        )
        moves = np.where(fall > _FAR_END, alone, 12.0 * rates)
        fastest = max(fastest, float(np.max(moves)))
    step = float(lengths(half, slope[None, :])[0])
    if not step * fastest <= 0.5:
        return None
    return gap_by(step, fastest)[0]


def best_normal(
    y: Array, c: Array, n: Array, long: "Array | None" = None
) -> "Best | None":
    """The best mean and spread for units at ``y`` with the codes ``c``, 0 for
    a failure there, 1 for a unit still running, -1 for one that failed by
    ``y`` and 2 for one that failed between ``y`` and ``y + long``, and the
    counts or weights ``n``. ``None`` where there is no best answer, or it was
    not shown to be the best.

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval.univariate.parametric.fitters.direct_normal import (
    ...     best_normal,
    ... )
    >>> y, c = np.array([-2.0, 0.0, 1.0, 2.0]), np.array([0, 0, 0, 1])
    >>> found = best_normal(y, c, np.ones(4))
    >>> found.params.round(4).tolist(), found.looks < 9
    ([0.5184, 1.8822], True)
    """
    two = c == 2
    if not (np.all(np.isfinite(y)) and np.all(n > 0)):
        return None
    long = np.zeros(len(y)) if long is None else np.where(two, long, 0.0)
    if not (np.all(np.isfinite(long)) and np.all(long[two] > 0)):
        return None
    with np.errstate(all="ignore"):
        return _best(y, c, n, long)


def best_late(
    y: Array,
    c: Array,
    n: Array,
    start: Array,
    short_by: "Callable[[Array], float | None]",
) -> "Best | None":
    """:func:`best_normal` for failures and units still running, first watched
    at ``start``, minus infinity for one watched all along. Such data have one
    peak at most (``fitters.one_peak``) and are not convex everywhere;
    ``short_by`` says of a mean and a spread how far the log-likelihood there
    can be below it, or ``None``.

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval.univariate.parametric.fitters.direct_normal import (
    ...     best_late,
    ... )
    >>> y, c = np.array([-2.0, 0.0, 1.0, 2.0]), np.array([0, 0, 0, 1])
    >>> start = np.array([-np.inf, -3.0, -1.0, -np.inf])
    >>> found = best_late(y, c, np.ones(4), start, lambda params: 0.0)
    >>> found.params.round(4).tolist()
    [0.2353, 2.0633]
    """
    late = np.isfinite(start)
    if not (np.all(np.isfinite(y)) and np.all(n > 0) and np.any(c == 0)):
        return None
    if not (np.all((c == 0) | (c == 1)) and np.all(start < np.inf)):
        return None
    with np.errstate(all="ignore"):
        return _best(
            y,
            c,
            n,
            np.zeros(len(y)),
            (start[late], n[late]),
            short_by,
        )


def _best(
    y: Array,
    c: Array,
    n: Array,
    long: Array,
    late: "tuple[Array, Array] | None" = None,
    short_of: "Callable[[Array], float | None] | None" = None,
) -> "Best | None":
    known, two, one = c == 0, c == 2, (c == 1) | (c == -1)
    centre = y + 0.5 * long
    failed = float(np.sum(n[known]))
    if failed:
        # (from the failures' own mean, which their spread is about)
        middle = float(n[known] @ y[known]) / failed
    else:
        # (among the ends of the ranges: a few long ones do not move it)
        middle = float(np.median(np.concatenate([y, (y + long)[two]])))
    y, centre = y - middle, centre - middle
    total = float(np.sum(n))
    first = float(n @ centre) / total
    spread = float(np.sqrt(n @ (centre - first) ** 2 / total))
    if not (np.isfinite(spread) and spread > 0):
        spread = float(np.max(long, initial=0.0))
        if not spread > 0:
            return None
    y, long, first = y / spread, long / spread, first / spread
    sign = np.where(c[one] == 1, -1.0, 1.0)
    mean = float(n[known] @ y[known]) / failed if failed else 0.0
    one_y, one_n = sign * y[one], n[one]
    if late is not None:
        # (a late entry takes away what a unit still running there adds)
        start = (late[0] - middle) / spread
        one_y, one_n = np.append(one_y, -start), np.append(one_n, -late[1])
        sign = np.append(sign, np.full(len(start), -1.0))
    units = _Units(
        failed,
        mean,
        float(n[known] @ (y[known] - mean) ** 2) / failed if failed else 0.0,
        np.column_stack([one_y, -sign]),
        one_n,
        np.column_stack([y[two], np.full(int(two.sum()), -1.0)]),
        long[two],
        n[two],
    )

    def params_at(at: Array) -> Array:
        b, a = at
        return np.array([middle + spread * a / b, spread / b])

    def short_by(look: _Look, at: Array, *rest: Any) -> "float | None":
        if short_of is None:
            return _short_by(units, look, at, *rest)
        return short_of(params_at(at))

    found = descend(
        lambda at: _look(units, at),
        lambda look, at: _slope(units, look, at),
        lambda look, at: _matrix(units, look, at),
        short_by,
        np.array([1.0, first]),
        total,
        above_of=(
            None
            if late is None
            else lambda look, at: _matrix_above(units, look, at)
        ),
    )
    if found is None:
        return None
    b, a = found.at
    half = half_of(found.H)
    assert half is not None
    L, scale = half
    out = solve_triangular(L, np.diag(1.0 / scale), lower=True).T
    # How the mean and the spread move with b and a, which are at the best:
    # their own bends times the slope are nothing
    moves = np.array([[-a / b**2, 1.0 / b], [-1.0 / b**2, 0.0]]) * spread
    out = moves @ out
    level = -found.value - failed * (np.log(spread) + _LOG_ROOT_2PI)
    return Best(
        params_at(found.at),
        out @ out.T,
        float(level),
        found.gap,
        found.looks,
    )
