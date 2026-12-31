r"""The most that the log-likelihood of an Exponential with an offset is at any
offset up to the first failure and any rate, in spite of all rounding.

A Weibull with an offset is compared with the best Exponential with one
(:mod:`.offset_shapes`), so what that is has to be *proven*, and not computed
to about sixteen digits. Where a unit was found failed by an age or between
two there is no formula for it. A search gives an offset and a rate, and here

- the log-likelihood *there* is worked out as a range that holds the exact
  number (:func:`_height`); and
- the most that any other is above it, from ranges that hold the exact slopes
  (:func:`_slopes`), in one of two ways.

The log-likelihood is concave in ``m`` and ``b``, the rate ``b`` times the
offset, and the rate (:mod:`.offset_proof`).

*On an age of the data* (:func:`on_an_age`, Theorem 2a of
``docs/proofs/offsets_mixtures.rst``), with two rates next to the best one: the
slope along ``b`` is above 0 at the first and below 0 at the second, that
towards an earlier offset above 0 at both, and that towards a later one below
0, or a unit failed at that age.

*Between two ages* (:func:`_between_ages`, Theorem 6 of "Proofs That a Fit Has
a Solution"), with three points around the best one. There the theorem allows
each slope an error of ``rho``, and here that is the most that its range allows
it, and not a number that is taken to be enough.

No proof comes out where the ranges are too wide for it, as with ages that are
next to one another for their size.
"""

from __future__ import annotations

import functools
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt

from surpyval.utils.enclosures import Iv, choose, iv_expm1, iv_log, trusted
from surpyval.utils.maximum_proof import (
    PROVEN_WITHIN,
    SIZES,
    inverse_root,
)

_Array = npt.NDArray[np.float64]

#: How far from the best rate the two rates on an age are, in standard errors
_APART = 1e-4

#: The most Newton steps to the best offset and rate
_STEPS = 20

#: The corners of a triangle around 0, each 1 away from it
_HALF_ROOT_3 = Iv(0.8660254037844386, 0.8660254037844387)
_CORNERS = (
    (Iv(1.0), Iv(0.0)),
    (Iv(-0.5), _HALF_ROOT_3),
    (Iv(-0.5), -_HALF_ROOT_3),
)


class _Slopes(NamedTuple):
    """The slopes of an Exponential's log-likelihood at an offset and a rate
    ``b``, as ranges that hold the exact numbers."""

    #: With ``b``, the offset held
    along: Iv
    #: With ``m`` alone, towards an earlier offset and a later one. (None goes
    #: past an exact failure.)
    earlier: Iv
    later: Iv


def _total(*terms: Iv) -> Iv:
    return functools.reduce(lambda a, b: a + b, (t.sum() for t in terms))


class _Seen(NamedTuple):
    """The rows as they are seen from an offset: how many of each kind, and
    their ages less the offset."""

    n_o: Iv
    n_r: Iv
    n_l: Iv
    n_i: Iv
    failed: Iv
    running: Iv
    by: Iv
    low: Iv
    high: Iv
    #: How wide an interval is from its start, or from the offset if that is
    #: later (it is then "failed by its end")
    wide: Iv


def _seen(data: Any, at: float, past: "Iv | None" = None) -> "_Seen | None":
    """The rows from the offset ``at + past``, or ``None`` where a unit is not
    shown to have failed after it. (``past`` is apart, so that ages that are
    far from 0 for the way between them keep their digits.)"""

    def less(ages: Any) -> Iv:
        ages = np.asarray(ages, dtype=float)
        way = Iv(ages) - at
        # (the same numbers are 0 apart, and others keep the sign)
        way = choose(ages == at, Iv(np.zeros(ages.shape)), way)
        return way if past is None else way - past

    failed, running, by, low, high = (
        less(v) for v in (data.x_o, data.x_r, data.x_l, data.x_il, data.x_ir)
    )
    if np.any(failed.lo < 0) or np.any(by.lo <= 0) or np.any(high.lo <= 0):
        return None
    n_o, n_r, n_l, n_i, starts, ends = (
        Iv(np.asarray(v, dtype=float))
        for v in (
            data.n_o,
            data.n_r,
            data.n_l,
            data.n_i,
            data.x_il,
            data.x_ir,
        )
    )
    # (two ages next to each other keep the digits of the way between them)
    wide = choose(low.lo >= 0, ends - starts, high - low.clip(low=0.0))
    return _Seen(n_o, n_r, n_l, n_i, failed, running, by, low, high, wide)


def _slopes(rows: _Seen, b: Iv) -> _Slopes:
    """:class:`_Slopes` at the rate ``b``. A row's slope in ``z = b x - m``
    is moved by ``x`` less the offset with ``b``, and by -1 with ``m``."""
    along = _total(
        rows.n_o / b,
        -rows.n_o * rows.failed,
        -rows.n_r * rows.running.clip(low=0.0),
        rows.n_l * rows.by / iv_expm1(b * rows.by),
        -rows.n_i * rows.low.clip(low=0.0),
        rows.n_i * rows.wide / iv_expm1(b * rows.wide),
    )

    def with_m(seen: npt.NDArray, whole: npt.NDArray) -> Iv:
        # A unit that stopped before the offset says nothing, and an interval
        # that started before it is "failed by its end"
        return _total(
            rows.n_o,
            rows.n_r[seen],
            -rows.n_l / iv_expm1(b * rows.by),
            rows.n_i[whole],
            -rows.n_i[~whole] / iv_expm1(b * rows.high[~whole]),
        )

    # (Where a range of offsets passes an age both sides are asked for what
    # makes them the furthest apart)
    return _Slopes(
        along,
        with_m(rows.running.hi >= 0, rows.low.hi >= 0),
        with_m(rows.running.lo > 0, rows.low.lo > 0),
    )


def _height(rows: _Seen, b: float) -> Iv:
    """The log-likelihood at the rate ``b``, as a range that holds it."""

    def failed_in(way: Iv) -> Iv:
        return iv_log(-iv_expm1(-(b * way)))

    return _total(
        rows.n_o * iv_log(Iv(b)),
        -rows.n_o * (b * rows.failed),
        -rows.n_r * (b * rows.running.clip(low=0.0)),
        rows.n_l * failed_in(rows.by),
        -rows.n_i * (b * rows.low.clip(low=0.0)),
        rows.n_i * failed_in(rows.wide),
    )


def _bend(rows: _Seen, b: float) -> _Array:
    """Minus the second derivatives in ``m`` and ``b``, near enough: they only
    say where to look."""

    def of(way: _Array) -> _Array:
        y = np.maximum(b * way, 1e-300)
        return np.exp(-y) / np.expm1(-y) ** 2

    by, wide, high = rows.by.mid, rows.wide.mid, rows.high.mid
    left, inside = rows.n_l.mid * of(by), rows.n_i.mid * of(wide)
    whole = rows.low.lo >= 0
    out = np.zeros((2, 2))
    out[1, 1] = float(np.sum(rows.n_o.mid)) / b**2
    out[1, 1] += float(np.sum(inside[whole] * wide[whole] ** 2))
    for n, way in ((left, by), (inside[~whole], high[~whole])):
        out += np.array(
            [
                [np.sum(n), -np.sum(n * way)],
                [-np.sum(n * way), np.sum(n * way**2)],
            ]
        )
    return out


def on_an_age(
    data: Any, at: float, rate: float
) -> "tuple[float, float] | None":
    """The best rate of an Exponential whose offset is held at ``at``, an age
    of the data, from a ``rate`` near it, and the most that the log-likelihood
    is above its value there at any offset and rate; ``None`` where that is not
    proven to be next to a maximum."""
    rows = _seen(data, at)
    if rows is None:
        return None
    # (numpy's number: Python's own raises where its square is 0 or too large)
    rate = np.float64(rate)
    given, bend = rate, 0.0
    for step in range(_STEPS):
        if not (np.isfinite(rate) and rate > 0):
            return None
        near = 1e-3 * rate
        E0 = float(_slopes(rows, Iv(rate)).along.mid)
        bend = (
            float(_slopes(rows, Iv(rate - near)).along.mid)
            - float(_slopes(rows, Iv(rate + near)).along.mid)
        ) / (2.0 * near)
        if not (np.isfinite(bend) and bend > 0):
            return None
        if abs(E0) <= 1e-4 * np.sqrt(bend):
            break
        # (by the log of the rate, which does not pass 0)
        rate = rate * float(np.exp(np.clip(E0 / (bend * rate), -1.0, 1.0)))
    else:
        return None
    rate = given if step == 0 else rate
    apart = max(_APART / np.sqrt(bend), 3.0 * abs(E0) / bend)
    rates = np.array([rate - apart, rate + apart])
    if not (rates[0] > 0 and trusted()):
        return None
    # (each slope has its sign in spite of all rounding)
    first, last = (_slopes(rows, Iv(float(v))) for v in rates)
    if not (first.along.lo > 0 and last.along.hi < 0):
        return None
    a_failure = bool(np.any(np.asarray(data.x_o) == at))
    for one in (first, last):
        if not (one.earlier.lo > 0 and (a_failure or one.later.hi < 0)):
            return None
    # At the fit's rate the mix of the planes is above the log-likelihood by at
    # most ``w1 (E1 - e) + w2 (e - E2)`` times the way to the two, ``e`` its
    # slope there, between ``E1`` and ``E2``: ``2 E1 |E2| / (E1 + |E2|) +
    # |e|``, at most 3/2 of ``E1 - E2``
    way = max((Iv(rate) - rates[0]).hi, (Iv(rates[1]) - rate).hi)
    short = float((1.5 * (Iv(first.along.hi) - Iv(last.along.lo)) * way).hi)
    if not (np.isfinite(short) and short <= PROVEN_WITHIN):
        return None
    return float(rate), short


class _Point(NamedTuple):
    """An offset ``at + u / b`` and a rate ``b``, as ranges that hold them."""

    u: Iv
    b: Iv


def _slopes_by(
    data: Any, at: float, z: _Point, S: _Array
) -> "tuple[Iv, Iv] | None":
    """The slopes at a point with ``u`` and ``b``, by ``S``: in standard
    errors."""
    past = z.u / z.b
    rows = _seen(data, at, past)
    if rows is None or not z.b.lo > 0:
        return None
    # The offset is before the first failure
    if not bool(np.all(rows.failed.lo > 0)):
        return None
    slopes = _slopes(rows, z.b)
    with_u = Iv(slopes.later.lo, slopes.earlier.hi)
    with_b = slopes.along - past * with_u
    x, y = (Iv(S[0, i]) * with_u + Iv(S[1, i]) * with_b for i in range(2))
    if not all(np.isfinite(v) for v in (x.lo, x.hi, y.lo, y.hi)):
        return None
    return x, y


def _norm(x: Iv, y: Iv) -> float:
    """The most that the length of ``(x, y)`` is."""
    return float(np.nextafter(np.sqrt((x.square() + y.square()).hi), np.inf))


def _middle(g: "tuple[Iv, Iv]") -> "tuple[_Array, float]":
    """The middle of the ranges of two slopes, and the most that these are away
    from it."""
    mid = np.array([float(v.mid) for v in g])
    return mid, _norm(g[0] - mid[0], g[1] - mid[1])


def _between_ages(
    data: Any, at: float, rate: float
) -> "tuple[float, float, float] | None":
    """``(u, b, short)``, from a point near the best: an offset ``at + u / b``,
    a rate ``b``, and the most that the log-likelihood is above its value there
    at any offset before the first failure and any rate; or ``None``."""
    if not trusted():
        return None
    u, b = np.float64(0.0), np.float64(rate)
    for _ in range(_STEPS):
        if not (np.isfinite(u) and np.isfinite(b) and b > 0):
            return None
        fit = _Point(Iv(u), Iv(b))
        rows = _seen(data, at, fit.u / fit.b)
        S = None if rows is None else inverse_root(_bend(rows, b))
        found = None if S is None else _slopes_by(data, at, fit, S)
        if S is None or found is None:
            return None
        G0, off0 = _middle(found)
        if float(G0 @ G0) <= PROVEN_WITHIN:
            break
        u, b = np.array([u, b]) + S @ G0
    else:
        return None
    for size in SIZES:
        short = _above(data, at, fit, S, G0, off0, size)
        if short is not None and short <= PROVEN_WITHIN:
            return float(u), float(b), short
    return None


def _above(
    data: Any,
    at: float,
    fit: _Point,
    S: _Array,
    G0: _Array,
    off0: float,
    size: float,
) -> "float | None":
    """The most that the log-likelihood is anywhere above its value at ``fit``,
    where the slope by ``S`` is within ``off0`` of ``G0``, from the slopes at
    the corners of a triangle of ``size`` around the end of the next step."""
    steps, slopes = [], []
    for corner in _CORNERS:
        p = tuple(Iv(g) + size * e for g, e in zip(G0, corner))
        z = _Point(
            *(
                x + (Iv(S[i, 0]) * p[0] + Iv(S[i, 1]) * p[1])
                for i, x in enumerate(fit)
            )
        )
        found = _slopes_by(data, at, z, S)
        if found is None:
            return None
        steps.append(p)
        slopes.append(_middle(found))
    # The most that a slope is off, and the most that leaves a mix of them that
    # cancels: ``size / (2 d)``, with the way from those of a parabola as much
    rho = max(off0, *(off for _, off in slopes))
    enough = float((Iv(size) / 4.0).lo)
    if not rho < enough:
        return None
    most = 0.0
    for (G, _), p, corner in zip(slopes, steps, _CORNERS):
        away = _norm(*(Iv(g) + size * e for g, e in zip(G, corner)))
        if not away < enough:
            return None
        apart = Iv(_norm(*(Iv(a) - b for a, b in zip(G0, G)))) + 2.0 * Iv(rho)
        most = max(most, float((apart * _norm(*p)).hi))
    return most


def _least_and_most(
    rows: "_Seen | None", b: float, short: float
) -> "tuple[float, float] | None":
    if rows is None:
        return None
    here = _height(rows, b)
    least, most = float(here.lo), float((here + short).hi)
    return (least, most) if np.isfinite(least + most) else None


def highest_exponential(
    data: Any, gamma: float, rate: float
) -> "tuple[float, float] | None":
    """The least and the most that the highest log-likelihood of an Exponential
    with an offset on ``data`` is, over the offsets up to the first exact
    failure, from the offset and the rate that a search found; ``None`` where
    that is not proven. The data (a ``SurpyvalData``) are watched from the
    start to no end, and no unit is known to have failed before that failure.

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval import SurpyvalData
    >>> from surpyval.univariate.parametric.fitters.offset_exponential import (
    ...     highest_exponential,
    ... )

    Three failures at 2, 3 and 7, the first at the best offset. The total time
    from there is 6, so the best rate is a half:

    >>> data = SurpyvalData([2, 3, 7])
    >>> least, most = highest_exponential(data, 2.0, 0.5)
    >>> least <= 3 * (np.log(0.5) - 1) <= most < least + 1e-6
    True
    """
    if not (data.x_o.size and np.isfinite(gamma) and np.isfinite(rate)):
        return None
    first = float(np.min(data.x_o))
    ages = np.unique(np.concatenate([data.x_o, data.x_r, data.x_il]))
    ages = ages[np.isfinite(ages) & (ages <= first)]
    with np.errstate(all="ignore"):
        if gamma < first:
            between = _between_ages(data, gamma, rate)
            if between is not None:
                u, b, short = between
                rows = _seen(data, gamma, Iv(u) / Iv(b))
                return _least_and_most(rows, b, short)
        at = float(ages[np.argmin(np.abs(ages - gamma))])
        on = on_an_age(data, at, rate)
        return None if on is None else _least_and_most(_seen(data, at), *on)
