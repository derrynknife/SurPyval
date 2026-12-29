r"""Every peak of the likelihood of a Logistic or a LogLogistic on truncated
data (``docs/proofs/logistic_peaks.rst``).

With ``z = b y - a``, ``y`` the age or its log, ``b`` one over sigma (the shape
of a LogLogistic, on the log of the age), and :math:`s(t) = \log(1 + e^t)`, the
log of the chance of a range from ``p`` to ``q`` is

.. math::
    - s(a - b q) - s(b p - a) + \log(1 - e^{-b (q - p)}) ,

a term being 0 where its end is infinite. A failure at a known age is the range
of that one age with :math:`\log b` for the last term, and a window is taken
off. As :math:`s(t) = t + s(-t)`, the log-likelihood is a sum over the
*different ages* ``y_j`` that an end of a range or of a window is at,

.. math::
    N \log b \pm \sum n \log(1 - e^{-b d}) - \sum_j v_j (b y_j - a)
    - \sum_j c_j s(a - b y_j) ,

``c_j`` the units with an end of their range at ``y_j`` (a failure at a known
age counts twice) less those with an end of their window there.

*At a held* ``b`` there can be several best ``a``, unlike the laws of
:mod:`._one_curve`: no more slopes of zero than the ``c_j``, in the order of
the ages, change their sign (Theorem 1). With one change there is one best
``a`` or none. With more, ``a`` is followed too, on a grid finer than the law
is wide, and every best ``a`` kept. The peaks of the likelihood are then on
several curves over ``b``. Each hump of each is climbed from, in both numbers.
"""

from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt
from scipy.special import expit

from surpyval.univariate.parametric.fitters._truncated_maximum import (
    Rows,
    _scaled,
    truncated_rows,
)
from surpyval.utils.aliases import is_own
from surpyval.utils.own_law import known_class

Array = npt.NDArray

#: The families, and whether they are on the log of the age.
FAMILIES = {"Logistic_": False, "LogLogistic_": True}

#: Points of the grid for each factor of ten of ``b``, and its first
_A_DECADE, _FIRST = 24, -3.0
#: The step in ``a``, the most points of it at one ``b``, and how far beyond
#: the ages it goes besides the log of the units
_STEP, _MOST, _BEYOND = 0.5, 600, 5.0
#: The ages above which the humps are looked for with them put together, and
#: the cells held at once
_MANY, _AT_ONCE = 150, 200_000
#: The ``b`` looked at together
_TOGETHER = 12
#: Steps of a search, at most, and the longest step that is left at a peak
_STEPS, _NEAR = 80, 1e-5
#: How much a peak has to bend, in the log of ``b`` and in ``a``: a share of
#: the log-likelihood's size. Less is a level stretch, bent by rounding.
_BEND = 1e-9
#: The share of the units that is the rounding of a sum of them
_NOTHING = 1e-12
_EPS = float(np.finfo(float).eps)


class Ages(NamedTuple):
    """The log-likelihood as a sum over the different ages ``y``, scaled to lie
    within half a unit of 0, with their ``c`` and ``v``; the lengths ``d`` of
    ranges (``m`` units, above 0) and windows (below 0); the ``exact``
    failures; what the scale adds (``density``); and all ``units``.
    ``middle`` and ``wide`` take a member back to the parameters. ``blur`` is
    how far rounding can have moved a ``y`` from that of the age itself.
    ``one``: the rows are of a kind for which there is one peak at most.
    ``least_b``: below it some start that was left out has a say."""

    y: Array
    c: Array
    v: Array
    d: Array
    m: Array
    exact: float
    density: float
    units: float
    middle: float
    wide: float
    logs: bool
    blur: float
    one: bool
    least_b: float = 0.0


def _one_peak_at_most(rows: Rows) -> bool:
    """Whether the rows are failures at known ages and units still running,
    all seen from one age, or the mirror image: failures and units found
    failed, all seen to one age. Such a likelihood has one peak at most
    (``docs/proofs/logistic_peaks.rst``, "Where nothing is looked for")."""
    exact, start, end, tl, tr = (
        rows.exact,
        rows.start,
        rows.end,
        rows.tl,
        rows.tr,
    )
    late = np.all(np.isposinf(tr)) and np.all(tl == tl[0])
    early = np.all(np.isneginf(tl)) and np.all(tr == tr[0])
    # (with a failure at the very age of its window's end it is not proven)
    apart = ~exact | ((start > tl) & (end < tr))
    return bool(np.all(apart)) and bool(
        (late and np.all(exact | np.isposinf(end)))
        or (early and np.all(exact | np.isneginf(start)))
    )


#: A start of a range or a window that is this many times the ages' stretch
#: before them adds two numbers of its size that cancel, and with them the
#: digits of all others (#2515). And the least of ``b`` times that distance at
#: which no digit of its chance is left
_FAR_START, _NONE_LEFT = 1e6, 40.0


def ages_of(dist: Any, data: Any, whole: bool = False) -> "Ages | None":
    """The log-likelihood of ``dist`` on truncated ``data``, or ``None`` where
    the family is not one of these or the rows say nothing of ``b``.

    A start far before the ages is left out (``_FAR_START``), which changes
    nothing from ``least_b`` on; with ``whole`` none is, as for a proof, which
    is of every ``b`` and allows for the rounding."""
    name = known_class(dist)
    if not is_own(dist) or name not in FAMILIES:
        return None
    rows = truncated_rows(dist, data)
    if rows is None or not len(rows.n):
        return None
    scaled, spans, middle, wide, density = _scaled(rows, FAMILIES[name])
    if not wide > 0:
        return None
    n, exact = scaled.n, scaled.exact
    least_b = 0.0
    if not whole:
        starts = np.concatenate([scaled.start, scaled.tl])
        gone = starts[np.isfinite(starts) & (starts < -_FAR_START)]
        if len(gone):
            least_b = _NONE_LEFT / float(np.min(-gone))
            scaled = scaled._replace(
                start=np.where(
                    scaled.start < -_FAR_START, -np.inf, scaled.start
                ),
                tl=np.where(scaled.tl < -_FAR_START, -np.inf, scaled.tl),
            )
    # (a log is right to a unit in its last digit, and the scaling to one more.
    # What the middle itself is rounded by moves all of them alike)
    far = (abs(middle) + 0.5 * wide) / wide if FAMILIES[name] else 0.0
    blur = _EPS * (far + 1.0)
    lower = [(scaled.start, n), (scaled.tl, -n)]
    upper = [(scaled.end, n), (scaled.tr, -n)]
    ends = np.concatenate([v for v, _ in lower + upper])
    count = np.concatenate([w for _, w in lower + upper])
    low = np.concatenate([w for _, w in lower] + [np.zeros(2 * len(n))])
    seen = np.isfinite(ends)
    y, at = np.unique(ends[seen], return_inverse=True)
    c = np.bincount(at, count[seen], len(y))
    v = np.bincount(at, low[seen], len(y))
    lengths = np.concatenate([spans.across, spans.window])
    ends_too = np.isfinite(np.concatenate([scaled.start, scaled.tl]))
    ends_too &= np.isfinite(np.concatenate([scaled.end, scaled.tr]))
    ends_too &= np.concatenate([~exact, np.ones(len(n), bool)])
    d, at = np.unique(lengths[ends_too], return_inverse=True)
    m = np.bincount(at, np.concatenate([n, -n])[ends_too], len(d))
    # (weights that cancel leave their rounding)
    c, v, m = (
        np.where(np.abs(w) > _NOTHING * np.sum(n), w, 0.0) for w in (c, v, m)
    )
    some, more = (c != 0) | (v != 0), m != 0
    return Ages(
        y[some],
        c[some],
        v[some],
        d[more],
        m[more],
        float(np.sum(n[exact])),
        density,
        float(np.sum(n)),
        middle,
        wide,
        FAMILIES[name],
        blur,
        _one_peak_at_most(rows),
        least_b,
    )


def sign_changes(ages: Ages) -> int:
    """How often the ``c`` change their sign from age to age, those of 0 left
    out: no fewer than the slopes of zero in ``a`` at any ``b``. A range or a
    window without a start has an end at an age before all others."""
    first = float(np.sum(ages.v))
    first = first if abs(first) > _NOTHING * ages.units else 0.0
    signs = np.sign(np.insert(-ages.c, 0, first))
    signs = signs[signs != 0]
    return int(np.sum(signs[1:] != signs[:-1]))


def _slope(ages: Ages, b: Array, a: Array) -> Array:
    """The slope in ``a`` at every ``a`` (a row) of each ``b``."""
    top = float(np.max(b)) * 0.5 + float(np.max(np.abs(a)))
    if top < 300.0:
        # (one exponential for each age and each a, and not for each pair)
        up, down = np.exp(b[:, None] * ages.y), np.exp(-a)
        share = up[:, None, :] * down[:, :, None]
        share += 1.0
        np.reciprocal(share, out=share)
    else:
        share = expit(a[:, :, None] - (b[:, None] * ages.y)[:, None, :])
    return np.sum(ages.v) - share @ ages.c


def _parts(ages: Ages, b: Array, a: Array) -> "tuple[Array, ...]":
    """The log-likelihood at each member, its slopes in ``b`` and ``a`` and
    its second derivatives (``bb``, ``ab``, ``aa``)."""
    y, c, v, m, d = ages.y, ages.c, ages.v, ages.m, ages.d
    away = a[:, None] - b[:, None] * y
    s, r = expit(away), expit(-away)
    plus = np.logaddexp(0.0, away)
    t = b[:, None] * d
    fall = np.expm1(np.minimum(t, 700.0))
    size = np.log(-np.expm1(-t)) @ m
    first = (1.0 / fall) @ (m * d)
    second = -((1.0 / fall) * (1.0 + 1.0 / fall)) @ (m * d * d)
    total, moment = float(np.sum(v)), float(np.sum(v * y))
    value = ages.exact * np.log(b) + size - moment * b + total * a - plus @ c
    share = s * r
    return (
        value + ages.density,
        ages.exact / b + first - moment + s @ (c * y),
        total - s @ c,
        -ages.exact / b**2 + second - share @ (c * y * y),
        share @ (c * y),
        -share @ c,
    )


def likelihood(ages: Ages, b: npt.ArrayLike, a: npt.ArrayLike) -> Array:
    """The log-likelihood at each ``b`` and ``a``."""
    b, a = np.broadcast_arrays(np.atleast_1d(b), np.atleast_1d(a))
    b, a = np.asarray(b, float), np.asarray(a, float)
    with np.errstate(all="ignore"):
        away = a[:, None] - b[:, None] * ages.y
        plus = np.maximum(away, 0.0) + np.log1p(np.exp(-np.abs(away)))
        size = np.log(-np.expm1(-b[:, None] * ages.d)) @ ages.m
    flat = float(np.sum(ages.v)) * a - float(np.sum(ages.v * ages.y)) * b
    return ages.exact * np.log(b) + size + flat - plus @ ages.c + ages.density


def _grid(ages: Ages, between: "tuple[float | None, float | None]") -> Array:
    """The ``b`` to look at: from where the law is level across all the ages
    to where it is gathered between the two that are the nearest, and no
    further than ``between``."""
    gaps = np.diff(ages.y)
    near = float(np.min(gaps[gaps > 1e-9], initial=1.0))
    low, high = _FIRST, float(np.log10(30.0 / near))
    if between[0] is not None:
        low = max(low, float(np.log10(between[0])))
    if between[1] is not None:
        high = min(high, float(np.log10(between[1])))
    high = max(high, low + 0.1)
    return np.logspace(low, high, int(np.ceil((high - low) * _A_DECADE)) + 1)


def _places(ages: Ages, b: Array) -> Array:
    """The ``a`` to look at for each ``b``, a row: as many for each."""
    beyond = float(np.log(ages.units + 1.0)) + _BEYOND
    first, last = b * ages.y[0] - beyond, b * ages.y[-1] + beyond
    many = int(np.ceil(np.max(last - first) / _STEP)) + 1
    if many <= _MOST:
        part = np.linspace(0.0, 1.0, many)
        return first[:, None] + (last - first)[:, None] * part
    # The slope only changes about an age: those between are left out
    each = max(_MOST // len(ages.y), 5)
    about = beyond * np.linspace(-1.0, 1.0, each) ** 3
    places = b[:, None, None] * ages.y[:, None] + about
    return np.sort(places.reshape(len(b), -1), axis=1)


class _Best(NamedTuple):
    """The best ``a`` at some ``b``: the number of the ``b`` that each is of,
    and the ``a`` on either side at which its hill ends."""

    of: Array
    a: Array
    low: Array
    high: Array


def _best_places(ages: Ages, b: Array) -> _Best:
    """Every best ``a`` that is found at each of ``b``, in rising order."""
    of, low, high, left, right = [], [], [], [], []
    alone = sign_changes(ages) <= 1
    for start in range(0, len(b), _TOGETHER):
        some = b[start : start + _TOGETHER]
        a = _places(ages, some)
        if alone:
            a = a[:, [0, -1]]
        cut = max(_AT_ONCE // (len(ages.y) * len(some)), 1)
        slope = np.concatenate(
            [
                _slope(ages, some, a[:, k : k + cut])
                for k in range(0, a.shape[1], cut)
            ],
            axis=1,
        )
        for i in range(len(some)):
            # (a slope of 0 to the last digit goes with the one before it)
            known = slope[i] != 0
            at, up = a[i][known], slope[i][known] > 0
            turns = np.flatnonzero(up[1:] != up[:-1])
            tops = turns[up[turns]]
            if not len(tops):
                continue
            lows = turns[~up[turns]]
            ends = np.concatenate(
                [[-np.inf], 0.5 * (at[lows] + at[lows + 1]), [np.inf]]
            )
            k = np.searchsorted(ends, at[tops], side="right")
            of.append(np.full(len(tops), start + i))
            low.append(at[tops])
            high.append(at[tops + 1])
            left.append(ends[k - 1])
            right.append(ends[k])
    if not of:
        none = np.empty(0)
        return _Best(np.empty(0, dtype=int), none, none, none)
    number = np.concatenate(of)
    found = _where_level(
        ages, b[number], np.concatenate(low), np.concatenate(high)
    )
    return _Best(number, found, np.concatenate(left), np.concatenate(right))


def _where_level(ages: Ages, b: Array, low: Array, high: Array) -> Array:
    """Where the slope in ``a`` is 0 between ``low``, where it is above 0, and
    ``high``, where it is below: Newton's steps, held to that."""
    a = 0.5 * (low + high)
    for i in range(_STEPS):
        r = expit(a[:, None] - b[:, None] * ages.y)
        g = np.sum(ages.v) - r @ ages.c
        h = -(r * (1.0 - r)) @ ages.c
        low, high = np.where(g > 0, a, low), np.where(g > 0, high, a)
        newton = a - g / np.where(h < 0, h, -1.0)
        good = (h < 0) & (newton > low) & (newton < high) & (i % 3 < 2)
        new = np.where(good, newton, 0.5 * (low + high))
        moved = np.max(np.abs(new - a))
        a = new
        if moved < 1e-7 * (1.0 + np.max(np.abs(a))):
            break
    return a


def _humps(ages: Ages, b: Array, best: _Best) -> Array:
    """Which of the ``best`` places are no lower than what each neighbouring
    ``b`` has on the same hill: it is told there by the place at the same age
    and by the one that the curve is on its way to. Where the two differ
    either will do."""
    at = b[best.of]
    value, _, _, _, ab, aa = _parts(ages, at, best.a)
    lean = np.where(aa < 0, -ab / np.where(aa < 0, aa, 1.0), best.a / at)
    keep = np.ones(len(at), dtype=bool)
    # The hill that an a is on at the b number j, by one sorted key for both
    size = 1.0 + float(np.max(np.abs(best.a)))
    starts = best.of + _squashed(best.low / size)
    for step in (-1, 1):
        j = best.of + step
        there = (j >= 0) & (j < len(b))
        to = b[np.clip(j, 0, len(b) - 1)]
        above = there
        for a in (best.a * to / at, best.a + lean * (to - at)):
            key = j + _squashed(a / size)
            hill = np.searchsorted(starts, key, side="right") - 1
            hill = np.maximum(hill, 0)
            above = above & (best.of[hill] == j) & (value[hill] > value)
        keep &= ~above
    return np.flatnonzero(keep)


def _squashed(a: Array) -> Array:
    """A rising function of ``a`` with values from 0 to below 1."""
    return np.clip(0.5 + np.arctan(a) / np.pi, 0.0, 1.0 - 1e-15)


def _climb(ages: Ages, b: Array, a: Array) -> "tuple[Array, ...]":
    """From each member up to the peak above it, by Newton's steps in the log
    of ``b`` and in ``a``, damped until each goes up: the members, their
    log-likelihoods, and whether each is a peak. The ``a`` are measured from
    where each begins, as its place hardly moves while ``b`` does."""
    x, place = np.log(b), a / b
    a = np.zeros(len(b))
    damp = np.full(len(x), 1e-3)
    now = _about(ages, np.exp(x), a, place)
    for _ in range(_STEPS):
        value, gx, ga, xx, xa, aa = _in_logs(np.exp(x), now)
        # (the damping in units of the bends themselves)
        size = np.maximum(np.maximum(np.abs(xx), np.abs(aa)), 1e-300)
        middle, half = 0.5 * (xx + aa), np.hypot(0.5 * (xx - aa), xa)
        shift = np.maximum(middle + half, 0.0) + damp * size
        p, q = xx - shift, aa - shift
        whole = p * q - xa * xa
        dx = -(q * gx - xa * ga) / whole
        da = -(p * ga - xa * gx) / whole
        far = np.maximum(np.maximum(np.abs(dx) / 0.5, np.abs(da) / 2.0), 1.0)
        dx, da = dx / far, da / far
        to = _about(ages, np.exp(x + dx), a + da, place)
        up = to[0] >= value
        # (a last step can lose a digit of the log-likelihood)
        small = np.abs(dx) + np.abs(da) < 1e-9 * (1.0 + np.abs(a))
        up |= small
        x, a = np.where(up, x + dx, x), np.where(up, a + da, a)
        now = tuple(np.where(up, new, old) for new, old in zip(to, now))
        damp = np.where(up, damp * 0.1, np.minimum(damp * 10.0, 1e12) + 1e-9)
        damp = np.where(up & (damp < 1e-9), 0.0, damp)
        if np.all(small & (damp <= 1e-3)):
            break
    value, gx, ga, xx, xa, aa = _in_logs(np.exp(x), now)
    level = 0.5 * (xx + aa) + np.hypot(0.5 * (xx - aa), xa)
    top = np.isfinite(value) & (level < -_BEND * np.maximum(1, np.abs(value)))
    # (on its way to a limit that it does not reach the slope is as small as
    # the bend, and Newton's step is 1 however far out)
    whole = np.where(top, xx * aa - xa * xa, 1.0)
    top &= np.abs(aa * gx - xa * ga) <= _NEAR * whole
    top &= np.abs(xx * ga - xa * gx) <= _NEAR * whole
    return np.exp(x), a + np.exp(x) * place, value, top


def _about(
    ages: Ages, b: Array, a: Array, place: Array
) -> "tuple[Array, ...]":
    """:func:`_parts` at ``b`` and ``a + b place``, with the derivatives for
    that ``a``."""
    value, gb, ga, bb, ab, aa = _parts(ages, b, a + b * place)
    turned = bb + 2.0 * place * ab + place * place * aa
    return value, gb + place * ga, ga, turned, ab + place * aa, aa


def _in_logs(b: Array, parts: "tuple[Array, ...]") -> "tuple[Array, ...]":
    """``parts`` with the derivatives in the log of ``b``."""
    value, gb, ga, bb, ab, aa = parts
    return value, b * gb, ga, b * b * bb + b * gb, b * ab, aa


def _put_together(ages: Ages) -> Ages:
    """The ages, and the lengths, in no more than ``_MANY`` groups each: half
    of the cuts at the widest gaps, so that an age by itself stays so, and
    half with as many ages in each."""

    def bins(at: Array, *weights: Array) -> "tuple[Array, ...]":
        if len(at) <= _MANY:
            return at, *weights
        half = _MANY // 2
        cuts = np.zeros(len(at), dtype=bool)
        cuts[1 + np.argsort(-np.diff(at))[: half - 1]] = True
        cuts[np.arange(1, half) * len(at) // half] = True
        group = np.cumsum(cuts)
        middle = np.bincount(group, at) / np.bincount(group)
        return middle, *(np.bincount(group, w) for w in weights)

    y, c, v = bins(ages.y, ages.c, ages.v)
    d, m = bins(ages.d, ages.m)
    return ages._replace(y=y, c=c, v=v, d=d, m=m)


def params_at(ages: Ages, b: float, a: float) -> Array:
    """The family's own parameters of a member."""
    place, slope = ages.middle + ages.wide * a / b, b / ages.wide
    if ages.logs:
        return np.array([np.exp(place), slope])
    return np.array([place, 1.0 / slope])


def member_at(ages: Ages, params: npt.ArrayLike) -> "tuple[float, float]":
    """``b`` and ``a`` of the member with the family's own ``params``:
    :func:`params_at` the other way."""
    first, second = (float(v) for v in np.asarray(params, dtype=float))
    place = float(np.log(first)) if ages.logs else first
    b = second * ages.wide if ages.logs else ages.wide / second
    return b, b * (place - ages.middle) / ages.wide


def every_peak(
    ages: Ages, between: "tuple[float | None, float | None]" = (None, None)
) -> "list[tuple[Array, float]]":
    """The peaks that are found, the highest first: the parameters and the
    log-likelihood of each. ``between`` are two ``b`` to look between,
    ``None`` for no end.

    Of many ages the humps are looked for with ages next to one another put
    together, and climbed from with all: one that only the ages themselves
    would show is missed."""
    with np.errstate(all="ignore"):
        few = _put_together(ages)
        b = _grid(few, between)
        best = _best_places(few, b)
        if not len(best.of):
            return []
        at = _humps(few, b, best)
        b, a, value, top = _climb(ages, b[best.of[at]], best.a[at])
        out: "list[tuple[Array, float]]" = []
        for k in np.argsort(-np.where(top, value, -np.inf)):
            params = params_at(ages, float(b[k]), float(a[k]))
            if not top[k] or not np.all(np.isfinite(params)):
                continue
            if b[k] < ages.least_b:
                # (a start that was left out would be seen there)
                continue
            if not any(np.allclose(params, p, rtol=1e-5) for p, _ in out):
                out.append((params, float(value[k])))
    return out


def top_beside(dist: Any, data: Any, params: npt.ArrayLike) -> "Array | None":
    """The parameters at the top of the peak that ``params`` are beside, or
    ``None`` where a climb from there ends at none."""
    ages = ages_of(dist, data)
    if ages is None:
        return None
    with np.errstate(all="ignore"):
        b, a = (np.array([v]) for v in member_at(ages, params))
        b, a, _, top = _climb(ages, b, a)
    return params_at(ages, float(b[0]), float(a[0])) if top[0] else None
