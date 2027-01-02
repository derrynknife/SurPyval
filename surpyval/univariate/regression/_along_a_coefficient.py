r"""Every peak of a regression whose hazard has its shape held, on units that
are in the data only because they failed by some age (right truncation).

An Exponential or a Rayleigh hazard is :math:`\theta_i t^{\beta - 1}`,
:math:`\beta` 1 or 2, and :math:`\log \theta_i = u + x_i' g`. There is one
peak at most (the pages named are in ``docs/proofs``)

- where no window ends, or where inequality (3) of ``ph_one_curve`` holds for
  each row of covariates that the data have (its Theorems 2, 4 and 9);
- where the data have as many different rows of covariates as there are
  numbers fitted (its Theorem 6): each group has a rate of its own.

There is nothing to look for then (:func:`one_peak_by`). For all others:

*One covariate.* Hold its coefficient. The likelihood is concave in the rate
:math:`e^u`, whatever the rows and windows are (``counting_peaks``, Theorem 2),
so there is one best rate or none, and all the peaks are those of a curve in
the coefficient (``ph_one_curve``, Theorem 1). It is followed from end to end.

*More.* Climbs from many places, all at once. A failure in a window that ends
adds what one without a window does and a term that falls as the hazard grows:
as fast as the log of the hazard rises where that is small, so that the
failure says no more than how long its unit ran, and by nothing where it is
large. So near a peak some of these rows count in full and the others for next
to nothing, and with failures and running units the likelihood is concave for
any choice of the two. The best places of some such choices are where the
climbs begin. A peak that none of them ends at is missed.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import NamedTuple

import numpy as np
import numpy.typing as npt

from surpyval.univariate.parametric.fitters import _one_curve as one
from surpyval.univariate.parametric.fitters._one_curve import (
    Along,
    Curve,
    Top,
)
from surpyval.univariate.parametric.fitters._truncated_maximum import Rows

Array = npt.NDArray

#: The shapes of the baselines that have none to fit.
SHAPES = {"Exponential": 1.0, "Rayleigh": 2.0}

#: How far apart the coefficients looked at are, in what the levels of the
#: rows move by, and how many there are at most on either side.
_APART, _PLACES = 1.0, 60
#: What the levels at which a row changes are further out than the ages say.
_BEYOND = 10.0
#: Of more rows than this, about as many say where the peaks are.
_MANY = 200
#: The climbs of more covariates, at most and at least, and what they, times
#: the rows and the entries of a second derivative, may be.
_CLIMBS, _FEWEST, _WORK = 48, 4, 400_000
#: Newton's steps of a climb, at most, of one for a place to begin at, and the
#: cuts of one.
_STEPS, _TO_BEGIN, _CUTS = 60, 12, 25
#: How far below its top a climb may end, as a share of the log-likelihood's
#: size (Newton's last step squares it): the first and the last.
_NEAR, _NEAREST = 1e-6, 1e-10
#: The most that a level moves in a step, and is at where a climb begins.
_REACH, _FAR = 5.0, 60.0
#: The least that a peak bends down by in any direction, as a share of the
#: log-likelihood's size.
_LEVEL = 1e-8
#: The share of what a place far out is higher by that a nearer one must have.
_MOST = 0.95
#: What two sums that are equal may differ by from rounding.
_ROUNDED = 1e-12


class _Held(NamedTuple):
    """The rows: ``X`` has a 1 and then the covariates of each, and the logs
    are those of what the hazard adds up to at a level of 0 before the range,
    across it and across the window that ends (infinite where it does not)."""

    X: Array
    exact: Array
    before: Array
    across: Array
    window: Array
    n: Array
    density: float


def held_rows(rows: Rows, X: Array, shape: float) -> "_Held | None":
    """The rows at the ``shape``; ``None`` where a failure is at the very age
    from which it was watched."""

    def raised(age: Array) -> Array:
        return np.where(age > 0, age, 0.0) ** shape

    opens, start = raised(rows.tl), raised(rows.start)
    end, closes = raised(rows.end), raised(rows.tr)
    exact = rows.exact.astype(bool)
    if np.any(exact & ~(start > opens)):
        return None
    across = np.where(np.isfinite(end), end - start, np.inf)
    window = np.where(np.isfinite(closes), closes - opens, np.inf)
    ages = rows.start[exact]
    return _Held(
        X,
        exact,
        np.log(start - opens),
        np.where(exact, -np.inf, np.log(np.where(exact, 1.0, across))),
        np.log(window),
        rows.n.astype(float),
        float(rows.n[exact] @ np.log(shape * ages ** (shape - 1.0))),
    )


def groups_of(X: Array) -> "tuple[Array, Array]":
    """The different rows of ``X``, and which of them each one is."""
    order = np.lexsort(X.T)
    new = np.any(X[order[1:]] != X[order[:-1]], axis=1)
    group = np.empty(len(X), dtype=int)
    group[order] = np.append(0, np.cumsum(new))
    return X[order[np.append(True, new)]], group


def one_peak_by(rows: _Held) -> "str | None":
    """Why there is one peak at most: the likelihood is concave in the log of
    the rate and the coefficients (``"levels"``), or in the rates of the
    groups (``"groups"``); ``None`` where neither is known."""
    shut = np.isfinite(rows.window)
    if not shut.any():
        return "levels"
    before = np.exp(rows.before)
    beyond = np.where(
        shut,
        np.exp(np.where(shut, rows.window, 0.0))
        - np.exp(np.where(shut, rows.across, 0.0)),
        0.0,
    )
    # (inequality (3), row by row and then for the rows of a group)
    over = beyond - 2.0 * before
    if np.all(over <= 0):
        return "levels"
    seen, group = groups_of(rows.X)
    if np.all(np.bincount(group, weights=rows.n * over) <= 0):
        return "levels"
    return "groups" if len(seen) == rows.X.shape[1] else None


class _Walk:
    """The curve along the one coefficient: as ``follow`` of ``_one_curve``,
    whose ``b`` is the coefficient."""

    def __init__(self, rows: _Held) -> None:
        self.rows, self.z = rows, rows.X[:, 1]
        nothing = np.zeros(0)
        self.curve = Curve(
            nothing,
            self.z,
            nothing,
            nothing,
            nothing,
            nothing,
            nothing,
            rows.exact,
            rows.n,
            rows.density,
            0.0,
            1.0,
            False,
            "",
        )
        #: The highest value at any place looked at, and that place.
        self.highest = -np.inf
        self.place = np.zeros(2)

    def __call__(self, curve: Curve, g: npt.ArrayLike) -> Along:
        at = np.atleast_1d(np.asarray(g, dtype=float))[:, None]
        rows, level = self.rows, at * self.z
        sizes = (
            level + rows.before,
            level + rows.across,
            level + rows.window,
        )
        by = np.max(sizes[0], axis=1, keepdims=True)
        by = np.where(np.isfinite(by), by, 0.0)
        less = tuple(v - by for v in sizes)
        c = one._best(curve, less)
        found = np.where(np.isposinf(c), np.nan, c)[:, None]
        value = one._value(curve, at, found, less, by)
        value = np.where(np.isnan(value), -np.inf, value)
        i = int(np.argmax(value))
        if value[i] > self.highest:
            self.highest = float(value[i])
            self.place = np.array([c[i] - by[i, 0], at[i, 0]])
        return Along(c - by[:, 0], value)

    def grid(self) -> Array:
        """The coefficients to look at. Two rows whose covariates are ``d``
        apart pull at the curve only while ``d`` times the coefficient is no
        more than the logs of what they ran through are apart; beyond, their
        parts are straight lines. So the places are ``_APART`` from each other
        up to that for ``d = 1``, about the most there is, and then further
        apart as the coefficient grows, up to that for the least ``d``."""
        rows = self.rows
        logs = np.concatenate([rows.before, rows.across, rows.window])
        logs = logs[np.isfinite(logs)]
        wide = float(np.max(logs) - np.min(logs)) + _BEYOND
        wide += float(np.log(np.sum(rows.n)))
        gaps = np.diff(np.unique(self.z))
        near = float(np.min(gaps[gaps > 1e-9], initial=1.0))
        up = np.arange(1, int(np.ceil(wide / _APART)) + 1) * _APART
        further = np.log(1.0 / near) / np.log1p(_APART / wide)
        more = min(int(np.ceil(further)), max(_PLACES - len(up), 0))
        if more:
            out = near ** (-np.arange(1, more + 1) / more)
            up = np.append(up, up[-1] * out)
        return np.concatenate([-up[::-1], [0.0], up])

    def tops(self) -> "list[Array]":
        """The log of the rate and the coefficient at each peak."""

        def member(curve: Curve, g: float, log_k: float) -> Array:
            return np.array([log_k, g])

        found = one.every_peak(self.curve, self, member, self.grid())
        return [top.params for top in found]


def _slopes(
    rows: _Held, k: Array, whole: "Array | None" = None
) -> "tuple[Array, Array, Array]":
    """The log-likelihood at each line of ``k``, and there each row's slope and
    minus its second derivative in its level. ``whole`` says, for each line, of
    the exact failures which count in full, with no window that ends; the
    others count as units still running."""
    s = k @ rows.X.T
    ran = np.exp(np.minimum(s + rows.before, 600.0))
    failed = rows.exact if whole is None else whole
    value = np.where(failed, s, 0.0) - ran
    slope, bend = np.where(failed, 1.0, 0.0) - ran, ran.copy()
    shut = np.isfinite(rows.window)
    if whole is not None:
        shut = shut & ~rows.exact
    for which, span, sign in (
        (np.isfinite(rows.across), rows.across, 1.0),
        (shut, rows.window, -1.0),
    ):
        if which.any():
            size = s[:, which] + span[which]
            first, second = one._slopes(size)
            value[:, which] += sign * one._phi(size)
            slope[:, which] += sign * first
            bend[:, which] -= sign * second
    return value @ rows.n + rows.density, slope, bend


def _climb(
    rows: _Held,
    k: Array,
    near: float,
    whole: "Array | None" = None,
    steps: int = _STEPS,
) -> "tuple[Array, Array, Array]":
    """Where Newton's steps from each line of ``k`` end, the value there, and
    whether that is a peak. Where the likelihood is not concave a step is taken
    as if it were bent the other way."""
    X, n = rows.X, rows.n
    k = np.array(k, dtype=float)
    value, slope, bend = _slopes(rows, k, whole)
    highest, peak = value.copy(), np.zeros(len(k), dtype=bool)
    left = np.flatnonzero(np.isfinite(value))
    value, slope, bend = value[left], slope[left], bend[left]
    for _ in range(steps):
        if not len(left):
            break
        H = np.matmul(X.T, (n * bend)[:, :, None] * X)
        unit = np.sqrt((n * np.abs(bend)) @ X**2)
        good = np.all(np.isfinite(H), axis=(1, 2)) & np.all(unit > 0, axis=1)
        left, H, unit = left[good], H[good], unit[good]
        value, slope = value[good], slope[good]
        if not len(left):
            break
        rise = ((n * slope) @ X) / unit
        sizes, turn = np.linalg.eigh(H / (unit[:, :, None] * unit[:, None, :]))
        step = np.einsum("mij,mi->mj", turn, rise)
        step = step / np.maximum(np.abs(sizes), 1e-9)
        step = np.einsum("mij,mj->mi", turn, step) / unit
        gain = 0.5 * np.sum(rise * unit * step, axis=1)
        room = 1.0 + np.abs(value)
        done = gain <= near * room
        far = np.max(np.abs(step @ X.T), axis=1)
        share = np.minimum(1.0, _REACH / np.maximum(far, 1e-300))
        least = value - np.where(done, _ROUNDED * room, 0.0)
        part = None if whole is None else whole[left]
        for _ in range(_CUTS):
            to = k[left] + share[:, None] * step
            there = _slopes(rows, to, part)
            worse = ~(there[0] >= least)
            if not worse.any():
                break
            share = np.where(worse, 0.25 * share, share)
        ok = ~worse
        k[left[ok]], highest[left[ok]] = to[ok], there[0][ok]
        # (rising in some direction, or level but for rounding: no top)
        least_bend = sizes[:, 0] * np.min(unit, axis=1) ** 2
        peak[left] = done & (sizes[:, 0] > 1e-9) & (least_bend > _LEVEL * room)
        go = ok & ~done
        left = left[go]
        value, slope, bend = (v[go] for v in there)
    return k, highest, peak


def _places(rows: _Held) -> Array:
    """Where to begin with several covariates: the best places of concave
    likelihoods in which some of the failures in windows that end count in
    full, in shares from none of them to all, and the others as units still
    running. (Which of them is drawn, the same ones each time.)"""
    N, m = rows.X.shape
    many = int(np.clip(_WORK // (N * m * m), _FEWEST, _CLIMBS))
    draw = np.random.default_rng(0).random((many, N))
    share = np.linspace(1.0, 0.0, many)[:, None]
    shut = np.isfinite(rows.window)
    whole = rows.exact & (~shut | (draw < share))
    ran = rows.before[np.isfinite(rows.before)]
    k = np.zeros((many, m))
    k[:, 0] = -float(np.median(ran)) if len(ran) else 0.0
    k = _climb(rows, k, _NEAR, whole, _TO_BEGIN)[0]
    # (one that runs off goes no further than where every level is far out)
    far = np.max(np.abs(k[:, 1:] @ rows.X[:, 1:].T), axis=1)
    k[:, 1:] *= np.minimum(1.0, _FAR / np.maximum(far, 1e-300))[:, None]
    return _climb(rows, k, _NEAR)[0]


def _some(rows: _Held) -> _Held:
    """About ``_MANY`` of the rows, each carrying the units of the rest: every
    so many of each kind in the order of their first covariate."""
    kinds = (rows.exact, np.isfinite(rows.across), np.isfinite(rows.window))
    kind = np.packbits(np.array(kinds), axis=0)[0].astype(int)
    order = np.lexsort([rows.X[:, 1], kind])
    apart = int(np.ceil(len(kind) / _MANY))
    n = np.zeros(len(kind))
    for one_kind in np.unique(kind):
        of_it = order[kind[order] == one_kind]
        kept = of_it[min(apart, len(of_it)) // 2 :: apart]
        n[kept] = rows.n[kept] * np.sum(rows.n[of_it]) / np.sum(rows.n[kept])
    keep = n > 0
    return _Held(
        rows.X[keep],
        rows.exact[keep],
        rows.before[keep],
        rows.across[keep],
        rows.window[keep],
        n[keep],
        rows.density,
    )


class Found(NamedTuple):
    """The peaks, the highest first; the ``highest`` value that was seen, which
    can be where the likelihood rises on its way to a limit; whether a best
    answer is proven to exist (:func:`has_a_best`), and whether there is one
    peak at most (:func:`one_peak_by`); and a place ``beyond`` them, no peak,
    where the likelihood is higher than at any."""

    tops: "list[Top]"
    highest: float
    exists: bool
    one: bool = False
    beyond: "Top | None" = None


def has_a_best(rows: _Held) -> bool:
    """Whether the units without a window that ends which failed at known ages
    or between two are enough for a best answer to exist
    (``truncated_regressions``, Theorem 8; for a Rayleigh in the square of the
    age): their covariates tell all the numbers fitted apart. (A unit that
    entered late counts here as one watched from the start for that much less:
    a constant hazard forgets the time before.)"""
    inside = np.isfinite(rows.before) & np.isinf(rows.window)
    X = rows.X[inside & (rows.exact | np.isfinite(rows.across))]
    return len(X) > 0 and np.linalg.matrix_rank(X) == X.shape[1]


def peaks_along(
    rows: Rows,
    X: Array,
    shape: float,
    k: Array,
    arrived: bool,
    params: "Callable[[Array], Array]",
) -> "Found | None":
    """The peaks of the likelihood of ``rows`` whose covariates are in ``X``, a
    1 first, for a hazard of the ``shape``. ``k`` is the fit's, the log of what
    its hazard adds up to by the age 1 first, and ``arrived`` whether its
    search ended at a peak; ``params`` gives the fit's own parameters of a
    ``k``. ``None`` where there is nothing to follow."""
    held = held_rows(rows, X, shape)
    if held is None:
        return None
    here = float(_slopes(held, k[None])[0][0])
    if not np.isfinite(here):
        return None
    if one_peak_by(held) is not None:
        known = has_a_best(held)
        if not arrived:
            return None
        return Found([Top(params(k), here)], here, known, True)
    many = len(held.n) > _MANY
    some = _some(held) if many else held
    if np.linalg.matrix_rank(some.X) < X.shape[1]:
        return None
    highest, place = here, k
    if X.shape[1] == 2:
        walk = _Walk(some)
        places = np.array(walk.tops()).reshape(-1, 2)
        if not many and walk.highest > highest:
            highest, place = walk.highest, walk.place
    else:
        places = _places(some)
        places = places[_which_differ(held, places)]
    # (the fit first, to the last digits, to be told from the others by)
    ends, value, peak = _climb(held, np.vstack([k, places]), _NEAREST)
    best = int(np.argmax(np.where(np.isfinite(value), value, -np.inf)))
    if value[best] > highest:
        highest, place = float(value[best]), ends[best]
    peak[0] |= arrived
    ends, value = ends[peak], value[peak]
    order = np.argsort(-value, kind="stable")
    tops = [
        Top(params(end), float(at))
        for end, at in zip(ends[order], value[order])
    ]
    different = _which_differ(held, ends[order])
    tops = [tops[i] for i in different]
    beyond = None
    if tops and highest > tops[0].log_likelihood:
        at, height = _nearer(held, ends[order[0]], place)
        beyond = Top(params(at), height)
    return Found(tops, highest, has_a_best(held), False, beyond)


def value_at(rows: _Held, k: Array) -> float:
    """The log-likelihood at the one line ``k``."""
    return float(_slopes(rows, np.asarray(k, dtype=float)[None])[0][0])


def _nearer(rows: _Held, top: Array, place: Array) -> "tuple[Array, float]":
    """The first place on the way from the ``top`` of a peak to a higher
    ``place``, which can be far out, that is higher by most of as much; and the
    value there."""
    share = np.append(0.0, np.geomspace(1e-3, 1.0, 100))[:, None]
    way = top + share * (place - top)
    value = _slopes(rows, way)[0]
    enough = value >= value[0] + _MOST * (value[-1] - value[0])
    enough[-1] = True
    i = int(np.argmax(enough[1:])) + 1
    return way[i], float(value[i])


def _which_differ(rows: _Held, k: Array) -> "list[int]":
    """The lines of ``k`` without those that are the same as one before: no
    unit's level is moved by more than a thousandth."""
    levels = k @ rows.X.T
    kept: "list[int]" = []
    for i in range(len(k)):
        off = [np.max(np.abs(levels[i] - levels[j])) for j in kept]
        if min(off, default=np.inf) > 1e-3:
            kept.append(i)
    return kept
