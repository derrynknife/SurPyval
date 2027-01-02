r"""Every peak of a mixture's likelihood that a search finds, for
``MixtureModel.fit(..., solve=True)``.

A mixture's likelihood has many peaks, and none of them is the highest point
where a failure is known to the day: a part that closes on one failure makes
it as large as one likes. So the search climbs from many starts, and keeps
every peak that it reaches.

The climb
---------
A part is ``z = z0 + b (y - c)``, ``y`` the age or its log, for the families
of :mod:`.fitters.share_proof`; ``z0`` is the mean of the law, so that ``c``
is the part's. Each row adds the log of a sum over the parts of ``w_k`` times
a chance (a density, for a failure), less the same for the chance of its
window. All starts climb at once. The step is Newton's, in the directions in
which the log-likelihood curves down. In the others, and where it is nearly
level, it is the gradient over the size of the curvature. Lengths are measured
by the information that the data would have if the part of each unit were
known, which is what one step of EM divides by. A step that gains nothing is
cut to a quarter.

A climb ends at a peak where the gradient is next to 0 and the curvature is
down in every direction. It is given up where a part closes on one age (its
``b`` times the smallest gap between two ages is above ``_ONTO_ONE``), where a
part is left with no unit, and where two parts are one.

The starts
----------
- the failures in their order, cut into as many blocks as there are parts;
- a window of them as one part, and the best fits with a part fewer as the
  others: windows of a half to an eighth of the failures, and the closest runs
  of two to six;
- for three parts and more, from each peak that is found: one part cut in two,
  and two others joined. This goes on until a round finds no new peak.
"""

from __future__ import annotations

from itertools import combinations
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt
from scipy.special import logsumexp

from .fitters.concave import family_of
from .fitters.share_proof import FAMILIES, LAWS

_Array = npt.NDArray

#: The kinds of a chance: a density, of living past an age, of failing by one,
#: and of failing between two
_EXACT, _AFTER, _BY, _BETWEEN = 0, 1, 2, 3
#: The one-parameter families have no spread to climb in
_PLACED = frozenset(FAMILIES) - {"Exponential_", "Rayleigh_"}

#: The most steps of a climb
_STEPS = 300
#: The least curvature that a step is divided by, as a share of that with the
#: part of each unit known
_LEVEL = 0.05
#: The gain that is left at a peak, at most
_LEFT = 1e-13
#: The least curvature at a peak, on the same scale: two parts that are one
#: have none
_CURVED = 1e-7
#: The least curvature of a peak whose numbers the data tell, of what known
#: ages would give
_TOLD = 1e-6
#: ``b`` times the smallest gap past which a part is on one age
_ONTO_ONE = 50.0
#: The units that a part is left with at least
_LEAST_UNITS = 0.5
#: The most numbers in one array: climbs, parts and rows
_AT_ONCE = 1_500_000
#: Every so many steps, climbs that came to the same place go on as one
_JOIN = 10


#: The mean and the standard deviation of each law
_MOMENTS = {
    "smallest": (-0.5772156649015329, 1.2825498301618641),
    "largest": (0.5772156649015329, 1.2825498301618641),
    "logistic": (0.0, 1.8137993642342178),
    "normal": (0.0, 1.0),
}


class Terms(NamedTuple):
    """The chances whose logs the log-likelihood adds: what is known of each
    row, ``units`` times, and the windows, minus as many times."""

    law: str
    kind: _Array
    y: _Array
    #: The later age, of a chance between two
    to: _Array
    units: _Array
    #: The units that have no window
    whole: float
    #: The ages at which units failed, in order, and how many there
    ages: _Array
    failed: _Array
    #: The smallest gap between two different ages
    gap: float


class Ends(NamedTuple):
    """Where climbs ended: a row each."""

    log_w: _Array
    #: The mean of each part, on the scale of ``y``
    c: _Array
    b: _Array
    value: _Array
    #: Whether it is at a peak
    peak: _Array
    #: Whether the climb was still going when it was stopped
    short: _Array


def terms_of(dist: Any, data: Any) -> "Terms | None":
    """The chances of ``data`` under a mixture of ``dist``, or ``None`` for a
    family that is no place and spread, or data that it has no chance for."""
    family = family_of(dist)
    if family not in _PLACED:
        return None
    law, of_log, _, _ = FAMILIES[family]
    x, c = np.asarray(data.x, dtype=float), np.asarray(data.c)
    n = np.asarray(data.n, dtype=float)
    low, high = (x[:, 0], x[:, 1]) if x.ndim == 2 else (x, x)
    t = np.asarray(data.t, dtype=float)
    start, end = t[:, 0], t[:, 1]
    if of_log:
        if np.any((c == 0) & (low <= 0)):
            return None
        with np.errstate(divide="ignore"):
            low, high, start, end = (
                np.log(np.maximum(v, 0.0)) for v in (low, high, start, end)
            )
    low = np.where(c == -1, -np.inf, low)
    high = np.where(c == 1, np.inf, high)
    # (a unit found failed, or still running, is what its window leaves of it)
    low = np.where(c == -1, np.maximum(low, start), low)
    high = np.where(c == 1, np.minimum(high, end), high)
    kind, y, to = _chances(c == 0, low, high)
    window, left, right = _chances(np.zeros(len(n), dtype=bool), start, end)
    seen = window >= 0
    says = kind >= 0
    if np.any(~says & seen):
        return None
    rows = np.concatenate(
        [
            np.stack([kind, y, to, n])[:, says],
            np.stack([window, left, right, -n])[:, seen],
        ],
        axis=1,
    )
    told, at = np.unique(rows[:3], axis=1, return_inverse=True)
    count = np.bincount(np.ravel(at), rows[3], minlength=told.shape[1])
    keep = count != 0
    told, count = told[:, keep], count[keep]
    at_failure = np.where(c == 0, low, _middle(low, high))
    which = (c != 1) & np.isfinite(at_failure) & (n > 0)
    ages, group = np.unique(at_failure[which], return_inverse=True)
    failed = np.bincount(np.ravel(group), n[which], minlength=len(ages))
    edges = np.unique(told[1:][np.isfinite(told[1:])])
    gap = float(np.min(np.diff(edges))) if len(edges) > 1 else 0.0
    if len(ages) < 2 or not gap > 0:
        return None
    whole = float(np.sum(n[~seen]))
    kinds = told[0].astype(int)
    return Terms(law, kinds, told[1], told[2], count, whole, ages, failed, gap)


def _chances(exact: _Array, low: _Array, high: _Array) -> tuple:
    """The kind of each chance, -1 for a certain one, and its two ages."""
    from_start, to_end = np.isneginf(low), np.isposinf(high)
    kind = np.select(
        [exact, from_start & to_end, to_end, from_start],
        [_EXACT, -1, _AFTER, _BY],
        _BETWEEN,
    )
    y = np.where(kind == _BY, high, low)
    return kind, y, np.where(kind == _BETWEEN, high, y)


def _middle(low: _Array, high: _Array) -> _Array:
    """An age to put a failure at that is known to lie between two."""
    with np.errstate(invalid="ignore"):
        middle = 0.5 * (low + high)
    return np.where(
        np.isneginf(low), high, np.where(np.isposinf(high), low, middle)
    )


# -- the log of each chance, and its slopes -----------------------------------


def _slopes(terms: Terms, c: _Array, b: _Array) -> _Array:
    """The log of each chance under the parts ``c``, ``b`` (climbs by parts),
    and its first and second slopes in a move of ``z`` and in the log of
    ``b``: ``h``, ``h_1``, ``h_2``, ``h_11``, ``h_12`` and ``h_22``, each
    climbs by parts by rows."""
    g, mirror = LAWS[terms.law], LAWS[LAWS[terms.law].mirror]
    mean = _MOMENTS[terms.law][0]
    c, b = c[..., None], b[..., None]
    out = np.zeros((6, *c.shape[:2], terms.y.size))
    for kind in np.unique(terms.kind):
        at = np.flatnonzero(terms.kind == kind)
        v = b * (terms.y[at] - c)
        z = mean + v
        if kind == _EXACT:
            first, second = g.rho(z), -g.kappa(z, z)[0]
            h = g.log_g(z) + np.log(b)
        elif kind == _AFTER:
            hazard = mirror.hazard(-z)
            h, first = mirror.log_G(-z), -hazard
            second = -hazard * mirror.excess(-z)
        elif kind == _BY:
            hazard = g.hazard(z)
            h, first = g.log_G(z), hazard
            second = -hazard * g.excess(z)
        else:
            out[:, :, :, at] = _between(
                g, mirror, mean, v, b * (terms.to[at] - c)
            )
            continue
        bend = second * v
        out[:, :, :, at] = np.stack(
            [
                h,
                first,
                first * v + (kind == _EXACT),
                second,
                bend,
                bend * v + first * v,
            ]
        )
    return out


def _between(g: Any, mirror: Any, mean: float, v: _Array, to: _Array) -> Any:
    """The same for a chance between two ages."""
    one, two = mean + v, mean + to
    # (from the end at which the chance is small)
    late = g.log_G(one) > mirror.log_G(-one)
    big = np.where(late, mirror.log_G(-one), g.log_G(two))
    small = np.where(late, mirror.log_G(-two), g.log_G(one))
    h = big + np.log(-np.expm1(np.minimum(small - big, -1e-300)))
    p, q = np.exp(g.log_g(one) - h), np.exp(g.log_g(two) - h)
    bend_p, bend_q = p * g.rho(one), q * g.rho(two)
    h_1, h_2 = q - p, q * to - p * v
    return np.stack(
        [
            h,
            h_1,
            h_2,
            bend_q - bend_p - h_1**2,
            bend_q * to - bend_p * v - h_1 * h_2,
            (bend_q * to + q) * to - (bend_p * v + p) * v - h_2**2,
        ]
    )


class _Here(NamedTuple):
    """The log-likelihood at the climbs' places, its slope, minus its second
    derivative, and the information with the part of each unit known. The
    coordinates are the logs of the weights over the first's, and each part's
    move of ``z`` and log of ``b``."""

    value: _Array
    slope: _Array
    minus: _Array
    known: _Array
    #: The units of each part
    units: _Array


def _at(terms: Terms, log_w: _Array, c: _Array, b: _Array) -> _Here:
    many, m = c.shape
    h, h_1, h_2, h_11, h_12, h_22 = _slopes(terms, c, b)
    e = log_w - logsumexp(log_w, axis=1, keepdims=True)
    joint = h + e[..., None]
    total = logsumexp(joint, axis=1)
    p = np.exp(joint - total[:, None])
    # (a row far from a narrow part has no share in it, and endless slopes)
    none = ~(p > 1e-100)
    p = np.where(none, 0.0, p)
    h_1, h_2, h_11, h_12, h_22 = (
        np.where(none, 0.0, v) for v in (h_1, h_2, h_11, h_12, h_22)
    )
    n, w = terms.units, np.exp(e)
    U = np.stack([np.ones_like(h_1), h_1, h_2], axis=1)
    # (climbs, which of the three for each part, rows)
    P = (p[:, None] * U).reshape(many, 3 * m, -1)
    slope = P @ n
    H = -(P * n) @ np.swapaxes(P, 1, 2)
    known = np.zeros((many, 3 * m, 3 * m))
    seen, at = np.maximum(n, 0.0), np.arange(m)
    bends = {(1, 1): h_11, (1, 2): h_12, (2, 1): h_12, (2, 2): h_22}
    for i in range(3):
        for j in range(3):
            own = U[:, i] * U[:, j]
            if (i, j) in bends:
                own = own + bends[i, j]
                # (in b itself the log of every chance curves down)
                flat = bends[i, j] - (h_2 if i == j == 2 else 0.0)
                known[:, i * m + at, j * m + at] = -(p * flat) @ seen
            H[:, i * m + at, j * m + at] += (p * own) @ n
    # The weights: those of the units with no window add up to 1
    slope[:, :m] -= terms.whole * w
    spread = -w[:, :, None] * w[:, None]
    spread[:, at, at] += w
    H[:, :m, :m] -= terms.whole * spread
    known[:, :m, :m] = np.sum(seen) * spread
    free = np.arange(1, 3 * m)
    return _Here(
        total @ n,
        slope[:, free],
        -H[:, free[:, None], free],
        known[:, free[:, None], free],
        p @ seen,
    )


# -- the climb ----------------------------------------------------------------


def _steps(here: _Here) -> tuple[_Array, _Array, _Array]:
    """The next step of each climb, the gain that Newton's method promises and
    the least curvature, on the scale of the information with the parts
    known."""
    size = here.known.shape[1]
    own = np.sqrt(np.einsum("bii->bi", here.known) + 1e-300)
    scaled = here.known / own[:, :, None] / own[:, None]
    scaled = _finite(scaled) + 1e-10 * np.eye(size)
    values, turn = np.linalg.eigh(scaled)
    root = turn / np.sqrt(np.maximum(values, 1e-10))[:, None]
    root = root / own[:, :, None]
    bent = _finite(np.swapaxes(root, 1, 2) @ here.minus @ root)
    curved, V = np.linalg.eigh(0.5 * (bent + np.swapaxes(bent, 1, 2)))
    to = root @ V
    along = _finite(np.einsum("bij,bi->bj", to, here.slope))
    gain = np.sum(along**2 / np.maximum(np.abs(curved), _CURVED), axis=1)
    # (at the end Newton's own steps, also where it is nearly level)
    last = (curved[:, 0] > _CURVED) & (gain < 1e-2)
    least = np.where(last, _CURVED, _LEVEL)[:, None]
    step = along / np.maximum(np.abs(curved), least)
    return np.einsum("bij,bj->bi", to, step), gain, curved[:, 0]


def _finite(v: _Array) -> _Array:
    return np.where(np.isfinite(v), v, 0.0)


def climb(
    terms: Terms, log_w: _Array, c: _Array, b: _Array, steps: int = _STEPS
) -> Ends:
    """Climb the log-likelihood from each start: a row of each array."""
    many, m = c.shape
    if not many:
        none = np.zeros(0)
        return Ends(log_w, c, b, none, none.astype(bool), none.astype(bool))
    groups = max(1, -(-many * m * terms.y.size * 6 // _AT_ONCE))
    parts = [
        _climb(terms, log_w[i], c[i], b[i], steps)
        for i in np.array_split(np.arange(many), min(groups, many))
    ]
    return Ends(*(np.concatenate(v) for v in zip(*parts)))


class _Place(NamedTuple):
    """Where climbs are."""

    log_w: _Array
    c: _Array
    b: _Array

    def of(self, at: Any) -> _Place:
        return _Place(*(v[at] for v in self))

    def moved(self, step: _Array, by: _Array) -> _Place:
        """``by`` times the ``step``: ``b`` at most halved or three times, and
        a share by ``e^2``, as much."""
        m = self.b.shape[1]
        move = step * by[:, None]
        e, one, two = move[:, : m - 1], move[:, m - 1 : -m], move[:, -m:]
        most = np.max(np.abs(np.column_stack([0.5 * e, two])), axis=1)
        cut = 1.0 / np.maximum(most, 1.0)[:, None]
        log_w = self.log_w.copy()
        log_w[:, 1:] += cut * e
        b = self.b * np.exp(cut * two)
        return _Place(log_w, self.c - cut * one / b, b)


def _climb(
    terms: Terms, log_w: _Array, c: _Array, b: _Array, steps: int
) -> Ends:
    many = len(c)
    log_w = log_w - log_w[:, :1]
    ends = Ends(
        np.array(log_w, dtype=float),
        np.array(c, dtype=float),
        np.array(b, dtype=float),
        np.full(many, -np.inf),
        np.zeros(many, dtype=bool),
        np.zeros(many, dtype=bool),
    )
    going = np.arange(many)
    with np.errstate(all="ignore"):
        place = _Place(*ends[:3])
        here = _at(terms, *place)
        step, gain, least = _steps(here)
        by = np.ones(many)
        for k in range(1, steps + 1):
            done = (gain < _LEFT) & (least > _CURVED)
            ends.peak[going[done]] = True
            lost = (
                ~np.isfinite(here.value)
                | (np.max(place.b, axis=1) * terms.gap > _ONTO_ONE)
                | (np.min(here.units, axis=1) < _LEAST_UNITS)
                | (by < 1e-9)
            )
            stay = ~(done | lost)
            if k % _JOIN == 0:
                stay[stay] = _first_of_each(place.of(stay), here.value[stay])
            for to, v in zip(ends, (*place, here.value)):
                to[going] = v
            going, by = going[stay], by[stay]
            if not going.size:
                break
            here = _Here(*(v[stay] for v in here))
            place = place.of(stay)
            step, gain, least = step[stay], gain[stay], least[stay]
            new = place.moved(step, by)
            there = _at(terms, *new)
            # (to rounding as good)
            better = there.value >= here.value - 1e-13 * np.abs(here.value)
            place = _Place(*(_either(better, *v) for v in zip(new, place)))
            here = _Here(*(_either(better, *v) for v in zip(there, here)))
            by = np.where(better, np.minimum(1.0, 4.0 * by), 0.25 * by)
            step, gain, least = _steps(here)
    ends.short[going] = True
    if np.any(ends.peak):
        ends.peak[ends.peak] = _determined(
            terms, *_Place(*ends[:3]).of(ends.peak)
        )
    return ends


def _either(which: _Array, one: _Array, other: _Array) -> _Array:
    return np.where(which.reshape(-1, *[1] * (one.ndim - 1)), one, other)


def _first_of_each(place: _Place, value: _Array) -> _Array:
    """Which of the climbs are not next to an earlier one: those go on."""
    near = np.round(np.column_stack([value, _signature(*place)]), 6)
    _, first = np.unique(near, axis=0, return_index=True)
    out = np.zeros(len(value), dtype=bool)
    out[first] = True
    return out


def _signature(log_w: _Array, c: _Array, b: _Array) -> _Array:
    """Numbers that are the same for the same mixture, on scales of 1: the
    logs of the shares and of the spreads, and the places in the widest."""
    size = np.min(b, axis=1, keepdims=True)
    log_w = log_w - logsumexp(log_w, axis=1, keepdims=True)
    return np.column_stack([log_w, np.log(b), c * size])


def _determined(terms: Terms, log_w: _Array, c: _Array, b: _Array) -> _Array:
    """Whether the data tell every number of the parts: the log-likelihood
    curves down in every direction by more than ``_TOLD`` of what it would for
    as many known ages. A part inside one range of ages has no such spread."""
    with np.errstate(all="ignore"):
        here = _at(terms, log_w, c, b)
        size = np.sqrt(here.units)
        size = np.column_stack([size[:, 1:], size, size])
        bent = here.minus / size[:, :, None] / size[:, None]
    fine = np.all(np.isfinite(bent), axis=(1, 2))
    out = np.zeros(len(c), dtype=bool)
    out[fine] = np.linalg.eigvalsh(bent[fine])[:, 0] > _TOLD
    return out


# -- the starts ---------------------------------------------------------------

#: The most cuts in blocks: for two parts, for three and for more
_CUTS = (40, 11, 8)
#: The lengths of the runs of failures, how many of each (the closest), and
#: the shares of the failures in a window
_LONG, _RUNS, _SHARES = (2, 3, 4, 5, 7, 10), 20_000, (2, 4, 8)
#: The most peaks with a part fewer that a part is added to
_FROM = 3
#: The most rounds of cutting one part in two and joining two others
_ROUNDS = 12


def _of_members(terms: Terms, members: _Array) -> tuple[_Array, _Array]:
    """``c`` and ``b`` of parts with the mean and the spread of their
    ``members``: the units that failed at each age, the ages last."""
    units = np.sum(members, axis=-1)
    c = members @ terms.ages / units
    apart = terms.ages - c[..., None]
    wide = np.sqrt(np.sum(members * apart**2, axis=-1) / units)
    return c, _MOMENTS[terms.law][1] / np.maximum(wide, 0.5 * terms.gap)


def _none(m: int) -> _Place:
    return _Place(*[np.empty((0, m))] * 3)


def _joined(starts: list[_Place], m: int) -> _Place:
    starts = [s for s in starts if len(s.c)]
    return _Place(*map(np.concatenate, zip(*starts))) if starts else _none(m)


def _cuts(terms: Terms, m: int) -> _Place:
    """The failures in their order in ``m`` blocks, each of two ages or
    more."""
    size = len(terms.ages)
    if size < 2 * m:
        return _none(m)
    so_far = np.cumsum(terms.failed)
    many = min(_CUTS[min(m, 4) - 2], size)
    at = np.searchsorted(so_far, np.linspace(0, so_far[-1], many + 2)[1:-1])
    at = np.unique(np.clip(at + 1, 2, size - 2))
    rows = []
    for cut in combinations(at, m - 1):
        if min(np.diff([0, *cut, size])) >= 2:
            which = np.searchsorted(cut, np.arange(size), side="right")
            rows.append(np.equal.outer(np.arange(m), which))
    if not rows:
        return _none(m)
    members = np.array(rows) * terms.failed
    c, b = _of_members(terms, members)
    share = np.log(np.sum(members, axis=-1)) - _let_be_seen(terms, c, b)
    return _Place(share, c, b)


def _let_be_seen(terms: Terms, c: _Array, b: _Array) -> _Array:
    """The log of the share of each part that the units' windows let be
    seen."""
    windows = terms.units < 0
    if not np.any(windows):
        return np.zeros_like(c)
    only = terms._replace(
        kind=terms.kind[windows],
        y=terms.y[windows],
        to=terms.to[windows],
        units=-terms.units[windows],
    )
    with np.errstate(all="ignore"):
        seen = terms.whole + np.exp(_slopes(only, c, b)[0]) @ only.units
    seen = np.nan_to_num(seen / (terms.whole + np.sum(only.units)))
    return np.log(np.clip(seen, 1e-3, 1.0))


def _windows(terms: Terms) -> _Array:
    """Runs of the failures in their order, as their first and last."""
    size = len(terms.ages)
    found = set()
    for share in _SHARES:
        long = -(-size // share)
        for first in np.linspace(0, size - long, 2 * share - 1).astype(int):
            found.add((int(first), int(first + long)))
    for long in _LONG:
        if long <= size:
            apart = terms.ages[long - 1 :] - terms.ages[: size - long + 1]
            close = np.argsort(apart, kind="stable")[: _RUNS // size + 5]
            found |= {(int(k), int(k) + long) for k in close}
    return np.array(sorted(f for f in found if f[1] - f[0] > 1))


def _with_one_more(terms: Terms, fewer: Ends) -> _Place:
    """Each of ``fewer``, with a window of the failures as one part more."""
    windows, at = _windows(terms), np.arange(len(terms.ages))
    inside = (at >= windows[:, :1]) & (at < windows[:, 1:])
    members = inside * terms.failed
    c, b = _of_members(terms, members)
    share = np.sum(members, axis=1) / np.sum(terms.failed)
    share = np.clip(share, 1e-3, 1 - 1e-3)
    new = np.log(share) - _let_be_seen(terms, c[None], b[None])[0]
    out = []
    for log_w, own_c, own_b in zip(*fewer[:3]):
        seen = _let_be_seen(terms, own_c[None], own_b[None])[0]
        others = log_w - logsumexp(log_w + seen)
        out.append(
            _Place(
                np.column_stack([np.log1p(-share)[:, None] + others, new]),
                np.column_stack([np.tile(own_c, (len(c), 1)), c]),
                np.column_stack([np.tile(own_b, (len(c), 1)), b]),
            )
        )
    return _joined(out, fewer.c.shape[1] + 1)


def _regrouped(peaks: Ends) -> _Place:
    """From each of ``peaks``: one part cut in two at its middle, and two
    others joined. (A part's ``1 / b`` stands for its spread.)"""
    m, rows = peaks.c.shape[1], []
    for log_w, c, b in zip(*peaks[:3]):
        w = np.exp(log_w - logsumexp(log_w))
        for i in range(m):
            rest = [j for j in range(m) if j != i]
            for pair in combinations(rest, 2):
                two = list(pair)
                stay = [j for j in rest if j not in two]
                both = float(np.sum(w[two]))
                middle = float(w[two] @ c[two]) / both
                over = w[two] @ (b[two] ** -2.0 + (c[two] - middle) ** 2)
                half = 1.0 / b[i]
                rows.append(
                    (
                        np.log([*w[stay], both, 0.5 * w[i], 0.5 * w[i]]),
                        [*c[stay], middle, c[i] - half, c[i] + half],
                        [*b[stay], np.sqrt(both / over), *[1.6 * b[i]] * 2],
                    )
                )
    return _Place(*map(np.array, zip(*rows))) if rows else _none(m)


# -- every peak ---------------------------------------------------------------

#: The middle of each law whose mean is not its middle
_MIDDLE = {
    "smallest": float(np.log(np.log(2.0))),
    "largest": -float(np.log(np.log(2.0))),
}


def _alone(terms: Terms, ends: "Ends | None", new: Ends) -> Ends:
    """The different peaks of ``ends`` and ``new``, the highest first, the
    parts of each in the order of their middles."""
    off = _MIDDLE.get(terms.law, 0.0) - _MOMENTS[terms.law][0]
    order = np.argsort(new.c + off / new.b, axis=1, kind="stable")
    log_w = new.log_w - logsumexp(new.log_w, axis=1, keepdims=True)
    parts = (np.take_along_axis(v, order, 1) for v in (log_w, *new[1:3]))
    new = Ends(*(v[new.peak] for v in (*parts, *new[3:])))
    if ends is not None:
        new = Ends(*map(np.concatenate, zip(ends, new)))
    place, kept = _signature(*new[:3]), np.zeros(0, dtype=int)
    for k in range(len(new.value)):
        near = np.abs(new.value[kept] - new.value[k]) < 1e-7
        near &= np.max(np.abs(place[kept] - place[k]), axis=1) < 1e-2
        if not np.any(near):
            kept = np.append(kept, k)
    kept = kept[np.argsort(-new.value[kept], kind="stable")]
    return Ends(*(v[kept] for v in new))


class Search(NamedTuple):
    """What a search found: the peaks, the highest first, how many climbs it
    made and how many of them had not ended."""

    peaks: Ends
    climbs: int
    short: int


def search(terms: Terms, m: int, own: "list[_Place] | None" = None) -> Search:
    """Every peak of a mixture of ``m`` parts that the climbs reach. ``own``
    are further places to climb from."""
    climbs = short = 0

    def go(starts: list[_Place], parts: int, found: "Ends | None") -> Ends:
        nonlocal climbs, short
        ends = climb(terms, *_joined(starts, parts))
        climbs += len(ends.value)
        short += int(np.sum(ends.short))
        return _alone(terms, found, ends)

    one = _Place(
        np.zeros((1, 1)), *_of_members(terms, terms.failed[None, None])
    )
    found = go([one], 1, None)
    for parts in range(2, m + 1):
        fewer = Ends(*(v[:_FROM] for v in found))
        if not len(fewer.value):
            # (truncated data can leave fewer parts without a peak)
            fewer = Ends(*one, *[np.zeros(1)] * 3)
        starts = [_cuts(terms, parts)]
        if fewer.c.shape[1] == parts - 1:
            starts.append(_with_one_more(terms, fewer))
        found = go(
            [*starts, *((own or []) if parts == m else [])], parts, None
        )
        told: set[bytes] = set()
        for _ in range(_ROUNDS if parts > 2 else 0):
            keys = [row.tobytes() for row in found.c]
            fresh = [k for k, key in enumerate(keys) if key not in told]
            if not fresh:
                break
            told |= set(keys)
            new = _regrouped(Ends(*(v[fresh] for v in found)))
            found = go([new], parts, found)
    return Search(found, climbs, short)


# -- to and from the parameters of a family -----------------------------------


def params_at(dist: Any, log_w: _Array, c: _Array, b: _Array) -> tuple:
    """The weights and the parameters, a row each part, of one mixture."""
    law, _, _, back = FAMILIES[family_of(dist)]
    a = _MOMENTS[law][0] - b * c
    w = np.exp(log_w - logsumexp(log_w))
    return w, np.array([back(*v) for v in zip(a, b)], dtype=float)


def place_of(dist: Any, w: Any, params: Any) -> "_Place | None":
    """One place to climb from, of the weights and the parameters; ``None``
    for a weight of 0 or parameters that are no member."""
    law, _, to, _ = FAMILIES[family_of(dist)]
    w = np.asarray(w, dtype=float)
    params = np.asarray(params, dtype=float)
    if not (np.all(w > 0) and np.all(np.isfinite(params))):
        return None
    a, b = np.array([to(*map(float, p)) for p in params]).T
    if not (np.all(b > 0) and np.all(np.isfinite([a, b]))):
        return None
    return _Place(np.log(w)[None], ((_MOMENTS[law][0] - a) / b)[None], b[None])
