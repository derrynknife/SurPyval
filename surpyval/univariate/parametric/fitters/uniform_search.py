r"""The best ends of a Uniform on rows of any kind in any windows
(``docs/proofs/uniform_any.rst``), and what no other pair of ends is above.

The pairs ``(a, b)`` with ``a <= alpha`` and ``b >= beta`` are cut into boxes.
In ``u = 1 / (b - a)``, ``v = -a / (b - a)`` a box is a convex figure with its
corners at the box's own: its sides are parts of straight lines. The
log-likelihood is there a sum of concave functions less a sum of concave
functions, so the ceiling of Theorem 7 is highest at a corner. Where ``b`` (or
``a``) has no end the corner is ``(0, 0)`` (or ``(0, 1)``), and Theorem 8 has
the units whose windows end there. Where neither has, these units are bounded
one by one and the others over the triangle with both corners. A range that is
all of its window in every law of a box, and one with nothing of its window in
some, adds at most 0 there and is left out.

A box whose ceiling is below the best value seen is dropped, and the others are
cut in two: first where the chance of some range changes its formula, as the
likelihood has a crease there, so that the best place of all, which mostly is
on such a crease, comes to lie at a corner of the boxes about it. There
Theorem 9 ends the search: where the log-likelihood is shown to be concave
over the least box that holds a box and the best pair, no pair in it is above
the tangent at that pair. The search stops at a limit of work with the
``gap`` that is left.
"""

from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt
from scipy.optimize import brentq

Array = npt.NDArray

#: How far above the answer anything may be, for it to be called the best
WITHIN = 1e-6
#: The most work, in boxes times rows
WORK = 100_000_000
#: The most boxes, whatever the rows
_BOXES = 60_000
#: How far out, in half the rows' length, boxes are cut
_AWAY = 1e12
#: For how many rounds boxes are cut that only tell whether there is a best law
_EXTRA = 40
#: The most places that a climb is begun from for the lower ones
_PLACES = 24
#: Boxes, and numbers, held at once
_AT_ONCE = 64
_NUMBERS = 200_000


class Place(NamedTuple):
    """A pair of ends that none beside it is above, and the log-likelihood
    there.

    A best place can be one that the laws only come near to (Theorem 5).
    ``limit_a`` is ``"far"`` where ``a`` goes to minus infinity, and
    ``"near"`` where it goes to the last age that every unit allows and some
    unit is known to have failed by that, the end of its window; ``limit_b``
    is the mirror image; both are empty for a law. ``flat`` is whether there
    are laws as good right beside it."""

    a: float
    b: float
    log_likelihood: float
    limit_a: str
    limit_b: str
    flat: bool


class Looked(NamedTuple):
    """The ``places`` seen, the highest first, and of those that are as good a
    law before a limit. ``gap``: no pair of ends, and no limit, is higher than
    the first by more; whether that is within what was asked (``ended``) and
    ``why`` not; and the ``work``, in boxes times rows, and the ``boxes``.
    Where it ended every place as good as the first is in ``places``. ``law``
    is whether the first is shown to be a law with no limit above it
    (``True``), or a limit that every law is below (``False``); ``None`` where
    neither is shown."""

    places: "tuple[Place, ...]"
    gap: float
    ended: bool
    why: str
    law: "bool | None"
    work: int
    boxes: int

    @property
    def best(self) -> Place:
        return self.places[0]


class _Rows(NamedTuple):
    """The rows: where each range starts and ends and its window opens and
    closes (a known age has the start and end at it), which are known ages,
    and the weights."""

    s: Array
    e: Array
    t: Array
    r: Array
    known: Array
    w: Array


def _lengths(low: Array, high: Array, a: Array, b: Array) -> Array:
    """What of the stretches lies between ``a`` and ``b`` (columns, that can
    be infinite where the stretch is not)."""
    return np.minimum(high, b) - np.maximum(low, a)


def _at_their_end(rows: _Rows, inside: Array, window: Array) -> Array:
    """Where a range is all that is left of its window, and that is nothing:
    the chance of it goes to 1 on the way there."""
    return ~rows.known & (inside == 0) & (window == 0)


def value(rows: _Rows, a: npt.ArrayLike, b: npt.ArrayLike) -> Array:
    """The log-likelihood at each pair of finite ends; where a range and its
    window both end where the law begins (or the mirror image), that of the
    laws that come near to it."""
    a, b = np.atleast_1d(a)[:, None], np.atleast_1d(b)[:, None]
    with np.errstate(all="ignore"):
        inside = np.where(rows.known, 1.0, _lengths(rows.s, rows.e, a, b))
        window = _lengths(rows.t, rows.r, a, b)
        none = _at_their_end(rows, inside, window)
        each = np.where(none, 1.0, inside / window)
        out = np.sum(rows.w * np.log(each), axis=1)
        bad = np.any(~none & ((inside <= 0) | (window <= 0)), axis=1)
    bad |= np.isnan(out) | (b <= a)[:, 0]
    return np.where(bad, -np.inf, out)


def _log(x: Array) -> Array:
    """The log, and minus infinity for 0 and less."""
    return np.where(x > 0, np.log(np.where(x > 0, x, 1.0)), -np.inf)


class _Tangents(NamedTuple):
    """For the box of each line, at a place ``c`` of it: what the tangents of
    Theorem 7 of the units ``of`` add up to anywhere is ``level + (d_c / d)
    (up b - down a + rest)`` with ``d = b - a``, ``d_c`` that at ``c``; and
    the weight of the units."""

    level: Array
    up: Array
    down: Array
    rest: Array
    d: Array
    weight: Array


def _tangents(rows: _Rows, of: Array, a: Array, b: Array) -> _Tangents:
    a, b = a[:, None], b[:, None]
    w = np.where(of, rows.w, 0.0)
    length = np.where(rows.known, 1.0, _lengths(rows.s, rows.e, a, b))
    each = np.where(w > 0, w / length, 0.0)
    ended, begun = rows.e < b, rows.s > a
    ranged = ~rows.known
    up = np.sum(np.where(ranged & ~ended, each, 0.0), axis=1)
    down = np.sum(np.where(ranged & ~begun, each, 0.0), axis=1)
    ends = np.where(ranged & ended, rows.e, 0.0)
    starts = np.where(ranged & begun, rows.s, 0.0)
    rest = np.sum(each * np.where(ranged, ends - starts, 1.0), axis=1)
    d = (b - a)[:, 0]
    total = np.sum(w, axis=1)
    level = np.sum(np.where(w > 0, w * _log(length), 0.0), axis=1)
    level = level - total * (1.0 + np.log(d))
    return _Tangents(level, up, down, rest, d, total)


def _at(rows: _Rows, of: Array, by: _Tangents, a: Array, b: Array) -> Array:
    """The ceiling's sum at the corner ``(a, b)`` of each box."""
    d = b - a
    window = _lengths(rows.t, rows.r, a[:, None], b[:, None])
    lost = np.sum(np.where(of, rows.w * _log(window), 0.0), axis=1)
    line = by.up * b - by.down * a + by.rest
    return by.level + by.d / d * line + by.weight * np.log(d) - lost


def _none_inside(at: Array, low: Array, high: Array) -> Array:
    """For each stretch whether none of ``at`` (rising) is inside it."""
    i = np.searchsorted(at, low, side="right")
    return i >= np.searchsorted(at, high, side="left")


def _ceilings(rows: _Rows, box: Array) -> Array:
    """A number for each box ``(a1, a2, b1, b2)``, a line, that no pair of
    ends in it has a higher log-likelihood than: the least of those that the
    theorems give for it, infinite for a box without an end that begins
    between the ends of the rows (the search has none).

    In a box an end beyond ``b2`` is as good as none, so Theorem 8 (a) serves
    wherever no range or window ends between ``b1`` and ``b2``. (It is only
    asked where the box is not small.)"""
    a1, a2, b1, b2 = box.T
    in_a, in_b = (
        np.unique(v[np.isfinite(v)])
        for v in (np.append(rows.s, rows.t), np.append(rows.e, rows.r))
    )
    no_first, no_last = np.isneginf(a1), np.isposinf(b2)
    after, before = _none_inside(in_b, b1, b2), _none_inside(in_a, a1, a2)
    far = no_first & no_last & after & before
    after &= ~no_first & (b2 - b1 > 0.05 * np.abs(b1))
    before &= ~no_last & (a2 - a1 > 0.05 * np.abs(a2))
    out = np.full(len(box), np.inf)
    turned = np.c_[-b2, -b1, -a2, -a1]
    for which, by in (
        (far, lambda i: _far(rows, a2[i], b1[i])),
        (after, lambda i: _open(rows, box[i])),
        (before, lambda i: _open(_turned(rows), turned[i])),
        (~(no_first | no_last), lambda i: _closed(rows, box[i])),
    ):
        some = np.flatnonzero(which)
        if len(some):
            out[some] = np.fmin(out[some], by(some))
    return out


def _beside(
    rows: _Rows, box: Array, best: "tuple[float, float, float]"
) -> Array:
    """A number for each box that no pair of ends in it has a higher
    log-likelihood than, by Theorem 9: on the least box that holds it and the
    ``best`` pair known, where the log-likelihood is shown to be concave there
    and that pair is at a corner; infinite elsewhere."""
    a0, b0, top = best
    a1, a2 = np.minimum(box[:, 0], a0), np.maximum(box[:, 1], a0)
    b1, b2 = np.minimum(box[:, 2], b0), np.maximum(box[:, 3], b0)
    out = np.full(len(box), np.inf)
    good = np.isfinite(a1) & np.isfinite(b2) & (a2 < b1)
    good &= ((a1 == a0) | (a2 == a0)) & ((b1 == b0) | (b2 == b0))
    some = np.flatnonzero(good)
    if not len(some):
        return out
    a1, a2, b1, b2 = (v[some, None] for v in (a1, a2, b1, b2))
    # Each window by one formula all over it
    single = ~((rows.r > b1) & (rows.r < b2) | (rows.t > a1) & (rows.t < a2))
    one = np.all(single, axis=1)

    def slope_and_value(low: Array, high: Array, known: Array) -> tuple:
        # (the formula at the best pair, seen from the box)
        ended = (high < b0) | ((high == b0) & (b2 > b0))
        begun = (low > a0) | ((low == a0) & (a1 < a0))
        first = np.where(ended, high, 0.0) - np.where(begun, low, 0.0)
        second = ended.astype(float) - begun
        corners = []
        for a in (a1, a2):
            for b in (b1, b2):
                v = np.where(ended, high, b) - np.where(begun, low, a)
                corners.append(np.where(known, 1.0, v) / (b - a))
        here = np.where(ended, high, b0) - np.where(begun, low, a0)
        here = np.where(known, 1.0, here) / (b0 - a0)
        return (
            np.where(known, 1.0, first),
            np.where(known, 0.0, second),
            here,
            corners,
        )

    no = np.zeros(len(rows.w), dtype=bool)
    n1, n2, n0, over = slope_and_value(rows.s, rows.e, rows.known)
    d1, d2, d0, under = slope_and_value(rows.t, rows.r, no)
    # Ranges by one formula all over it count for the curvature
    crease = (rows.e > b1) & (rows.e < b2) | (rows.s > a1) & (rows.s < a2)
    counts = rows.known | ~crease
    most, least = np.max(over, axis=0), np.min(under, axis=0)
    gain = rows.w / np.where(least > 0, least, np.nan) ** 2
    loss = np.where(counts, rows.w / most**2, 0.0)
    # (a unit that adds nothing at the best pair adds at most that elsewhere)
    counted = ~_at_their_end(rows, n0, d0)
    one |= np.all(~counted | single, axis=1)
    gain = np.where(counted, gain, 0.0)
    loss = np.where(counted, loss, 0.0)
    m11 = np.sum(gain * d1**2 - loss * n1**2, axis=1)
    m12 = np.sum(gain * d1 * d2 - loss * n1 * n2, axis=1)
    m22 = np.sum(gain * d2**2 - loss * n2**2, axis=1)
    size = np.sum(np.abs(gain) * d2**2 + loss * n2**2, axis=1) + 1.0
    concave = one & (m11 <= 0) & (m22 <= 1e-12 * size)
    concave &= m11 * m22 - m12**2 >= 0
    g1, g2 = (
        np.sum(np.where(counted, rows.w * (n / n0 - m / d0), 0.0), axis=1)
        for n, m in ((n1, d1), (n2, d2))
    )
    u0, v0 = 1.0 / (b0 - a0), -a0 / (b0 - a0)
    rise = np.full(len(some), -np.inf)
    for a in (a1[:, 0], a2[:, 0]):
        for b in (b1[:, 0], b2[:, 0]):
            u, v = 1.0 / (b - a), -a / (b - a)
            rise = np.maximum(rise, g1 * (u - u0) + g2 * (v - v0))
    out[some] = np.where(concave, top + rise, np.inf)
    return np.where(np.isnan(out), np.inf, out)


def _turned(rows: _Rows) -> _Rows:
    """The rows for minus the ages."""
    return rows._replace(s=-rows.e, e=-rows.s, t=-rows.r, r=-rows.t)


def _seen(rows: _Rows, box: Array) -> Array:
    """The rows but for ranges that add nothing: what of the range is in a law
    of the box is all that of its window is. And but for those of which
    nothing of the window is in the shortest law of the box: these add at most
    0, and are left out."""
    a1, a2, b1, b2 = (v[:, None] for v in box.T)
    same = (rows.s <= a1) | (rows.s == rows.t)
    same &= (rows.e >= b2) | (rows.e == rows.r)
    return rows.known | ~same & (_lengths(rows.t, rows.r, a2, b1) > 0)


def _closed(rows: _Rows, box: Array) -> Array:
    a1, a2, b1, b2 = box.T
    of = _seen(rows, box)
    by = _tangents(rows, of, 0.5 * (a1 + a2), 0.5 * (b1 + b2))
    corners = [_at(rows, of, by, a, b) for a in (a1, a2) for b in (b1, b2)]
    return np.max(corners, axis=0)


def _open(rows: _Rows, box: Array) -> Array:
    """The same for boxes in which no range or window ends at a ``b``, with an
    upper end or without (Theorem 8 (a)); those that end further on are taken
    as without an end, which is the same in the box.

    The units whose windows end have there one chance whatever ``b`` is, the
    same all along the line from ``(a, b1)`` to ``(0, 0)`` in ``(u, v)``. The
    ceiling of the others is on that line highest at one of its ends; so the
    two are added at each corner with ``b1``, and the highest of the first to
    the others' at ``(0, 0)``."""
    a1, a2, b1, b2 = box.T
    if np.min(b2) < np.inf and np.any(
        rows.r[np.isfinite(rows.r)] > np.min(b1)
    ):
        on = b2[:, None]
        rows = rows._replace(
            e=np.where(rows.e >= on, np.inf, rows.e),
            r=np.where(rows.r >= on, np.inf, rows.r),
        )
    mid = 0.5 * (a1 + a2)
    seen = _seen(rows, box)
    ended = seen & np.isfinite(rows.r)
    by = _tangents(rows, ended, mid, b1)
    first = [_at(rows, ended, by, a, b1) for a in (a1, a2)]
    others = seen & ~np.isfinite(rows.r)
    by = _tangents(rows, others, mid, 2.0 * b1 - mid)
    near = [_at(rows, others, by, a, b1) for a in (a1, a2)]
    # (at (0, 0) each window without an end is all of the law)
    at_0 = np.maximum(*first) + by.level + by.d * by.up
    top = np.maximum(first[0] + near[0], first[1] + near[1])
    return np.maximum(top, at_0)


def _far(rows: _Rows, a: Array, b: Array) -> Array:
    """The same for laws that begin before every end of the rows, at ``a`` or
    before, and end after them, at ``b`` or after."""
    late, shut = np.isfinite(rows.t), np.isfinite(rows.r)
    a, b = a[:, None], b[:, None]
    length = np.where(rows.known, 1.0, rows.e - rows.s)
    whole = np.isfinite(rows.s) & np.isfinite(rows.e) | rows.known
    both = np.where(late & shut, _log(length) - _log(rows.r - rows.t), 0.0)
    one = np.where(shut & ~late & whole, _log(length) - _log(rows.r - a), 0.0)
    one = one + np.where(
        late & ~shut & whole, _log(length) - _log(b - rows.t), 0.0
    )
    out = np.sum(rows.w * (both + one), axis=1)
    free = (~late & ~shut)[None, :]
    if not free.any():
        return out
    # Those without a window: concave in (u, v), over the triangle with the
    # corners (0, 0), (0, 1) and that of (a, b)
    found = float(np.sum(rows.w[(free & np.isneginf(rows.s))[0]]))
    running = float(np.sum(rows.w[(free & np.isposinf(rows.e))[0]]))
    share = (found + 1e-3) / (found + running + 2e-3)
    a, b = a[:, 0], b[:, 0]
    best = np.full(len(a), np.inf)
    for part in (1e-6, 0.03, 0.25, 0.7):
        # (a place with u a part of the most, and that share before the ages
        # where it can have it)
        u = part / (b - a)
        first = -np.clip(share, -a * u, 1.0 - b * u) / u
        last = first + 1.0 / u
        by = _tangents(rows, free, first, last)
        at_0 = by.level + by.d * by.up
        # (at (0, 1) every start that is an end of a row has the chance 1)
        begun = free & ~rows.known & (rows.s > first[:, None])
        each = np.where(
            free & ~rows.known,
            rows.w / _lengths(rows.s, rows.e, first[:, None], last[:, None]),
            0.0,
        )
        at_1 = by.level + by.d * np.sum(np.where(begun, 0.0, each), axis=1)
        top = np.maximum(np.maximum(at_0, at_1), _at(rows, free, by, a, b))
        best = np.fmin(best, top)
    return out + best


class _Domain(NamedTuple):
    """The scaled rows; the last ``a`` and the first ``b`` that every row
    allows; the first and the last of all their ends; and the places at which
    the chance of a range changes its formula, in ``a`` and in ``b``, with the
    weight there."""

    rows: _Rows
    alpha: float
    beta: float
    first: float
    last: float
    in_a: "tuple[Array, Array]"
    in_b: "tuple[Array, Array]"
    #: All the ends, rising
    ends: Array
    #: The windows' own, rising, and the root of the share of the units whose
    #: windows open at each or before, and close at each or after
    opens: "tuple[Array, Array]"
    closes: "tuple[Array, Array]"


def _creases(at: Array, w: Array, low: float, high: float) -> tuple:
    some = np.isfinite(at) & (at > low) & (at < high)
    where, which = np.unique(at[some], return_inverse=True)
    return where, np.bincount(np.ravel(which), w[some], len(where))


def _domain(rows: _Rows) -> _Domain:
    known = rows.known
    alpha = float(np.min(np.where(known, rows.s, rows.e)))
    beta = float(np.max(np.where(known, rows.e, rows.s)))
    ends = np.concatenate([rows.s, rows.e, rows.t, rows.r])
    ends = ends[np.isfinite(ends)]
    w = np.where(known, 0.0, rows.w)
    first, last = float(np.min(ends)), float(np.max(ends))
    # (those of a, the starts below alpha, and of b, the ends above beta)
    return _Domain(
        rows,
        alpha,
        beta,
        first,
        last,
        _creases(rows.s, w, -np.inf, alpha),
        _creases(rows.e, w, beta, np.inf),
        np.unique(ends),
        _shares(rows.t, rows.w),
        _shares(-rows.r, rows.w),
    )


def _shares(at: Array, w: Array) -> "tuple[Array, Array]":
    order = np.argsort(at)
    total = np.cumsum(w[order])
    return at[order], np.sqrt(np.append(0.0, total) / total[-1])


def _cut(
    low: float, high: float, creases: tuple, here: float, far: float
) -> float:
    """Where to cut a side of a box: at a crease, the one at the best place
    seen, ``here``, or the heaviest where there are few; else in the middle,
    by how far it is from the ages (these lie between -1 and 1) where one end
    is many times further out. ``far`` is how far a side without an end goes
    on in one step."""
    if np.isposinf(high):
        return low + far
    if np.isneginf(low):
        return high - far
    if low < here < high:
        # (the boxes about it then have it at a corner: Theorem 9)
        return here
    at, weight = creases
    i, j = np.searchsorted(at, (low, high), side="right")
    j = j - 1 if j > i and at[j - 1] >= high else j
    if j > i:
        if j - i <= 8:
            return float(at[i + int(np.argmax(weight[i:j]))])
    near, out = sorted((abs(low), abs(high)))
    if low * high > 0 and out > 16.0 * near:
        return float(np.copysign(np.sqrt(near * out), low))
    return 0.5 * (low + high)


def _long(short: float, far: float) -> float:
    """How long the side of a box is of which the ends are so ``far`` from the
    other end of the law; the rows are 2 long."""
    share = 1.0 if np.isinf(far) else (far - short) / far
    return share * min(1.0, 2.0 / max(short, 1e-300))


def _seen_by(shares: "tuple[Array, Array]", low: float, high: float) -> float:
    at, share = shares
    i = int(np.searchsorted(at, low, side="right"))
    return float(share[i]) if i >= np.searchsorted(at, high) else 1.0


def _halves(box: Array, data: _Domain, here: "tuple[float, float]") -> Array:
    """Each box in two, by the side that is longer beside ``b - a``."""
    out = []
    for a1, a2, b1, b2 in box:
        # (as they are in u and v: a side is long beside the way to the other
        # end, or to where the nearest window opens, and far beyond the ages
        # it is short)
        near_a = data.ends[np.searchsorted(data.ends, a2, side="left")]
        near_b = data.ends[np.searchsorted(data.ends, b1, side="right") - 1]
        wide_a = _long(near_b - a2, near_b - a1)
        wide_b = _long(b1 - near_a, b2 - near_a)
        # (and where no window opens on it an end is seen only by the units
        # whose windows did before)
        wide_a *= _seen_by(data.opens, a1, a2)
        wide_b *= _seen_by(data.closes, -b2, -b1)
        if wide_a >= wide_b and a2 > a1:
            far = max(data.last - a2, 1.0)
            m = _cut(a1, a2, data.in_a, here[0], far)
            if not a1 < m < a2:
                m = 0.5 * (a1 + a2)
            out += [(a1, m, b1, b2), (m, a2, b1, b2)]
        else:
            far = max(b1 - data.first, 1.0)
            m = _cut(b1, b2, data.in_b, here[1], far)
            if not b1 < m < b2:
                m = 0.5 * (b1 + b2)
            out += [(a1, a2, b1, m), (a1, a2, m, b2)]
    return np.array(out)


def _polished(
    data: _Domain, a: float, b: float, near: bool = False
) -> "tuple[float, float, float]":
    """The top by ``(a, b)``: each end in turn, the other held, over ever
    shorter stretches, with the creases there; from any place, or that which
    is ``near``."""
    rows = data.rows
    best = float(value(rows, a, b)[0])
    # (each end by its own way from the ages: one can be far out)
    size = [2.0 - a, 2.0 + b]
    wide = [0.25 * v for v in size]
    if near:
        wide = [0.06 * (data.alpha - a) + 1e-3, 0.06 * (b - data.beta) + 1e-3]
    most = 1e3 * _AWAY * max(data.last - data.first, 1.0)
    for _ in range(80):
        for side in (0, 1):
            here, long = (a, b)[side], wide[side]
            at = here + np.linspace(-1.0, 1.0, 9) * long
            crease = (data.in_a, data.in_b)[side][0]
            i, j = map(
                int, np.searchsorted(crease, (here - long, here + long))
            )
            if j - i > 16:
                k = int(np.searchsorted(crease, here))
                i, j = max(k - 8, 0), k + 8
            edge = data.alpha if side == 0 else data.beta
            out = float(np.clip(here * 20.0, -most, most))
            at = np.concatenate([at, crease[i:j], [] if near else [edge, out]])
            at = np.minimum(at, edge) if side == 0 else np.maximum(at, edge)
            v = value(rows, at if side == 0 else a, at if side == 1 else b)
            k = int(np.argmax(v))
            if v[k] > best:
                best = float(v[k])
                a, b = (float(at[k]), b) if side == 0 else (a, float(at[k]))
            else:
                wide[side] *= 0.3
        # (and both together, on the way to a limit)
        x, y = max(20.0 * a, -most), min(20.0 * b, most)
        far = a < data.first and b > data.last and max(-x, y) < most
        if far and not near:
            v = value(rows, x, y)
            if v[0] > best:
                a, b, best = x, y, float(v[0])
        size = [2.0 - a, 2.0 + b]
        if wide[0] < 1e-9 * size[0] and wide[1] < 1e-9 * size[1]:
            break
    return a, b, best


def search(
    s: Array,
    e: Array,
    t: Array,
    r: Array,
    known: Array,
    w: Array,
    within: float = WITHIN,
    most: float = WORK,
) -> Looked:
    """The best ends for rows that failed in ``(s, e]``, or at the ``known``
    age ``s = e``, each in the data as it failed in ``(t, r]``, weighted
    ``w``. ``alpha <= beta``, and ``<`` with a known age; and no
    known age may be both ``alpha`` and the end of its own window, or ``beta``
    and the start of it, as the log-likelihood then has no upper limit."""
    known = np.asarray(known, dtype=bool)
    s, e, t, r = (np.asarray(v, dtype=float) for v in (s, e, t, r))
    # On ages with alpha at -1 and beta at 1: a window can end far beyond
    alpha = float(np.min(np.where(known, s, e)))
    beta = float(np.max(np.where(known, e, s)))
    middle, size = 0.5 * alpha + 0.5 * beta, 0.5 * beta - 0.5 * alpha
    if alpha == beta:
        # (one age that every row allows: at 0, the next end at 2 or more)
        others = np.abs(np.concatenate([s, e, t, r]) - alpha)
        size = 0.5 * float(np.min(others[others > 0]))
    low, high = (-1.0, 1.0) if alpha < beta else (0.0, 0.0)
    s, e, t, r = (
        np.where(v == alpha, low, np.where(v == beta, high, scaled))
        for v, scaled in ((v, (v - middle) / size) for v in (s, e, t, r))
    )
    # (rows that are the same are one)
    each = np.column_stack([s, e, t, r, known])
    _, first, which = np.unique(
        each, axis=0, return_index=True, return_inverse=True
    )
    n = np.bincount(np.ravel(which), np.asarray(w, dtype=float))
    rows = _Rows(s[first], e[first], t[first], r[first], known[first] > 0, n)
    data = _domain(rows)
    # (the log-likelihood on the ages as given)
    density = -float(np.sum(n[rows.known])) * float(np.log(size))

    def on_the_ages(at: float) -> float:
        return {low: alpha, high: beta}.get(at, at * size + middle)

    with np.errstate(all="ignore"):
        found = _searched(data, within, most)
    places = tuple(
        one._replace(
            a=on_the_ages(one.a),
            b=on_the_ages(one.b),
            log_likelihood=one.log_likelihood + density,
        )
        for one in found.places
    )
    return found._replace(places=places)


def _place(
    data: _Domain, a: float, b: float, high: float, climbs: bool = False
) -> "Place | None":
    """The pair as a :class:`Place`; ``None`` where one beside it is higher,
    or, asked for with ``climbs``, one a little further on."""
    rows, d = data.rows, b - a
    level = high - 1e-14 * (10.0 * float(np.sum(rows.w)) + abs(high))

    def at(x: float, y: float) -> float:
        # (no further than every row allows)
        return float(value(rows, min(x, data.alpha), max(y, data.beta))[0])

    # (an end that is the last that every row allows, but for rounding, is
    # that: a step back to it is none to another law)
    near = 1e-6 * d
    x = data.alpha if abs(a - data.alpha) <= near else a
    y = data.beta if abs(b - data.beta) <= near else b
    if (x, y) != (a, b) and x < y and at(x, y) >= level:
        a, b, d = x, y, y - x
        high = max(high, at(a, b))
    # A law that is far longer yet, and one that is just past every row
    far_a = a < data.first and at(a - 16.0 * d, b) >= high - 1e-9
    far_b = b > data.last and at(a, b + 16.0 * d) >= high - 1e-9
    if a < data.first and b > data.last:
        # (both by the same share)
        both = at(16.0 * a, 16.0 * b) >= high - 1e-9
        far_a, far_b = far_a or both, far_b or both
    past_a = data.first - 1.0 if far_a else a
    past_b = data.last + 1.0 if far_b else b
    if (far_a or far_b) and at(past_a, past_b) >= level:
        far_a = far_b = False
    near_a, near_b = _meets(data)
    near_a, near_b = near_a and a == data.alpha, near_b and b == data.beta
    # (beside it, a little and a hundredth of the law's length away)
    beside: "list[float]" = []
    beyond: "list[float]" = []
    for sign in (1.0, -1.0):
        for x, y in ((1, 0), (0, 1), (1, 1), (1, -1)):
            for share, out in ((1e-6, beside), (1e-2, beyond)):
                step = sign * share * d
                to_a = min(a + x * step, data.alpha)
                to_b = max(b + y * step, data.beta)
                there = to_a != a or to_b != b
                out.append(at(to_a, to_b) if there else -np.inf)
    if max(beside) > high + 1e-9 * (1.0 + 1e-3 * abs(high)):
        return None
    if climbs and any(
        one >= level and two > high + 1e-9 for one, two in zip(beside, beyond)
    ):
        # (still on its way up)
        return None
    # (about one age that every row allows, each narrow law is as good as the
    # narrower ones with the same share before it)
    narrow = data.alpha == data.beta and a >= -2.0 and b <= 2.0
    return Place(
        a,
        b,
        high,
        "far" if far_a else "near" if near_a else "",
        "far" if far_b else "near" if near_b else "",
        not (far_a or far_b) and (narrow or max(beyond) >= level),
    )


def _places(
    data: _Domain,
    best: "tuple[float, float, float]",
    starts: "list[tuple[float, float]]",
) -> "tuple[Place, ...]":
    """The ``best`` place, and those that the ``starts`` lead to."""
    tops = [best]
    for a, b in starts:
        x, y, high = _polished(data, a, b, near=True)
        d = y - x
        if not any(
            abs(x - one[0]) <= 1e-4 * d and abs(y - one[1]) <= 1e-4 * d
            for one in tops
        ):
            tops.append((x, y, high))
    first = _place(data, *best) or Place(
        best[0], best[1], best[2], "", "", False
    )
    out = [_place(data, *one, True) for one in tops[1:]]
    others = [one for one in out if one is not None]
    # (of a flat stretch, or on the way to a limit, one is enough)
    kept = [first]
    for one in sorted(others, key=lambda one: -one.log_likelihood):
        if not any(_same(one, two) for two in kept):
            kept.append(one)
    top = first.log_likelihood
    level = top - 1e-12 * (float(np.sum(data.rows.w)) + abs(top))

    def key(one: Place) -> tuple:
        good = one.log_likelihood >= level
        limit = bool(one.limit_a or one.limit_b)
        return (-top, limit, -one.a) if good else (-one.log_likelihood, 0, 0)

    return tuple(sorted(kept, key=key))


def _same(one: Place, two: Place) -> bool:
    """Whether they are one place, on a flat stretch or on the way to one
    limit."""
    if (one.limit_a, one.limit_b) != (two.limit_a, two.limit_b):
        return False
    if "far" in (one.limit_a, one.limit_b):
        near_a = one.limit_a == "far" or abs(one.a - two.a) < 1e-3
        near_b = one.limit_b == "far" or abs(one.b - two.b) < 1e-3
        return near_a and near_b
    level = abs(one.log_likelihood - two.log_likelihood)
    alike = level <= 1e-9 * (1.0 + abs(one.log_likelihood))
    return alike and one.flat and two.flat


def _narrow(rows: _Rows, at: float) -> "tuple[Array, Array]":
    """The best of the laws about an age ``at`` that every row allows that are
    too narrow to hold another end: those with a share before it that the
    units known to have failed by it, and to have run past it, give."""
    by = float(np.sum(rows.w[(rows.e == at) & (rows.r > at)]))
    past = float(np.sum(rows.w[(rows.s == at) & (rows.t < at)]))
    share = by / (by + past) if by + past > 0 else 0.5
    return np.array([at - share]), np.array([at + 1.0 - share])


def _opens_only_running(data: _Domain) -> bool:
    """Whether, once ``b`` is past every end of the rows, each law is below
    the one with the same ``a`` and ``b`` further on: some unit still running
    has a window without an end, and ran past every ``a`` there can be.
    (Such a unit adds the log of ``(b - s) / (b - max(a, t))``. If another
    unit's window has no end, no limit with ``b`` far out is a best place.)"""
    rows = data.rows
    on = np.isinf(rows.e) & np.isinf(rows.r) & ~rows.known
    return bool(np.any(on & (rows.s > data.alpha)))


def _rises(rows: _Rows, box: Array, alpha: float) -> Array:
    """Whether in each box the log-likelihood rises with ``a`` all the way to
    ``alpha``, where some range and its window both end: every law is then
    below the limit with ``a`` there and its own ``b``. By a number that the
    slope is nowhere below; the ranges that end at ``alpha`` with their
    windows only rise."""
    a1, a2, b1, b2 = (v[:, None] for v in box.T)
    only = ~rows.known & (rows.e == alpha) & (rows.r == alpha)
    shortest = _lengths(rows.s, rows.e, a2, b1)
    longest = _lengths(rows.t, rows.r, a1, b2)
    loss = np.where(~rows.known & (rows.s < a2), rows.w / shortest, 0.0)
    gain = np.where(rows.t <= a1, rows.w / longest, 0.0)
    least = np.sum(np.where(only, 0.0, gain - loss), axis=1)
    return (box[:, 1] == alpha) & (least > 0)


def _mirrored(data: _Domain) -> _Domain:
    return _domain(_turned(data.rows))


def _tells(data: _Domain, place: "Place | None", box: Array) -> Array:
    """The boxes that have to be below the best ``place`` for
    :func:`_known`: about a law all that come to a limit; about a limit with
    one end far out those where that end is between the rows'; about one with
    an end at ``alpha`` or ``beta`` those where nothing else tells."""
    a1, a2, b1, b2 = box.T
    if place is None:
        return np.zeros(len(box), dtype=bool)
    ways = place.limit_a, place.limit_b
    if ways == ("", ""):
        near_a, near_b = _meets(data)
        out = np.isinf(a1) | np.isinf(b2)
        out |= near_a & (a2 == data.alpha) | near_b & (b1 == data.beta)
        return out
    if ways[0] == "near":
        return ~_rises(data.rows, box, data.alpha)
    if ways[1] == "near":
        turned = np.c_[-b2, -b1, -a2, -a1]
        return ~_rises(_turned(data.rows), turned, -data.beta)
    if ways == ("", "far"):
        return b1 < data.last
    if ways == ("far", ""):
        return a2 > data.first
    return np.zeros(len(box), dtype=bool)


def _known(data: _Domain, place: Place) -> "bool | None":
    ways = place.limit_a, place.limit_b
    if ways == ("", ""):
        return True
    if "near" in ways:
        return False
    if ways == ("", "far") and _opens_only_running(data):
        return False
    if ways == ("far", "") and _opens_only_running(_mirrored(data)):
        return False
    return None


def _meets(data: _Domain) -> "tuple[bool, bool]":
    """Whether some range and its window both end at ``alpha``; and both begin
    at ``beta``."""
    rows = data.rows
    at_a = (rows.e == rows.r) & (rows.e == data.alpha)
    at_b = (rows.s == rows.t) & (rows.s == data.beta)
    return (
        bool(np.any(~rows.known & at_a)),
        bool(np.any(~rows.known & at_b)),
    )


def _searched(data: _Domain, within: float, most: float) -> Looked:
    rows, A, B = data.rows, data.alpha, data.beta
    many = max(min(_AT_ONCE, _NUMBERS // len(rows.w)), 1)
    done = boxes = 0
    best = (np.nan, np.nan, -np.inf)

    def look(a: Array, b: Array) -> Array:
        nonlocal best
        v = np.concatenate(
            [
                value(rows, a[i : i + many], b[i : i + many])
                for i in range(0, len(a), many)
            ]
        )
        k = int(np.argmax(v))
        if v[k] > best[2]:
            best = float(a[k]), float(b[k]), float(v[k])
        return v

    # High places first: near the ends of the rows, and a grid out from there
    d, long = max(B - A, 1.0), max(data.last - data.first, 1.0)
    if A == B:
        look(*_narrow(rows, A))
    out = 2.0 ** np.arange(-12.0, 9.0)
    way = np.arange(10.0, np.log2(long) + 41.0, 3.0)
    out = d * np.concatenate([[0.0], out, 2.0**way])
    x, y = np.meshgrid(A - out, B + out)
    seen = look(x.ravel(), y.ravel()).reshape(x.shape)
    beside = np.pad(seen, 1, constant_values=-np.inf)
    top = np.all(
        [
            seen >= beside[1 + i : 1 + i + len(out), 1 + j : 1 + j + len(out)]
            for i in (-1, 0, 1)
            for j in (-1, 0, 1)
        ],
        axis=0,
    )
    order = np.argsort(-seen[top], kind="stable")[:_PLACES]
    starts = [*zip(x[top][order].tolist(), y[top][order].tolist())]
    asgood: "list[tuple[float, float]]" = []
    if np.isfinite(best[2]):
        best = _polished(data, *best[:2])
        # (and lower places with one of the best's ends)
        steps = d * np.append(0.0, 1.05 ** np.arange(-140.0, 141.0))
        lines = (A - steps, best[1] + 0 * steps), (
            best[0] + 0 * steps,
            B + steps,
        )
        for x, y in lines:
            seen = look(x, y)
            beside = np.pad(seen, 1, constant_values=-np.inf)
            top = (seen > beside[:-2]) & (seen >= beside[2:])
            order = np.argsort(-seen[top], kind="stable")[: _PLACES // 3]
            starts += zip(x[top][order].tolist(), y[top][order].tolist())
    # The four parts, by whether a and b are past every end of the rows
    sides_a = [(-np.inf, min(data.first, A)), (data.first, A)]
    sides_b = [(B, data.last), (max(data.last, B), np.inf)]
    if A == B:
        # (the laws with both ends within 1 of that age are no better than the
        # narrow ones, and are left out)
        sides_a = [(-np.inf, data.first), (data.first, -1.0), (-1.0, 0.0)]
        sides_b = [(0.0, 1.0), (1.0, data.last), (data.last, np.inf)]
        if data.first == 0:
            sides_a[0] = -np.inf, -1.0
        if data.last == 0:
            sides_b[2] = 1.0, np.inf
    box = np.array(
        [
            (*p, *q)
            for p in sides_a
            for q in sides_b
            if p[1] > p[0]
            and q[1] > q[0]
            and not (A == B and p[0] == -1 and q[1] == 1)
        ]
    )
    kept, high, why, extra = -np.inf, np.inf, "", 0
    seen_as = _place(data, *best) if np.isfinite(best[2]) else None
    rounding = 1e-12 * float(np.sum(rows.w))
    away = _AWAY * long
    dropped = [np.empty((0, 5))]

    def not_below(U: Array, box: Array) -> Array:
        """The boxes that keep the best place from being shown a law, or a
        limit that no law reaches."""
        out = ~(U < best[2] - rounding - 1e-12 * abs(best[2]))
        some = np.flatnonzero(out)
        for i in range(0, len(some), many):
            k = some[i : i + many]
            out[k] = _tells(data, seen_as, box[k])
        return out

    while len(box):
        if boxes + len(box) > _BOXES or done + len(box) * len(rows.w) > most:
            why = "that would have taken too much work"
            break
        U = np.concatenate(
            [
                _ceilings(rows, box[i : i + many])
                for i in range(0, len(box), many)
            ]
        )
        if not np.any(rows.known):
            # (every chance is at most 1)
            U = np.minimum(U, 0.0)
        boxes, done = boxes + len(box), done + len(box) * len(rows.w)
        a1, a2, b1, b2 = box.T
        near = np.where(np.isneginf(a1), a2, 0.5 * (a1 + a2))
        past = np.where(np.isposinf(b2), b1, 0.5 * (b1 + b2))
        before = best[2]
        look(near, past)
        look(a2, b1)
        if best[2] > before:
            best = max(_polished(data, *best[:2]), best, key=lambda v: v[2])
            seen_as = _place(data, *best)
        left = ~(U <= best[2] + within)
        some = np.flatnonzero(left)
        for i in range(0, len(some), many):
            # (the end game: beside the best pair)
            k = some[i : i + many]
            U[k] = np.minimum(U[k], _beside(rows, box[k], best))
        left = ~(U <= best[2] + within)
        high = min(high, max(float(np.max(U)), kept, best[2]))
        kept = max(kept, float(np.max(U[~left], initial=-np.inf)))
        # (a law is shown to exist, or none to, by boxes that are below the
        # best place itself: for some rounds more these are cut on)
        if not left.any():
            extra += 1
        if extra <= _EXTRA and len(box) <= _AT_ONCE * 8:
            left |= not_below(U, box)
        dropped.append(np.c_[box, U][~left])
        # (a place as good as the best can be in these alone)
        some = np.flatnonzero(~left & (U >= best[2] - 1e-9))
        asgood += [*zip(near[some].tolist(), past[some].tolist())]
        box = _halves(box[left], data, best[:2])
        if len(box) and max(-np.min(box[:, 1]), np.max(box[:, 2])) > away:
            why = "pairs as good are left however far the ends go"
            break
        if len(box) and np.any(
            (box[:, 1] - box[:, 0] < 1e-13) & (box[:, 3] - box[:, 2] < 1e-13)
        ):
            why = "rounding hides the rest"
            break
    gap = (high if why else max(kept, best[2])) - best[2]
    # (those beside the best place lead to it)
    a, b = best[:2]
    asgood = [
        (x, y)
        for x, y in asgood
        if max(abs(x - a), abs(y - b)) > 1e-3 * (b - a)
    ]
    asgood = asgood[:: len(asgood) // _PLACES + 1]
    places = _places(data, best, [*starts, *asgood])
    law = None
    if not why and seen_as is not None:
        # (all of them, by the place that is the best in the end)
        done_with = np.concatenate(dropped)
        if not not_below(done_with[:, 4], done_with[:, :4]).any():
            law = _known(data, seen_as)
    return Looked(places, float(gap), not why, why, law, done, boxes)


class Found(NamedTuple):
    """What is known of the best ends (:func:`solve`).

    ``peaks``: the separate best places that are laws, ``(a, b, the
    log-likelihood)``, the best first. ``limit``: the highest value seen that
    the laws only come near to, minus infinity where none was; ``toward``: in
    words what they tend to there, where that is as high as any law. Whether
    a best answer is proven to ``exists``: ``None`` where that is not known.
    ``level``: whether a whole stretch of answers is equally good. No law is
    above the first by more than the ``gap``; ``ended`` is whether that is as
    small as was asked, and ``why`` not. The ``theorems`` of
    ``docs/proofs/uniform_any.rst`` that this rests on, and the ``looks``, in
    boxes times rows."""

    peaks: "tuple[tuple[float, float, float], ...]"
    limit: float
    toward: str
    exists: "bool | None"
    level: bool
    gap: float
    ended: bool
    theorems: str
    looks: int
    why: str


_WIDE = "an ever wider Uniform, "


def _toward(place: Place) -> str:
    ways = place.limit_a, place.limit_b
    if ways == ("far", "far"):
        return _WIDE + "neither of whose ends has a limit"
    words = {
        ("far", 0): _WIDE + "whose a has no limit",
        ("far", 1): _WIDE + "whose b has no limit",
        ("near", 0): (
            f"a Uniform that begins at {place.a:.6g}, by which a unit is "
            "known to have failed as its window (`tr`) ends there"
        ),
        ("near", 1): (
            f"a Uniform that ends at {place.b:.6g}, at which a unit is known "
            "to have been alive as its window (`tl`) opens there"
        ),
    }
    return " and ".join(
        words[way, side] for side, way in enumerate(ways) if way
    )


def solve(rows: Any, budget: float = WORK) -> Found:
    """The best ends of a Uniform on ``rows``
    (:class:`._truncated_maximum.Rows`: each failed in ``(start, end]``, or at
    that age where ``exact``, and is in the data as it failed in ``(tl,
    tr]``), with work up to the ``budget``.

    Examples
    --------
    Failures at 3, 5 and 9, and a unit still running at 12:

    >>> import numpy as np
    >>> from surpyval.univariate.parametric.fitters._truncated_maximum import (
    ...     Rows,
    ... )
    >>> from surpyval.univariate.parametric.fitters.uniform_search import (
    ...     solve,
    ... )
    >>> x, no = np.array([3.0, 5, 9, 12]), np.full(4, np.inf)
    >>> failed = np.array([True, True, True, False])
    >>> end = np.where(failed, x, np.inf)
    >>> found = solve(Rows(x, end, -no, no, np.ones(4), failed))
    >>> found.exists, np.round(found.peaks[0], 6).tolist()
    (True, [3.0, 15.0, -8.841014])
    """
    s, e, t, r = (np.asarray(v, dtype=float) for v in rows[:4])
    n, known = np.asarray(rows.n, dtype=float), np.asarray(rows.exact) > 0
    if not len(s):
        raise ValueError("There are no rows that say anything of the ends.")
    alpha = float(np.min(np.where(known, s, e)))
    beta = float(np.max(np.where(known, e, s)))
    end = _without_a_search(s, e, t, r, known, alpha, beta)
    if end is not None:
        return end
    solved = _by_one_equation(s, e, t, r, known, n)
    if solved is not None:
        return solved
    looked = search(s, e, t, r, known, n, most=budget)
    first = looked.best
    laws = [one for one in looked.places if not (one.limit_a or one.limit_b)]
    limits = [one for one in looked.places if one.limit_a or one.limit_b]
    at_limit = bool(first.limit_a or first.limit_b)
    exists, by = looked.law, "Theorems 5, 7, 8 and 9"
    if exists is False:
        by = "Theorems 5, 7, 8, 9 and 10"
    if not np.any(np.isfinite(t)) and not np.any(np.isfinite(r)):
        by = "Theorems 3, 7, 8 and 9"
        exists = _exists_without_windows(s, e, known, n)
        if exists is False and alpha == beta:
            # (Theorem 3 (b): narrow laws, all as good)
            exists = None
        if exists is False:
            # (whatever was seen last on the way there)
            return Found(
                (),
                first.log_likelihood,
                _toward(first._replace(limit_a="far", limit_b="far")),
                False,
                False,
                looked.gap,
                looked.ended,
                "Theorem 3",
                looked.work,
                looked.why,
            )
    elif _failed_and_running(s, e, t, r, known) or _failed_and_running(
        -e, -s, -r, -t, known
    ):
        exists, by = True, "Theorems 4, 7, 8 and 9"
    return Found(
        tuple((one.a, one.b, one.log_likelihood) for one in laws),
        max((one.log_likelihood for one in limits), default=-np.inf),
        _toward(first) if at_limit else "",
        exists if not (exists and at_limit) else None,
        first.flat and not at_limit,
        looked.gap,
        looked.ended,
        by,
        looked.work,
        looked.why,
    )


def _failed_and_running(
    s: Array, e: Array, t: Array, r: Array, known: Array
) -> bool:
    """Whether the rows are failures and units still running with no window
    end, and some failure has none either (Theorem 4: there is a best
    answer)."""
    running = ~known & np.isposinf(e) & np.isposinf(r)
    return bool(np.all(known | running) and np.any(known & np.isposinf(r)))


def _by_one_equation(
    s: Array, e: Array, t: Array, r: Array, known: Array, n: Array
) -> "Found | None":
    """The best ends for failures and units still running, none of which
    entered after the first failure or has a window that ends, by Theorem 4,
    or for the mirror image: the first failure, and the one ``b`` at which the
    slope is 0, or the last failure; ``None`` for other rows."""
    if not np.any(known):
        return None
    if not _failed_and_running(s, e, t, r, known):
        found = None
        if _failed_and_running(-e, -s, -r, -t, known):
            found = _by_one_equation(-e, -s, -r, -t, known, n)
        if found is None:
            return None
        a, b, top = found.peaks[0]
        return found._replace(peaks=((-b, -a, top),))
    first, last = float(np.min(s[known])), float(np.max(s[known]))
    run = ~known & (s > first)
    if np.any(np.isfinite(r)) or np.any(t > first) or not run.any():
        return None
    failed, at, w = float(np.sum(n[known])), s[run], n[run]
    furthest = float(np.max(at))
    if not max(last, furthest) > first:
        return None

    # In z = b - (the last running age), with b - first = z + wide
    behind, wide = furthest - at, furthest - first

    def slope(z: float) -> float:
        # (each term less the 1 that it falls to)
        return float(np.sum(w * (at - first) / (z + behind))) - failed

    low = wide * float(np.sum(w[behind == 0])) / failed
    high = wide * float(np.sum(w)) / failed
    beyond = max(last - furthest, 0.0)
    if beyond > 0 and slope(beyond) <= 0:
        b = last
    else:
        low = max(low, beyond)
        z = low
        if slope(low) > 0 and high > low:
            top = high * (1.0 + 1e-9)
            z = brentq(slope, low, top, xtol=1e-300, rtol=1e-15)
        b = furthest + z
    d = b - first
    value = -float(np.sum(n)) * float(np.log(d))
    value += float(np.sum(n[~known & ~run])) * float(np.log(d))
    value += float(np.sum(w * np.log(b - at)))
    peak = first, float(b), value
    by = "Theorem 4"
    # (at the one root of an equation: b is off by its last digits, and the
    # log-likelihood by the square of that)
    return Found((peak,), -np.inf, "", True, False, 0.0, True, by, len(n), "")


def _exists_without_windows(
    s: Array, e: Array, known: Array, n: Array
) -> bool:
    """Theorem 3 (c) and (d)."""
    if np.any(known | np.isfinite(s) & np.isfinite(e)):
        return True
    found = np.isfinite(e)
    return bool(
        np.average(e[found], weights=n[found])
        > np.average(s[~found], weights=n[~found])
    )


def _without_a_search(
    s: Array,
    e: Array,
    t: Array,
    r: Array,
    known: Array,
    alpha: float,
    beta: float,
) -> "Found | None":
    """What is known where the rows all agree with one age, or a failure is
    at the very end of its own window."""
    if beta < alpha:
        # (either can be infinite: a unit still running alone)
        low, high = max(beta, -1e300), min(alpha, 1e300)
        if np.isinf(beta):
            low = high - 1.0
        elif np.isinf(alpha):
            high = low + 1.0
        peak = low, high, 0.0
        by = "Theorem 3 (a)"
        return Found((peak,), -np.inf, "", True, True, 0.0, True, by, 0, "")
    toward = ""
    if alpha == beta:
        if not np.any(known):
            return None
        toward = f"an ever narrower Uniform about {alpha:.6g}"
    elif np.any(known & (s == alpha) & (r == alpha)):
        toward = (
            f"a Uniform that begins ever nearer to {alpha:.6g}, a failure at "
            "the very end of its own window (`tr`)"
        )
    elif np.any(known & (s == beta) & (t == beta)):
        toward = (
            f"a Uniform that ends ever nearer to {beta:.6g}, a failure at "
            "the very start of its own window (`tl`)"
        )
    if not toward:
        return None
    return Found(
        (), np.inf, toward, False, False, np.inf, True, "Theorem 5", 0, ""
    )
