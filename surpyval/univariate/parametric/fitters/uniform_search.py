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

from typing import NamedTuple

import numpy as np
import numpy.typing as npt

Array = npt.NDArray

#: How far above the answer anything may be, for it to be called the best
WITHIN = 1e-6
#: The most work, in boxes times rows
WORK = 100_000_000
#: The most boxes, whatever the rows
_BOXES = 60_000
#: How far out, in half the rows' length, boxes are cut
_AWAY = 1e12
#: Boxes, and numbers, held at once
_AT_ONCE = 64
_NUMBERS = 200_000


class Found(NamedTuple):
    """The best ends seen and the log-likelihood there; ``gap``: no other pair
    is higher by more; whether that is within what was asked (``ended``) and
    ``why`` not; whether a law many times longer is as good within that
    (``endless``: the data then have no best finite ends that can be told
    from a limit); and the ``work``, in boxes times rows, and the
    ``boxes``."""

    a: float
    b: float
    log_likelihood: float
    gap: float
    ended: bool
    why: str
    endless: bool
    work: int
    boxes: int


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


def value(rows: _Rows, a: npt.ArrayLike, b: npt.ArrayLike) -> Array:
    """The log-likelihood at each pair of finite ends."""
    a, b = np.atleast_1d(a)[:, None], np.atleast_1d(b)[:, None]
    with np.errstate(all="ignore"):
        inside = np.where(rows.known, 1.0, _lengths(rows.s, rows.e, a, b))
        window = _lengths(rows.t, rows.r, a, b)
        out = np.sum(rows.w * np.log(inside / window), axis=1)
        bad = np.any((inside <= 0) | (window <= 0), axis=1)
    return np.where(bad | np.isnan(out), -np.inf, out)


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


def _ceilings(rows: _Rows, box: Array) -> Array:
    """A number for each box ``(a1, a2, b1, b2)``, a line, that no pair of
    ends in it has a higher log-likelihood than: the least of those that the
    theorems give for it, infinite for a box without an end that begins
    between the ends of the rows (the search has none)."""
    a1, a2, b1, b2 = box.T
    no_first, no_last = np.isneginf(a1), np.isposinf(b2)
    ends = np.concatenate([rows.s, rows.e, rows.t, rows.r])
    ends = ends[np.isfinite(ends)]
    after, before = b1 >= np.max(ends), a2 <= np.min(ends)
    far = no_first & no_last & after & before
    after, before = after & ~no_first, before & ~no_last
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
    one = ~((rows.r > b1) & (rows.r < b2) | (rows.t > a1) & (rows.t < a2))
    one = np.all(one, axis=1)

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
    m11 = np.sum(gain * d1**2 - loss * n1**2, axis=1)
    m12 = np.sum(gain * d1 * d2 - loss * n1 * n2, axis=1)
    m22 = np.sum(gain * d2**2 - loss * n2**2, axis=1)
    size = np.sum(np.abs(gain) * d2**2 + loss * n2**2, axis=1) + 1.0
    concave = one & (m11 <= 0) & (m22 <= 1e-12 * size)
    concave &= m11 * m22 - m12**2 >= 0
    g1 = np.sum(rows.w * (n1 / n0 - d1 / d0), axis=1)
    g2 = np.sum(rows.w * (n2 / n0 - d2 / d0), axis=1)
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
    """The same for boxes that begin past every end of the rows in ``b``, with
    an upper end or without (Theorem 8 (a)). The units whose windows end have
    there one chance whatever ``b`` is, the same all along the line from
    ``(a, b1)`` to ``(0, 0)`` in ``(u, v)``. The ceiling of the others is on
    that line highest at one of its ends; so the two are added at each corner
    with ``b1``, and the highest of the first to the others' at ``(0, 0)``."""
    a1, a2, b1, b2 = box.T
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
    #: The root of the share of the units whose windows have no first, or no
    #: last, age
    see_a: float
    see_b: float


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
        *(
            float(np.sqrt(np.sum(rows.w[np.isinf(v)]) / np.sum(rows.w)))
            for v in (rows.t, rows.r)
        ),
    )


def _cut(
    low: float, high: float, creases: tuple, here: float, far: float
) -> float:
    """Where to cut a side of a box: at a crease, the one at the best place
    seen, ``here``, or the heaviest where there are few; else in the middle.
    ``far`` is how far a side without an end goes on in one step."""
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
    return 0.5 * (low + high)


def _long(short: float, far: float) -> float:
    """How long the side of a box is of which the ends are so ``far`` from the
    other end of the law; the rows are 2 long."""
    share = 1.0 if np.isinf(far) else (far - short) / far
    return share * min(1.0, 2.0 / max(short, 1e-300))


def _halves(box: Array, data: _Domain, here: "tuple[float, float]") -> Array:
    """Each box in two, by the side that is longer beside ``b - a``."""
    out = []
    for a1, a2, b1, b2 in box:
        # (as they are in u and v: a side is long beside the way to the other
        # end, and far beyond the rows it is short)
        near_b, near_a = min(b1, data.last), max(a2, data.first)
        wide_a = _long(near_b - a2, near_b - a1)
        wide_b = _long(b1 - near_a, b2 - near_a)
        # (and past the rows an end is seen only by the units whose window has
        # none there)
        wide_a *= data.see_a if a2 <= data.first else 1.0
        wide_b *= data.see_b if b1 >= data.last else 1.0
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
    data: _Domain, a: float, b: float
) -> "tuple[float, float, float]":
    """The top by ``(a, b)``: each end in turn, the other held, over ever
    shorter stretches, with the creases there."""
    rows = data.rows
    best = float(value(rows, a, b)[0])
    wide = 0.25 * (b - a)
    for _ in range(60):
        before = best
        for side in (0, 1):
            here = (a, b)[side]
            steps = np.linspace(-1.0, 1.0, 9) * wide
            at = here + steps
            crease = (data.in_a, data.in_b)[side][0]
            i, j = np.searchsorted(crease, (here - wide, here + wide))
            if j - i > 16:
                near = np.searchsorted(crease, here)
                i, j = max(near - 8, 0), near + 8
            edge = data.alpha if side == 0 else data.beta
            at = np.concatenate([at, crease[i:j], [edge]])
            at = np.minimum(at, edge) if side == 0 else np.maximum(at, edge)
            v = value(rows, at if side == 0 else a, at if side == 1 else b)
            k = int(np.argmax(v))
            if v[k] > best:
                best = float(v[k])
                a, b = (float(at[k]), b) if side == 0 else (a, float(at[k]))
        if best <= before:
            wide *= 0.3
            if wide < 1e-9 * (b - a):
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
) -> Found:
    """The best ends for rows that failed in ``(s, e]``, or at the ``known``
    age ``s = e``, each in the data as it failed in ``(t, r]``, weighted
    ``w``. Some pair of ends has to be possible, ``alpha < beta`` there; and no
    known age may be both ``alpha`` and the end of its own window, or ``beta``
    and the start of it, as the log-likelihood then has no upper limit."""
    ends = np.concatenate([s, e, t, r])
    ends = ends[np.isfinite(ends)]
    middle = 0.5 * float(np.min(ends)) + 0.5 * float(np.max(ends))
    size = 0.5 * float(np.max(ends)) - 0.5 * float(np.min(ends))
    s, e, t, r = (
        (np.asarray(v, dtype=float) - middle) / size for v in (s, e, t, r)
    )
    # (rows that are the same are one)
    each = np.column_stack([s, e, t, r, known])
    _, first, which = np.unique(
        each, axis=0, return_index=True, return_inverse=True
    )
    n = np.bincount(np.ravel(which), np.asarray(w, dtype=float))
    known = np.asarray(known, dtype=bool)
    rows = _Rows(s[first], e[first], t[first], r[first], known[first], n)
    data = _domain(rows)
    density = -float(np.sum(n[rows.known])) * float(np.log(size))
    with np.errstate(all="ignore"):
        found = _searched(data, within, most)
    a, b = found.a * size + middle, found.b * size + middle
    return found._replace(
        a=a, b=b, log_likelihood=found.log_likelihood + density
    )


def _searched(data: _Domain, within: float, most: float) -> Found:
    rows, A, B = data.rows, data.alpha, data.beta
    many = max(min(_AT_ONCE, _NUMBERS // len(rows.w)), 1)
    done = boxes = 0
    best = (np.nan, np.nan, -np.inf)

    def look(a: Array, b: Array) -> None:
        nonlocal best
        for i in range(0, len(a), many):
            v = value(rows, a[i : i + many], b[i : i + many])
            k = int(np.argmax(v))
            if v[k] > best[2]:
                best = float(a[i + k]), float(b[i + k]), float(v[k])

    # High places first: near the ends of the rows, and a grid out from there
    d = B - A
    out = 2.0 ** np.concatenate([np.arange(-12.0, 9.0), [13, 20, 30, 40]])
    out = d * np.append(0.0, out)
    x, y = np.meshgrid(A - out, B + out)
    look(x.ravel(), y.ravel())
    if np.isfinite(best[2]):
        best = _polished(data, *best[:2])
    # The four parts, by whether a and b are past every end of the rows
    sides_a = [(-np.inf, min(data.first, A)), (data.first, A)]
    sides_b = [(B, data.last), (max(data.last, B), np.inf)]
    box = np.array(
        [
            (*p, *q)
            for p in sides_a
            for q in sides_b
            if p[1] > p[0] and q[1] > q[0]
        ]
    )
    kept, top, why = -np.inf, np.inf, ""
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
        boxes, done = boxes + len(box), done + len(box) * len(rows.w)
        a1, a2, b1, b2 = box.T
        near = np.where(np.isneginf(a1), a2, 0.5 * (a1 + a2))
        past = np.where(np.isposinf(b2), b1, 0.5 * (b1 + b2))
        before = best[2]
        look(near, past)
        look(a2, b1)
        if best[2] > before:
            best = max(_polished(data, *best[:2]), best, key=lambda v: v[2])
        left = ~(U <= best[2] + within)
        some = np.flatnonzero(left)
        for i in range(0, len(some), many):
            # (the end game: beside the best pair)
            k = some[i : i + many]
            U[k] = np.minimum(U[k], _beside(rows, box[k], best))
        left = ~(U <= best[2] + within)
        top = min(top, max(float(np.max(U)), kept, best[2]))
        kept = max(kept, float(np.max(U[~left], initial=-np.inf)))
        box = _halves(box[left], data, best[:2])
        if len(box) and max(-np.min(box[:, 1]), np.max(box[:, 2])) > _AWAY:
            why = "pairs as good are left however far the ends go"
            break
        if len(box) and np.any(
            (box[:, 1] - box[:, 0] < 1e-13) & (box[:, 3] - box[:, 2] < 1e-13)
        ):
            why = "rounding hides the rest"
            break
    gap = (top if why else max(kept, best[2])) - best[2]
    a, b, high = best
    # (whether it is as good with an end far further out)
    x = np.array([a - 16.0 * (b - a), a, a - 16.0 * (b - a)])
    y = np.array([b, b + 16.0 * (b - a), b + 16.0 * (b - a)])
    endless = bool(np.max(value(rows, x, y)) >= high - within)
    return Found(a, b, high, float(gap), not why, why, endless, done, boxes)
