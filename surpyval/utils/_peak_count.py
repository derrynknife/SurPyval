r"""How many peaks a log-likelihood has: every point of a region at which
its slope is zero, counted exactly (theorems 7 and 8 of
``docs/proofs/general_prover.rst``; not used by any fit).

The region is cut into boxes, as in :mod:`surpyval.utils.box_proof`. A box is
closed where some slope keeps its sign over it, so that it holds no such
point, or where every matrix in the range of the second derivatives over it
can be inverted, so that it holds one at most. Whether it holds one is settled
by an interval Newton step from its centre (Krawczyk's form). The signs of the
second derivative's eigenvalues at the point say what it is.

A point at which the second derivative cannot be inverted is in no box that
can be closed: then there is no count, and the answer says so.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt

from surpyval.utils.box_proof import _EPS, Terms, _rows, evaluate
from surpyval.utils.enclosures import Iv, trusted

Array = npt.NDArray

#: Above what a few roundings to 0 lose, in a middle or half of the range
_LEAST = 1e-322

#: How far a box is widened to look for a point next to its faces
_WIDER = 0.1


class Level(NamedTuple):
    """A point at which every slope is zero, proven to be there."""

    #: The ends of a box that holds it, and no other.
    lo: Array
    hi: Array
    #: In how many directions the log-likelihood curves up from it: none at a
    #: peak, all at a pit, and some at a saddle.
    up: int


class Count(NamedTuple):
    """What :func:`count_levels` found."""

    #: Whether ``points`` are all there are in the region.
    complete: bool
    points: "list[Level]"
    #: How many boxes were looked at.
    boxes: int

    @property
    def peaks(self) -> int:
        return sum(p.up == 0 for p in self.points)

    @property
    def balance(self) -> int:
        """The points with an even ``up`` less those with an odd one: 1
        where the log-likelihood falls away through every face of the
        region (two parameters: peaks and pits less saddles)."""
        return sum(1 - 2 * (p.up % 2) for p in self.points)


def _halves(x: Iv) -> Array:
    """The half widths of the ranges from their computed middles, rounded
    up: half of the least float is 0, which would make a range of it none."""
    return 0.5 * (x.hi - x.lo) + 4.0 * _EPS * x.size + _LEAST


def _step(
    terms: Terms, lo: Array, hi: Array
) -> "tuple[Array, Array, Array, Array]":
    """For each box: whether some slope keeps its sign; whether every second
    derivative in the range can be inverted; and the ends of the interval
    Newton step, which hold every zero of the slopes in the box."""
    n, d = lo.shape
    over = evaluate(terms, lo, hi, 2)
    c = np.clip(0.5 * lo + 0.5 * hi, lo, hi)
    r = np.maximum(hi - c, c - lo) * (1.0 + 4.0 * _EPS)
    at = evaluate(terms, c, c, 1).slope
    slope, bend = over.slope, over.bend
    assert slope is not None and bend is not None and at is not None
    smooth = np.all(np.isfinite(slope.size), axis=1)
    smooth &= np.isfinite(over.value.hi)
    signed = smooth & np.any((slope.lo > 0) | (slope.hi < 0), axis=1)
    known = smooth & np.all(np.isfinite(bend.size), axis=(1, 2))
    known &= np.all(np.isfinite(at.size), axis=1)
    near, far = np.full((n, d), -np.inf), np.full((n, d), np.inf)
    regular = np.zeros(n, dtype=bool)
    halves, around = _halves(bend), _halves(at)
    for k in np.flatnonzero(known & ~signed):
        middle, half = bend.mid[k], halves[k]
        try:
            Y = np.linalg.inv(middle)
        except np.linalg.LinAlgError:
            continue
        if not np.all(np.isfinite(Y)):
            continue
        # 1 - Y H for every H in the range, as large as it gets, with the
        # rounding of the products
        sizes = np.abs(Y) @ (np.abs(middle) + half)
        off = np.abs(np.eye(d) - Y @ middle) + np.abs(Y) @ half
        off = off + 64.0 * _EPS * (sizes + 1.0)
        reach = (off @ r[k]) * (1.0 + 64.0 * _EPS) + _LEAST
        # Less than 1 in the largest-row norm, in units of the half widths
        regular[k] = bool(np.all(reach < r[k] * (1.0 - 1e-9)))
        move = Y @ at.mid[k]
        wide = np.abs(Y) @ around[k] + _LEAST
        wide = wide + 64.0 * _EPS * (np.abs(Y) @ at.size[k])
        wide = wide + reach + 8.0 * _EPS * (np.abs(c[k]) + np.abs(move))
        near[k], far[k] = c[k] - move - wide, c[k] - move + wide
    return signed, regular, near, far


def _curving_up(bend: Iv) -> "int | None":
    """How many eigenvalues above 0 every matrix in the range has; ``None``
    where that is not the same for all, or not shown."""
    middle, half = bend.mid, _halves(bend)
    if not np.all(np.isfinite(bend.size)):
        return None
    V = np.linalg.eigh(middle)[1]
    sizes = np.abs(V).T @ (np.abs(middle) + half) @ np.abs(V)
    T = V.T @ middle @ V
    wide = np.abs(V).T @ half @ np.abs(V) + 128.0 * _EPS * sizes
    wide = wide + _LEAST
    diagonal = np.diag(T)
    others = np.sum(np.abs(T) + wide, axis=1) - np.abs(diagonal)
    if not np.all(np.abs(diagonal) > others * (1.0 + 1e-9)):
        return None
    # (V can be inverted, or V' H V could not be)
    return int(np.sum(diagonal > 0))


def _settle(terms: Terms, lo: Array, hi: Array) -> "Level | None":
    """The point of zero slope in a box that is known to hold exactly one,
    closed in on; ``None`` where its kind is not shown."""
    for _ in range(60):
        out = evaluate(terms, lo[None], hi[None], 2)
        assert out.bend is not None
        up = _curving_up(out.bend[0])
        _, _, near, far = _step(terms, lo[None], hi[None])
        tight_lo, tight_hi = np.maximum(lo, near[0]), np.minimum(hi, far[0])
        if up is not None and not np.any(
            tight_hi - tight_lo < 0.5 * (hi - lo)
        ):
            return Level(tight_lo, tight_hi, up)
        if np.any(tight_lo > tight_hi) or (
            np.array_equal(lo, tight_lo) and np.array_equal(hi, tight_hi)
        ):
            return None
        lo, hi = tight_lo, tight_hi
    return None


def count_levels(
    terms: Terms, lo: npt.ArrayLike, hi: npt.ArrayLike, boxes: int = 200_000
) -> Count:
    """Every point of the region ``[lo, hi]`` at which all slopes of the
    log-likelihood ``terms`` (``box_proof.Terms``) are zero.

    With ``complete`` these are all. If the slope is zero nowhere outside the
    region, by the model's own argument, ``peaks`` is then the number of
    peaks that the log-likelihood has inside its parameter space.

    Examples
    --------
    Two peaks and the saddle between them:

    >>> from surpyval.utils._peak_count import count_levels
    >>> def terms(p):
    ...     return -(p[0].square() - 1.0).square() - p[1].square()
    >>> found = count_levels(terms, [-2.0, -2.0], [2.1, 2.2])
    >>> found.complete, found.peaks, len(found.points), found.balance
    (True, 2, 3, 1)
    """
    first = np.atleast_1d(np.asarray(lo, dtype=float))
    last = np.atleast_1d(np.asarray(hi, dtype=float))
    if not (
        first.shape == last.shape
        and np.all(np.isfinite(first) & np.isfinite(last))
        and np.all(first < last)
    ):
        raise ValueError("the region needs finite ends, `lo` below `hi`")
    if not trusted():
        return Count(False, [], 0)
    at_once = max(4, min(512, 60_000 // max(_rows(terms, first), 1)))
    waiting: Any = [(first[None], last[None])]
    found: list[Level] = []
    looked = 0
    while waiting:
        a, b = waiting.pop()
        if a.shape[0] > at_once:
            waiting.append((a[:-at_once], b[:-at_once]))
            a, b = a[-at_once:], b[-at_once:]
        if looked >= boxes:
            return Count(False, found, looked)
        looked += a.shape[0]
        signed, regular, near, far = _step(terms, a, b)
        # (every zero in the box is in its Newton step)
        gone = signed | np.any((near > b) | (far < a), axis=1)
        left = ~gone
        for k in np.flatnonzero(left & regular):
            closed = _one_at_most(terms, a[k], b[k], first, last, found)
            if closed is None:
                return Count(False, found, looked)
            left[k] = not closed
            looked += 1
        a, b, near, far = a[left], b[left], near[left], far[left]
        if not a.shape[0]:
            continue
        a, b = np.maximum(a, near), np.minimum(b, far)
        i = np.argmax((b - a) / (last - first), axis=1)
        row = np.arange(a.shape[0])
        cut = 0.5 * a[row, i] + 0.5 * b[row, i]
        if np.any((cut <= a[row, i]) | (cut >= b[row, i])):
            return Count(False, found, looked)
        b1, a2 = b.copy(), a.copy()
        b1[row, i], a2[row, i] = cut, cut
        waiting.append((np.concatenate([a, a2]), np.concatenate([b1, b])))
    return Count(True, found, looked)


def _one_at_most(
    terms: Terms,
    a: Array,
    b: Array,
    first: Array,
    last: Array,
    found: "list[Level]",
) -> "bool | None":
    """Whether a box with at most one zero is closed: its zero is in
    ``found``, now or before, or it has none. ``None`` where a zero cannot be
    told from the region's edge or from another."""
    wide = _WIDER * (b - a)
    lo, hi = a - wide, b + wide
    _, regular, near, far = _step(terms, lo[None], hi[None])
    near, far = near[0], far[0]
    if not regular[0]:
        return False
    if np.any((near > b) | (far < a)):
        return True
    if not np.all((lo < near) & (far < hi)):
        return False
    # Exactly one in the wider box
    for other in found:
        if np.all((lo <= other.lo) & (other.hi <= hi)):
            return True
    level = _settle(terms, np.maximum(lo, near), np.minimum(hi, far))
    if level is None:
        return None
    if np.any((level.lo > last) | (level.hi < first)):
        return True
    if not np.all((first < level.lo) & (level.hi < last)):
        return None
    for other in found:
        if np.all((level.lo <= other.hi) & (other.lo <= level.hi)):
            # (the same point or not: this box cannot tell)
            return None
    found.append(level)
    return True
