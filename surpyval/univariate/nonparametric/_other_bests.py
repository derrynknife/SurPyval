r"""Whether a truncated Turnbull estimate is the only most likely curve.

The setting is that of ``_turnbull_npmle``. That a best curve exists does not
say that it is the only one. Two things are decided here, both from which rows
hold which pieces, in whole numbers; the proofs are in
``docs/proofs/nonparametric.rst``.

*There are others* (:func:`falls_apart`, Theorem 32). Rows and pieces that
decide nothing are left out one after another, as for the ceiling
(``_npmle_proof.simplify``): a row whose support is its window, and a piece
whose mass can be moved to another without a loss. If the pieces that remain
come in groups that no window left joins, the share of each group is free. Two
units, one found failed by 1 and one that was running at 1 and failed between
2 and 4, are the smallest case: nothing says how many fail by 1.

What is *not* reported is mass that is free within one interval: pieces that
the same rows hold, cut apart by the entry of a unit that says nothing else.
The masses of an estimate without truncation are free in the same way within
each innermost interval.

*There is no other* (:func:`only_one`, Theorems 5, 11 and 26), again but for
where in an interval the mass is.

Where neither is shown the counts can decide it (Theorem 26 (iii)). Then the
fit is looked at (:func:`at_the_best`).

What the likelihood depends on
------------------------------
Theorem 43 of the same page, in short. It is worked out there, and Lean has not
checked it.

*Windows that all run to the last piece.* Let :math:`u_k \ge 0` be the step of
the cumulative hazard in piece :math:`k`, so that :math:`e^{-u_k}` is the
curve's step: the share of those alive at its start that outlive it. Rows whose
support is their window are left out, and pieces that the same rows hold are
one. Let :math:`a^*` be the last start of a support and :math:`c_k` the units
known to have outlived :math:`k` inside their windows. A row whose support goes
on to :math:`a^*` adds no term of its own, and

.. math::
    \ell = \sum_{i : b_i < a^*} n_i f\Big(\sum_{k \in S_i} u_k\Big)
    - \sum_k c_k u_k, \qquad f(s) = \log(1 - e^{-s}).

So the likelihood depends on the curve through these products of its steps and
nothing else: one over the support of each row that ends before :math:`a^*`,
and one over all pieces, each step to the power :math:`c_k`. Let the rows of
the matrix :math:`M` be the supports, as zeros and ones, and the numbers
:math:`c_k`. Two curves with the same :math:`M u` are as likely, and as
:math:`f` is strictly concave, two *best* curves have the same :math:`M u`. So
with a best :math:`u` in hand the best ones are all the :math:`u + v` with
:math:`M v = 0` and no step below 0, and **there is another exactly when some**
:math:`v \ne 0` **has** :math:`M v = 0` **and** :math:`v_k \ge 0` **wherever**
:math:`u_k = 0`.

Such a :math:`v`, if there is one, can have entries -1, 0 and 1, from the
arrows of Theorem 26. That :math:`M v = 0` is then a sum of whole numbers, with
no rounding: the likelihood is the same all along :math:`v`, from any curve. So
where many are reported the only thing read off the fit is which steps are not
0. Where one is reported, so are the slopes that are below 0.

*Any other windows.* The log-likelihood is a sum over runs of pieces: each
support with its count, each window with its count taken away. Runs for which
the two cancel drop out. Masses :math:`q` that give every row the ratio
that :math:`p` gives it are as likely as :math:`p`, and so are those that give
every run that is left the same mass. Both are linear in :math:`q`, so that a
second curve is found by linear algebra, and its likelihood is worked out to
see that it is as high. The other way, the fit is the only curve of its height
near it where the log-likelihood curves down in every direction among the
pieces that have mass, or whose slope is 0. That says nothing of a peak
elsewhere. Where neither is seen, it is not settled.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import numpy.typing as npt

from surpyval.utils.linalg import finite_svd
from surpyval.utils.maximum_proof import PROVEN_WITHIN

from ._npmle_proof import (
    MOST_PIECES,
    Rows,
    Runs,
    _polish_few,
    blocks,
    carries_over,
    distinct,
    log_likelihood,
    prove,
    simplify,
)
from ._turnbull_npmle import EXISTS, NOT_UNIQUE, UNDETERMINED

#: The most work, rows times the square of the pieces, that a fit does to see
#: whether its curve is the only best one, and that is done when it is asked
MOST_AT_FIT, MOST_ASKED = 2e6, 2e9
#: The most rows times pieces that can have mass in a look at the fit of units
#: with windows closed on both sides (two matrices of so many numbers)
MOST_NEAR = 3e6
#: The least that the log-likelihood has to curve down in every direction, as a
#: share of the units, for the fit to be the only curve of its height near it.
#: (Where it is level, rounding leaves less than 1e-9.)
_BENT = 1e-7

_Mask = npt.NDArray[np.bool_]


def _joined_for_good(rows: Rows) -> bool:
    """A quick look that settles most data: whether rows that are never left
    out join all of the pieces, for data with a best curve. The piece of a
    failure at a known time has mass at it, so it is only ever left out for one
    alike. A row with such a piece in its window and not in its support holds
    those alike to it in the same way, and is never left out."""
    says = (rows.lo > rows.wl) | (rows.hi < rows.wh)
    fixed = np.zeros(rows.K, dtype=np.int64)
    fixed[rows.lo[says & (rows.lo == rows.hi)]] = 1
    before = np.concatenate([[0], np.cumsum(fixed)])
    in_window = before[rows.wh + 1] - before[rows.wl]
    stay = in_window > before[rows.hi + 1] - before[rows.lo]
    if not stay.any():
        return False
    # Every piece in the window of such a row, and any two neighbours among the
    # pieces that stay in one of these
    wl, wh = rows.wl[stay], rows.wh[stay]
    held = np.bincount(wl, minlength=rows.K + 1)
    held = held - np.bincount(wh + 1, minlength=rows.K + 1)
    if not np.all(np.cumsum(held)[: rows.K] > 0):
        return False
    first, last = before[wl], before[wh + 1] - 1
    pairs = np.bincount(first, minlength=before[-1] + 1)
    pairs = pairs - np.bincount(last, minlength=before[-1] + 1)
    return bool(np.all(np.cumsum(pairs)[: before[-1] - 1] > 0))


def _alike(S: npt.NDArray, W: npt.NDArray) -> npt.NDArray:
    """The number of the first piece that the same rows hold, for each."""
    keys = np.vstack([S, W]).T
    if not keys.shape[1]:
        return np.zeros(len(keys), dtype=np.int64)
    _, first, which = np.unique(
        keys, axis=0, return_index=True, return_inverse=True
    )
    return first[which.reshape(-1)]


def _can_move(S: npt.NDArray, W: npt.NDArray) -> _Mask:
    """At ``[a, b]``, whether the mass of piece ``a`` can be moved to ``b``:
    every support that holds ``a`` holds ``b``, and every window that holds
    ``b`` holds ``a``."""
    S, W = S.astype(float), W.astype(float)
    # (numbers of rows, exact in floating point)
    both, seen = S.T @ S, W.T @ W
    to = (both == np.diag(both)[:, None]) & (seen == np.diag(seen)[None, :])
    np.fill_diagonal(to, False)
    return to


def falls_apart(rows: Rows, most: float = MOST_AT_FIT) -> "bool | None":
    """Whether ``rows``, data with a best curve and on pieces that are each in
    some support, are shown to have others as likely (Theorem 32). ``False``
    says only that they are not shown to; ``None``, that it takes more than
    ``most`` to tell.

    Examples
    --------
    Three units failed between 2 and 4, of those running at 1, and four by 1,
    of those that failed by 3:

    >>> import numpy as np
    >>> from surpyval.univariate.nonparametric._npmle_proof import Rows
    >>> from surpyval.univariate.nonparametric._other_bests import (
    ...     falls_apart,
    ... )
    >>> lo, hi = np.array([1, 0]), np.array([2, 0])
    >>> wl, wh = np.array([1, 0]), np.array([2, 1])
    >>> falls_apart(Rows(lo, hi, wl, wh, np.array([3.0, 4.0]), 3))
    True
    """
    if _joined_for_good(rows):
        return False
    rows = distinct(rows)
    if float(len(rows.lo)) * rows.K**2 > most:
        return None
    return _by_the_steps(rows)


def _by_the_steps(rows: Rows) -> bool:
    """:func:`falls_apart`, leaving out rows and pieces one after another."""
    at = np.arange(rows.K)
    support = (rows.lo[:, None] <= at) & (at <= rows.hi[:, None])
    window = (rows.wl[:, None] <= at) & (at <= rows.wh[:, None])
    left = np.ones(rows.K, dtype=bool)
    says = np.ones(len(rows.lo), dtype=bool)
    # Which pieces the mass of each can be shared with, and whether some became
    # alike only when others had been left out
    share, late = np.eye(rows.K, dtype=bool), np.zeros(rows.K, dtype=bool)
    begun = False
    while True:
        some = np.flatnonzero(left)
        S, W = support[says][:, some], window[says][:, some]
        # (first, so that pieces cut apart within one interval are known)
        first = _alike(S, W)
        if len(np.unique(first)) < len(some):
            for k in np.unique(first):
                same = some[first == k]
                if len(same) > 1:
                    share[some[k]] |= share[same].any(axis=0)
                    late[some[k]] |= begun or bool(late[same].any())
            left = np.isin(at, some[np.unique(first)])
            continue
        now = np.any(S != W, axis=1)
        if not now.all():
            says[says] = now
            continue
        costs = ~S.any(axis=0) & W.any(axis=0)
        if costs.any():
            begun, left = True, np.isin(at, some[~costs])
            continue
        to, keep = _can_move(S, W), np.ones(len(some), dtype=bool)
        for a in range(len(some)):
            keep[a] = not np.any(to[a] & keep)
        if keep.all():
            break
        begun, left = True, np.isin(at, some[keep])
    some = np.flatnonzero(left)
    free = ~window[says][:, some].any(axis=0)
    joined = (window[says][:, some[:-1]] & window[says][:, some[1:]]).any(0)
    if joined.all() and not np.any(free & late[some]):
        return False
    return _all_have_some(support, says, some, free, share)


def _all_have_some(
    support: _Mask, says: _Mask, some: npt.NDArray, free: _Mask, share: _Mask
) -> bool:
    """Whether every row given has some mass at a best answer of the rows that
    are left, ``says``, on the pieces ``some``, with some in each piece that is
    ``free`` and in all that share its mass."""
    reached = (support.astype(float) @ share[some].T.astype(float)) > 0
    if not says.any():
        return bool(np.all(reached[:, free].any(axis=1)))
    # (the supports that are left, each wholly in the row's)
    of_left = support[says][:, some].astype(float)
    within = reached.astype(float) @ of_left.T == of_left.sum(axis=1)
    return bool(np.all(reached[:, free].any(axis=1) | within.any(axis=1)))


def _tied_to_the_end(rows: Rows, most: float) -> bool:
    """Theorem 26 with the arrows that are known from the data alone, for
    windows that all run to the last piece."""
    rows = distinct(rows)
    if float(len(rows.lo)) * rows.K**2 > most:
        return False
    at = np.arange(rows.K)
    S = (rows.lo[:, None] <= at) & (at <= rows.hi[:, None])
    W = rows.wl[:, None] <= at
    first = np.unique(_alike(S, W))
    if len(first) < rows.K:
        rows = distinct(rows.among(np.isin(at, first)))
        at = np.arange(rows.K)
    says = (rows.lo > rows.wl) | (rows.hi < rows.wh)
    last = int(rows.lo.max())
    S = ((rows.lo[:, None] <= at) & (at <= rows.hi[:, None]))[says]
    W = (rows.wl[says, None] <= at)[:]
    # The pieces with D < 0 at every best curve: in a window and no support,
    # or worth less than another
    lower = W.any(axis=0) & ~S.any(axis=0)
    to = _can_move(S, W)
    more = S.sum(axis=0)[None, :] > S.sum(axis=0)[:, None]
    lower |= np.any(to & more, axis=1)
    # The ends 0 .. last, joined
    group = np.arange(last + 1)

    def root(k: int) -> int:
        while group[k] != k:
            group[k] = group[group[k]]
            k = int(group[k])
        return k

    for k in np.flatnonzero(lower[:last]):
        group[root(int(k))] = root(int(k) + 1)
    ends = rows.hi < last
    for a, b in zip(rows.lo[ends], rows.hi[ends] + 1):
        group[root(int(a))] = root(int(b))
    return len({root(k) for k in range(last + 1)}) == 1


def only_one(rows: Rows, most: float = MOST_ASKED) -> bool:
    """Whether ``rows``, data with a best curve and on pieces that are each in
    some support, are shown to have no other, but for where in an interval the
    mass is.

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval.univariate.nonparametric._npmle_proof import Rows
    >>> from surpyval.univariate.nonparametric._other_bests import only_one
    >>> at, first, last = np.arange(3), np.zeros(3, int), np.full(3, 2)
    >>> only_one(Rows(at, at, first, last, np.ones(3), 3))
    True
    """
    last = rows.K - 1
    if np.all(rows.wl == 0) and np.all(rows.wh == last):
        return True
    if np.all(rows.lo == rows.hi):
        return len(blocks(rows).start) == 1
    if np.all(rows.wh == last):
        return _tied_to_the_end(rows, most)
    if np.all(rows.wl == 0):
        lo, hi, wl, wh, n, K = rows
        return _tied_to_the_end(
            Rows(last - hi, last - lo, last - wh, last - wl, n, K), most
        )
    return False


def on_held_pieces(
    lo: npt.NDArray,
    hi: npt.NDArray,
    wl: npt.NDArray,
    wh: npt.NDArray,
    n: npt.NDArray,
    K: int,
) -> Rows:
    """The rows with a count, on the pieces that are in some support."""
    rows = Rows(lo, hi, wl, wh, np.asarray(n, dtype=float), K)
    if not np.all(rows.n > 0):
        rows = rows.take(rows.n > 0)
    return rows.among(Runs(rows.lo, rows.hi, K).cover(rows.n) > 0)


#: A slope counts as 0 down to this share of the units, as in
#: ``_npmle_proof.stationary``, and a piece as one without mass up to this
#: share of those alive at its start. (So curves that differ by less are one.)
_LEVEL, _BARE = 1e-6, 1e-4


class Ridge(NamedTuple):
    """What :func:`at_the_best` found."""

    #: ``"exists"`` (no other curve near the fit's is as likely), ``"not
    #: unique"`` or ``"undetermined"``
    verdict: str
    #: Why it is not settled: the fit ``"stopped"`` short of the maximum; it
    #: is one of ``"many"``, and whether another curve is more likely is not
    #: known; or the likelihood is next to ``"level"`` and no other curve was
    #: found; or the sample is of a ``"size"`` that takes too much work
    reason: str = ""
    #: The pieces, among those given, at whose start the survival is free
    free: tuple[int, ...] = ()
    #: Whether no other curve at all is as likely, near the fit's or not
    alone: bool = False


_ONE = Ridge(EXISTS, alone=True)


def at_the_best(rows: Rows, p: npt.NDArray) -> Ridge:
    """Whether another curve is as likely as the best one of truncated
    ``rows``, near which the masses ``p`` are: for data whose likelihood has a
    maximum and for which :func:`falls_apart` shows nothing.

    Examples
    --------
    One unit found failed by the end of the second piece, one last seen
    running at the end of the first, and one first watched there and still
    running at the end of the second. The chance of the three is
    ``(1 - S(2)) S(1) S(2) / S(1)``: ``S(1)`` is free.

    >>> import numpy as np
    >>> from surpyval.univariate.nonparametric._npmle_proof import Rows
    >>> from surpyval.univariate.nonparametric._other_bests import (
    ...     at_the_best,
    ... )
    >>> lo, hi = np.array([0, 1, 2]), np.array([1, 2, 2])
    >>> wl, wh = np.array([0, 0, 1]), np.array([2, 2, 2])
    >>> p = np.array([0.25, 0.25, 0.5])
    >>> at_the_best(Rows(lo, hi, wl, wh, np.ones(3), 3), p)
    Ridge(verdict='not unique', reason='', free=(1,), alone=False)
    >>> twice = np.array([1.0, 2.0, 1.0])
    >>> at_the_best(Rows(lo, hi, wl, wh, twice, 3), p).verdict
    'exists'
    """
    found = _merged(rows, p)
    if found is None:
        return _ONE
    rows, p, first = found
    b = blocks(rows)
    if len(b.start) > 1:
        # (the share of each group is free: no window joins two)
        return Ridge(NOT_UNIQUE, "", tuple(first[b.start[1:]].tolist()))
    if b.left[0]:
        ridge = _by_the_products(rows, p)
    elif b.right[0]:
        # (the mirror image: the start of a piece is the end of the one
        # before it)
        lo, hi, wl, wh, n, K = rows
        back = K - 1
        ridge = _by_the_products(
            Rows(back - hi, back - lo, back - wh, back - wl, n, K), p[::-1]
        )
        ridge = ridge._replace(free=tuple(K - k for k in ridge.free[::-1]))
    elif b.exact[0]:
        # Theorem 11: one group
        return _ONE
    else:
        ridge = _by_what_is_left(rows, p)
        if ridge.verdict != NOT_UNIQUE:
            ridge = _by_the_ratios(rows, p)
    return ridge._replace(free=tuple(int(first[k]) for k in ridge.free))


def _by_what_is_left(rows: Rows, p: npt.NDArray) -> Ridge:
    """Whether the best curves are seen to be many on the rows and pieces that
    :func:`~._npmle_proof.simplify` leaves, if their windows are open on one
    side: each of those is one of the whole (Theorem 12 (iii)). That there is
    one of them says nothing of the whole."""
    less, pieces = simplify(rows)
    if not len(less.lo) or not carries_over(rows, less, pieces):
        return Ridge(UNDETERMINED, "level")
    b = blocks(less)
    if len(b.start) > 1 or not (b.left[0] or b.right[0]):
        return Ridge(UNDETERMINED, "level")
    ridge = at_the_best(less, np.maximum(p[pieces], 1e-9 * p.sum()))
    return ridge._replace(free=tuple(int(pieces[k]) for k in ridge.free))


def _merged(
    rows: Rows, p: npt.NDArray
) -> "tuple[Rows, npt.NDArray, npt.NDArray] | None":
    """The ``rows`` that say something, those alike as one, on the pieces in
    their supports, neighbours that the same rows hold as one, with the masses
    ``p`` of these and the first of the pieces given in each. ``None`` where
    one piece is left, or none."""
    says = (rows.lo > rows.wl) | (rows.hi < rows.wh)
    rows = distinct(rows.take(says & (rows.n > 0)))
    if not len(rows.lo):
        return None
    held = Runs(rows.lo, rows.hi, rows.K).cover(rows.n) > 0
    pieces, rows = np.flatnonzero(held), rows.among(held)
    new = np.zeros(rows.K + 1, dtype=bool)
    new[0] = True
    for at in (rows.lo, rows.hi + 1, rows.wl, rows.wh + 1):
        new[at] = True
    starts = np.flatnonzero(new[: rows.K])
    if len(starts) < 2:
        return None
    return (
        distinct(rows.among(new[: rows.K])),
        np.add.reduceat(p[pieces], starts),
        pieces[starts],
    )


def _by_the_products(rows: Rows, p: npt.NDArray) -> Ridge:
    """:func:`at_the_best` for windows that all run to the last piece
    (Theorem 43 (a) to (c))."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    last = int(rows.lo.max())
    ended = rows.hi < last
    c = Runs(rows.wl, rows.lo - 1, rows.K).cover(rows.n)[:last]
    lo, hi, n = rows.lo[ended], rows.hi[ended], rows.n[ended]
    only = np.zeros(last, dtype=bool)
    only[lo[lo == hi]] = True
    # (every piece with something to gain is a failure's own: Kaplan-Meier's
    # case, and the quick way out)
    if last == 0 or (np.all(lo == hi) and np.all(only | (c > 0))):
        return _ONE
    units = float(rows.n.sum())
    p = np.maximum(p, 1e-9 * p.sum() / rows.K)
    with np.errstate(all="ignore"):
        p = _polish_few(rows, p)
        after = np.cumsum(p[::-1])[::-1]
        share = p[:last] / after[:last]
        u = np.log(after[:last] / after[1 : last + 1])
        ends = Runs(lo, hi, last)
        slope = ends.cover(n / np.expm1(ends.sums(u))) - c
        short = max(float(slope.max()), float((np.abs(slope) * share).max()))
    if not short <= 0.1 * _LEVEL * units:
        return Ridge(UNDETERMINED, "stopped")
    # The arrows of Theorem 26 between the ends of the pieces
    k = np.arange(last)
    tied = slope < -_LEVEL * units
    up = tied | (share <= _BARE)
    a = np.concatenate([lo, hi + 1, k[up], k[tied] + 1])
    b = np.concatenate([hi + 1, lo, k[up] + 1, k[tied]])
    arrows = coo_matrix((np.ones(len(a)), (a, b)), shape=(last + 1, last + 1))
    many, group = connected_components(arrows, connection="strong")
    if many == 1:
        return _ONE
    # A group that no arrow leaves: 1 there and 0 elsewhere does not fall along
    # any. Its steps are v, for which the supports' products do not change
    leaves = np.zeros(many, dtype=bool)
    leaves[group[a[group[a] != group[b]]]] = True
    for g in np.flatnonzero(~leaves):
        v = np.diff((group == g).astype(float))
        # (whole numbers; the allowance is for weights)
        if abs(float(c @ v)) <= 1e-9 * float(c @ np.abs(v)):
            free = np.flatnonzero(group != group[0])
            return Ridge(NOT_UNIQUE, "", tuple(free.tolist()))
    return Ridge(UNDETERMINED, "level")


def _by_the_ratios(whole: Rows, p: npt.NDArray) -> Ridge:
    """:func:`at_the_best` for windows closed on both sides, with censored
    rows (Theorem 43 (d) and (e))."""
    units, full = float(whole.n.sum()), p / p.sum()
    # The pieces that can have mass at the peak, for narrow matrices: for a
    # large sample the hills of the masses. Those that turn out to be wanted
    # come in, the steepest of their neighbourhood first
    slope = _slope(whole, full)
    use = (full > 1e-9) | (slope > -1e-3 * units)
    if float(len(whole.lo)) * use.sum() > MOST_NEAR:
        use = _tops(full) & (full > 1e-2 / units)
    for _ in range(10):
        near = np.flatnonzero(use)
        rows = whole.among(use)
        if float(len(rows.lo)) * rows.K > MOST_NEAR:
            return Ridge(UNDETERMINED, "size")
        at = np.arange(rows.K)
        S = (rows.lo[:, None] <= at) & (at <= rows.hi[:, None])
        W = (rows.wl[:, None] <= at) & (at <= rows.wh[:, None])
        if not S.any(axis=1).all():
            return Ridge(UNDETERMINED, "size")
        S, W = S.astype(float), W.astype(float)
        mass = _uphill(S, W, rows.n, full[near] / full[near].sum())
        full = np.zeros(whole.K)
        full[near] = mass
        slope = _slope(whole, full)
        wanted = (slope > 1e-3 * _LEVEL * units) & ~use
        if not wanted.any():
            break
        use = use | (wanted & _tops(slope))
    answer = prove(*whole[:5], full)
    full = answer.p / answer.p.sum()
    slope = _slope(whole, full)
    short = max(float(slope.max()), float((np.abs(slope) * full).max()))
    if not short <= _LEVEL * units:
        return Ridge(UNDETERMINED, "stopped")
    p = full[near]
    s, w = S @ p, W @ p
    has = np.flatnonzero((p > _BARE) | (slope[near] >= -_LEVEL * units))
    # (pieces that the same rows hold are one)
    some = has[np.unique(_alike(S[:, has], W[:, has]))]
    size = np.maximum(p[some], 1.0 / rows.K)
    A, B = S[:, some] * size / s[:, None], W[:, some] * size / w[:, None]
    root = np.sqrt(rows.n)[:, None]
    along = p[some] / size
    along /= np.sqrt(along @ along)
    bend = (root * A).T @ (root * A) - (root * B).T @ (root * B)
    # (level in the direction of a common factor)
    bend += units * np.outer(along, along)
    if np.linalg.eigvalsh(bend)[0] > _BENT * units:
        return Ridge(EXISTS)
    for same in (A - B, _runs_left(rows, some) * size):
        other = _another(same, along, p[some] > _BARE)
        if other is None:
            continue
        q = full.copy()
        q[near[some]] += other * size
        free = np.flatnonzero(
            np.abs(np.cumsum(q / q.sum() - full))[:-1] > 0.01 * _BARE
        )
        if len(free) and _as_likely(whole, full, q):
            ends = tuple((free + 1).tolist())
            if answer.gap is not None and answer.gap <= PROVEN_WITHIN:
                return Ridge(NOT_UNIQUE, "", ends)
            return Ridge(UNDETERMINED, "many", ends)
    return Ridge(UNDETERMINED, "level")


def _tops(height: npt.NDArray) -> _Mask:
    """Which are no lower than the ones beside them."""
    wall = np.array([-np.inf])
    before = np.concatenate([wall, height[:-1]])
    return (height >= before) & (height >= np.concatenate([height[1:], wall]))


def _slope(rows: Rows, p: npt.NDArray) -> npt.NDArray:
    """The slope of the log-likelihood in the mass of each piece at ``p``;
    infinite where a row has no chance."""
    support = Runs(rows.lo, rows.hi, rows.K)
    window = Runs(rows.wl, rows.wh, rows.K)
    s, w = support.sums(p), window.sums(p)
    if not np.all(s > 0):
        return np.full(rows.K, np.inf)
    return support.cover(rows.n / s) - window.cover(rows.n / w)


def _uphill(
    S: npt.NDArray, W: npt.NDArray, n: npt.NDArray, p: npt.NDArray
) -> npt.NDArray:
    """The masses ``p`` taken on to the peak that they are near, by Newton's
    method in their logs: the EM leaves some mass for long where the peak has
    none."""
    units = float(n.sum())

    def height(q: npt.NDArray) -> float:
        with np.errstate(all="ignore"):
            high = float(n @ (np.log(S @ q) - np.log(W @ q)))
        return high if np.isfinite(high) else -np.inf

    high = height(p)
    if not np.isfinite(high):
        return p
    for _ in range(60):
        s, w = S @ p, W @ p
        slope = (n / s) @ S - (n / w) @ W
        # Pieces worth less than nothing go, as many as can at no loss, and
        # others come in
        new = (slope > 0) & (p < 1e-9)
        for least in (_BARE, 1e-2 / units, 1e-3 * _BARE / units):
            q = np.where((slope < 0) & (p < least), 0.0, p)
            q = np.where(new, 1e-3 / units, q)
            q /= q.sum()
            if (there := height(q)) >= high - 1e-13 * units:
                p, high = q, there
                break
        s, w = S @ p, W @ p
        slope = (n / s) @ S - (n / w) @ W
        gain = np.abs(slope) * p
        if max(float(gain.max()), float(slope.max())) < 1e-10 * units:
            break
        on = np.flatnonzero(p > 0)
        if len(on) > MOST_PIECES:
            break
        root = np.sqrt(n)[:, None] * p[on]
        A, B = root * S[:, on] / s[:, None], root * W[:, on] / w[:, None]
        bend = A.T @ A - B.T @ B
        size, V = np.linalg.eigh(bend)
        step = V @ (
            (V.T @ (p[on] * slope[on]))
            / np.maximum(np.abs(size), 1e-9 * units)
        )
        step *= min(1.0, 2.0 / max(float(np.abs(step).max()), 1e-300))
        for _ in range(30):
            q = p.copy()
            q[on] *= np.exp(step)
            q /= q.sum()
            if (there := height(q)) >= high - 1e-14 * units:
                p, high = q, there
                break
            step = step / 2.0
        else:
            break
    return p


def _runs_left(rows: Rows, at: npt.NDArray) -> npt.NDArray:
    """The runs of pieces whose mass the likelihood has a power of, as zeros
    and ones on the pieces ``at``: those that are supports as often as windows
    drop out."""
    runs = np.concatenate([rows.lo, rows.wl]), np.concatenate(
        [rows.hi, rows.wh]
    )
    each, which = np.unique(np.column_stack(runs), axis=0, return_inverse=True)
    power = np.bincount(
        which.reshape(-1), np.concatenate([rows.n, -rows.n]), len(each)
    )
    total = np.bincount(which.reshape(-1), np.concatenate([rows.n, rows.n]))
    each = each[np.abs(power) > 1e-9 * total]
    return ((each[:, :1] <= at) & (at <= each[:, 1:])).astype(float)


def _another(
    same: npt.NDArray, along: npt.NDArray, has: _Mask
) -> "npt.NDArray | None":
    """A change of the masses, of which those that are not ``has`` are 0, that
    the rows of ``same`` do not see, and that is no common factor (``along``);
    ``None`` where there is none."""
    from scipy.optimize import linprog

    seen = np.vstack([same, along])
    bare = np.flatnonzero(~has)
    if len(bare):
        # One that gives some piece without mass a mass
        want = np.where(has, 0.0, -1.0)
        ends = [(-1.0, 1.0) if yes else (0.0, 1.0) for yes in has]
        found = linprog(
            want,
            A_eq=seen,
            b_eq=np.zeros(len(seen)),
            bounds=ends,
            method="highs",
        )
        if found.status == 0 and found.fun < -1e-6:
            return _within(found.x, along, has)
    on = seen[:, has]
    _, size, V = finite_svd(on)
    rank = int(np.sum(size > 1e-6 * max(float(size[0]), 1.0)))
    if rank == on.shape[1]:
        return None
    v = np.zeros(len(has))
    v[has] = V[-1]
    return _within(v, along, has)


def _within(
    v: npt.NDArray, along: npt.NDArray, has: _Mask
) -> "npt.NDArray | None":
    """``v``, as far as half the way to where a mass comes to 0, and no more
    than the masses."""
    here = along / np.max(along)
    down = has & (v < 0)
    far = float(np.max(-v[down] / here[down], initial=0.0))
    most = max(far, float(np.max(np.abs(v))))
    return None if most <= 0 else 0.5 * v / most


def _as_likely(rows: Rows, p: npt.NDArray, q: npt.NDArray) -> bool:
    """Whether the masses ``q`` are as likely as ``p``, but for the rounding of
    the two and what is hidden by that of the matrix that they are from."""
    if np.any(q < 0):
        return False
    here, slack = log_likelihood(rows, p)
    there, more = log_likelihood(rows, q)
    return there >= here - slack - more - 1e-9 * float(rows.n.sum())
