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

Where neither is shown the counts can decide it (Theorem 26 (iii)).
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from ._npmle_proof import Rows, Runs, blocks, distinct

#: The most work, rows times the square of the pieces, that a fit does to see
#: whether its curve is the only best one, and that is done when it is asked
MOST_AT_FIT, MOST_ASKED = 2e6, 2e9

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
