"""Sums over windows of times: over the rows at risk at each time, or over
the times at which each row is, by additions only.

With late entries the rows at risk at a time are those that have not left,
less those still to enter. Taken as that difference, a sum is rounding where
the rows still to enter weigh by far the most."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
from scipy.sparse import csr_matrix


def tree_size(m: int) -> int:
    """The number of leaves of a segment tree over ``m`` times: the least
    power of two at least ``m``."""
    return 1 << max(int(m) - 1, 0).bit_length()


def tree_cover(
    lo: npt.NDArray, hi: npt.NDArray, size: int
) -> tuple[npt.NDArray, npt.NDArray]:
    """The nodes of a segment tree with ``size`` leaves (node ``j`` has
    children ``2j`` and ``2j + 1``, leaf ``i`` is node ``size + i``) that
    cover each range ``lo..hi`` (inclusive) exactly once, at most two per
    level, and for each node the range it covers part of."""
    lo_n = np.asarray(lo, dtype=np.int64) + size
    hi_n = np.asarray(hi, dtype=np.int64) + size + 1
    which = np.arange(lo_n.size)
    # (no range at all is covered by no node)
    nodes, owners = [lo_n[:0]], [which[:0]]
    while lo_n.size:
        left = (lo_n & 1) == 1
        nodes.append(lo_n[left])
        owners.append(which[left])
        lo_n = lo_n + left
        right = (hi_n & 1) == 1
        hi_n = hi_n - right
        nodes.append(hi_n[right])
        owners.append(which[right])
        lo_n, hi_n = lo_n >> 1, hi_n >> 1
        keep = lo_n < hi_n
        lo_n, hi_n, which = lo_n[keep], hi_n[keep], which[keep]
    return np.concatenate(nodes), np.concatenate(owners)


class WindowSums:
    """Sums over windows of event times: each row is at risk at the times
    ``first .. last - 1`` of ``m`` (none where ``last <= first``).

    With late entries a risk set's sum is often taken as that of every row
    that has not left, less that of the rows still to enter. Where those
    have by far the larger risks, the difference is rounding: with risks
    1e8 times larger the partial likelihood was maximised up to 4 short of
    its maximum. Here every sum is one of additions only, through a segment
    tree over the times (:func:`tree_cover`), so that a sum of terms that
    are not negative keeps all but the last of its digits. ``O(n log m)``."""

    def __init__(self, first: npt.NDArray, last: npt.NDArray, m: int) -> None:
        rows = np.flatnonzero(last > first)
        size = tree_size(m)
        nodes, owners = tree_cover(first[rows], last[rows] - 1, size)
        self._shape = (int(m), int(np.size(first)))
        # Rows to nodes, and nodes to times: a time sums the nodes above it
        self._rows = csr_matrix(
            (np.ones(nodes.size), (nodes, rows[owners])),
            shape=(2 * size, self._shape[1]),
        )
        levels = size.bit_length()
        above = np.arange(m)[:, None] + size >> np.arange(levels)[None, :]
        self._times = csr_matrix(
            (
                np.ones(above.size),
                (np.repeat(np.arange(m), levels), above.ravel()),
            ),
            shape=(self._shape[0], 2 * size),
        )

    def by_time(self, values: npt.NDArray) -> npt.NDArray:
        """At each time the sum of the rows' ``values`` (one row each, any
        shape after) over the rows at risk."""
        flat = values.reshape(self._shape[1], -1)
        out = self._times @ (self._rows @ flat)
        return out.reshape((self._shape[0],) + values.shape[1:])

    def by_row(self, values: npt.NDArray) -> npt.NDArray:
        """For each row the sum of the times' ``values`` (one row each, any
        shape after) over the times that it is at risk."""
        flat = values.reshape(self._shape[0], -1)
        out = self._rows.T @ (self._times.T @ flat)
        return out.reshape((self._shape[1],) + values.shape[1:])


def at_risk_counts(
    first: npt.NDArray, last: npt.NDArray, n: npt.NDArray, m: int
) -> npt.NDArray:
    """At each of ``m`` times the sum of the counts or weights ``n`` (none
    negative) of the rows at risk there, a row being so at the times
    ``first .. last - 1``. Whole numbers are added up as one running sum,
    which is exact; others by :class:`WindowSums`.

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval.utils.window_sums import at_risk_counts
    >>> first, last = np.array([0, 0, 1]), np.array([2, 1, 3])
    >>> at_risk_counts(first, last, np.array([1.0, 2.0, 5.0]), 3)
    array([3., 6., 5.])

    The difference of two sums loses the 0.5 beside 1e17:

    >>> at_risk_counts(first, last, np.array([0.5, 2.0, 1e17]), 3)[0]
    np.float64(2.5)
    """
    there = last > first
    first, last, n = first[there], last[there], n[there]
    if not (np.all(n == np.floor(n)) and n.sum() < 2.0**53):
        return WindowSums(first, last, m).by_time(n)
    change = np.bincount(first, n, m + 1) - np.bincount(last, n, m + 1)
    return np.cumsum(change)[:m]
