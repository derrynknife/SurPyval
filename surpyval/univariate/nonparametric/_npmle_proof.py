r"""Proof that a Turnbull estimate is the maximum: a ceiling on the
likelihood of every distribution there is. The theorems, with their proofs in
full, are in ``docs/proofs/nonparametric.rst``; here is what the code uses.

The setting is that of ``_turnbull_npmle``: pieces ``0 .. K-1`` with masses
``p``, and rows with a support ``S_i``, a run of pieces, inside a window
``W_i``, a run too. The log-likelihood is

.. math::
    \ell(p) = \sum_i n_i [\log p(S_i) - \log p(W_i)].

With truncation it is not concave in the masses. It is concave in other
coordinates in two cases, and both give a ceiling.

1. Windows open on one side, any censoring
------------------------------------------
Rows whose window runs to the end of the pieces (left truncation, or
none). Write :math:`u_k \ge 0` for the step of the cumulative hazard in
piece :math:`k`: :math:`e^{-u_k}` is the share of the mass from :math:`k` on
that is after :math:`k`. A row then adds

.. math::
    n_i [f(s_i) - \sum_{w_i \le k < lo_i} u_k], \qquad
    s_i = \sum_{k \in S_i} u_k, \quad f(s) = \log(1 - e^{-s}),

and :math:`f` is concave and :math:`s_i` linear, so the log-likelihood is
concave in :math:`u`, whatever the censoring. With :math:`c_k` the units
known to have outlived piece :math:`k` inside their windows it is
:math:`\sum_i n_i f(s_i) - \sum_k c_k u_k`.

*The ceiling.* For any :math:`y \ge 0` and every :math:`s \in [0, \infty]`,
:math:`f(s) - y s \le g(y) = y \log y - (1 + y) \log(1 + y)` (the left side
is highest at :math:`e^{-s} = y / (1 + y)`). So if the :math:`y_i` keep

.. math::
    \sum_{i : k \in S_i} n_i y_i \le c_k \quad \text{for every } k,

then :math:`\ell \le \sum_i n_i g(y_i)` for every distribution. (Where
:math:`c_k` is 0 the :math:`y_i` over it are 0, and :math:`g(0) = 0`: a step
of infinity is allowed.) At the maximum :math:`y_i = f'(s_i)`, the mass of the
window after the support over the mass of the support, keeps to it and the
ceiling is the likelihood. Near it each :math:`y_i` is scaled down by the worst
excess over its support, which keeps to it always. So any masses give a true
ceiling, and good ones a close one.

Windows that all start at the first piece (right truncation) are the
mirror image, with the mass before the support in place of that after it.
Rows of the two kinds may be in one sample where their windows share no
piece: the likelihood is then a product (the *blocks* of
``_turnbull_npmle``).

2. Exact observations, any windows
----------------------------------
With one piece to each support the log-likelihood is linear in
:math:`\theta = \log p`, less logs of sums of exponentials of it: concave
(Vardi 1985). With :math:`d_k` the failures in piece :math:`k` it is
:math:`\sum_k d_k \theta_k - \sum_i n_i \log \sum_{k \in W_i} e^{\theta_k}`.

*The ceiling.* Let :math:`q_i` be any distribution over the window of row
:math:`i`, for each row, such that :math:`\sum_i n_i q_{ik} = d_k`. The log of
the sum of exponentials is at least :math:`\sum_k q_{ik} (\theta_k - \log
q_{ik})`, so :math:`\ell \le \sum_i n_i \sum_k q_{ik} \log q_{ik}` at every
:math:`\theta`. The masses of the fit give :math:`\hat q_{ik} = p_k / p(W_i)`,
which meets the condition at the maximum, and misses it by a little beside it.
What is missing is carried from piece to piece: over the end of piece
:math:`k` by a window that holds both :math:`k` and :math:`k + 1` (in one block
there is always one). With the :math:`q_i` so corrected the ceiling is above
the fit's log-likelihood by exactly

.. math::
    \sum_i n_i \sum_k q_{ik} \log (q_{ik} / \hat q_{ik})
    \le \sum_{ik} \frac{(n_i q_{ik} - n_i \hat q_{ik})^2}{n_i \hat q_{ik}},

the square of the little. No two log-likelihoods are subtracted, and it costs a
few sums.

3. Fewer pieces and rows
------------------------
Before either, a block with windows closed on both sides is made simpler,
without changing the least upper bound of its likelihood (:func:`simplify`):

- a row whose support is its whole window says nothing (its ratio is 1), nor
  is mass needed on a piece that only such rows held;
- mass in piece ``a`` may be moved to ``b`` where every support that holds
  ``a`` holds ``b`` and every window that holds ``b`` holds ``a``: no numerator
  falls and no denominator rises. ``a`` is left out.

So a ceiling for what is left is one for the whole. *Whether the bound is
reached* needs more care (:func:`settle`). A maximum of the whole, with its
mass moved, is one of what is left, so where that has none the whole has none.
The other way a maximum of what is left is one of the whole only if every row
left out still has mass in its support, as it has where that holds the support
of a row that is left, or a piece that no window of a row with something to say
holds, whose mass is free. And there is none where a row left out has its
whole support on pieces that no row with something to say has in its support,
and each has in some window: whatever mass a maximum had there could be taken
away, which the others would gain from, and the bound is theirs. (A unit that
can only have failed in the first period, and one that failed in the second and
could have failed in the first, are such a sample.) Otherwise nothing is
concluded.

What is left can have only exact rows, or windows open on one side.

Exact formulas
--------------
The Kaplan-Meier estimate needs no search and no ceiling. With exact and right
censored rows and late entry, let :math:`h_j` be the chance that a unit working
just before the failure time :math:`x_j` fails at it, under any distribution
that gives every row a probability above 0. The chance of all the rows is at
most :math:`\prod_j h_j^{d_j} (1 - h_j)^{r_j - d_j}`: a unit that failed at
:math:`x_j`, or was at risk and did not, adds that factor, and what else is
known of it (that it did not fail between those times) adds one of at
most 1.
Each factor is highest at :math:`h_j = d_j / r_j`. The Kaplan-Meier estimate
has those, puts nothing between the failure times, and so reaches the product.
It does so as a distribution as long as every unit has a chance above 0 of
reaching its entry. Where the estimate is 0 before the last entry
(:func:`ends_before_an_entry`) that fails, and nothing reaches the product: it
would take that chance of 0 (which is what makes :math:`h_j = 1`), though
distributions come as near to it as one likes. With several causes the factors
are :math:`\prod_k h_{jk}^{d_{jk}} (1 - h_j)^{r_j - d_j}`, highest at
:math:`h_{jk} = d_{jk} / r_j`, the Aalen-Johansen estimate. Weights multiply
the counts and change nothing.

The curve :math:`\exp(-\sum d_j / r_j)` of the Nelson-Aalen estimate has
:math:`h_j = 1 - e^{-d_j / r_j}`, below :math:`d_j / r_j` wherever there is a
failure, so it is never the maximum of this likelihood (nor is the
Fleming-Harrington one, but for data without failures). Its steps
:math:`d_j / r_j` maximise :math:`\prod_j \lambda_j^{d_j} e^{-r_j \lambda_j}`,
the likelihood of a Poisson process, which is not the chance of the data under
the curve.

Where the maximum is not unique
-------------------------------
- *Within a piece*, always: the likelihood does not see where in it the mass
  is, nor where the rest is after the last failure of a Kaplan-Meier estimate
  that has not reached 0.
- *Between pieces, without truncation*: never, for the masses of the innermost
  intervals. The rows fix :math:`F_{hi} - F_{lo - 1}` of the cumulative masses
  at every maximum, as the logarithm is strictly concave. Join the two numbers
  of the pieces' ends that a row reads. Every end ``k`` before the last is
  where some support ends (it is an innermost interval's end), so it is joined
  to one before it, and so on down to the end at 0: every :math:`F_k` is fixed.
- *Between pieces, with truncation*: where a gap leaves it free (``npmle`` is
  ``"not unique"``), and it can be elsewhere (section 4 of
  ``_turnbull_npmle``), where the counts too can decide it. With windows open
  on one side the exact condition is Theorem 26 of
  ``docs/proofs/nonparametric.rst``. In the coordinates of sections 1 and 2
  the maxima are a convex set, so there is one height, and no second peak.

What stays open
---------------
Windows closed on both sides with censored rows that the steps above do not
remove. There the likelihood is concave in neither coordinates, and it can have
two peaks. With the 19 units

.. code-block:: text

    units   failed in   seen only if it failed in
    6       (3, 4]      (1, 4]
    7       (2, 4]      (1, 4]
    4       (1, 3]      (0, 4]
    2       (0, 2]      (0, 3]

masses of 1/4, 0, 1/4 and 1/2 in the four periods are a peak, at -9.364, and
the search ends there; 0, 2/9, 1/36 and 3/4 have -9.266. So no proof is offered
there, and :func:`stationary` checks only the peak that was reached.

Rounding
--------
Sums over runs of pieces are never the difference of two cumulative sums
(:class:`Runs`): every sum is of numbers of one sign, right to a share of some
tens of units of rounding (``Runs.slack``), or of ``K`` more where ``K`` is
small. The scaling of ``y`` is made smaller by that share, so the condition
holds for the numbers used, and what rounding can do to the two totals that are
compared is added to the gap.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt

from surpyval.utils.maximum_proof import PROVEN_WITHIN, not_below_rounding
from surpyval.utils.no_maximum import maximum_warnings_quiet
from surpyval.utils.warnings import caller_stacklevel

from ._turnbull_npmle import (
    DOES_NOT_EXIST,
    EXISTS,
    NOT_UNIQUE,
    UNDETERMINED,
    npmle_existence,
)

_EPS = float(np.finfo(float).eps)

#: The most pieces of a block that :func:`simplify` compares two by two, and
#: that :func:`stationary` checks the curvature of (it costs their cube).
MOST_PIECES = 1000

#: The most pieces that are summed one after another: the rounding of such a
#: sum can be a unit in the last place for each.
MOST_CUMULATED = 1000


def ends_before_an_entry(r: npt.ArrayLike, d: npt.ArrayLike) -> int:
    """The first time at which every unit at risk failed though units are at
    risk later, as an index into the numbers at risk ``r`` and of failures
    ``d``; -1 where there is none. The Kaplan-Meier estimate is 0 from there
    on, before those units entered, and no distribution is the most likely
    one ("Exact formulas" in the module docstring).

    Examples
    --------
    >>> from surpyval.univariate.nonparametric._npmle_proof import (
    ...     ends_before_an_entry,
    ... )
    >>> ends_before_an_entry([2, 1, 3], [1, 1, 1])
    1
    >>> ends_before_an_entry([3, 2, 1], [1, 1, 1])
    -1
    """
    r, d = np.asarray(r, dtype=float), np.asarray(d, dtype=float)
    # (weighted counts are added up in different orders)
    all_failed = (r > 0) & (d >= r * (1.0 - 1e-12))
    later = np.cumsum((r > 0)[::-1])[::-1] > 1
    at = np.flatnonzero(all_failed & later)
    return int(at[0]) if len(at) else -1


def warn_ends_before_an_entry(r: Any, d: Any, x: Any, name: str) -> bool:
    """Whether the curve ``name`` over the times ``x`` ends before an entry
    (:func:`ends_before_an_entry`), saying what can still be read off it."""
    at = ends_before_an_entry(r, d)
    if at < 0:
        return False
    if not maximum_warnings_quiet():
        when = f"{x[at]:.4g}"
        warnings.warn(
            f"The {name} reaches 0 at {when}, where every unit then being "
            "watched failed, although other units are watched from then on or "
            "later. No distribution is the most likely one for such data. "
            f"Before {when} the curve can be used as usual; from {when} on it "
            "says nothing of the units that entered later. Fit those on "
            "their own to see their survival from their entry on.",
            UserWarning,
            stacklevel=caller_stacklevel(),
        )
    return True


def _gathered(
    op: np.ufunc, out: npt.NDArray, at: npt.NDArray, values: npt.NDArray
) -> None:
    """``op.at(out, at, values)``, the values of a place put together first:
    numpy adds numbers that lie together in pairs of sums, so ``m`` of them
    are right to a share of ``25 + log2 m`` units of rounding, not ``m``."""
    if not len(at):
        return
    if op is not np.add or np.bincount(at).max() <= 25:
        op.at(out, at, values)
        return
    order = np.argsort(at, kind="stable")
    at = at[order]
    first = np.flatnonzero(np.r_[True, at[1:] != at[:-1]])
    places = at[first]
    out[places] = op(out[places], op.reduceat(values[order], first))


class Runs:
    """Sums over runs ``[lo, hi]`` of ``K`` pieces, and the sums at each piece
    over the runs that hold it: numbers are only ever added, so those of one
    sign keep their digits. A run of one piece is read; one from the first
    piece, or to the last, is a cumulative sum (up to ``most`` pieces); the
    others are made of blocks of 1, 2, 4, ... pieces."""

    def __init__(
        self,
        lo: npt.NDArray,
        hi: npt.NDArray,
        K: int,
        most: "int | None" = None,
    ) -> None:
        self.K, self.rows = K, len(lo)
        self.lo, self.hi = lo, hi
        some = lo <= hi
        short = K <= (MOST_CUMULATED if most is None else most)
        one = some & (lo == hi)
        first = some & ~one & (lo == 0) & short
        last = some & ~one & ~first & (hi == K - 1) & short
        self.one, self.first, self.last = map(
            np.flatnonzero, (one, first, last)
        )
        # (level, rows, block) of the blocks that make up each other run
        self.parts: list[tuple[int, npt.NDArray, npt.NDArray]] = []
        self.levels = 1
        at = np.flatnonzero(some & ~one & ~first & ~last)
        if len(at):
            self.levels = int(K - 1).bit_length() + 1
            a, b = lo[at], hi[at] + 1
            for level in range(self.levels):
                odd = (a & 1).astype(bool) & (a < b)
                self.parts.append((level, at[odd], a[odd]))
                a = a + odd
                odd = (b & 1).astype(bool) & (a < b)
                b = b - odd
                self.parts.append((level, at[odd], b[odd]))
                on = a < b
                at, a, b = at[on], a[on] >> 1, b[on] >> 1
        #: The share of a sum that its rounding can be. (The rows of a block
        #: are added by :func:`_gathered`.)
        self.slack = (
            30.0
            + float(np.log2(max(self.rows, 1)))
            + 2.0 * self.levels
            + (K if len(self.first) or len(self.last) else 0)
        ) * _EPS

    def _down(
        self, values: npt.NDArray, op: np.ufunc, start: float
    ) -> npt.NDArray:
        sizes = [((self.K - 1) >> k) + 1 for k in range(self.levels)]
        tree = [np.full(size, start) for size in sizes]
        for level, rows, block in self.parts:
            _gathered(op, tree[level], block, values[rows])
        for level in range(self.levels - 1, 0, -1):
            half = np.repeat(tree[level], 2)[: len(tree[level - 1])]
            tree[level - 1] = op(tree[level - 1], half)
        out = tree[0]
        _gathered(op, out, self.lo[self.one], values[self.one])
        # A run from the first piece holds every piece up to its end
        for rows, ends, back in (
            (self.first, self.hi, True),
            (self.last, self.lo, False),
        ):
            if len(rows):
                at = np.full(self.K, start)
                _gathered(op, at, ends[rows], values[rows])
                at = (
                    op.accumulate(at[::-1])[::-1]
                    if back
                    else op.accumulate(at)
                )
                out = op(out, at)
        return out

    def _up(self, v: npt.NDArray, op: np.ufunc, start: float) -> npt.NDArray:
        out = np.full(self.rows, start)
        v = np.asarray(v, dtype=float)
        out[self.one] = v[self.lo[self.one]]
        if len(self.first):
            out[self.first] = op.accumulate(v)[self.hi[self.first]]
        if len(self.last):
            out[self.last] = op.accumulate(v[::-1])[::-1][self.lo[self.last]]
        if self.parts:
            tree = [v]
            for _ in range(self.levels - 1):
                down = tree[-1]
                up = down[::2].copy()
                half = len(down) // 2
                up[:half] = op(up[:half], down[1::2])
                tree.append(up)
            for level, rows, block in self.parts:
                out[rows] = op(out[rows], tree[level][block])
        return out

    def sums(self, v: npt.NDArray) -> npt.NDArray:
        """The sum of ``v`` over each run (0 over an empty one)."""
        return self._up(v, np.add, 0.0)

    def least(self, v: npt.NDArray) -> npt.NDArray:
        """The least of ``v`` over each run (infinity over an empty one)."""
        return self._up(v, np.minimum, np.inf)

    def cover(self, w: npt.NDArray) -> npt.NDArray:
        """At each piece, the sum of ``w`` over the runs that hold it."""
        return self._down(np.asarray(w, dtype=float), np.add, 0.0)

    def highest(self, w: npt.NDArray) -> npt.NDArray:
        """At each piece, the greatest ``w`` of the runs that hold it (0
        where none does)."""
        return self._down(np.asarray(w, dtype=float), np.maximum, 0.0)


class Rows(NamedTuple):
    """Rows as runs of the ``K`` pieces ``0 .. K-1``: supports ``[lo, hi]``
    inside windows ``[wl, wh]``, and counts ``n``."""

    lo: npt.NDArray
    hi: npt.NDArray
    wl: npt.NDArray
    wh: npt.NDArray
    n: npt.NDArray
    K: int

    def take(self, at: npt.NDArray) -> Rows:
        lo, hi, wl, wh, n, K = self
        return Rows(lo[at], hi[at], wl[at], wh[at], n[at], K)

    def between(self, first: int, K: int) -> Rows:
        """The rows on the ``K`` pieces from ``first`` on, where they are."""
        lo, hi, wl, wh, n, _ = self
        return Rows(lo - first, hi - first, wl - first, wh - first, n, K)

    def among(self, keep: npt.NDArray) -> Rows:
        """The same rows on the pieces ``keep`` alone (a mask)."""
        before = np.concatenate([[0], np.cumsum(keep)])
        return Rows(
            before[self.lo],
            before[self.hi + 1] - 1,
            before[self.wl],
            before[self.wh + 1] - 1,
            self.n,
            int(before[-1]),
        )


def distinct(rows: Rows) -> Rows:
    """The rows that differ, with their counts added, those of no count left
    out."""
    seen = rows.n > 0
    keys = np.column_stack(rows[:4])[seen]
    if not len(keys):
        none = np.empty(0, dtype=np.int64)
        return Rows(none, none, none, none, np.empty(0), rows.K)
    # (each row as one number, which sorts far faster)
    one = keys[:, 0]
    for column in keys.T[1:]:
        _, one = np.unique(one, return_inverse=True)
        one = one.reshape(-1) * rows.K + column
    _, first, which = np.unique(one, return_index=True, return_inverse=True)
    n = np.bincount(which.reshape(-1), rows.n[seen], len(first))
    lo, hi, wl, wh = keys[first].T
    return Rows(lo, hi, wl, wh, n, rows.K)


def log_likelihood(rows: Rows, p: npt.NDArray) -> "tuple[float, float]":
    """The log-likelihood of the masses ``p``, and the most that its rounding
    can be; minus infinity where a row has no probability."""
    with np.errstate(divide="ignore", invalid="ignore"):
        support = Runs(rows.lo, rows.hi, rows.K)
        S = support.sums(p)
        W = Runs(rows.wl, rows.wh, rows.K).sums(p)
        terms = np.where(S > 0, np.log(S) - np.log(W), -np.inf)
    if not np.all(np.isfinite(terms)):
        return -np.inf, 0.0
    size = np.abs(np.log(S)) + np.abs(np.log(W)) + 1.0
    windows = Runs(rows.wl, rows.wh, rows.K).slack
    # (added in pairs of sums, as a product of vectors need not be)
    many = 32.0 + np.log2(max(len(S), 2))
    slack = support.slack + windows + many * _EPS * size
    return float(np.sum(rows.n * terms)), float(np.sum(rows.n * slack))


def _as_high(rows: Rows, new: npt.NDArray, old: npt.NDArray) -> bool:
    """Whether the masses ``new`` are as likely as ``old``, but for the
    rounding of the two log-likelihoods."""
    a, slack = log_likelihood(rows, new)
    b, more = log_likelihood(rows, old)
    return a >= b - slack - more


class Blocks(NamedTuple):
    """The runs of pieces over which windows overlap, each row's, and which
    kind the block's rows are."""

    of: npt.NDArray
    start: npt.NDArray
    end: npt.NDArray
    #: Every window runs to the block's end, or every one from its start
    left: npt.NDArray
    right: npt.NDArray
    #: Every support is one piece
    exact: npt.NDArray


def blocks(rows: Rows) -> Blocks:
    """The blocks of ``rows``, of which there is at least one."""
    order = np.argsort(rows.wl, kind="stable")
    reach = np.maximum.accumulate(rows.wh[order])
    new = np.concatenate([[True], rows.wl[order][1:] > reach[:-1]])
    of = np.empty(len(order), dtype=np.int64)
    of[order] = np.cumsum(new) - 1
    start = rows.wl[order][new]
    end = reach[np.concatenate([np.flatnonzero(new)[1:] - 1, [-1]])]

    def every(what: npt.NDArray) -> npt.NDArray:
        out = np.ones(len(start), dtype=bool)
        np.logical_and.at(out, of, what)
        return out

    return Blocks(
        of,
        start,
        end,
        every(rows.wh == end[of]),
        every(rows.wl == start[of]),
        every(rows.lo == rows.hi),
    )


def _undominated(rows: Rows) -> npt.NDArray:
    """The pieces left once the mass of each other can be moved to one of
    them (section 3 of the module docstring), as a mask."""
    at = np.arange(rows.K)
    S = ((rows.lo[:, None] <= at) & (at <= rows.hi[:, None])).astype(float)
    W = ((rows.wl[:, None] <= at) & (at <= rows.wh[:, None])).astype(float)
    # (numbers of rows, exact in floating point)
    SS, WW = S.T @ S, W.T @ W
    # to[a, b]: the mass of a may be moved to b
    to = (SS == np.diag(SS)[:, None]) & (WW == np.diag(WW)[None, :])
    keep = np.ones(rows.K, dtype=bool)
    np.fill_diagonal(to, False)
    for a in range(rows.K):
        if (to[a] & keep).any():
            keep[a] = False
    return keep


def simplify(rows: Rows) -> "tuple[Rows, npt.NDArray]":
    """Rows and pieces with the same highest likelihood (section 3 of the
    module docstring), and which of the pieces given they are. Blocks of the
    provable kinds are left as they are."""
    pieces = np.arange(rows.K)
    while True:
        rows = rows.take((rows.lo > rows.wl) | (rows.hi < rows.wh))
        if not len(rows.lo):
            return rows, pieces
        # (the pieces that only those rows held may be left out with them)
        held = Runs(rows.lo, rows.hi, rows.K).cover(rows.n) > 0
        if not held.all():
            rows, pieces = rows.among(held), pieces[held]
        b = blocks(rows)
        hard = ~(b.left | b.right | b.exact)
        if not hard.any():
            return rows, pieces
        keep = np.ones(rows.K, dtype=bool)
        for k in np.flatnonzero(hard):
            first, size = b.start[k], b.end[k] - b.start[k] + 1
            if size > MOST_PIECES:
                continue
            these = distinct(rows.take(b.of == k))
            keep[first : first + size] = _undominated(
                these.between(int(first), int(size))
            )
        if keep.all():
            return rows, pieces
        rows, pieces = rows.among(keep), pieces[keep]


def _one_sided_ceiling(
    rows: Rows, left: npt.NDArray, p: npt.NDArray
) -> "tuple[float, float]":
    """A number that no distribution's log-likelihood is above, for rows of
    blocks whose windows are open on one side (``left``: which side each
    row's is), and the most that its rounding can be: section 1 of the
    module docstring, with the ``y`` that the masses ``p`` give."""
    lo, hi, wl, wh, n, K = rows
    # The rest of the window on the side that counts, and on the other
    after = Runs(np.where(left, hi + 1, wl), np.where(left, wh, lo - 1), K)
    before = Runs(np.where(left, wl, hi + 1), np.where(left, lo - 1, wh), K)
    support = Runs(lo, hi, K)
    c = before.cover(n)
    with np.errstate(divide="ignore", invalid="ignore"):
        y = after.sums(p) / support.sums(p)
        y = np.where(np.isfinite(y), y, 0.0)
        load = support.cover(n * y)
        room = np.where(load > 0, c / load, np.inf)
    y = y * np.minimum(support.least(room) * (1.0 - 4.0 * support.slack), 1.0)
    # (rows held by nothing over them keep y; the rounding of the load may
    # still take one over by its share, so every y is made smaller)
    y = y * (1.0 - 4.0 * support.slack)
    log1p = np.log1p(y)
    ylogy = np.where(y > 0, y * np.log(np.where(y > 0, y, 1.0)), 0.0)
    # y log y - (1 + y) log(1 + y), without the loss of a large y
    big = y > 1.0
    down = np.where(big, y, 1.0)
    terms = np.where(
        big, -y * np.log1p(1.0 / down) - log1p, ylogy - log1p - y * log1p
    )
    many = 40.0 + np.log2(max(len(n), 2))
    slack = float(n @ (np.abs(ylogy) * ~big + (2.0 + y * ~big) * log1p + 1.0))
    return float(np.sum(n * terms)), many * _EPS * slack


def _exact_shortfall(rows: Rows, p: npt.NDArray) -> "float | None":
    """The most that a distribution's log-likelihood can be above that of the
    masses ``p``, for one block of exact rows (section 2 of the module
    docstring); ``None`` where that is not proven."""
    K = rows.K
    if K == 1:
        return 0.0
    if not np.all(p > 0):
        return None
    windows = Runs(rows.wl, rows.wh, K)
    rate = rows.n / windows.sums(p)
    expected = p * windows.cover(rate)
    seen = np.bincount(rows.lo, rows.n, K)
    # What has to be carried over the end of each piece but the last, with the
    # rounding of the counts before it and that of adding them up
    carried = np.abs(np.cumsum(seen - expected)[:-1])
    size = np.cumsum(seen + expected)[:-1]
    carried = carried + 4.0 * (
        size * windows.slack + np.cumsum(carried) * _EPS
    )
    # The most units a mass of 1 stands for, among windows that hold both
    # pieces
    both = Runs(rows.wl, rows.wh - 1, K - 1).highest(rate)
    with np.errstate(divide="ignore", over="ignore"):
        share = carried / (both * np.minimum(p[:-1], p[1:]))
        if not np.all(share <= 0.5):
            return None
        cost = 2.0 * carried * carried / both * (1.0 / p[:-1] + 1.0 / p[1:])
    return float(np.sum(cost)) * (1.0 + 1e-6)


def _polish_exact(rows: Rows, p: npt.NDArray) -> npt.NDArray:
    """The masses of one block of exact rows after Newton's method from ``p``
    in their logs, each step by conjugate gradients (a few sums over the
    windows each) and halved until the likelihood does not fall."""
    if rows.K == 1 or not np.all(p > 0):
        return p
    from scipy.sparse.linalg import LinearOperator, cg

    K = rows.K
    d = np.bincount(rows.lo, rows.n, K)
    windows = Runs(rows.wl, rows.wh, K)

    def value(theta: npt.NDArray) -> float:
        return float(d @ theta - rows.n @ np.log(windows.sums(np.exp(theta))))

    # Each mass at what the windows of the others give it: quick where it
    # settles, which it need not
    start, enough = p, 1e-9 / np.sqrt(rows.n.sum())
    for _ in range(50):
        new = d / windows.cover(rows.n / windows.sums(p))
        change = float(np.abs(new / p - 1.0).max())
        p = new
        if change < enough:
            return p / p.sum()
        if not np.isfinite(change):
            break
    theta, best = np.zeros(K), -np.inf
    for near in (start, p):
        here = np.log(near / near.max())
        there = value(here)
        if np.isfinite(there) and there > best:
            theta, best = here, there
    for _ in range(50):
        q = np.exp(theta)
        W = windows.sums(q)
        m = q * windows.cover(rows.n / W)

        def bend(v: npt.NDArray) -> npt.NDArray:
            v = np.ravel(v)
            return m * v - q * windows.cover(
                rows.n / W**2 * windows.sums(q * v)
            )

        # (level in the direction of a common factor, as the slope is too)
        slope = d - m
        step, _ = cg(
            LinearOperator((K, K), matvec=bend, dtype=float),
            slope,
            rtol=1e-6,
            maxiter=200,
            M=LinearOperator((K, K), matvec=lambda v: np.ravel(v) / m),
        )
        rise = float(slope @ step)
        if not np.isfinite(rise) or rise <= 0:
            break
        size = 1.0
        # What rounding hides in the log-likelihood
        level = 64.0 * _EPS * float(np.abs(theta) @ d + rows.n.sum())
        for _ in range(40):
            new = theta + size * step
            there = value(new)
            if np.isfinite(there) and there >= best - level:
                break
            size *= 0.5
        else:
            break
        theta, best = new - new.max(), there
        if rise < 1e-14:
            break
    return np.exp(theta) / np.exp(theta).sum()


def network_step(
    lo: npt.NDArray,
    hi: npt.NDArray,
    bend: npt.NDArray,
    some: npt.NDArray[np.bool_],
    more: npt.NDArray,
    right: npt.NDArray,
) -> "npt.NDArray | None":
    """The ``du`` that solves ``(H + diag(more)) du = right`` in the pieces
    ``some``, 0 in the others, where ``H`` has ``bend_i`` for each two pieces
    of the run ``[lo_i, hi_i]``. In the cumulative sums of ``du``, one number
    for each end of a piece in ``some``, a row reads two of them: the
    equations are those of a network with an edge for each row and piece."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import splu

    end = np.concatenate([[0], np.cumsum(some)])
    size = int(end[-1])
    if not size:
        return np.zeros(len(some))
    k = np.arange(size)
    a = np.concatenate([end[lo], k])
    b = np.concatenate([end[hi + 1], k + 1])
    w = np.concatenate([bend, more[some]])
    i, j = np.concatenate([a, b, a, b]), np.concatenate([a, b, b, a])
    net = coo_matrix(
        (np.concatenate([w, w, -w, -w]), (i, j)), shape=(size + 1, size + 1)
    ).tocsc()[1:, 1:]
    flow = right[some] - np.append(right[some][1:], 0.0)
    try:
        ends = splu(net).solve(flow)
    except RuntimeError:
        return None
    out = np.zeros(len(some))
    out[some] = np.diff(np.concatenate([[0.0], ends]))
    return out if np.isfinite(out).all() else None


def _polish_left(rows: Rows, p: npt.NDArray, steps: int = 100) -> npt.NDArray:
    """The masses of one block with windows open to the right, by a
    primal-dual interior-point search in the steps ``u`` of the cumulative
    hazard (section 1 of the module docstring), ``p`` its start.

    The pieces from the last start of a support on hold one mass together: no
    support starts after it, so all of it may as well be where every support
    that reaches it holds it."""
    last = int(rows.lo.max())
    p = p / p.sum()
    out = p.copy()
    ends = rows.hi[rows.hi >= last]
    out[last:] = 0.0
    out[last : int(ends.min()) + 1] = p[last:].sum() / (
        int(ends.min()) + 1 - last
    )
    if last == 0:
        return out
    c = Runs(rows.wl, rows.lo - 1, rows.K).cover(rows.n)[:last]
    # What no unit is known to have outlived (a gap) is left as it is
    free = c > 0
    now = rows.take(rows.hi < last)
    now = distinct(now._replace(wl=now.lo, wh=now.hi, K=last))
    tail = np.cumsum(p[::-1])[::-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = np.log(tail[:last] / tail[1 : last + 1])
    if not np.all(np.isfinite(u)):
        return p
    held = np.where(free, 0.0, u)
    lo, hi, n = now.lo, now.hi, now.n
    # (well inside, where the search has room)
    typical = float(u[free].sum()) / max(int(free.sum()), 1)
    u = np.maximum(u, 1e-2 * max(typical, 1e-6))
    s_of = Runs(lo, hi, last)

    def slope(u: npt.NDArray) -> "tuple[npt.NDArray, npt.NDArray]":
        s = s_of.sums(u)
        y = 1.0 / np.expm1(s)
        return c - s_of.cover(n * y), n * y * (1.0 + y)

    g, bend = slope(u)
    z = np.where(free, np.maximum(g, 1e-3 * np.maximum(c, 1.0)), 1.0)
    best, since = (np.inf, u, z), 0
    for _ in range(steps):
        # What the log-likelihood can still gain, near enough. Once the
        # equations are too ill-conditioned to take it down it goes up.
        off = float(np.abs(np.where(free, g - z, 0.0)) @ u)
        gain = float(u[free] @ z[free]) + off
        since = since + 1 if gain >= best[0] else 0
        if gain < best[0]:
            best = gain, u, z
        if since == (5 if best[0] < 1e-4 else 30) or gain < 1e-11:
            break
        target = 0.1 * float(u[free] @ z[free]) / max(int(free.sum()), 1)
        # (H + z / u) du = target / u - g
        du = network_step(lo, hi, bend, free, z / u, target / u - g)
        if du is None:
            break
        dz = np.where(free, target / u - z - z / u * du, 0.0)
        step = 1.0
        for v, dv in ((u, du), (z, dz)):
            down = dv < 0
            if down.any():
                step = min(step, 0.99 * float(np.min(-v[down] / dv[down])))
        u, z = u + step * du, z + step * dz
        g, bend = slope(u)
    _, u, z = best
    # The steps that the maximum has at 0 are left there, and Newton's method
    # takes the others on to the last digits
    some = free & (u > z)
    u = np.where(some, u, held)
    # (a row's pieces cannot all be at 0)
    if np.all(s_of.sums(u) > 0):
        size = np.inf
        for _ in range(20):
            g, bend = slope(u)
            now_size = float(np.abs(g[some]) @ u[some])
            if not now_size < 0.5 * size:
                break
            size, kept = now_size, u
            du = network_step(lo, hi, bend, some, np.zeros(last), -g)
            if du is None:
                break
            down = du < 0
            far = float(np.max(-du[down] / u[down], initial=0.0))
            u = u + min(1.0, 0.9 / far if far > 0 else 1.0) * du
        u = kept
    left = np.exp(-np.concatenate([[0.0], np.cumsum(u)]))
    out[:last] = -np.expm1(-u) * left[:-1]
    out[last:] *= left[-1] / out[last:].sum()
    return out / out.sum()


#: The search is among a few pieces at a time where there are more than these
_FEW = 8
#: With how many it begins: with more it is quicker, and now and then stops
#: short, where it begins again with fewer
_FIRST = (125, 10)


def _polish_few(rows: Rows, p: npt.NDArray) -> npt.NDArray:
    """:func:`_polish_left`, whose steps cost up to the cube of the pieces,
    for many of them. The maximum has mass on few: the search is among those
    that the masses ``p`` gather on, and then, as long as another piece has a
    slope above 0, with the steepest between each two of them let in."""
    if rows.K <= _FEW:
        return _polish_left(rows, p)
    best, kept = np.inf, p
    for first in _FIRST:
        most, new = _from_hills(rows, p, first)
        if most < best:
            best, kept = most, new
        if best < 0.1 * PROVEN_WITHIN:
            break
    return kept


def _from_hills(
    rows: Rows, p: npt.NDArray, first: int
) -> "tuple[float, npt.NDArray]":
    """:func:`_polish_few` from the ``first`` highest hills of ``p``: the
    greatest slope of the masses found, and the masses."""
    support = Runs(rows.lo, rows.hi, rows.K)
    window = Runs(rows.wl, rows.wh, rows.K)
    units = float(rows.n.sum())
    # The hills of the masses, and a piece of each support
    before, after = np.r_[0.0, p[:-1]], np.r_[p[1:], 0.0]
    height = np.where((p >= before) & (p >= after), p, 0.0)
    keep = np.zeros(rows.K, dtype=bool)
    keep[np.argsort(-height, kind="stable")[:first]] = True
    keep &= height > 0
    best, kept = np.inf, p
    for _ in range(40):
        bare = support.sums(keep.astype(float)) <= 0
        if bare.any():
            # The fewest pieces that every such support holds one of
            order = np.flatnonzero(bare)[np.argsort(rows.hi[bare])]
            at = -1
            for i in order:
                if rows.lo[i] > at:
                    at = int(rows.hi[i])
                    keep[at] = True
        some = rows.among(keep)
        start = p[keep]
        start = np.maximum(start, 1e-6 * start.sum() / len(start))
        few = _polish_left(some, start)
        if not np.all(np.isfinite(few)):
            break
        new = np.zeros(rows.K)
        new[keep] = few
        S = support.sums(new)
        W = window.sums(new)
        if not (np.all(S > 0) and np.all(W > 0)):
            break
        slope = support.cover(rows.n / S) - window.cover(rows.n / W)
        most = float(slope.max())
        if most < best:
            best, kept = most, new
        if most <= 1e-12 * units:
            break
        # The steepest piece of each stretch without one
        out = np.where(keep, -np.inf, slope)
        stretch = np.cumsum(keep)
        top = np.full(int(stretch[-1]) + 1, -np.inf)
        np.maximum.at(top, stretch, out)
        enter = (out == top[stretch]) & (out > 1e-12 * units)
        if not enter.any():
            break
        keep = (new > 1e-13) | enter
        p = np.maximum(new, 0.0)
        p[enter] = 1e-3 / units
    return best, kept


def _reduced(
    lo: npt.NDArray,
    hi: npt.NDArray,
    wl: npt.NDArray,
    wh: npt.NDArray,
    n: npt.NDArray,
    K: int,
) -> "tuple[Rows, npt.NDArray]":
    """The rows with a count, on the pieces inside a support, and which those
    are."""
    rows = Rows(lo, hi, wl, wh, np.asarray(n, dtype=float), K)
    if not np.all(rows.n > 0):
        rows = rows.take(rows.n > 0)
    held = Runs(rows.lo, rows.hi, K).cover(rows.n) > 0
    return rows.among(held), np.flatnonzero(held)


def settle(
    lo: npt.NDArray,
    hi: npt.NDArray,
    wl: npt.NDArray,
    wh: npt.NDArray,
    n: npt.NDArray,
    K: int,
) -> str:
    """``_turnbull_npmle.npmle_existence``'s verdict on the rows and pieces
    that are left by :func:`simplify`, where it is one on the data too: for
    data on which its own is "undetermined"."""
    rows, _ = _reduced(lo, hi, wl, wh, n, K)
    less, pieces = simplify(rows)
    verdict = npmle_existence(*less)[0] if len(less.lo) else EXISTS
    if verdict == DOES_NOT_EXIST or _needs_what_costs(rows):
        return DOES_NOT_EXIST
    if verdict == UNDETERMINED:
        return verdict
    return verdict if carries_over(rows, less, pieces) else UNDETERMINED


def carries_over(rows: Rows, less: Rows, pieces: npt.NDArray) -> bool:
    """Whether every one of the ``rows`` has some mass at a maximum of those
    that are left, ``less`` on the ``pieces``: the ``rows`` have a maximum too
    then (Theorem 12)."""
    mass = _free_pieces(rows)
    some = Runs(rows.lo, rows.hi, rows.K).sums(mass) > 0
    a, b = pieces[less.lo], pieces[less.hi]
    for i in np.flatnonzero(~some):
        some[i] = np.any((rows.lo[i] <= a) & (b <= rows.hi[i]))
    return bool(some.all())


def _needs_what_costs(rows: Rows) -> bool:
    """Whether some row whose support is its window needs mass where every
    piece only costs (section 3 of the module docstring)."""
    says = (rows.lo > rows.wl) | (rows.hi < rows.wh)
    if says.all() or not says.any():
        return False
    others = rows.take(says)
    helps = Runs(others.lo, others.hi, rows.K).cover(others.n) > 0
    costs = Runs(others.wl, others.wh, rows.K).cover(others.n) > 0
    only = (costs & ~helps).astype(float)
    rest = rows.take(~says)
    return bool(np.any(Runs(rest.lo, rest.hi, rows.K).least(only) > 0))


def _free_pieces(rows: Rows) -> npt.NDArray:
    """1 at the pieces inside no window of a row whose support is less than
    its window: their mass costs nothing. 0 at the others."""
    says = (rows.lo > rows.wl) | (rows.hi < rows.wh)
    windows = Runs(rows.wl[says], rows.wh[says], rows.K)
    return (windows.cover(rows.n[says]) == 0).astype(float)


def has_maximum(
    lo: npt.NDArray,
    hi: npt.NDArray,
    wl: npt.NDArray,
    wh: npt.NDArray,
    n: npt.NDArray,
    K: int,
) -> "tuple[bool | None, str]":
    """Whether there is a most likely distribution, for rows with supports
    ``[lo, hi]`` in windows ``[wl, wh]`` over ``K`` pieces and counts ``n``:
    ``True``, ``False`` or ``None`` (not known), and why.

    Examples
    --------
    The first unit is seen to fail before the second enters:

    >>> import numpy as np
    >>> from surpyval.univariate.nonparametric._npmle_proof import (
    ...     has_maximum,
    ... )
    >>> at, end, n = np.array([0, 1]), np.array([1, 1]), np.ones(2)
    >>> has_maximum(at, at, np.array([0, 1]), end, n, 2)[0]
    False
    >>> has_maximum(at, at, np.array([0, 0]), end, n, 2)[0]
    True
    """
    verdict, _, _ = npmle_existence(lo, hi, wl, wh, n, K)
    if verdict == UNDETERMINED:
        verdict = settle(lo, hi, wl, wh, n, K)
    return {
        EXISTS: (True, "no window can lose all its mass"),
        NOT_UNIQUE: (
            True,
            "and how much mass is on each side of a gap is free",
        ),
        DOES_NOT_EXIST: (
            False,
            "the likelihood keeps rising as some rows' windows lose all "
            "their mass",
        ),
        UNDETERMINED: (
            None,
            "censored rows in windows closed on both sides, whose counts can "
            "decide it",
        ),
    }[verdict]


def stationary(
    lo: npt.NDArray,
    hi: npt.NDArray,
    wl: npt.NDArray,
    wh: npt.NDArray,
    n: npt.NDArray,
    p: npt.NDArray,
) -> bool:
    """Whether the masses ``p`` pass the checks of a peak: no piece's
    share of the mass can be raised with a gain at a rate of more than 1e-6 a
    unit, and the log-likelihood does not curve up in any direction among the
    pieces with mass that its slope is level in. It says nothing of other
    peaks."""
    rows, atoms = _reduced(lo, hi, wl, wh, n, len(p))
    p, units = p[atoms] / p[atoms].sum(), float(rows.n.sum())
    support = Runs(rows.lo, rows.hi, rows.K)
    window = Runs(rows.wl, rows.wh, rows.K)
    S, W = support.sums(p), window.sums(p)
    if not np.all(S > 0):
        return False
    slope = support.cover(rows.n / S) - window.cover(rows.n / W)
    if max(float(slope.max()), float((np.abs(slope) * p).max())) > (
        1e-6 * units
    ):
        return False
    some = np.flatnonzero(p > 1e-6 / rows.K)
    if len(some) > MOST_PIECES:
        return True
    at = some[None, :]
    root = np.sqrt(rows.n)[:, None] * p[some]
    A = (
        root
        / S[:, None]
        * ((rows.lo[:, None] <= at) & (at <= rows.hi[:, None]))
    )
    B = (
        root
        / W[:, None]
        * ((rows.wl[:, None] <= at) & (at <= rows.wh[:, None]))
    )
    # In the logs of the masses, where the slope is level
    H = A.T @ A - B.T @ B
    return bool(np.linalg.eigvalsh(H)[0] >= -1e-6 * units)


class Answer(NamedTuple):
    """What :func:`prove` found."""

    #: The masses the proof is of: those given, or better ones.
    p: npt.NDArray
    #: The most that a distribution's log-likelihood can be above theirs;
    #: ``None`` where that is not proven.
    gap: "float | None"
    #: Whether ``p`` are not the masses given.
    moved: bool


def _gap(
    whole: Rows,
    less: Rows,
    p: npt.NDArray,
    q: npt.NDArray,
    other: "Callable[[Blocks, int], float | None] | None" = None,
) -> "float | None":
    """The most that a distribution can be above the masses ``p`` of the
    rows ``whole``, from a ceiling for ``less`` (:func:`simplify`), on whose
    pieces the masses are ``q``. ``other`` gives that of a block, by its
    number, for which there is none here."""
    if len(less.lo) == len(whole.lo) and less.K == whole.K:
        b = blocks(less)
        if len(b.start) == 1 and b.exact[0] and not (b.left[0] or b.right[0]):
            # The bound is of the difference itself: nothing to subtract
            short = _exact_shortfall(less, q)
            size = float(np.sum(less.n))
            return None if short is None else not_below_rounding(short, size)
    here, slack = log_likelihood(whole, p)
    if not np.isfinite(here):
        return None
    if not len(less.lo):
        return max(-here, 0.0) + slack
    b = blocks(less)
    easy = b.left | b.right
    if other is None and not np.all(easy | b.exact):
        return None
    top = 0.0
    side = easy[b.of]
    if side.any():
        rows = less.take(side)
        top, more = _one_sided_ceiling(rows, b.left[b.of][side], q)
        slack += more
    for k in np.flatnonzero(~easy):
        rows = _block_rows(less, b, int(k))
        mass = q[b.start[k] : b.end[k] + 1]
        if other is not None and not b.exact[k]:
            high = other(b, int(k))
            if high is None:
                return None
            top += high
            continue
        short = _exact_shortfall(rows, mass)
        if short is None:
            return None
        there, more = log_likelihood(rows, mass)
        top += there + short
        slack += more
    return float(not_below_rounding(max(top - here, 0.0) + slack, here))


def _untruncated_gap(rows: Rows, p: npt.NDArray) -> float:
    """The most that a distribution's log-likelihood can be above that of the
    masses ``p``, for rows that are not truncated: the log-likelihood is
    concave in the masses, so it is at most the units times the excess of the
    greatest directional derivative over 1 (as
    ``_bivariate_npmle.most_below``, with the rounding in it). Infinite where
    a row has no probability."""
    support = Runs(rows.lo, rows.hi, rows.K)
    S = support.sums(p)
    if not np.all(S > 0):
        return np.inf
    units = float(np.sum(rows.n))
    most = float(support.cover(rows.n / S).max())
    slack = 4.0 * support.slack + 8.0 * _EPS
    off = abs(float(np.sum(p)) - 1.0) + (rows.K + 30.0) * _EPS
    return max(most - units, 0.0) + most * slack + units * off


def _block_rows(rows: Rows, b: Blocks, k: int) -> Rows:
    first, size = int(b.start[k]), int(b.end[k] - b.start[k] + 1)
    return rows.take(b.of == k).between(first, size)


def _moved(less: Rows, q: npt.NDArray) -> npt.NDArray:
    """The masses ``q`` taken on to the maximum, a block at a time, each
    block keeping its share."""
    b = blocks(less)
    q = q.copy()
    for k in range(len(b.start)):
        at = slice(b.start[k], b.end[k] + 1)
        mass, rows = q[at], _block_rows(less, b, int(k))
        share = mass.sum()
        if not share > 0:
            continue
        if b.left[k]:
            new = _polish_few(rows, mass)
        elif b.right[k]:
            back = rows.K - 1
            turned = Rows(
                back - rows.hi,
                back - rows.lo,
                back - rows.wh,
                back - rows.wl,
                rows.n,
                rows.K,
            )
            new = _polish_few(turned, mass[::-1])[::-1]
        elif b.exact[k]:
            new = _polish_exact(rows, mass / share)
        else:
            continue
        # (one block alone is compared by the caller)
        alone = len(b.start) == 1
        if np.all(np.isfinite(new)) and (alone or _as_high(rows, new, mass)):
            q[at] = new * share
    return q


def _spread_back(
    given: Rows,
    whole: Rows,
    atoms: npt.NDArray,
    pieces: npt.NDArray,
    q: npt.NDArray,
) -> npt.NDArray:
    """Masses for the rows ``given`` from those, ``q``, on the ``pieces`` that
    :func:`simplify` left of the ``atoms`` of the ``whole``."""
    better = np.zeros(given.K)
    if q.sum() > 0:
        better[pieces] = q / q.sum()
    # What the rows left out need: mass where it is free, or next to none
    free = atoms[_free_pieces(whole) > 0]
    better[free] = np.maximum(better[free], 1.0 / given.K)
    bare = Runs(given.lo, given.hi, given.K).sums(better) <= 0
    better[given.lo[bare]] = 1e-12
    return better / better.sum()


class Search(NamedTuple):
    """What :func:`search` found."""

    #: The most that any masses can be above those given, or ``None``
    gap: "float | None"
    #: Whether some masses are the best is shown
    exists: bool
    #: Better masses, if any were met, and by how much
    better: "npt.NDArray | None"
    by: float
    #: The boxes that were looked at
    boxes: int
    #: Why there is no gap (``_window_ceiling.Ceiling.stopped``), and the
    #: most different windows that a block has
    stopped: str
    windows: int
    #: Whether the EM goes from the masses given to the better ones: the
    #: search stopped short of its own peak
    short: bool


def search(
    lo: npt.NDArray,
    hi: npt.NDArray,
    wl: npt.NDArray,
    wh: npt.NDArray,
    n: npt.NDArray,
    p: npt.NDArray,
) -> Search:
    """As :func:`prove`, but for blocks of censored rows with windows closed
    on both sides too, by the slower ceiling of ``_window_ceiling``."""
    from ._window_ceiling import Windows, window_ceiling

    p = np.asarray(p, dtype=float)
    given = Rows(lo, hi, wl, wh, np.asarray(n, dtype=float), len(p))
    if not np.all(given.n > 0):
        given = given.take(given.n > 0)
    whole, atoms = _reduced(lo, hi, wl, wh, n, len(p))
    less, among = simplify(whole)
    pieces = atoms[among]
    q, exists, boxes = p[pieces].copy(), [], []
    near, stopped, windows = q.copy(), [], [0]

    def ceiling(b: Blocks, k: int) -> "float | None":
        at = slice(b.start[k], b.end[k] + 1)
        share = q[at].sum()
        rows = _block_rows(less, b, k)
        found = window_ceiling(rows, q[at] + 1e-12 * share)
        problem = Windows(rows)
        climbed = problem.climb(q[at] + 1e-12 * share, 20000)
        if problem.value(climbed) >= problem.value(found.p) - 1e-7:
            near[at] = found.p * share
        q[at] = found.p * share
        stopped.append(found.stopped)
        windows.append(len(problem.N))
        exists.append(found.exists)
        boxes.append(found.boxes)
        return found.top

    gap = _gap(given, less, p, p[pieces], ceiling)
    here, slack = log_likelihood(given, p)
    better = _spread_back(given, whole, atoms, pieces, q)
    there, more = log_likelihood(given, better)
    by = there - here - slack - more
    # (a block of the other kinds has a best answer of its own or not)
    sure = bool(exists) and all(exists) and len(blocks(less).start) == 1
    return Search(
        gap,
        sure and carries_over(whole, less, among),
        better if by > PROVEN_WITHIN else None,
        max(by, 0.0),
        sum(boxes),
        next(filter(None, stopped), ""),
        max(windows),
        bool(np.array_equal(near, q)),
    )


def prove(
    lo: npt.NDArray,
    hi: npt.NDArray,
    wl: npt.NDArray,
    wh: npt.NDArray,
    n: npt.NDArray,
    p: npt.NDArray,
    move: bool = True,
) -> Answer:
    """How far the masses ``p`` on the pieces can be below the most likely
    distribution, for rows with supports ``[lo, hi]`` in windows ``[wl,
    wh]`` (piece indices) and counts ``n``, whose likelihood is known to have
    a maximum. With ``move``, masses more than ``PROVEN_WITHIN`` short are
    taken on to the maximum, if that proves better ones.

    Examples
    --------
    Three units, the second seen only from the second piece on:

    >>> import numpy as np
    >>> from surpyval.univariate.nonparametric._npmle_proof import prove
    >>> at, end = np.array([0, 1, 2]), np.array([2, 2, 2])
    >>> wl, n = np.array([0, 1, 0]), np.ones(3)
    >>> prove(at, at, wl, end, n, np.ones(3) / 3, move=False).gap < 1e-6
    False
    >>> answer = prove(at, at, wl, end, n, np.ones(3) / 3)
    >>> answer.p.round(4)
    array([0.5 , 0.25, 0.25])
    >>> answer.gap < 1e-12, answer.moved
    (True, True)
    """
    p = np.asarray(p, dtype=float)
    given = Rows(lo, hi, wl, wh, np.asarray(n, dtype=float), len(p))
    if not np.all(given.n > 0):
        given = given.take(given.n > 0)
    if not (np.any(wl > 0) or np.any(wh < len(p) - 1)):
        first = _untruncated_gap(given, p)
        if first <= PROVEN_WITHIN:
            return Answer(p, first, False)
    whole, atoms = _reduced(lo, hi, wl, wh, n, len(p))
    less, among = simplify(whole)
    # The pieces that are left, among those given. (The masses may have some
    # on the others, which the ceiling need not know of.)
    pieces = atoms[among]
    gap = _gap(given, less, p, p[pieces])
    if not move or (gap is not None and gap <= PROVEN_WITHIN):
        return Answer(p, gap, False)
    q = p[pieces]
    # (a piece that the search left without mass it may need)
    q = np.maximum(q, 1e-9 * q.sum() / len(q)) if q.sum() > 0 else q + 1.0
    if len(less.lo):
        with np.errstate(all="ignore"):
            q = _moved(less, q)
    better = _spread_back(given, whole, atoms, pieces, q)
    new = _gap(given, less, better, better[pieces])
    if (
        new is None
        or (gap is not None and new >= gap)
        or not _as_high(given, better, p)
    ):
        return Answer(p, gap, False)
    return Answer(better, new, True)
