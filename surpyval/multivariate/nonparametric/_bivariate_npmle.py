r"""The non-parametric maximum likelihood estimate of the joint distribution
of two lifetimes, each exactly observed or left, right or interval
censored: the support, the masses and what the data leave undetermined.

Setting
-------
Each row says its pair of lifetimes lies in a *box*, an interval in each
series. With a probability :math:`P` the log-likelihood is
:math:`\sum_i n_i \log P(B_i)`.

Every interval is written as a run of *slots* (:class:`Slots`): with the
distinct finite times :math:`v_0 < v_1 < \dots` of a series, slot 0 is
:math:`(-\infty, v_0)`, slot :math:`2k + 1` the point :math:`\{v_k\}` and
slot :math:`2k + 2` the open gap after it. An exact time is one slot, and
:math:`(l, r]` runs from the gap after :math:`l` to the point :math:`r`, so
open and closed ends, ties and exact times are integer comparisons, and
nothing depends on a tolerance.

1. The support
--------------
The likelihood only counts which boxes hold each piece of the mass, so mass
at a point held by the boxes :math:`C` may be moved to any point whose boxes
include all of :math:`C` without lowering it. The mass is therefore on the
places whose set of boxes is as large as possible, the *maximal
intersections*: a non-empty intersection :math:`M` of boxes that every other
box either holds or misses (Betensky and Finkelstein 1999; Gentleman and
Vandal 2002). Boxes that meet two by two all share a point (true of
intervals, so of boxes), so they are also the maximal cliques of the graph
that joins boxes that meet.

:func:`maximal_intersections` finds them all. The lower corner of one is
:math:`(a, b)`, :math:`a` where some box starts in the first series and
:math:`b` where some box starts in the second, both boxes holding it. For
each such corner let :math:`C` be the boxes that hold it and :math:`M` their
intersection, whose lower corner is :math:`(a, b)`. :math:`M` is maximal
exactly when the number of boxes that meet :math:`M` is the size of
:math:`C`: a box outside :math:`C` that meets :math:`M` could be added, and
if none does every box holds :math:`M` or misses it. Two corners never give
the same :math:`M`, so none is found twice. At most :math:`N^2` corners are
tried, each against the boxes alive at :math:`a`.

2. The masses
-------------
With :math:`A_{ik} = 1` where box :math:`i` holds maximal intersection
:math:`k` and :math:`w_i = n_i / N`, the masses maximise
:math:`\sum_i w_i \log (A p)_i` over the probability simplex, a concave
problem. Its dual is to maximise :math:`\sum_i w_i \log v_i` subject to
:math:`A^T v \le 1`, and the two are solved together
by Newton steps on

.. math::
    A p = w / v, \qquad A^T v + z = 1, \qquad p_k z_k = \mu,

with :math:`\mu` falling to 0 (a primal-dual interior-point method;
:func:`solve_masses`).

The answer is certified by itself, whatever path led to it: with
:math:`D_k = \sum_i w_i A_{ik} / (A p)_i`, concavity gives
:math:`\ell(q) - \ell(p) \le N (\max_k D_k - 1)` for every :math:`q`, and
the right side is 0 exactly at the maximum (the Karush-Kuhn-Tucker
conditions). That is the ``gap`` :func:`certificate` computes from the masses
alone.

3. What the data do not determine
---------------------------------
Two things (the names are Gentleman and Vandal's):

- *Representational* non-uniqueness: where in its maximal intersection a
  mass lies. The likelihood never sees it.
- *Mixture* non-uniqueness: the masses themselves. The probability of each
  box, :math:`u = A p`, is the same at every maximum (the logarithm is
  strictly concave), but different masses can give the same :math:`u`, which
  one lifetime's intervals never allow. The maxima are exactly the
  :math:`p \ge 0` with :math:`A p = u`: a point, or a polytope.
  :class:`Face` holds that set, decides whether it is a point, and gives the
  least and the greatest value over it of any sum of masses, by linear
  programming.

Following :math:`\mu` to 0 ends at the *analytic centre* of that set, the
maximum with the largest product of masses. It depends on nothing arbitrary
(not on the order of the rows, nor on a starting point), and is the one
reported, beside the range.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import numpy.typing as npt

from surpyval.utils.linalg import finite_svd

#: The certificate a verified maximum meets, per unit: the log-likelihood is
#: within ``N * GAP_TOL`` of its maximum.
GAP_TOL = 1e-9
#: The certificate the search aims for: far inside ``GAP_TOL``, so that the
#: maximal intersections with mass stand clear of those without.
_AIM = 1e-12
#: Self-consistency steps before the interior-point search.
_EM_STEPS = 50
#: Steps of the interior-point search before it gives up.
MAX_ITER = 200
#: A maximal intersection with ``1 - D_k`` above this holds no mass at any
#: maximum (it could hold at most ``gap / SLACK``).
SLACK = 1e-6
#: A singular value this far below the largest is 0.
_RANK = 1e-9


class Slots(NamedTuple):
    """Each row's box as runs of slots: ``lo`` and ``hi``, both ``(N, 2)``
    and inclusive, and the finite times ``v`` of each series."""

    lo: npt.NDArray
    hi: npt.NDArray
    v: tuple[npt.NDArray, npt.NDArray]


def to_slots(lower: npt.NDArray, upper: npt.NDArray) -> Slots:
    """The boxes ``(lower, upper]`` as :class:`Slots` (``lower == upper``
    is an exact time), both of shape ``(N, 2)``, their ends infinite where
    the lifetime is not bounded on that side."""
    lo = np.empty(lower.shape, dtype=np.int64)
    hi = np.empty(lower.shape, dtype=np.int64)
    v = []
    for d in range(2):
        a, b = lower[:, d], upper[:, d]
        ends = np.concatenate([a, b])
        times = np.unique(ends[np.isfinite(ends)])
        v.append(times)
        at_a = 2 * np.searchsorted(times, a) + 1
        at_b = 2 * np.searchsorted(times, b) + 1
        lo[:, d] = np.where(a == b, at_a, at_a + 1)
        lo[np.isneginf(a), d] = 0
        hi[:, d] = np.where(np.isposinf(b), 2 * len(times), at_b)
    return Slots(lo, hi, (v[0], v[1]))


def from_slots(
    lo: npt.NDArray, hi: npt.NDArray, v: tuple[npt.NDArray, npt.NDArray]
) -> npt.NDArray:
    """Boxes of slots as times, shape ``(K, 2, 2)``: ``out[k, d]`` is
    ``(lower, upper]`` in series ``d``, or an exact time where the two are
    equal."""
    out = np.empty((len(lo), 2, 2))
    for d in range(2):
        # The time at or before a start, at or after an end
        ends = np.concatenate([[-np.inf], v[d], [np.inf]])
        a, b = lo[:, d], hi[:, d]
        out[:, d, 0] = ends[(a + 1) // 2]
        out[:, d, 1] = ends[b // 2 + 1]
    return out


def maximal_intersections(
    lo: npt.NDArray, hi: npt.NDArray
) -> tuple[npt.NDArray, npt.NDArray]:
    """The maximal intersections of the boxes ``[lo, hi]`` (inclusive
    integers, ``(N, 2)``), as boxes of the same form, sorted by lower
    corner. See section 1 of the module docstring."""
    rows = np.unique(np.column_stack([lo, hi]), axis=0)
    s1, s2, e1, e2 = rows.T
    out = []
    for a in np.unique(s1):
        alive = (s1 <= a) & (a <= e1)
        t2, f1, f2 = s2[alive], e1[alive], e2[alive]
        starts = np.unique(t2)
        # Corners by the boxes that hold them
        holds = (t2 <= starts[:, None]) & (starts[:, None] <= f2)
        corner = (holds & (s1[alive] == a)).any(axis=1)
        starts, holds = starts[corner], holds[corner]
        big = np.iinfo(np.int64).max
        end1 = np.where(holds, f1, big).min(axis=1)
        end2 = np.where(holds, f2, big).min(axis=1)
        # Among the boxes that reach a at all
        later = e1 >= a
        meets = (
            (s1[later] <= end1[:, None])
            & (s2[later] <= end2[:, None])
            & (e2[later] >= starts[:, None])
        ).sum(axis=1)
        keep = meets == holds.sum(axis=1)
        out.append(
            np.column_stack(
                [np.full(keep.sum(), a), starts[keep], end1[keep], end2[keep]]
            )
        )
    found = np.concatenate(out)
    return found[:, :2], found[:, 2:]


def coverage(
    lo: npt.NDArray, hi: npt.NDArray, m_lo: npt.NDArray, m_hi: npt.NDArray
) -> npt.NDArray[np.bool_]:
    """``A``: whether box ``i`` holds maximal intersection ``k``."""
    out = np.ones((len(lo), len(m_lo)), dtype=bool)
    for d in range(2):
        out &= lo[:, d : d + 1] <= m_lo[None, :, d]
        out &= hi[:, d : d + 1] >= m_hi[None, :, d]
    return out


def certificate(
    A: npt.NDArray, w: npt.NDArray, p: npt.NDArray
) -> tuple[npt.NDArray, float]:
    """``(D, gap)`` of the masses ``p``: ``D_k`` is the derivative of the
    mean log-likelihood in the mass of ``k``, and the mean log-likelihood
    is at most ``gap = max D - 1`` below its maximum. ``gap`` is infinite
    where a row has probability 0."""
    u = A @ p
    if not np.all(u > 0):
        return np.full(A.shape[1], np.inf), np.inf
    D = (w / u) @ A
    return D, max(float(D.max()) - 1.0, 0.0)


def most_below(A: npt.NDArray, n: npt.NDArray, p: npt.NDArray) -> float:
    r"""The most by which the log-likelihood :math:`\sum_i n_i \log (A
    p)_i` of the masses ``p`` can be below that of any distribution: the
    certificate of section 2, for the ``N`` units together and with the
    rounding of its own calculation in it.

    With :math:`s = \sum_k p_k` (1 but for rounding) the masses are the
    distribution :math:`p / s`, and :math:`\log x \le x - 1` gives, for
    every distribution :math:`q`,

    .. math::
        \ell(q) - \ell(p / s) \le N \log s
        + \sum_i n_i \Big(\frac{(A q)_i}{(A p)_i} - 1\Big)
        \le N \Big(\max_k \sum_i \frac{n_i}{N}
        \frac{A_{ik}}{(A p)_i} - 1 + |s - 1|\Big).

    Every sum here is of numbers of one sign, taken pairwise (numpy's sum
    along rows that lie together in memory): with ``m`` terms each is
    right to a share of :math:`(25 + \log_2 m)` units of rounding, so
    ``100 + 4 log2`` of the most terms covers both, the divisions and the
    last sums."""
    A = np.ascontiguousarray(A, dtype=float)
    N = float(np.sum(n))
    u = (A * p).sum(axis=1)
    if not np.all(u > 0):
        return np.inf
    D = (np.ascontiguousarray(A.T) * (n / u)).sum(axis=1)
    slack = (100.0 + 4.0 * np.log2(max(A.shape))) * np.finfo(float).eps
    most = float(D.max())
    out = max(most - N, 0.0) + most * slack
    return out + N * (abs(float(np.sum(p)) - 1.0) + slack)


class Solution(NamedTuple):
    p: npt.NDArray
    D: npt.NDArray
    gap: float
    iters: int


def _longest(x: npt.NDArray, dx: npt.NDArray) -> float:
    """The longest step up to 1 that keeps ``x + step dx > 0``."""
    down = dx < 0
    if not down.any():
        return 1.0
    return min(1.0, 0.995 * float(np.min(-x[down] / dx[down])))


def _central_path(
    A: npt.NDArray, w: npt.NDArray, max_iter: int, drop: bool = False
) -> Solution:
    """The primal-dual interior-point search of :func:`solve_masses`,
    ``mu`` falling tenfold a step (by half after a short one), which
    keeps the path near its centre.
    With ``drop``, a column whose mass is far below its slack late in the
    search is left out from there on, which only saves time: the
    certificate is over every column."""
    from scipy.linalg import LinAlgError, cho_factor, cho_solve

    everything = A
    K = A.shape[1]
    at = np.arange(K)
    # Self-consistency (EM) steps for a start: the dual point their masses
    # give, scaled to be feasible, and no mass far off the path there
    p = np.full(K, 1.0 / K)
    for _ in range(min(_EM_STEPS, max_iter)):
        p = p * ((w / (A @ p)) @ A)
    best = Solution(p, *certificate(A, w, p), 0)
    v = 0.95 * w / (A @ p) / float(best.D.max())
    z = 1.0 - v @ A
    p = np.maximum(p, float(p @ z) / K / z)
    held = iters = 0
    step = 1.0
    for iters in range(1, max_iter + 1):
        mean = float(p @ z) / len(p)
        # Once the aim is met, a few steps with mu held centre the answer
        met = best.gap <= _AIM
        mu = mean if met else (0.1 if step > 0.5 else 0.5) * mean
        target = mu / z - p
        try:
            H = (A * (p / z)) @ A.T
            H[np.diag_indices_from(H)] += w / v**2
            dv = cho_solve(cho_factor(H), w / v - A @ p - A @ target)
        except (LinAlgError, ValueError):
            break
        slope = dv @ A
        dp = target + p / z * slope
        p = p + _longest(p, dp) * dp
        step = min(_longest(z, -slope), _longest(v, dv))
        v = v + step * dv
        z = z - step * slope
        if not (np.isfinite(p).all() and (z > 0).all() and mu > 0):
            break
        q = np.zeros(K)
        q[at] = p / p.sum()
        D, gap = certificate(everything, w, q)
        if gap < best.gap or (met and gap <= 10 * _AIM):
            best = Solution(q, D, gap, iters)
        held += met
        if held == 3:
            break
        if drop and gap < 1e-2:
            stay = p > 1e-2 * z
            if stay.sum() < 0.8 * len(p) and A[:, stay].any(axis=1).all():
                A, p, z, at = A[:, stay], p[stay], z[stay], at[stay]
    return best._replace(iters=iters)


def solve_masses(
    A: npt.NDArray, w: npt.NDArray, max_iter: int = MAX_ITER
) -> Solution:
    """The masses ``p`` that maximise ``sum_i w_i log (A p)_i`` over the
    simplex (``w`` sums to 1), with their certificate: section 2 of the
    module docstring. The result's ``gap`` says whether the search got
    there: it is above ``GAP_TOL`` where ``max_iter`` ran out first.

    The search leaves a trace of mass (of order ``mu``) where there is
    none. Those are set to 0, the rest solved for again on their own, and
    the answer kept if its certificate, over all of them, is met."""
    A = np.asarray(A, dtype=float)
    K = A.shape[1]
    if K == 1:
        p = np.ones(1)
        return Solution(p, *certificate(A, w, p), 0)
    found = _central_path(A, w, max_iter, drop=True)
    if found.gap > GAP_TOL:
        # (a column dropped too soon, or the search out of steps)
        found = _central_path(A, w, max_iter)
    if found.gap > GAP_TOL:
        return found
    # Centred over every one that could hold mass at a maximum ...
    found = _on_their_own(A, w, 1.0 - found.D <= SLACK, max_iter, found)
    # ... and then only those that stand clear of 0
    for held in (found.p > 1e-5, found.p > 1.0 - found.D):
        clear = _on_their_own(A, w, held, max_iter, found)
        if clear is not found:
            found = clear
            break
    return _polish(A, w, found)


def _polish(A: npt.NDArray, w: npt.NDArray, found: Solution) -> Solution:
    """``found`` to round-off. A log-likelihood within ``1e-12`` of its
    maximum leaves the masses about ``1e-6`` from it, so among those with
    mass, where nothing binds, a few Newton steps take the gradient to 0,
    and then a few more, along the directions the likelihood does not see,
    take their product to its largest. Kept if every mass stays above 0 and
    the certificate is as good."""
    held = found.p > 0
    B, p = A[:, held], found.p[held]
    for _ in range(4):
        u = B @ p
        _, s, Vt = finite_svd(np.sqrt(w)[:, None] / u[:, None] * B)
        rank = int(np.sum(s > _RANK * s[0]))
        V = Vt[:rank]
        p = p + ((V @ ((w / u) @ B - 1.0)) / s[:rank] ** 2) @ V
        if not (p > 0).all():
            return found
    free = Vt[rank:]
    for _ in range(50 if len(free) else 0):
        F = free / p
        dy = np.linalg.solve(F @ F.T, F.sum(axis=1))
        dp = dy @ free
        p = p + _longest(p, dp) * dp
        if np.abs(dp).max() < 1e-14:
            break
    out = np.zeros(len(found.p))
    out[held] = p / p.sum()
    D, gap = certificate(A, w, out)
    if gap > max(found.gap, _AIM):
        return found
    return Solution(out, D, gap, found.iters)


def _on_their_own(
    A: npt.NDArray,
    w: npt.NDArray,
    held: npt.NDArray[np.bool_],
    max_iter: int,
    found: Solution,
) -> Solution:
    """The maximum with mass on ``held`` alone, if its certificate over all
    of them is met; ``found`` otherwise."""
    if held.all() or not A[:, held].any(axis=1).all():
        return found
    p = np.zeros(A.shape[1])
    p[held] = (
        _central_path(A[:, held], w, max_iter).p if held.sum() > 1 else 1.0
    )
    D, gap = certificate(A, w, p)
    return Solution(p, D, gap, found.iters) if gap <= GAP_TOL else found


class Face:
    """The set of all maxima, ``{p >= 0 : A p = u}`` (section 3 of the
    module docstring), from one of them.

    Attributes
    ----------
    can : numpy.ndarray of bool
        The maximal intersections that could hold mass at some maximum.
    identified : numpy.ndarray of bool
        Whether each one's mass is the same at every maximum.
    unique : bool
        Whether there is one maximum.
    """

    def __init__(self, A: npt.NDArray, p: npt.NDArray, D: npt.NDArray) -> None:
        self.K = len(p)
        self.can = (1.0 - D <= SLACK) | (p > 0)
        self._at = np.flatnonzero(self.can)
        # (rows that hold the same of these say the same)
        rows = np.unique(A[:, self._at], axis=0).astype(float)
        self._rows, self._p = rows, p[self._at]
        free = self._free(np.ones(len(self._at), dtype=bool))
        if free.any():
            held = self._p > 0
            if not held.all():
                # Of those with no mass here, can any have some?
                more = self._extreme((~held).astype(float), 1.0)
                if more <= 1e-7:
                    free = self._free(held)
        self.identified = np.ones(self.K, dtype=bool)
        self.identified[self._at] = ~free
        self.unique = not bool(free.any())

    def _free(self, among: npt.NDArray) -> npt.NDArray:
        """Which masses move along some direction that leaves every row's
        probability as it is, the others outside ``among`` held at 0."""
        out = np.zeros(len(among), dtype=bool)
        cols = np.flatnonzero(among)
        if not len(cols):
            return out
        _, s, Vt = finite_svd(self._rows[:, cols], full_matrices=True)
        rank = int(np.sum(s > _RANK * s[0]))
        out[cols] = (np.abs(Vt[rank:]) > 1e-9).any(axis=0)
        return out

    def _extreme(self, cost: npt.NDArray, sign: float) -> float:
        """The greatest (``sign`` 1) or least (-1) ``cost @ p`` over the
        set, among the ones in ``can``."""
        from scipy.optimize import linprog

        res = linprog(
            -sign * cost,
            A_eq=self._rows,
            b_eq=self._rows @ self._p,
            bounds=(0, None),
            method="highs",
        )
        here = float(cost @ self._p)
        if res.status != 0:  # pragma: no cover - feasible and bounded
            raise RuntimeError(
                "The range over the maxima could not be computed "
                f"({res.message})."
            )
        # (never on the wrong side of the maximum we have, by round-off)
        found = -sign * float(res.fun)
        return max(found, here) if sign > 0 else min(found, here)

    def extremes(self, cost: npt.NDArray, greatest: bool) -> npt.NDArray:
        """The greatest or least value over every maximum of each row of
        ``cost @ p``, ``cost`` of shape ``(Q, K)``."""
        cost = np.asarray(cost, dtype=float)[:, self._at]
        here = cost @ self._p
        if self.unique:
            return here
        sign = 1.0 if greatest else -1.0
        moves = np.flatnonzero(~self.identified[self._at])
        seen: dict[bytes, float] = {}
        for q in range(len(cost)):
            # A sum that holds none, or all, of the free masses alike
            if np.ptp(cost[q]) == 0 or not cost[q, moves].any():
                continue
            key = cost[q].tobytes()
            if key not in seen:
                seen[key] = self._extreme(cost[q], sign)
            here[q] = seen[key]
        return here
