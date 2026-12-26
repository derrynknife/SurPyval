r"""The chain of states over whole counts that the discrete-time
multi-state model (:mod:`surpyval.multistate.discrete_time`) predicts
from, with the derivatives its bounds need.

On count ``k`` a unit in state ``a`` moves into ``b`` with chance
:math:`h_{ab}(k)` or stays, so with :math:`M_k` the matrix of those
chances (each row summing to 1) the states ``n`` counts after ``s`` are
the row :math:`p_0 M_{s+1} \cdots M_{s+n}`. On the reset clock the chances
depend on the count ``d`` since the state was entered, and the same sum
runs over the pairs (state, counts in it), a Markov chain of its own.

Every quantity bounded is :math:`g = \sum_k p_k \cdot r_k`, the chain's
distribution after ``k`` counts against a reward: 1 on a state at the last
count (its occupation probability), 1 on it at every count but the last
(the counts spent in it), or the first with the state made absorbing (the
chance of having reached it). With :math:`v_k = r_k + M_{k+1} v_{k+1}` what
is still to come from each state,

.. math::

    dg = \sum_k p_{k-1}\, dM_k\, v_k, \qquad
    d^2 g = \sum_k p_{k-1}\, d^2 M_k\, v_k
        + \sum_k \left(dp_{k-1}\, dM_k\, v_k + \text{transpose}\right),

so the gradient takes one pass forward and one back, and the Hessian the
derivative of :math:`p_k` carried forward beside them.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from surpyval.univariate.competing_risks.regression._discrete_time_engine import (  # noqa: E501
    Path,
)

__all__: list[str] = []


class Moves:
    """The chances of every move on each of the counts ``counts`` at one
    covariate row.

    ``fits[a]`` is state ``a``'s fit (an engine
    :class:`~surpyval.univariate.competing_risks.regression.
    _discrete_time_engine.Fit`), whose causes are the states ``into[a]``;
    a state with no way out has none. A state with a way out and no fit (a
    resample in which no unit was in it) has unknown chances, ``nan``.
    ``at[a]`` is where state ``a``'s coefficients are among all ``P``;
    without ``slopes`` no derivative is worked out."""

    def __init__(
        self,
        fits: list,
        into: list,
        at: list,
        P: int,
        counts: npt.NDArray,
        row: npt.NDArray,
        slopes: bool = False,
    ) -> None:
        K, C = len(fits), counts.size
        #: ``(from, count, into)``: the chance of each move, and
        #: ``(from, count)`` that of none.
        self.h = np.zeros((K, C, K))
        self.stay = np.ones((K, C))
        self.P = P
        self.at = at
        self.into = into
        #: The derivative of ``h`` in the coefficients.
        self.J = np.zeros((K, C, K, P)) if slopes else None
        self._parts: dict[int, tuple] = {}
        for a, fit in enumerate(fits):
            if len(into[a]) == 0:
                continue
            if fit is None:
                self.h[a][:, into[a]] = np.nan
                self.stay[a] = np.nan
                continue
            zs = fit.d.scaled(row)
            path = Path(counts, np.broadcast_to(zs, (C, zs.size)))
            stay, p, p1, p2, q = fit.chances(path)
            self.stay[a] = stay
            self.h[a][:, into[a]] = p[:, None] * q
            if self.J is not None:
                D = fit.blocks(path)
                # (the shares' mean of the design rows)
                mean = np.einsum("cj,cjp->cp", q, D)
                own = q[:, :, None] * (
                    (p1 - p)[:, None, None] * mean[:, None, :]
                    + p[:, None, None] * D
                )
                for j, b in enumerate(into[a]):
                    self.J[a, :, b, at[a]] = own[:, j]
                self._parts[a] = (p, p1, p2, q, D)

    def absorbing(self, b: int) -> None:
        """Make state ``b`` one that is never left."""
        self.h[b], self.stay[b] = 0.0, 1.0
        if self.J is not None:
            self.J[b] = 0.0
        self._parts.pop(b, None)

    def curvature(self, weights: npt.NDArray) -> npt.NDArray:
        """``sum weights * d2h`` over the states, counts and moves, the
        second derivatives in the coefficients."""
        out = np.zeros((self.P, self.P))
        for a, (p, p1, p2, q, D) in self._parts.items():
            w = weights[a][:, self.into[a]]
            mean = np.sum(q * w, axis=1)[:, None]
            step = (p1 - p)[:, None]
            own = q * (step * mean + p[:, None] * w)
            cross = ((p2 - 3.0 * p1 + 2.0 * p)[:, None] * mean)[:, :, None]
            cross = cross + step[:, :, None] * (w[:, :, None] + w[:, None, :])
            W = q[:, :, None] * q[:, None, :] * cross
            j = np.arange(q.shape[1])
            W[:, j, j] += own
            out[self.at[a], self.at[a]] += np.einsum(
                "cjp,cjl,clr->pr", D, W, D, optimize=True
            )
        return out


class Course:
    """How ``steps`` counts are read from the tables of :class:`Moves`:
    which row of them each count uses (``at``), and whether the chain is
    Markov in the state alone (``markov``), or in the state and the counts
    spent in it, row ``d`` then being count ``d + 1`` in the state."""

    def __init__(self, at: npt.NDArray, markov: bool) -> None:
        self.at, self.markov = at, markov
        self.steps = at.size


def _moved(p: npt.NDArray, chance: npt.NDArray) -> npt.NDArray:
    """``p`` times ``chance``, 0 where no unit is there to move (an
    unknown chance then says nothing)."""
    with np.errstate(invalid="ignore"):
        return np.where(p == 0, 0.0, p * chance)


def occupation(
    moves: Moves,
    course: Course,
    p0: npt.NDArray,
    unseen: npt.NDArray | None = None,
) -> tuple[npt.NDArray, npt.NDArray]:
    """``(steps + 1, A, K)``: the chance of each state after each number
    of counts from each of the ``(A, K)`` starts ``p0``; and
    ``(steps + 1, A)``, the largest chance so far of having been in a
    state on a count its chances of moving are not known for (``unseen``,
    ``(K, C)``)."""
    A, K = p0.shape
    N = course.steps
    out = np.empty((N + 1, A, K))
    out[0] = p0
    lost = np.zeros((N + 1, A))
    if course.markov:
        for k, c in enumerate(course.at):
            p = out[k]
            out[k + 1] = _moved(p, moves.stay[:, c]) + _moved(
                p[:, :, None], moves.h[None, :, c, :]
            ).sum(axis=1)
            if unseen is not None:
                here = p @ unseen[:, c]
                lost[k + 1] = np.maximum(lost[k], here)
        return out, lost
    p = np.zeros((A, K, N + 1))
    p[:, :, 0] = p0
    for k in range(N):
        d = k + 1
        now = p[:, :, :d]
        enters = _moved(now[..., None], moves.h[None, :, :d, :]).sum((1, 2))
        if unseen is not None:
            here = np.einsum("akd,kd->a", now, unseen[:, :d])
            lost[k + 1] = np.maximum(lost[k], here)
        p[:, :, 1 : d + 1] = _moved(now, moves.stay[None, :, :d])
        p[:, :, 0] = enters
        out[k + 1] = p[:, :, : d + 1].sum(axis=2)
    return out, lost


def functional(
    moves: Moves,
    course: Course,
    p0: npt.NDArray,
    state: int,
    summed: bool,
    hessian: bool = False,
) -> tuple[float, npt.NDArray, npt.NDArray]:
    """The chance of ``state`` after the ``course`` from the distribution
    ``p0`` (or, ``summed``, the counts spent in it over the course), with
    its gradient and, if asked, its Hessian in the coefficients."""
    P, N = moves.P, course.steps
    none = np.zeros((P, P))
    K = p0.size
    reward = np.zeros(K)
    reward[state] = 1.0
    if N == 0:
        return (
            0.0 if summed else float(p0[state]),
            np.zeros(P),
            none,
        )
    work = _markov if course.markov else _reset
    value, weights, cross = work(moves, course, p0, reward, summed, hessian)
    J = moves.J
    assert J is not None
    grad = np.einsum("acb,acbp->p", weights, J, optimize=True)
    if not hessian:
        return value, grad, none
    return value, grad, moves.curvature(weights) + cross + cross.T


def _markov(
    moves: Moves,
    course: Course,
    p0: npt.NDArray,
    reward: npt.NDArray,
    summed: bool,
    hessian: bool,
) -> tuple[float, npt.NDArray, npt.NDArray]:
    """The value, the weight of each move's chance in the gradient, and
    the Hessian's cross term, of a chain Markov in the state."""
    N, K, P = course.steps, p0.size, moves.P
    at = course.at
    v = np.zeros((N + 1, K))
    v[N] = 0.0 if summed else reward
    for k in range(N - 1, -1, -1):
        c = at[k]
        v[k] = moves.h[:, c] @ v[k + 1] + moves.stay[:, c] * v[k + 1]
        if summed:
            v[k] += reward
    weights = np.zeros_like(moves.h)
    cross = np.zeros((P, P))
    p, dp = np.array(p0, dtype=float), np.zeros((K, P))
    assert moves.J is not None
    for k in range(N):
        c = at[k]
        gain = v[k + 1][None, :] - v[k + 1][:, None]
        weights[:, c] += p[:, None] * gain
        h, stay, J = moves.h[:, c], moves.stay[:, c], moves.J[:, c]
        if hessian:
            cross += dp.T @ np.einsum("ab,abp->ap", gain, J)
            flow = p[:, None, None] * J
            dp = h.T @ dp + stay[:, None] * dp
            dp = dp + flow.sum(axis=0) - flow.sum(axis=1)
        p = p @ h + stay * p
    return float(p0 @ v[0]), weights, cross


def _reset(
    moves: Moves,
    course: Course,
    p0: npt.NDArray,
    reward: npt.NDArray,
    summed: bool,
    hessian: bool,
) -> tuple[float, npt.NDArray, npt.NDArray]:
    """:func:`_markov` on the reset clock, over the pairs of a state and
    the counts spent in it: after ``k`` counts, 0 to ``k`` of them."""
    N, K, P = course.steps, p0.size, moves.P
    h, stay, J = moves.h, moves.stay, moves.J
    assert J is not None
    v = np.zeros((N + 1, K, N + 1))
    v[N] = 0.0 if summed else reward[:, None]
    for k in range(N - 1, -1, -1):
        d = k + 1
        v[k, :, :d] = (
            h[:, :d] @ v[k + 1, :, 0] + stay[:, :d] * v[k + 1, :, 1 : d + 1]
        )
        if summed:
            v[k, :, :d] += reward[:, None]
    weights = np.zeros_like(h)
    cross = np.zeros((P, P))
    p = np.zeros((K, N + 1))
    p[:, 0] = p0
    dp = np.zeros((K, N + 1, P)) if hessian else np.zeros((0, 0, 0))
    for k in range(N):
        d = k + 1
        now = p[:, :d]
        gain = v[k + 1, :, 0][None, None, :] - v[k + 1, :, 1 : d + 1, None]
        weights[:, :d] += now[:, :, None] * gain
        if hessian:
            here = dp[:, :d]
            own = np.einsum("adb,adbp->adp", gain, J[:, :d])
            cross += here.reshape(-1, P).T @ own.reshape(-1, P)
            flow = now[:, :, None, None] * J[:, :d]
            enters = np.einsum("adb,adp->bp", h[:, :d], here)
            enters = enters + flow.sum(axis=(0, 1))
            left = stay[:, :d, None] * here - flow.sum(axis=2)
            dp[:, 1 : d + 1], dp[:, 0] = left, enters
        into = np.einsum("ad,adb->b", now, h[:, :d])
        p[:, 1 : d + 1] = stay[:, :d] * now
        p[:, 0] = into
    return float(p0 @ v[0, :, 0]), weights, cross


def ever(
    moves: Moves, p0: npt.NDArray, state: int, hessian: bool = False
) -> tuple[float, npt.NDArray, npt.NDArray]:
    """The chance of ever being in ``state`` (made absorbing) from ``p0``
    where the chances of moving are the same on every count (the tables'
    one row), with its gradient and Hessian: the absorption probability of
    the chain, a linear system over the states it can be reached from."""
    K, P = p0.size, moves.P
    h, stay = moves.h[:, 0], moves.stay[:, 0]
    none = np.zeros((P, P))
    reaches = np.zeros(K, dtype=bool)
    reaches[state] = True
    # (a state nothing is known of, in a resample, is taken as leading on:
    # its nan then shows wherever it matters)
    linked = np.isnan(h) | (h > 0)
    for _ in range(K):
        reaches |= np.any(linked & reaches[None, :], axis=1)
    U = np.flatnonzero(reaches & (np.arange(K) != state))
    v = np.zeros(K)
    v[state] = 1.0
    missing = np.isnan(stay)
    if np.any(missing[U]):
        # (only starts with no path through an unknown state have a value)
        touched = missing.copy()
        for _ in range(K):
            touched |= np.any((h > 0) & touched[None, :], axis=1)
        v[touched] = np.nan
        v[state] = 1.0
        U = U[~touched[U]]
    # (leaving from each state: the chances of moving, not 1 less staying,
    # which loses a small one's digits)
    A = np.diag(h[U].sum(axis=1)) - h[np.ix_(U, U)]
    v[U] = np.linalg.solve(A, h[U, state])
    value = float(_moved(p0, v).sum())
    if moves.J is None:
        return value, np.zeros(P), none
    visits = np.zeros(K)
    visits[U] = np.linalg.solve(A.T, p0[U])
    gain = v[None, :] - v[:, None]
    weights = np.zeros_like(moves.h)
    weights[:, 0] = visits[:, None] * gain
    J = moves.J[:, 0]
    grad = np.einsum("ab,abp->p", weights[:, 0], J)
    if not hessian:
        return value, grad, none
    # (the visits' derivative, of p0 + visits (M - I) = 0)
    flow = visits[:, None, None] * J
    push = flow.sum(axis=0) - flow.sum(axis=1)
    dvisits = np.linalg.solve(A.T, push[U])
    cross = dvisits.T @ np.einsum("ab,abp->ap", gain, J)[U]
    return value, grad, moves.curvature(weights) + cross + cross.T
