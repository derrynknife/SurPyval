"""The gradient of a product integral on its fixed grid, by its adjoint.

:func:`~surpyval.multistate._forward.evaluate` builds the transition
probabilities from the transitions' cumulative hazards and hazards at the
points of a grid. Here the same computation is run, and then backwards:
given the derivative of some function of the probabilities with respect to
them, the derivative with respect to every hazard value, in one pass
however many parameters the hazards have. The caller multiplies by the
hazards' own derivatives.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import numpy.typing as npt

from surpyval.multistate import _forward


def _from_generators(
    bar: npt.NDArray,
    values: npt.NDArray,
    frm: npt.NDArray,
    to: npt.NDArray,
    cap: float,
) -> npt.NDArray:
    """The adjoint of ``_forward._generators``: from ``bar`` (``(m, K,
    K)``) to the transitions' increments ``values``, none through one that
    was clipped."""
    out = bar[:, frm, to] - bar[:, frm, frm]
    return np.where((values >= 0.0) & (values <= cap), out, 0.0)


def _frechet_adjoint(omega: npt.NDArray, bar: npt.NDArray) -> npt.NDArray:
    """The adjoint of ``expm`` at each of ``omega`` applied to ``bar``: its
    Frechet derivative at the transpose, the upper right block of the
    exponential of a block triangular matrix."""
    k = omega.shape[1]
    T = omega.transpose(0, 2, 1)
    # (the derivative is linear in its direction: scaled to the size of a
    # small step, so that the block stays one the series takes)
    size = np.abs(bar).sum(axis=2).max(axis=1)
    scale = np.where(size > 0, size / 0.01, 1.0)[:, None, None]
    block = np.zeros((omega.shape[0], 2 * k, 2 * k))
    block[:, :k, :k] = block[:, k:, k:] = T
    block[:, :k, k:] = bar / scale
    return _forward._exponentials(block)[:, :k, k:] * scale


class _Piece:
    """One set of nodes' steps, as ``_forward._pieces_steps`` takes them,
    with what the way back needs."""

    def __init__(
        self,
        cumhaz: _forward.Hazards,
        nodes: npt.NDArray,
        frm: npt.NDArray,
        to: npt.NDArray,
        k: int,
    ) -> None:
        a, b = nodes[:-1], nodes[1:]
        mid = 0.5 * (a + b)
        self.m = a.size
        self.t_H = np.concatenate([a, mid, b])
        lo, hi = np.concatenate([a, mid]), np.concatenate([mid, b])
        self.t_r = np.concatenate(_forward.gauss_points(lo, hi))
        self.d = hi - lo
        self.frm, self.to = frm, to
        m = self.m
        H = _forward._checked(cumhaz, self.t_H)
        r = _forward._checked(cumhaz, self.t_r, True)
        self.r1, self.r2 = r[: 2 * m], r[2 * m :]
        self.dH = H[m:] - H[: 2 * m]
        self.q1 = _forward._generators(self.r1, frm, to, k, np.inf)
        self.q2 = _forward._generators(self.r2, frm, to, k, np.inf)
        comm = self.q1 @ self.q2 - self.q2 @ self.q1
        self.M = (_forward._MAGNUS * self.d**2)[:, None, None]
        self.omega = _forward._generators(self.dH, frm, to, k) + self.M * comm
        half = _forward._exponentials(self.omega)
        self.first, self.second = half[:m], half[m:]
        self.steps = self.first @ self.second

    def back(self, bar: npt.NDArray) -> tuple[npt.NDArray, npt.NDArray]:
        """From ``bar`` on ``steps`` to the derivatives with respect to
        ``H`` at ``t_H`` and the hazards at ``t_r``."""
        half = np.concatenate(
            [
                bar @ self.second.transpose(0, 2, 1),
                self.first.transpose(0, 2, 1) @ bar,
            ]
        )
        omega = _frechet_adjoint(self.omega, half)
        q1, q2 = self.q1.transpose(0, 2, 1), self.q2.transpose(0, 2, 1)
        bar1 = self.M * (omega @ q2 - q2 @ omega)
        bar2 = self.M * (q1 @ omega - omega @ q1)
        frm, to = self.frm, self.to
        r = np.concatenate(
            [
                _from_generators(bar1, self.r1, frm, to, np.inf),
                _from_generators(bar2, self.r2, frm, to, np.inf),
            ]
        )
        dH = _from_generators(omega, self.dH, frm, to, _forward._CERTAIN)
        H = np.zeros((3 * self.m, frm.size))
        H[self.m :] += dH
        H[: 2 * self.m] -= dH
        return H, r


def _chain_adjoint(steps: npt.NDArray, bar: npt.NDArray) -> npt.NDArray:
    """From ``bar`` on ``steps[0] @ ... @ steps[-1]`` to each step."""
    n, k = steps.shape[0], steps.shape[1]
    before = np.empty_like(steps)
    before[0] = np.eye(k)
    before[1:] = _forward._prefixes(steps[:-1])
    # (the transposes of what follows each step)
    after = np.empty_like(steps)
    after[n - 1] = np.eye(k)
    turned = steps[:0:-1].transpose(0, 2, 1)
    after[: n - 1] = _forward._prefixes(turned)[::-1]
    out: npt.NDArray = before.transpose(0, 2, 1) @ bar @ after
    return out


def evaluate_and_back(
    cumhaz: _forward.Hazards,
    grid: _forward.Plan,
    frm: npt.NDArray,
    to: npt.NDArray,
    k: int,
    seed: Callable[[npt.NDArray], npt.NDArray],
) -> tuple[npt.NDArray, list]:
    """``P`` as ``_forward.evaluate`` gives it (``(len(times), K, K)``),
    and for a function of it whose derivative ``seed(P)`` returns (of
    ``P``'s shape), a list of ``(t, rate, bar)``: the derivative ``bar``
    (``(len(t), n_transitions)``) of that function with respect to the
    transitions' hazards (``rate``) or cumulative hazards at ``t``."""
    top = int(grid.last.max()) + 1
    main = _Piece(cumhaz, grid.nodes[:top], frm, to, k)
    tails = [
        None if t is None else _Piece(cumhaz, t, frm, to, k)
        for t in grid.tails
    ]
    prefix = _forward._product(main.steps, k)
    out = np.empty((grid.times.size, k, k))
    chains = []
    for n, (j, tail) in enumerate(zip(grid.last, tails)):
        chain = None if tail is None else _forward._chain(tail.steps)
        chains.append(chain)
        out[n] = prefix[j] if chain is None else prefix[j] @ chain
    bar = seed(out)
    main_bar = np.zeros_like(main.steps)
    found: list = []
    for n, (j, tail) in enumerate(zip(grid.last, tails)):
        j = int(j)
        at_node = bar[n]
        chain = chains[n]
        if tail is not None and chain is not None:
            at_node = bar[n] @ chain.T
            down = _chain_adjoint(tail.steps, prefix[j].T @ bar[n])
            H, r = tail.back(down)
            found += [(tail.t_H, False, H), (tail.t_r, True, r)]
        if j:
            main_bar[:j] += _chain_adjoint(main.steps[:j], at_node)
    H, r = main.back(main_bar)
    found += [(main.t_H, False, H), (main.t_r, True, r)]
    return out, found
