r"""The exact gradient of the joint likelihood with every item's nodes
placed at the parameters asked for (#1775), for the likelihood-ratio
searches (:func:`._bounds.region`) to take in place of differences.

An item's integral on its adaptive grid (:func:`._likelihood.place`) is

    F(theta) = log sum_k exp(logw_k) f(b_k; theta) det R,
    b_k = m + sqrt(2) R z_k,

with ``m(theta)`` the integrand's mode and ``R R' = H(m, theta)^-1`` its
Gauss-Newton curvature inverted, so its derivative has three parts:

- the integrand's own, the nodes held: autograd's, of ``neg_ll_at``;
- the mode's movement. ``m`` solves ``g(m, theta) = 0``, ``g`` the gradient
  of the mode search's objective, so by the implicit function theorem
  ``dm = -J^-1 (dg/dtheta) dtheta``, ``J = dg/db``;
- the root's. ``dR = -R Phi(R' dH R)``, ``Phi`` the lower triangle with
  half the diagonal (the derivative of a Cholesky factor, here of an
  inverse), and ``dH`` is ``H``'s own in ``theta`` and through ``m``.

Autograd gives the derivative of the likelihood in the nodes in the same
backward pass as in the parameters; the chain is followed back from there,
to weights ``lam`` on ``g`` and ``bar_H`` on ``H`` with

    dF = (the nodes held) + d_theta [lam . g + bar_H : H] at b = m held.

That bracket is one evaluation of the mode search's objective
(:func:`._likelihood._mode_objective`, whatever the model: links, causes,
markers, AFT), and is differentiated by central differences: 2 evaluations
a parameter in place of the 2 whole likelihoods, each with its own mode
search, that a difference of ``F`` takes. The last two parts are as small
as the quadrature's own error (an exact integral does not depend on its
nodes), so what the differences lose is far below what a difference of
``F`` does.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import autograd
import numpy as np
import numpy.typing as npt

from . import _likelihood
from ._likelihood import (
    Apart,
    JointArrays,
    Model,
    _mode_objective,
    adaptive_nodes,
    apart,
    gh_grid,
    neg_ll_at,
    numeric_theta,
)
from ._ranges import POINTS

#: The relative step of the central differences: the cube root of the
#: machine's precision, about.
_STEP = 6e-6

#: The relative step of a one-sided difference, whose error is in the
#: step's square and the round-off's share larger.
_SIDE_STEP = 1e-4


def _step(
    value: float, size: float, bounds: tuple[float | None, float | None]
) -> float:
    """The difference's step at ``value`` for a parameter of that
    ``size``, at most half way to an end of its range."""
    room = [abs(value - end) / 2 for end in bounds if end is not None]
    return min([_STEP * max(abs(value), size), *room])


def bounded_differences(
    f: Callable[[npt.NDArray], float],
    at: npt.NDArray,
    which: npt.NDArray,
    size: npt.NDArray,
    bounds: list,
) -> npt.NDArray:
    """The derivatives of ``f`` at ``at`` in its entries ``which``, by
    central differences, or, where an end of the parameter's range is
    nearer than a step, by the three-point one-sided difference away from
    it."""
    out = np.empty(len(which))

    def moved(j: int, by: float) -> float:
        there = at.copy()
        there[j] += by
        return f(there)

    here: float | None = None
    for k, j in enumerate(which):
        h = _STEP * max(abs(at[j]), size[j])
        low, high = bounds[j]
        if low is not None and at[j] - h < low:
            side = _SIDE_STEP * size[j]
        elif high is not None and at[j] + h > high:
            side = -_SIDE_STEP * size[j]
        else:
            out[k] = (moved(j, h) - moved(j, -h)) / (2 * h)
            continue
        here = f(at) if here is None else here
        out[k] = (4 * moved(j, side) - moved(j, 2 * side) - 3 * here) / (
            2 * side
        )
    return out


class NoGradient(Exception):
    """The gradient is not defined, or not found, at the parameters."""


class _Placed:
    """One set of items' nodes (those of the likelihood, or of the
    truncated items' chance of being in the data), ``points`` a parameter:
    the arguments of their mode search, and their modes and roots. Points
    evenly apart (``even``, :mod:`._even`) are so many that the integral does
    not depend on where they are, and count as fixed."""

    def __init__(
        self,
        model: Model,
        arrays: JointArrays,
        d: npt.NDArray,
        t: npt.NDArray,
        readings: bool,
        upper: npt.NDArray | None,
        mode: npt.NDArray,
        root: npt.NDArray,
        points: int,
    ) -> None:
        self.points = points
        self.even = points > max(POINTS, _likelihood.GH_FIT)
        self.prune = model.prune
        if points > _likelihood.GH_FIT:
            from ._even import pruned

            # (an item with a reading known as a range)
            self.prune = pruned(model)
        self.model, self.arrays = model, arrays
        self.d, self.t, self.upper = d, t, upper
        self.readings = readings
        self.mode, self.root = mode, root

    def nodes(self, theta: dict) -> tuple[npt.NDArray, npt.NDArray]:
        if self.even:
            from ._even import even_nodes

            own = self.mode, self.root
            ends = self.t, self.d, self.upper
            return even_nodes(
                theta, self.model, self.arrays, own, self.points, ends
            )
        return adaptive_nodes(self.mode, self.root, self.points, self.prune)

    def slope_and_curvature(
        self, theta: dict, b: npt.NDArray
    ) -> tuple[npt.NDArray, npt.NDArray]:
        """``g`` and ``H`` of the mode search at ``b``."""
        _, g, H = _mode_objective(
            theta,
            self.model.layout,
            self.model.path,
            self.arrays,
            b,
            self.d,
            self.t,
            self.model.centre,
            self.readings,
            self.upper,
        )
        return g, H

    def weights(
        self, theta: dict, bar_b: npt.NDArray, bar_logw: npt.NDArray
    ) -> tuple[npt.NDArray, npt.NDArray]:
        """``(lam, bar_H)`` of the module's docstring, from the
        likelihood's derivatives in the nodes ``(N, K, q)`` and in their
        log weights ``(N, K)``."""
        q = self.mode.shape[1]
        z, _ = gh_grid(q, self.points, self.prune)
        R = self.root
        # R is H's inverse's factor, unless the search widened it
        _, H = self.slope_and_curvature(theta, self.mode)
        if not np.allclose(
            np.swapaxes(R, 1, 2) @ H @ R, np.eye(q), rtol=0, atol=1e-6
        ):
            raise NoGradient
        bar_R = np.sqrt(2.0) * np.einsum("nki,kj->nij", bar_b, z)
        at = np.arange(q)
        bar_R[:, at, at] += bar_logw.sum(axis=1)[:, None] / R[:, at, at]
        P = np.tril(np.swapaxes(R, 1, 2) @ bar_R)
        P[:, at, at] *= 0.5
        P = 0.5 * (P + np.swapaxes(P, 1, 2))
        bar_H = -R @ P @ np.swapaxes(R, 1, 2)
        # The mode's: the nodes', and the curvature's through it. Along
        # each direction of the root, in which the integrand's width is 1
        bar_m = bar_b.sum(axis=1)
        J = np.empty_like(H)
        through = np.empty_like(bar_m)
        h = 1e-4
        for j in range(q):
            g1, H1 = self.slope_and_curvature(theta, self.mode + h * R[..., j])
            g0, H0 = self.slope_and_curvature(theta, self.mode - h * R[..., j])
            J[..., j] = np.einsum("nij,ni->nj", R, g1 - g0) / (2 * h)
            through[:, j] = np.einsum("nij,nij->n", bar_H, H1 - H0) / (2 * h)
        bar_z = np.einsum("nij,ni->nj", R, bar_m) + through
        lam = -np.linalg.solve(np.swapaxes(J, 1, 2), bar_z[..., None])
        return (R @ lam)[..., 0], bar_H


def neg_ll_gradient(
    own: npt.NDArray,
    internal: Callable[[Any], dict],
    model: Model,
    arrays: JointArrays,
    modes: tuple,
    size: npt.NDArray,
    bounds: list,
) -> npt.NDArray:
    """The gradient of ``neg_ll_at`` in the reported parameters ``own`` of
    ``model`` (``internal`` takes them to the internal ones), every item's
    nodes placed at them, from its ``modes``: ``((mode, root), entry)`` as
    :func:`._likelihood.find_modes` found them there, ``entry`` the
    truncated items' or ``None``. ``size`` and ``bounds``: each
    parameter's, for the differences' steps. Raises :class:`NoGradient`
    where a root is not the curvature's (widened by a floor, or the
    prior's)."""
    (mode, root), entry = modes
    points = _likelihood.GH_FIT
    # (items with a reading known as a range have more nodes than others)
    groups = apart(model, arrays, points)
    sets = []
    for rows, count in groups:
        some = arrays.take(rows)
        sets.append(
            _Placed(
                *(model, some, some.d, some.T, True, some.U),
                *(mode[rows], root[rows], count),
            )
        )
    if entry is not None:
        sub = arrays.take(arrays.truncated).of_any_cause()
        sets.append(
            _Placed(
                *(model, sub, np.zeros(len(sub.w)), sub.L, False, sub.Rt),
                *(*entry, points),
            )
        )
    here = numeric_theta(internal(own))
    with np.errstate(all="ignore"):
        nodes = [s.nodes(here) for s in sets]

    def value(own: Any, nodes: Any) -> Any:
        # (as plain tuples: autograd's boxed ones are not)
        its = [(nodes[i][0], nodes[i][1]) for i in range(len(sets))]
        items: Any = its[0]
        if len(groups) > 1:
            items = Apart((rows, its_) for (rows, _), its_ in zip(groups, its))
        placed = (items, its[-1] if entry is not None else None)
        return neg_ll_at(internal(own), model, arrays, placed)

    out, bars = autograd.grad(value, (0, 1))(own, nodes)
    out = np.array(out, dtype=float)
    if model.layout.q == 0:
        # (nothing varies: no nodes to move)
        return out
    weights = [
        (s, *s.weights(here, *bar)) for s, bar in zip(sets, bars) if not s.even
    ]

    def moved(at: npt.NDArray) -> float:
        th = numeric_theta(internal(at))
        total = 0.0
        for s, lam, bar_H in weights:
            g, H = s.slope_and_curvature(th, s.mode)
            total += float(np.sum(lam * g) + np.sum(bar_H * H))
        return total

    for j in range(own.size):
        h = _step(own[j], size[j], bounds[j])
        up, down = own.copy(), own.copy()
        up[j] += h
        down[j] -= h
        out[j] += (moved(up) - moved(down)) / (up[j] - down[j])
    if not np.all(np.isfinite(out)):
        raise NoGradient
    return out
