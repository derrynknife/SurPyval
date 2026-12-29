r"""The likelihood-ratio bounds of a joint model by Newton's method, asked
before the search of :func:`._bounds.region`.

A bound on ``P``, a parameter or a function of the parameters, is where ``P``
is greatest (or least) on the region ``{F <= c}``, ``F`` half the deviance and
``c`` half the critical value: there

    slope of F = m slope of P,  m > 0,  F = c

(Venzon and Moolgavkar 1988 for a parameter, whose profile then crosses ``c``).
These equations take some ten likelihoods with their slopes, where a search by
constrained optimisation takes a thousand. The likelihood is the same one.

**The coordinates.** The spread of the items' path parameters is ``D = L L'``,
and the search is in the entries of ``L``, those of its diagonal of either
sign. A correlation of +-1 or a spread of 0 is a 0 there, inside the range, and
the likelihood is smooth across it (it is that of ``D``). In the spreads and
the correlations themselves it is a wall. (``L`` is not singular in the
computation: an entry of its diagonal is kept a little away from 0,
:data:`_LEAST`.)

The life is by its shape and the log of its level, ``beta (log t - log
alpha)`` at a middle age ``t``: the log hazard is a sum of the level, the shape
times the log age and the coefficients times what they go with, and the
likelihood is close to a parabola in these also where they stand for one
another. (In ``alpha`` the region is a thin crescent there.)

**The slopes** are autograd's with every item's nodes held. The integral does
not depend on where its nodes are, so what that leaves out is as small as the
grid's own error, and is counted (``Placed.grid``): where that is above
:data:`_HELD` they are the exact ones of :mod:`._gradient`. ``F`` itself is
always with the nodes placed there.

**What is checked.** The end is followed out from the estimate, over ends of
smaller regions (:data:`_LEVELS`), so that it is the first one that the
profile comes to and not another further out. By the second slopes there
the function does not go on along the region's edge. Nor does the edge go
beyond it along the coordinates' axes, where it may not be much further out
than a parabola's (:data:`_TOO_LONG`), nor do the same steps come to a further
end from the furthest of those places (:meth:`Space.around`). That no other
place is further is looked for in these ways, not shown.

A spread or a correlation whose bound is the end of its range has that
(:func:`at_an_end`). Where neither is found, :class:`NotFound` is raised, and
the search of ``region`` is run as if this one had never been asked.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import autograd
import autograd.numpy as anp
import numpy as np
import numpy.typing as npt

from surpyval.utils.linalg import finite_lstsq, finite_svd

from ._gradient import NoGradient, neg_ll_gradient
from ._likelihood import (
    neg_ll_at,
    numeric_theta,
    settled_nodes,
    unsettled_searches,
)
from .joint_model import internal_theta, reported_params

if TYPE_CHECKING:
    from .joint_model import JointModel

Array = npt.NDArray

#: The regions on the way to the one asked for, as shares of its ``c``
_LEVELS = (0.0625, 0.25, 0.5625, 1.0)
#: What may be left of the equations at the ends on the way, and at the last
#: (whose value is put right to second order for it)
_ON_THE_WAY, _LEFT = 1e-2, 1e-3
#: The most steps at one level, and at every how many of them, after the first
#: ones, the second slopes are worked out and not guessed from the steps
_STEPS, _GUESSED = 24, 4
#: The grid's error up to which the slopes are taken with the nodes held
_HELD = 1e-6
#: The step of the differences of slopes, of the parabola's unit
_BEND = 1e-2
#: How near 0 an entry of the diagonal of ``L`` may come, of the distance over
#: which ``F`` rises by about a hundredth. (``F`` is out by the square of that,
#: 1e-8; nearer, the slopes lose their digits, as one over the distance.)
_LEAST = 1e-3
#: How far above the fit's a log-likelihood may come out and still be the fit's
#: (the fit holds the nodes while it searches)
_BETTER = 1e-4
#: How far an end that is none is left for the way in which it is none, of the
#: region's size, and how often
_ASIDE, _AGAIN = 0.2, 3
#: From how many of the places all around the steps are taken again, how many
#: steps at most, and how near to the end, of half the region's size, they
#: are on their way to it
_ELSEWHERE, _OTHER_STEPS, _SAME = 3, 10, 0.2
#: How many times as far as the estimate's parabola has it the edge may be
#: along an axis. Further, and the region has room for ends that the steps do
#: not come to: with 15 items at 99% and one at 1.98, a second branch of the
#: profile, with the marker's effect turned round, went further. Past the first
#: of these the steps are taken from all the places around that are beyond the
#: estimate. (With 25 items and more it was below 1.4.)
_LONG, _TOO_LONG = 1.25, 1.5
#: An end this far aside of straight out from the estimate, in lengths of the
#: region's, is one the steps turned away to: there the profile is looked at
#: this share of the way beyond the end, by so many steps from each start.
_TURNED, _BEYOND, _LOOKS = 0.2, 0.02, 12


class NotFound(Exception):
    """There is no bound here; what it says is why."""


class Space:
    """``F`` of a fit in coordinates ``z`` in which it is ``|z|^2 / 2`` near
    the estimate."""

    def __init__(self, model: JointModel, best: float) -> None:
        self.model, self.best = model, best
        self.lock = threading.RLock()
        self.arrays, self.refs = model._fit_data.arrays, model._refs
        self.params = np.asarray(model.params, dtype=float)
        self.mask = model._estimated_of((), None)
        self.lik = model._likelihood_model(model._sub_layout((), None))
        layout = self.layout = self.lik.layout
        if self.lik.laplace or self.lik.steep or not layout.q:
            raise NotFound("the integral is of another kind")
        first = layout.P + layout.n_shifts
        self.diagonal = np.arange(first, first + layout.q)
        after = self.diagonal[-1] + 1
        self.lower = np.arange(after, after + len(layout.lower))
        self.column = np.array([c for _, c in layout.lower], dtype=int)
        life = first + layout.n_spread + layout.n_markers
        slots = np.array([[0, 1]])
        if layout.n_causes > 1:
            slots = layout.cause_slots[:, :2]
        #: Where each cause's ``log alpha`` and ``log beta`` are, and its
        #: level and shape in these coordinates
        self.scale, self.shape = life + slots.T
        self.age = float(np.median(np.log(self.arrays.T[self.arrays.T > 0])))
        self.starts: tuple = (None, None)
        self.edges: dict[float, list[Array]] = {}
        self.w_hat = self._at_the_fit()
        self.W = np.eye(self.w_hat.size)
        # (a spread of 0 has no size of its own to go by, yet)
        rows = self._rows()
        mean = 1e-3 * np.abs(self.w_hat[list(layout.varying)]) + 1e-9
        self.least = 1e-6 * np.where(rows > 0, rows, mean)
        at_fit = self.F(np.zeros(self.w_hat.size))
        if not abs(at_fit) < 1e-5:
            raise NotFound("the likelihood is not the fit's at the fit")
        self.starts = self.last[0], self.last[1]
        self._scale()

    def _at_the_fit(self) -> Array:
        """The estimate: the entries of ``Layout.pack``, but the diagonal of
        ``L`` itself and not its log."""
        model, layout = self.model, self.layout
        est = np.nan_to_num(self.params, nan=0.0)
        fitted, mask = model._model_at(est)
        theta = numeric_theta(
            internal_theta(est[mask], fitted.layout, self.refs)
        )
        names = list(model.parameter_names)
        at = [names.index(f"sd_{v}") for v in model.varying]
        sd = est[at]
        q = layout.q
        D = np.diag(sd**2)
        for r, c in layout.lower:
            a, b = model.varying[c], model.varying[r]
            D[r, c] = D[c, r] = (
                est[names.index(f"corr_{a}_{b}")] * sd[r] * sd[c]
            )
        L = np.zeros((q, q))
        for c in range(q):
            left = D[c:, c] - L[c:, :c] @ L[c, :c]
            if left[0] > 1e-14 * D[c, c]:
                L[c:, c] = left / np.sqrt(left[0])
        theta = {k: v for k, v in theta.items() if k != "lam"}
        with np.errstate(divide="ignore"):
            w = layout.pack(dict(theta, L=L))
        w[self.diagonal] = np.diag(L)
        beta = np.exp(w[self.shape])
        w[self.scale] = beta * (self.age - w[self.scale])
        w[self.shape] = beta
        return w

    def _rows(self) -> Array:
        """The spreads at the estimate: the lengths of ``L``'s rows."""
        rows = np.abs(self.w_hat[self.diagonal])
        for (r, _), at in zip(self.layout.lower, self.lower):
            rows[r] = np.hypot(rows[r], self.w_hat[at])
        return rows

    # -- the maps ---------------------------------------------------------

    def w(self, z: Array) -> Array:
        w = self.w_hat + self.W @ z
        d = w[self.diagonal]
        near = np.abs(d) < self.least
        if near.any():
            w[self.diagonal] = np.where(
                near, np.where(d < 0, -self.least, self.least), d
            )
        return w

    def packed(self, w: Any, signs: Array) -> Any:
        """``Layout.pack``'s vector: the diagonal of ``L`` made positive, which
        leaves ``D``, and its log; and ``log alpha`` and ``log beta``."""
        i, j = self.diagonal[0], self.diagonal[-1] + 1
        k = j + self.lower.size
        # (each entry of the life by its place: a shape can be shared)
        life = {int(b): anp.log(w[b]) for b in self.shape}
        for a, b in zip(self.scale, self.shape):
            life[int(a)] = self.age - w[a] / w[b]
        at = sorted(life)
        parts = [w[:i], anp.log(w[i:j] * signs), w[j:k] * signs[self.column]]
        for start, place in zip([k, *(p + 1 for p in at)], at):
            parts += [w[start:place], anp.reshape(life[place], (1,))]
        return anp.concatenate([*parts, w[at[-1] + 1 :]])

    def inside(self, w: Any, signs: Array) -> dict:
        return self.layout.unpack(self.packed(w, signs))

    def signs(self, w: Array) -> Array:
        return np.where(w[self.diagonal] < 0, -1.0, 1.0)

    def reported(self, w: Any, signs: Array) -> Any:
        """The reported parameters that are estimated."""
        return reported_params(self.inside(w, signs), self.layout, self.refs)

    def theta(self, z: Array) -> Array:
        """All the reported parameters, an aliased coefficient as 0."""
        w = self.w(z)
        out = np.nan_to_num(self.params, nan=0.0)
        out[self.mask] = np.asarray(
            self.reported(w, self.signs(w)), dtype=float
        )
        return out

    # -- the likelihood ---------------------------------------------------

    def F(self, z: Array) -> float:
        """Half the deviance, infinite where it is not known."""
        w = self.w(z)
        if not np.all(w[self.shape] > 0):
            return np.inf
        try:
            theta = numeric_theta(self.inside(w, self.signs(w)))
            unsettled = unsettled_searches()
            at, found, placed = settled_nodes(
                theta,
                self.lik,
                self.arrays,
                self.starts,
                far=True,
                beyond=self.best + 1e3,
            )
        except (ValueError, np.linalg.LinAlgError, ArithmeticError):
            return np.inf
        if not np.isfinite(placed.value) or placed.lost:
            return np.inf
        if unsettled_searches() != unsettled:
            raise NotFound("an item's mode was not found")
        own, entry = found
        self.last = own[0], None if entry is None else entry[0]
        self.kept = z.tobytes(), at, found, placed
        out = float(placed.value - self.best)
        if out < -_BETTER:
            raise NotFound("a likelihood above the fit's was met")
        return out

    def slope(self, z: Array) -> Array:
        """The slope of ``F`` where it was asked for last."""
        if self.kept[0] != z.tobytes():
            self.F(z)
        _, at, found, placed = self.kept
        w = self.w(z)
        signs = self.signs(w)
        if placed.grid <= _HELD:
            g = autograd.grad(
                lambda v: neg_ll_at(
                    self.inside(v, signs), at, self.arrays, placed
                )
            )(w)
        else:
            try:
                g = neg_ll_gradient(
                    w,
                    lambda v: self.inside(v, signs),
                    at,
                    self.arrays,
                    found,
                    np.maximum(np.abs(np.diag(self.W)), 1e-6),
                    [(None, None)] * w.size,
                )
            except NoGradient:
                raise NotFound("the likelihood has no slope there") from None
        # (even in an entry of the diagonal that was kept from 0)
        d = (self.w_hat + self.W @ z)[self.diagonal]
        g = np.array(g)
        g[self.diagonal] *= np.minimum(np.abs(d) / self.least, 1.0)
        return self.W.T @ g

    def _scale(self) -> None:
        """``W``: where ``F`` rises by about a hundredth along each coordinate,
        and from there the inverse root of its second slopes."""
        k = self.w_hat.size
        size = np.maximum(np.abs(self.w_hat), 1e-3) * 0.01
        one = np.eye(k)
        for j in range(k):
            for _ in range(30):
                self.W = np.diag(size)
                f = max(self.F(one[j]), self.F(-one[j]))
                if 1e-3 < f < 0.1:
                    break
                more = np.sqrt(0.01 / f) if 0 < f < np.inf else 0.1
                if f <= 1e-9:
                    more = 30.0
                size[j] *= np.clip(more, 0.01, 100.0)
            else:
                raise NotFound("a parameter has no scale")
        self.W = np.diag(size)
        self.least = _LEAST * size[self.diagonal]
        h = 0.03
        H = self.bend(np.zeros(k), h)
        v, U = np.linalg.eigh(H)
        if not v[-1] > 0 or v[0] < -1e-3 * v[-1]:
            raise NotFound("the estimate is no peak in these coordinates")
        # (level along a turn of L, where a spread is 0)
        v = np.maximum(v, 1e-9 * v[-1])
        self.W = self.W @ (U / np.sqrt(v))

    def around(self, c: float) -> list[Array]:
        """Where the edge of the region ``{F <= c}`` is along each axis, both
        ways, to about a twentieth of ``c``; kept."""
        size = np.sqrt(2 * c)
        if c not in self.edges:
            out = []
            for axis in np.eye(self.w_hat.size):
                for way in (axis, -axis):
                    low, high, r = 0.0, np.inf, np.sqrt(2 * c)
                    for _ in range(12):
                        f = self.F(r * way)
                        if abs(f - c) < 0.05 * c:
                            out.append(r * way)
                            break
                        low, high = (r, high) if f < c else (low, r)
                        r *= np.sqrt(c / f) if 0 < f < np.inf else 0.5
                        if not low < r < high:
                            closed = np.isfinite(high)
                            r = 0.5 * (low + high) if closed else 2 * low
            self.edges[c] = out
        out = self.edges[c]
        if len(out) < 2 * self.w_hat.size or any(
            float(np.linalg.norm(z)) > _TOO_LONG * size for z in out
        ):
            raise NotFound("the region goes far out along an axis")
        return out

    def bend(self, z: Array, h: float) -> Array:
        """The second slopes of ``F`` at ``z``, by differences of its slopes
        ``h`` to both sides."""

        def at(there: Array) -> Array:
            if not np.isfinite(self.F(there)):
                raise NotFound("the likelihood is not known all around")
            return self.slope(there)

        H = np.array([at(z + e) - at(z - e) for e in h * np.eye(z.size)])
        return (H + H.T) / (4 * h)


class Aim:
    """``P`` in the coordinates ``z``, turned so that the end is its greatest
    value: the reported parameter ``of`` (its place among the estimated ones),
    or a function of all of them."""

    def __init__(self, space: Space, of: Any, way: float) -> None:
        self.space, self.of, self.way = space, of, way
        #: Whether it is the parameter's log (one that is above 0)
        self.log = False
        if not callable(of):
            at = np.flatnonzero(space.mask)[of]
            low = space.model.parameter_bounds[at][0]
            self.log = low == 0 and space.params[at] > 0

    def __call__(self, z: Array) -> float:
        s = self.space
        if callable(self.of):
            return self.way * float(self.of(s.theta(z)))
        w = s.w(z)
        value = float(s.reported(w, s.signs(w))[self.of])
        return self.way * (float(np.log(value)) if self.log else value)

    def slope(self, z: Array) -> Array:
        s = self.space
        exact = getattr(self.of, "gradient", None)
        if exact is not None:
            theta = s.theta(z)
            own = np.asarray(exact(theta), dtype=float)[s.mask]
            if np.all(np.isfinite(own)):
                w = s.w(z)
                signs = s.signs(w)
                g = autograd.grad(lambda v: anp.dot(own, s.reported(v, signs)))
                return self.way * (s.W.T @ g(w))
        if callable(self.of):
            h = 1e-4
            one = np.eye(z.size) * h
            return np.array([self(z + e) - self(z - e) for e in one]) / (2 * h)
        w = s.w(z)
        signs = s.signs(w)
        g = autograd.grad(lambda v: s.reported(v, signs)[self.of])(w)
        if self.log:
            g = g / float(s.reported(w, signs)[self.of])
        return self.way * (s.W.T @ g)

    def bend(self, z: Array, h: float) -> Array:
        """Its second slopes, by differences of its slopes."""
        H = np.array(
            [self.slope(z + e) - self.slope(z - e) for e in h * np.eye(z.size)]
        )
        return (H + H.T) / (4 * h)

    def told(self, value: float) -> float:
        """What a greatest value of it says of the parameter or function."""
        out = self.way * value
        return float(np.exp(out)) if self.log else float(out)


def _learnt(B: Array, s: Array, y: Array) -> Array:
    """``B``, a guess of second slopes, with ``B s = y`` (symmetric, of rank
    one)."""
    r = y - B @ s
    d = float(r @ s)
    if abs(d) <= 1e-8 * float(np.linalg.norm(r) * np.linalg.norm(s)):
        return B
    return B + np.outer(r, r) / d


def _across(way: Array) -> Array:
    """Directions at right angles to ``way`` and to each other, in columns."""
    return finite_svd(way[None] / np.linalg.norm(way))[2][1:].T


class _Place:
    """Where the steps are: ``z``, ``m``, ``F`` and both slopes there, and what
    is guessed of the second slopes."""

    def __init__(self, space: Space, P: Aim, z: Array, m: float = 0.0) -> None:
        self.space, self.P = space, P
        k = z.size
        self.BF, self.BP = np.eye(k), np.zeros((k, k))
        self.z = z
        self.f = space.F(z)
        if not np.isfinite(self.f):
            raise NotFound("the likelihood is not known on the way")
        self.gF, self.gP = space.slope(z), P.slope(z)
        self.m = m if m > 0 else self.least_squares()

    def least_squares(self) -> float:
        """The ``m`` that goes best with the slopes."""
        up = float(self.gP @ self.gP)
        return max(float(self.gF @ self.gP) / max(up, 1e-300), 1e-12)

    def to(self, z: Array, f: float) -> None:
        """Go to ``z``, where ``F`` is ``f``, and learn from the slopes."""
        gF, gP = self.space.slope(z), self.P.slope(z)
        if not (np.all(np.isfinite(gF)) and np.all(np.isfinite(gP))):
            raise NotFound("a slope is not a number")
        self.BF = _learnt(self.BF, z - self.z, gF - self.gF)
        self.BP = _learnt(self.BP, z - self.z, gP - self.gP)
        self.z, self.f, self.gF, self.gP = z, f, gF, gP

    def solve(
        self, c: float, most: float, steps: int, known: Any = None
    ) -> bool:
        """Newton's steps to where the equations hold at the level ``c``, all
        but ``most`` of them; whether they came there, and not to the end
        ``known``."""
        k = self.z.size
        size = max(0.5 * np.sqrt(2 * c), 0.2)
        for taken in range(steps):
            if known is not None and (
                float(np.linalg.norm(self.z - known)) < _SAME * size
            ):
                return False
            if known is None and taken and taken % _GUESSED == 0:
                self.BF = self.space.bend(self.z, _BEND)
                self.BP = self.P.bend(self.z, _BEND)
            left = self.gF - self.m * self.gP
            if (
                np.linalg.norm(left) <= most * np.linalg.norm(self.gF)
                and abs(self.f - c) <= 0.1 * most * c
            ):
                return True
            M = self.BF - self.m * self.BP
            T = _across(self.gP)
            v, V = np.linalg.eigh(T.T @ M @ T)
            M = M + T @ (V * (np.maximum(np.abs(v), 0.05) - v)) @ V.T @ T.T
            A = np.zeros((k + 1, k + 1))
            A[:k, :k], A[:k, k], A[k, :k] = M, -self.gP, self.gF
            step = np.linalg.solve(A, -np.append(left, self.f - c))
            long = max(float(np.linalg.norm(step[:k])), 1e-300)
            share = min(1.0, size / long)
            for _ in range(8):
                there = self.z + share * step[:k]
                f = self.space.F(there)
                if np.isfinite(f) and abs(f - c) <= max(
                    2 * abs(self.f - c), c
                ):
                    break
                share *= 0.4
            else:
                return False
            self.to(there, f)
            self.m += share * step[k]
            if not self.m > 0:
                self.m = self.least_squares()
        return False

    def dips(self, goal: float, value: float, c: float, known: Array) -> bool:
        """Whether steps downhill in ``F`` with ``P`` held at ``goal`` come to
        a place in ``{F < c}`` with ``P`` above ``value``, before they come to
        the end ``known`` or to rest."""
        size = np.sqrt(2 * c)
        for _ in range(_LOOKS):
            now = self.P(self.z)
            if self.f < (1 - 1e-3) * c and now > value + 0.5 * (goal - value):
                return True
            if float(np.linalg.norm(self.z - known)) < 0.5 * _SAME * size:
                return False
            T = _across(self.gP)
            v, V = np.linalg.eigh(T.T @ (self.BF - self.m * self.BP) @ T)
            down = -T @ (V @ ((V.T @ (T.T @ self.gF)) / np.maximum(v, 0.2)))
            step = down + (goal - now) * self.gP / (self.gP @ self.gP)
            long = float(np.linalg.norm(step))
            if not long > 1e-3 * size:
                return False
            step *= min(1.0, 0.5 * size / long)
            for _ in range(5):
                f = self.space.F(self.z + step)
                if np.isfinite(f):
                    break
                step *= 0.4
            else:
                return False
            self.to(self.z + step, f)
            self.m = self.least_squares()
        return False

    def value(self, c: float) -> float:
        """``P`` at the end nearest by, from what is left of the equations and
        the second slopes."""
        left = self.gF - self.m * self.gP
        k = self.z.size
        A = np.zeros((k + 1, k + 1))
        A[:k, :k] = self.BF - self.m * self.BP
        A[:k, k], A[k, :k] = -self.gP, self.gF
        step = np.linalg.solve(A, -np.append(left, self.f - c))[:k]
        # (``P - (F - c) / m`` there, which is level in every direction)
        at = self.P(self.z) - (self.f - c) / self.m
        bend = step @ (self.BP - self.BF / self.m) @ step
        return float(at - left @ step / self.m + 0.5 * bend)

    def goes_on(self) -> Array | None:
        """A direction along the edge in which ``P`` goes on from here, by the
        second slopes, which are worked out; ``None`` where it falls in all, as
        at an end. (Where a spread is 0 at the estimate the steps can stay on
        the line of that 0, by the symmetry about it, past the place where the
        end leaves it to both sides.)"""
        self.BF = self.space.bend(self.z, _BEND)
        self.BP = self.P.bend(self.z, _BEND)
        T = _across(self.gP)
        v, V = np.linalg.eigh(T.T @ (self.BF - self.m * self.BP) @ T)
        return None if v.size == 0 or v[0] > -1e-4 else T @ V[:, 0]


def end(space: Space, P: Aim, crit: float) -> tuple[float, Array]:
    """Where ``P`` is greatest on the edge of the region at ``crit``: its value
    and ``z``."""
    c_last = 0.5 * crit
    space.around(c_last)
    nowhere = np.zeros(space.w_hat.size)
    gP = P.slope(nowhere)
    long = float(np.linalg.norm(gP))
    if not (np.isfinite(long) and long > 1e-10):
        raise NotFound("the function is level at the estimate")
    r = np.sqrt(2 * c_last * _LEVELS[0])
    at, before = _Place(space, P, r * gP / long, r / long), P(nowhere)
    for level, further in zip(_LEVELS, (*_LEVELS[1:], None)):
        most = _LEFT if further is None else _ON_THE_WAY
        if not at.solve(level * c_last, most, _STEPS):
            raise NotFound("the steps did not settle")
        value = P(at.z)
        if not value > before:
            raise NotFound("the function does not rise on the way out")
        if further is not None:
            before = value
            grown = np.sqrt(further / level)
            f = space.F(grown * at.z)
            if not np.isfinite(f):
                raise NotFound("the likelihood is not known on the way out")
            at.to(grown * at.z, f)
            at.m *= grown
    for _ in range(_AGAIN):
        way = at.goes_on()
        if way is None:
            break
        z = at.z + _ASIDE * np.sqrt(2 * c_last) * way
        f = space.F(z)
        if not np.isfinite(f):
            raise NotFound("the likelihood is not known beside the end")
        at.to(z, f)
        if not at.solve(c_last, _LEFT, _STEPS):
            raise NotFound("the steps did not settle")
    else:
        raise NotFound("the function goes on along the edge")
    value = at.value(c_last)
    if not value > before:
        raise NotFound("the function does not rise on the way out")
    _none_further(space, P, at, value, c_last)
    _no_other_branch(space, P, at, value, c_last)
    return value, at.z


def _no_other_branch(
    space: Space, P: Aim, at: _Place, value: float, c: float
) -> None:
    """Refuse the end ``at``, of the ``value``, where the profile just beyond
    it is still in the region ``{F <= c}``, on another branch: then it is not
    the first crossing. Looked for downhill from straight out from the
    estimate, and from the other side of that, where the end is aside of it."""
    nowhere = np.zeros(at.z.size)
    out = P.slope(nowhere)
    out = out / np.linalg.norm(out)
    ahead = (at.z @ out) * out
    aside = at.z - ahead
    if float(np.linalg.norm(aside)) <= _TURNED * np.sqrt(2 * c):
        return
    goal = value + _BEYOND * (value - P(nowhere))
    for z in (ahead, ahead - aside):
        if np.isfinite(space.F(z)) and _Place(space, P, z).dips(
            goal, value, c, at.z
        ):
            raise NotFound("the profile goes on on another branch")


def _none_further(
    space: Space, P: Aim, at: _Place, value: float, c: float
) -> None:
    """Refuse the end ``at``, of the ``value``, where another place on the
    edge goes beyond it."""
    much = 1e-7 * max(1.0, abs(value))

    def beyond(z: Array, f: float, m: float) -> bool:
        return P(z) - (f - c) / m > value + much

    size = np.sqrt(2 * c)
    others = [
        (P(z), z)
        for z in space.around(c)
        if float(np.linalg.norm(z - at.z)) > 0.5 * size
    ]
    others.sort(key=lambda one: -one[0])
    if max(float(np.linalg.norm(z)) for z in space.around(c)) > _LONG * size:
        at_fit = P(np.zeros(at.z.size))
        others = [one for one in others if one[0] > at_fit]
    else:
        others = others[:_ELSEWHERE]
    for reached, z in others:
        if reached > value + much:
            raise NotFound("another place on the edge is further")
        other = _Place(space, P, z)
        if other.solve(c, 1e-3, _OTHER_STEPS, at.z) and beyond(
            other.z, other.f, other.m
        ):
            raise NotFound("another end is further")


def at_an_end(space: Space, name: str, way: float, c: float) -> float | None:
    """The end of the range of the spread or the correlation ``name`` on the
    side ``way``, where the bound is that; ``None`` where it is not found to
    be.

    It is where a place with the spread 0, or the correlation 1 (or -1), is in
    the region ``{F <= c}`` with the way there from the estimate: then every
    value between is at a place in it, so none is outside the interval. And a
    correlation has the whole of its range where one of its two spreads can be
    0: beside that place, with a spread near 0, are places of every
    correlation, and their ``F`` is as near as one likes to the one there."""
    layout, varying = space.layout, list(space.model.varying)

    def row(r: int) -> list[int]:
        own = [at for (i, _), at in zip(layout.lower, space.lower) if i == r]
        return [int(space.diagonal[r]), *own]

    if name.startswith("sd_") and name[3:] in varying:
        if way > 0:
            return None
        found = _with_zeros(space, row(varying.index(name[3:])), c)
        return None if found is None else 0.0
    pairs = {
        f"corr_{varying[k]}_{varying[r]}": (r, k) for r, k in layout.lower
    }
    if name not in pairs:
        return None
    r, k = pairs[name]
    for one in (r, k):
        if _with_zeros(space, row(one), c) is not None:
            return way
    # (a correlation of the first two of their block: the second one's own
    # entry is what makes it less than 1)
    if [i for i, j in layout.lower if j in (r, k) or i in (r, k)][0] != r or (
        sum(i in (r, k) for i, _ in layout.lower) != 1
    ):
        return None
    z = _with_zeros(space, [int(space.diagonal[r])], c)
    if z is None:
        return None
    j = list(space.model.parameter_names).index(name)
    return way if abs(space.theta(z)[j] - way) < 1e-3 else None


def _with_zeros(space: Space, zero: list[int], c: float) -> Array | None:
    """A place with the coordinates ``zero`` at 0 that is well inside the
    region ``{F <= c}``, with the straight way to it from the estimate;
    ``None`` where Newton's steps down to the least ``F`` there find none."""
    fixed = space.W[zero]
    z = -finite_lstsq(fixed, space.w_hat[zero], rcond=None)[0]
    free = finite_svd(fixed)[2][len(zero) :].T
    B, f = np.eye(free.shape[1]), space.F(z)
    for _ in range(12):
        if not np.isfinite(f) or f <= 0.9 * c:
            break
        g = free.T @ space.slope(z)
        step = -np.linalg.solve(B, g)
        step *= min(1.0, np.sqrt(2 * c) / max(np.linalg.norm(step), 1e-300))
        for _ in range(6):
            there = z + free @ step
            after = space.F(there)
            if after < f:
                break
            step *= 0.3
        else:
            break
        B = _learnt(B, step, free.T @ space.slope(there) - g)
        v, V = np.linalg.eigh(B)
        B = V * np.maximum(np.abs(v), 0.05) @ V.T
        z, f = there, after
    if not f <= c * (1 - 1e-6):
        return None
    way = np.linspace(0, 1, 9)[1:-1]
    return z if all(space.F(t * z) <= c for t in way) else None


def _space(model: JointModel, best: float) -> Space:
    """The fit's :class:`Space`, kept while its parameters are as they are."""
    point = np.nan_to_num(np.asarray(model.params, float)).tobytes()
    kept = model.__dict__.get("_lr_newton")
    if kept is None or kept[0] != point:
        made: Any
        try:
            made = Space(model, best)
        except NotFound as why:
            made = str(why)
        kept = model.__dict__["_lr_newton"] = (point, made)
    if isinstance(kept[1], str):
        raise NotFound(kept[1])
    return kept[1]


def bounds(
    model: JointModel,
    of: str | Callable[[Array], float],
    crit: float,
    ways: tuple,
    best: float,
) -> list[float]:
    """The ends of the likelihood-ratio bounds at the critical value ``crit``
    on the sides ``ways`` (-1 the lower, 1 the upper) of the parameter named
    ``of``, or of a function of the reported parameters. ``best`` is the fit's
    negative log-likelihood. Raises :class:`NotFound` where one is not found
    here."""
    if model.maximum not in ("verified", "not proven"):
        raise NotFound("the fit is no peak that it can vouch for")
    with np.errstate(all="ignore"):
        try:
            space = _space(model, best)
            # (what a space keeps on the way is one search's)
            with space.lock:
                what: Any = of
                if isinstance(of, str):
                    j = list(model.parameter_names).index(of)
                    if not space.mask[j]:
                        raise NotFound("the parameter is not estimated")
                    what = int(np.sum(space.mask[:j]))
                out = []
                for way in ways:
                    if isinstance(of, str):
                        limit = at_an_end(space, of, way, 0.5 * crit)
                        if limit is not None:
                            out.append(limit)
                            continue
                    aim = Aim(space, what, way)
                    out.append(aim.told(end(space, aim, crit)[0]))
                return out
        except (np.linalg.LinAlgError, ArithmeticError, ValueError) as why:
            raise NotFound(str(why)) from None
