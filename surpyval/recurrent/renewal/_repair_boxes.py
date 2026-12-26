r"""Whether a Kijima or ARA fit with one covariate that does more than name
groups is the maximum, with a Weibull life.

Groups have a scale each, and then two numbers are left, ``q`` and ``b``
(:mod:`~surpyval.recurrent.renewal._repair_ceiling`, whose notation this is).
A covariate ``z`` with more values than two ties the scales together through
its coefficient ``g``, a third:

.. math::
    L(q, b, g) = \sum_{failures} [(b - 1) \ln(v + x) + g z] - N \ln
    \sum_{rows} e^{g z} \int_v^{v + x} t^{b - 1} dt + N \ln N - N .

The search by boxes of :mod:`surpyval.utils.box_proof` settles a region of the
three. Outside it:

- *The bound.* Items of one value of ``z`` with a scale of their own are no
  less likely. So ``L`` is nowhere above ``P(q, b)`` of these groups, whatever
  ``g``.
- *Large q* (Kijima): the ceiling of ``p(q)``, the most of ``P`` over ``b``,
  for these groups, from some ``q`` on, by the cells and the tail of that
  module.
- *Extreme b*: ``P`` is concave in ``b`` at each ``q``. Where it is below the
  fit at some ``b``, and falls away from the fit there, at every ``q`` that is
  left, it is below the fit past that ``b``. The cells of ``q`` bound both.
- *Extreme g*: ``L`` is concave in ``g``, with the slope ``sum z - N E[z]``,
  ``E`` weighted by ``exp(g z)`` times each row's integral. Bounds on the
  integrals over the region give a ``g`` past which it points inward.

Nothing is proven where the groups' own bound is above the fit however large
``q`` is, or ``b`` (few items of each ``z``, all failing at one age for some
``q``, say): the bound is too loose there, and what is missing is a better one.
Nor with two or more such covariates, whose search has too many numbers. It
takes seconds, and is for a check that is asked for.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from surpyval.recurrent.renewal._repair_ceiling import (
    _TOPS,
    Ends,
    History,
    Profile,
    ceiling,
    limit_law,
    tail_ceiling,
)
from surpyval.utils import box_proof
from surpyval.utils import enclosures as en
from surpyval.utils.enclosures import Iv, Jet

Array = npt.NDArray

_BOXES = 200_000
_CELLS = 20_000


class RepairBoxes:
    """``L`` over boxes of ``(q, ln b, g)``."""

    def __init__(self, h: History, z: Array) -> None:
        self.h, self.z = h, z[h.kept]
        k = h.kept
        later = h.position[k] > 0
        self.first, self.later = np.flatnonzero(~later), np.flatnonzero(later)
        self.f = np.flatnonzero(h.f)
        rows = k[self.later]
        degree = h.degree[rows]
        self.gap = en.constant(h.gap[rows])
        self.log_new = en.log(en.constant(h.gap[k[self.first]]))
        # the coefficient of each power of q, from the first
        self.powers = [
            np.where(
                degree == j,
                h.before[rows - j + 1],
                np.where(degree > j, h.gap[rows - j], 0.0),
            )
            for j in range(1, int(degree.max()) + 1)
        ]
        self.new_f = np.flatnonzero(h.f[self.first])
        self.old_f = np.flatnonzero(h.f[self.later])

    def _masses(self, q: Jet, b: Jet) -> tuple[Jet, Jet, Jet]:
        """The logs of the rows' integrals, and of the ages at the ends of the
        later ones."""
        v = q * self.powers[-1]
        for a in self.powers[-2::-1]:
            v = q * (v + a)
        u = v + self.gap
        log_u = en.log(u)
        # the share of the age at the end that the start is, two ways
        share = en.intersect(v / u, 1.0 - self.gap / u)
        old = b * log_u + en.log1p(-en.power(share, b)) - en.log(b)
        return b * self.log_new - en.log(b), old, log_u

    def terms(self, p: list[Jet]) -> list[Jet]:
        q, b, g = p[0], en.exp(p[1]), p[2]
        new, old, log_u = self._masses(q, b)
        N = self.h.N
        total = en.logaddexp(
            en.log_sum_exp(new + g * self.z[self.first]),
            en.log_sum_exp(old + g * self.z[self.later]),
        )
        out = [-N * total + (N * float(np.log(N)) - N)]
        if self.new_f.size:
            out.append((b - 1.0) * self.log_new[self.new_f])
        out.append((b - 1.0) * log_u[..., self.old_f])
        return [*out, g * self.z[self.f]]

    def reach(self, lo: Array, hi: Array) -> float:
        """A size of ``g`` past which the slope in it points inward, over the
        region of ``(q, ln b)``; infinite where none is found."""
        cuts = [np.linspace(a, b, n + 1) for a, b, n in zip(lo, hi, (32, 32))]
        first, second = (
            np.meshgrid(*(c[k] for c in cuts), indexing="ij")
            for k in (slice(None, -1), slice(1, None))
        )
        q, y = (
            Jet(Iv(u.reshape(-1, 1), v.reshape(-1, 1)), order=0)
            for u, v in zip(first, second)
        )
        new, old, _ = self._masses(q, en.exp(y))
        return inward(
            self.z,
            float(self.z[self.f].mean()),
            [(new.v, self.first), (old.v, self.later)],
        )


def inward(z: Array, mean: float, logs: list[tuple[Iv, Array]]) -> float:
    """A size of ``g`` past which the mean of ``z``, with weights ``exp(g z)``
    times numbers whose logs are known to lie in ``logs`` (boxes by rows, with
    the rows' places in ``z``), is past ``mean`` on the side of ``g``, in every
    box; infinite where none is found. (It moves out with ``g``, so it is so
    for every larger one.)"""
    low = np.concatenate([x.lo for x, _ in logs], axis=1)
    high = np.concatenate([x.hi for x, _ in logs], axis=1)
    own = np.concatenate([z[rows] for _, rows in logs])
    size = high.max(axis=1, keepdims=True)
    low, high = low - size - 1e-9, high - size + 1e-9
    far = 4.0
    while far < 1e4:
        holds = True
        for sign in (1.0, -1.0):
            gap = sign * (own - mean)
            weight = far * (gap - gap.max())
            pull = np.exp(np.where(gap > 0, low, high) + weight) @ gap
            holds &= bool(np.all(pull > 0))
        if holds:
            return far
        far *= 2.0
    return np.inf


def _past(p: Profile, top: float, b: float, up: bool, level: float) -> bool:
    """Whether ``P`` is at most ``level`` at the shape ``b``, and falls from
    there on (up, or down), for every ``q`` from 0 to ``exp(top)``."""
    edges = np.linspace(min(-7.0, top - 7.0), top, 25)
    A, B = np.r_[-np.inf, edges[:-1]], edges
    used = 0
    while A.size:
        used += A.size
        if used > _CELLS:
            return False
        _, ends = p.ends(np.r_[A, B])
        one, two = (
            Ends(*(x[i * A.size : (i + 1) * A.size] for x in ends))
            for i in range(2)
        )
        least, most = p.shape_slope(one, two, np.full(A.size, b))
        falls = most < 0 if up else least > 0
        done = falls & (p.most_at(one, two, b) <= level)
        A, B = A[~done], B[~done]
        start = np.where(np.isneginf(A), B - 2.0, A)
        if np.any(B - start < 1e-6):
            return False
        middle = np.where(np.isneginf(A), B - 1.0, 0.5 * (A + B))
        A, B = np.r_[A, middle], np.r_[middle, B]
    return True


def prove(
    h: History,
    z: Array,
    q: float,
    shape: float,
    coefficient: float,
    log_likelihood: float,
) -> "tuple[float | None, Array | None]":
    """The most that ``log_likelihood``, in the units of ``h``, can be below
    the maximum, ``None`` where that is not proven; and a better ``(q, ln b,
    g)`` where one is met. ``h`` has the values of ``z`` as its groups."""
    if h.gap[h.kept].min() == 0:
        return None, None
    level = log_likelihood - 1e-9 * (1 + abs(log_likelihood) + h.N)
    own = Profile(h)
    bounded = h.kind == "ara"
    with np.errstate(all="ignore"):
        above, end = -np.inf, 1.0
        if not bounded:
            found = _large_q(h, own, q, level)
            if found is None:
                return None, None
            end = found
        top = float(np.log(end))
        low = high = shape
        for up in (True, False):
            b = shape * 1.5 if up else shape / 1.5
            for _ in range(24):
                if _past(own, top, b, up, level):
                    break
                b = b * 1.5 if up else b / 1.5
            else:
                return None, None
            low, high = (low, b) if up else (b, high)
        p = RepairBoxes(h, z)
        lo, hi = np.array([0.0, np.log(low)]), np.array([end, np.log(high)])
        reach = p.reach(lo, hi)
        if not np.isfinite(reach):
            return None, None
        reach = max(reach, 2 * abs(coefficient))
        lower = np.array([0.0, -np.inf, -np.inf])
        upper = np.array([1.0 if bounded else np.inf, np.inf, np.inf])
        at = np.array([q, np.log(shape), coefficient])
        at = box_proof.climb(p.terms, at, lower, upper)
        found_ = box_proof.prove_maximum(
            p.terms,
            at,
            np.r_[lo, -reach],
            np.r_[hi, reach],
            max(above, level),
            lower,
            upper,
            boxes=_BOXES,
        )
        here = box_proof.evaluate(p.terms, at[None], at[None]).value
    if found_.status == "higher" and found_.point is not None:
        return None, found_.point
    if found_.status != "proven" or found_.gap is None:
        return None, None
    gap = float(here.hi[0]) + found_.gap - log_likelihood
    return (max(gap, 0.0), None) if gap <= 1e-6 else (None, at)


def _large_q(h: History, own: Profile, q: float, level: float) -> float | None:
    """A ``q`` from which on nothing is above ``level``."""
    law = limit_law(h)
    if law is None:
        return None
    top = next((t for t in _TOPS if tail_ceiling(h, law, t) <= level), None)
    if top is None:
        return None
    grid = np.linspace(np.log(max(q, 0.05)), top, 200)
    value = own.best_at(grid)[0]
    over = np.flatnonzero(value > level - 1e-3 * (1 + abs(level)))
    start = grid[min(int(over.max(initial=-1)) + 1, grid.size - 1)]
    if start < top:
        found = ceiling(own, top, level - 1e-6, 1e-6, low=float(start))
        if not found.top <= level:
            return None
    return float(np.exp(start)) if start < 30 else None
