"""Whether a one-parameter copula's log-likelihood has a highest point,
its margins held, and whether a fit is proven to be it.

With the margins held, the log-likelihood ``L`` is a function of one
number. The argument, with every case, is in
``research/best_answer/copulas``; in short:

*The ends.* Towards perfect dependence each row's likelihood has a limit.
Two kinds of data are proven to have no maximum there (:func:`runs_off`):
rows observed in both series that all have ``u = v`` exactly, whose density
grows without bound; and rows each of which is likeliest at the limit,
which no member of the family reaches. Otherwise a bound that falls with the
parameter (:meth:`Problem.beyond`) shows from where on ``L`` is below the
fit's.

*Between them.* :mod:`_curvature` gives numbers ``K`` with ``L'' <= K`` over
each cell of a grid. So from any point with a value and a slope, ``L`` is at
most the parabolas that start there and curve up by ``K``
(:func:`_climb`). The slope at a point is at most that of the chord to it
from a point a step ``h`` before, plus ``K h / 2``, so only values of ``L``
are needed. Where the parabolas reach the fit's own value they are started
again, further on.

The label that comes of it is about this stage alone: the copula's
parameter, given the margins.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt
from scipy.linalg import eigh
from scipy.optimize import minimize_scalar
from scipy.special import log_ndtr, ndtri

from surpyval.multivariate.parametric.copula import _curvature, _powers
from surpyval.multivariate.parametric.copula._curvature import (
    Cells,
    Points,
)
from surpyval.multivariate.parametric.copula.copula import (
    _SMALL_DIFFERENCE,
    _U_CLIP,
)
from surpyval.utils import maximum_proof
from surpyval.utils.intervals import widened
from surpyval.utils.maximum_proof import PROVEN_WITHIN

#: How far a row's log-likelihood may be off by rounding, as a share of
#: one more than its size; and more by the factor ``1 + _NEAR_A_SIDE/d``
#: where it is only ``d`` from a side of the unit square. The parameter
#: adds a factor of its own (``Problem.strain``), and an interval one over
#: its width. Measured, not
#: derived: ``research/best_answer/copulas/check_rounding.py``.
_ROUNDING, _NEAR_A_SIDE = 1e-13, 1e-3
#: The rounding of the probabilities whose difference is the likelihood of a
#: row with an interval, with a factor for the log of the nearest side.
_DIFFERENCE = 1.5e-14
#: A rotated family reads a turned series at ``1 - u``, which is off by up to
#: half a unit in the last place of 1: a share ``5.6e-17/d`` of what is left,
#: that a power ``theta`` multiplies. This is four times that.
_TURNED = 2.3e-16
#: The AMH's own factor: its upper quadrant is a difference next to
#: ``theta = 1``, where the others' have none.
_AMH = 4.0

#: Rows of a kind beyond this many are put in about this many boxes, or
#: about a fifteenth of the rows if that is more.
_BOXES = 196

#: The cells a side of the fit gets first, the most rounds of splitting one,
#: into how many, and the most values of ``L`` a side may cost.
_CELLS, _SPLITS, _INTO, _VALUES = 16, 8, 5, 100

#: The work a proof may take, about that of the fit itself (margins
#: included): so much for any data, and so much more a row. It is counted,
#: not timed, so that the same data have the same label on every machine.
#: The unit is a row's likelihood, once.
_WORK, _WORK_A_ROW = 800_000, 90

#: What one value of the log-likelihood takes beside its rows, what the
#: curvature of one kind of rows takes beside its cells, and what each cell
#: takes a row, or a box.
_WORK_VALUE, _WORK_KIND, _WORK_CELL = 1_000, 20_000, 4

_CELLS_OF: dict[str, type[Cells]] = {
    "Clayton": _curvature.ClaytonCells,
    "Gumbel": _curvature.GumbelCells,
    "Joe": _curvature.JoeCells,
    "Frank": _curvature.FrankCells,
    "AMH": _curvature.AMHCells,
    "Gaussian": _curvature.GaussianCells,
}


class Rows(NamedTuple):
    """Rows of one kind, seen so that the first series is the observed one
    where only one is. ``kind`` is "density", "below" or "above" (the second
    series, given the first) or a quadrant: "low" (``C``), "high" (the
    opposite one) or "side" (``u`` below, ``v`` above)."""

    kind: str
    u0: npt.NDArray
    u1: npt.NDArray
    v0: npt.NDArray
    v1: npt.NDArray
    n: npt.NDArray
    #: Whether the rows are intervals, not points
    wide: bool
    #: 1, or -1 for the mass of a truncation window
    sign: float = 1.0
    #: Whether the values are exact: not at the clip of the probabilities,
    #: and not rounded where a series was turned
    exact: bool = True


_QUADRANTS = {"low": 1.0, "high": 1.0, "side": -1.0}


def _kind(a: int, b: int) -> tuple[str, bool]:
    """The kind of the rows with codes ``a`` and ``b``, and whether the
    two series change places."""
    a, b = (0 if c == 2 else c for c in (a, b))
    if a == 0 and b == 0:
        return "density", False
    if a == 0:
        return ("below" if b == -1 else "above"), False
    if b == 0:
        return ("below" if a == -1 else "above"), True
    if a == b:
        return ("low" if a == -1 else "high"), False
    return "side", a == 1


def _by_its_numbers(d: dict) -> npt.NDArray:
    """Which rows of the series ``d`` have the likelihood that its numbers
    ``u`` give: not one with a window or an interval that holds next to none
    of the margin, nor one whose value, or an end of whose interval, is cut
    off next to 0 or 1: those are taken from the margin's logs
    (``_small_windows``)."""
    if "windows" not in d:
        return np.ones(np.shape(d["c"]), dtype=bool)
    from ._small_windows import small_parts

    interval, window = small_parts(d)
    ranged = d["c"] == 2
    low = np.where(ranged, d["ulo"], d["u"])
    high = np.where(ranged, d["uhi"], d["u"])
    cut = (low <= _U_CLIP) | (high >= 1.0 - _U_CLIP)
    return ~(interval | window | (d["small"] & cut))


def rows_of(
    dims: list, weights: Any, turn_u: bool, turn_v: bool, order: bool = False
) -> list[Rows] | None:
    """The rows by kind, with a series that is turned (a rotation) seen
    from its other end; ``None`` for a truncation window that is not
    covered (one with a right end in both series), and for a row whose
    likelihood is not that of its numbers (:func:`_by_its_numbers`), unless
    they are asked for their ``order`` alone: which of a row's two is the
    larger is right wherever they are cut off."""
    weights = np.asarray(weights, dtype=float)
    ends: list = []
    codes = []
    sure = np.ones(weights.shape, dtype=bool)
    for d, turn in zip(dims, (turn_u, turn_v)):
        wide = d["c"] == 2
        x = np.asarray(d["u"], dtype=float)
        sure &= (x > _U_CLIP) & (x < 1.0 - _U_CLIP)
        if turn:
            sure &= 1.0 - (1.0 - x) == x
        lo = np.where(wide, d["ulo"], d["u"])
        hi = np.where(wide, d["uhi"], d["u"])
        c = np.asarray(d["c"])
        if turn:
            lo, hi = 1.0 - hi, 1.0 - lo
            c = np.where(np.abs(c) == 1, -c, c)
        ends.append((lo, hi))
        codes.append(c)
    out: list[Rows] = []
    counted = weights > 0
    if not order and any((~_by_its_numbers(d) & counted).any() for d in dims):
        return None
    (u0, u1), (v0, v1) = ends
    for a in np.unique(codes[0]):
        for b in np.unique(codes[1]):
            m = (codes[0] == a) & (codes[1] == b) & counted
            if not m.any():
                continue
            kind, swap = _kind(int(a), int(b))
            one, two = (u0[m], u1[m]), (v0[m], v1[m])
            if swap:
                one, two = two, one
            wide, exact = 2 in (a, b), bool(sure[m].all())
            n = weights[m]
            out.append(Rows(kind, *one, *two, n, wide, 1.0, exact))
    if dims[0]["has_trunc"] or dims[1]["has_trunc"]:
        windows = [(d["ul"], d["ur"]) for d in dims]
        both = counted.copy()
        for lo, hi in windows:
            both &= (lo > 0.0) | (hi < 1.0)
        if both.any():
            if any((hi[both] < 1.0).any() for _, hi in windows):
                return None
            u, v = (
                np.clip(lo[both], 1e-300, 1.0 - 1e-16) for lo, _ in windows
            )
            kinds = {
                (False, False): ("high", u, v),
                (True, True): ("low", 1.0 - u, 1.0 - v),
                (True, False): ("side", 1.0 - u, v),
                (False, True): ("side", 1.0 - v, u),
            }
            kind, u, v = kinds[turn_u, turn_v]
            out.append(Rows(kind, u, u, v, v, weights[both], False, -1.0))
    return out


def _bands(size: int, k: int) -> npt.NDArray:
    """Where to cut ``size`` sorted values into about ``k`` bands: equal
    ones, with the first and the last cut finer towards the ends, where a
    band of equal count would be wide."""
    step = size / k
    fine = step * 0.25 ** np.arange(1, 5)
    cuts = np.r_[np.arange(k) * step, fine, size - fine]
    return np.unique(np.clip(cuts.astype(int), 0, size - 1))


def _boxed(r: Rows) -> Rows:
    """The rows put into boxes that hold them, where they are many."""
    size = r.n.size
    if size <= _BOXES:
        return r
    k = int(max(_BOXES, size / 15) ** 0.5)
    first = np.argsort(r.u0, kind="stable")
    order, starts = [], []
    cuts = np.r_[_bands(size, k), size]
    for a, b in zip(cuts[:-1], cuts[1:]):
        band = first[a:b]
        order.append(band[np.argsort(r.v0[band], kind="stable")])
        starts.append(a + _bands(b - a, k))
    at, start = np.concatenate(order), np.concatenate(starts)
    least, most = np.minimum.reduceat, np.maximum.reduceat
    return r._replace(
        u0=least(r.u0[at], start),
        u1=most(r.u1[at], start),
        v0=least(r.v0[at], start),
        v1=most(r.v1[at], start),
        n=np.add.reduceat(r.n[at], start),
    )


class _Stopped(Exception):
    """The ceiling could not be brought down to the fit's value, or not
    within the work allowed."""


class _Work:
    """What is left of the work allowed on ``rows`` rows."""

    def __init__(self, rows: int, times: float = 1.0) -> None:
        self.left = times * (_WORK + _WORK_A_ROW * rows)

    def take(self, units: int) -> None:
        self.left -= units
        if self.left < 0:
            raise _Stopped


def _to_a_side(d: dict) -> npt.NDArray:
    """How far each row's numbers in the series ``d`` are from the nearest
    of 0 and 1."""
    near = np.full(np.shape(d["c"]), 0.5)
    for name in ("u", "ulo", "uhi", "ul", "ur"):
        x = np.asarray(d[name], dtype=float)
        if name in ("ulo", "uhi"):
            x = np.where(d["c"] == 2, x, 0.5)
        inner = (x > 0.0) & (x < 1.0)
        near = np.minimum(near, np.where(inner, np.minimum(x, 1.0 - x), 0.5))
    return near


def _width(d: dict) -> npt.NDArray:
    """The width of each row's interval in the series ``d``; 1 for a row
    that has none."""
    width = np.asarray(d["uhi"], float) - np.asarray(d["ulo"], float)
    return np.where(d["c"] == 2, np.maximum(width, 1e-300), 1.0)


class Problem:
    """The log-likelihood of one family on given rows, as a function of one
    number ``t``: the parameter, but ``atanh(rho)`` for the Gaussian and
    minus the parameter for the ``mirrored`` side of the Frank."""

    def __init__(
        self,
        family: Any,
        dims: list,
        weights: Any,
        mirrored: bool = False,
        work: _Work | None = None,
    ) -> None:
        self.work = _Work(len(weights)) if work is None else work
        self.family = family
        self.weights = np.asarray(weights, dtype=float)
        # How far each row is from the nearest side of the square
        near = np.minimum(*(_to_a_side(d) for d in dims))
        self.rounding = _ROUNDING * self.weights * (1.0 + _NEAR_A_SIDE / near)
        # An interval's likelihood is a difference, the finer the less of it
        for d in dims:
            self.rounding = self.rounding / _width(d)
        # ... and it is off by about this over itself (``_DIFFERENCE``)
        wide = (dims[0]["c"] == 2) | (dims[1]["c"] == 2)
        self.difference = np.where(
            wide, _DIFFERENCE * self.weights * (1.0 - np.log(near)), 0.0
        )
        rotation = family.rotation
        turns = (rotation in (90, 180), rotation in (180, 270))
        self.turned = np.zeros(self.weights.shape)
        for d, turn in zip(dims, turns):
            if turn:
                self.turned += _TURNED * self.weights / _to_a_side(d)
        for d in dims:
            self.turned = self.turned / _width(d)
        # The margins' densities do not depend on the parameter
        self.dims = [
            {**d, "logf": np.zeros_like(np.asarray(d["logf"], dtype=float))}
            for d in dims
        ]
        base = getattr(family, "base", family)
        self.base = base
        self.name = base.name
        self.mirrored = mirrored
        self.gaussian = self.name == "Gaussian"
        if self.name == "AMH":
            self.rounding = _AMH * self.rounding
        rows = rows_of(
            dims,
            weights,
            turns[0],
            turns[1] != mirrored,
        )
        self.known = rows is not None
        self.rows = rows or []
        self.boxes = [_boxed(r) for r in self.rows]
        self.boxed = any(
            r.n.size > b.n.size for r, b in zip(self.rows, self.boxes)
        )
        self.low = {
            "Clayton": 0.0,
            "Gumbel": 1.0,
            "Joe": 1.0,
            "Frank": 0.0,
        }.get(self.name, -1.0 if self.name == "AMH" else -np.inf)
        self.high = 1.0 if self.name == "AMH" else np.inf
        self.calls = 0
        self._sums()

    def _sums(self) -> None:
        """The sums over the rows observed in both series that the bounds
        far out use."""
        exact = [r for r in self.rows if r.kind == "density" and not r.wide]
        self.n = sum(float(r.n.sum()) for r in exact)
        self.d = self.k = self.m = self.squares = 0.0
        # The sums of (a - b)^2 and (a + b)^2, from below and from above
        self.apart = np.zeros((2, 2))
        for r in exact:
            u, v, n = r.u0, r.v0, r.n
            if self.gaussian:
                a, b = ndtri(u), ndtri(v)
                self.squares += float(n @ (a * a + b * b))
                # Summed as they are: from the squares and the products
                # they would cancel. The scores are off by a few units.
                off = 1e-15 * (1.0 + np.abs(a) + np.abs(b))
                for k, s in ((0, np.abs(a - b)), (1, np.abs(a + b))):
                    self.apart[0, k] += n @ np.maximum(s - off, 0.0) ** 2
                    self.apart[1, k] += n @ (s + off) ** 2
                continue
            if self.name == "Frank":
                self.d += float(n @ np.abs(u - v))
                continue
            if self.name == "Joe":
                x, y = -np.log1p(-u), -np.log1p(-v)
            else:
                x, y = -np.log(u), -np.log(v)
            least, most = np.minimum(x, y), np.maximum(x, y)
            self.k += float(n @ least)
            if self.name == "Gumbel":
                self.d += float(n @ (np.log(most) - np.log(least)))
                self.k -= float(n @ np.log(most))
                self.m += float(n @ most)
            else:
                self.d += float(n @ (most - least))

    #: The cells a side of the fit gets first
    first = _CELLS

    def climb(self, *args: Any) -> tuple[float, float, float]:
        """:func:`_climb`."""
        return _climb(*args)

    # -- the log-likelihood -------------------------------------------------
    def parameter(self, t: float) -> float:
        if self.gaussian:
            return float(np.tanh(t))
        return -t if self.mirrored else t

    def value(self, t: float) -> tuple[float, float]:
        """``L``, without the margins' densities, and the most that
        rounding can have changed it by."""
        self.calls += 1
        if self.gaussian and not abs(self.parameter(t)) < 1.0:
            return -np.inf, np.inf  # (it rounds to 1: no copula)
        self.work.take(_WORK_VALUE + self.weights.size)
        known = np.ones(self.weights.shape, dtype=bool)
        rows = self.family._rows_loglik([self.parameter(t)], self.dims, known)
        if not np.all((known & np.isfinite(rows)) | ~(self.weights > 0)):
            # A row whose likelihood is too small for a float, and has no
            # form in logs, stands at a floor: this is no value of ``L``
            return -np.inf, np.inf
        return (
            float(self.weights @ rows),
            self.strain(t)
            * float(
                self.rounding @ (1.0 + np.abs(rows))
                + self.difference
                @ np.exp(-np.maximum(rows, np.log(_SMALL_DIFFERENCE)))
            )
            + (1.0 + abs(t)) * float(self.turned.sum()),
        )

    def strain(self, t: float) -> float:
        """What the parameter multiplies a rounding of the data by: a power
        ``theta``, or ``1/sqrt(1 - rho^2)`` for a normal score."""
        if self.gaussian:
            return float(np.cosh(min(abs(t), 300.0)))
        return 1.0 + abs(t) / 30.0

    def snapped(self, t: float) -> float:
        """The number whose parameter is exactly the double that ``t``'s is
        rounded to: a correlation next to 1 has few digits left."""
        if not self.gaussian:
            return t
        rho = self.parameter(t)
        return 0.5 * float(np.log1p(rho) - np.log1p(-rho))

    # -- its curvature ------------------------------------------------------
    def _points(self, r: Rows) -> Points:
        if self.gaussian:
            u, v = (
                widened(ndtri(p), ndtri(q), 1e-13)
                for p, q in ((r.u0, r.u1), (r.v0, r.v1))
            )
            return Points(u, u, v, v)
        u, v = (widened(p, q) for p, q in ((r.u0, r.u1), (r.v0, r.v1)))
        return Points(
            u,
            widened(1.0 - r.u1, 1.0 - r.u0),
            v,
            widened(1.0 - r.v1, 1.0 - r.v0),
        )

    def _mass(self, r: Rows, edges: npt.NDArray) -> npt.NDArray:
        """The mass of the quadrants ``r`` at each of ``edges``, at the
        corner of each box where it is least, and then where it is most."""
        corner = {
            "low": (r.u0, r.v0, r.u1, r.v1),
            "high": (r.u1, r.v1, r.u0, r.v0),
            "side": (r.u0, r.v1, r.u1, r.v0),
        }[r.kind]
        point = r.u0 is r.u1 and r.v0 is r.v1
        u, v = (
            corner[:2]
            if point
            else (
                np.concatenate([corner[0], corner[2]]),
                np.concatenate([corner[1], corner[3]]),
            )
        )
        out = np.array([self._quadrant(r.kind, u, v, t) for t in edges])
        return np.stack([out, out] if point else np.split(out, 2, axis=1))

    def _quadrant(self, kind: str, u: Any, v: Any, t: float) -> Any:
        if self.gaussian:
            from .elliptical import _normal_cdf2

            a, b, rho = ndtri(u), ndtri(v), float(np.tanh(t))
            if kind == "high":
                a, b = -a, -b
            elif kind == "side":
                b, rho = -b, -rho
            return _normal_cdf2(a, b, rho)
        # (the mirrored side: the rows are turned already)
        return self.base._quadrant(
            u, v, kind == "high", kind != "low", (float(t),)
        )

    def bends(self, edges: npt.NDArray, whole: bool = False) -> npt.NDArray:
        """For each cell between two of ``edges``, a number that ``L''`` is
        nowhere above in it; from every row where ``whole``, or else from
        the boxes."""
        family = _CELLS_OF[self.name]
        if family.SWITCH is not None:
            i = int(np.searchsorted(edges, family.SWITCH))
            if 0 < i < edges.size - 1:
                return np.concatenate(
                    [
                        self.bends(edges[: i + 1], whole),
                        self.bends(edges[i:], whole),
                    ]
                )
        lo, hi = edges[:-1, None], edges[1:, None]
        cells = family(lo, hi)
        total = np.zeros(lo.shape[0])
        used = self.rows if whole else self.boxes
        for r in used:
            self.work.take(_WORK_KIND + _WORK_CELL * lo.size * r.n.size)
            if self.gaussian and r.kind == "density" and not r.wide:
                continue
            p = self._points(r)
            curve = cells.side(p) if r.kind == "side" else None
            if curve is not None:
                pass
            elif r.kind in _QUADRANTS:
                least, most = self._mass(r, edges)
                a, b = least[:-1], most[1:]
                if r.kind == "side":
                    a, b = least[1:], most[:-1]
                # (the Gaussian's is within 6e-16, the others' relative)
                slack = 4e-15 if self.gaussian else 0.0
                mass = widened(a - slack, b + slack, 1e-10)
                curve = cells.quadrant(p, _QUADRANTS[r.kind], mass)
            elif r.kind == "density":
                curve = cells.density(p)
            elif r.kind == "below":
                curve = cells.below_given(p)
            else:
                curve = cells.above_given(p)
            if r.sign > 0:
                top = curve.bend.hi
                if r.wide:
                    top = top + 0.25 * (curve.slope.hi - curve.slope.lo) ** 2
            else:
                top = -curve.bend.lo
            top = np.where(np.isnan(top), np.inf, top)
            total = total + np.sum(
                np.broadcast_to(top, (lo.shape[0], r.n.size)) * r.n, axis=1
            )
        if self.gaussian and self.n:
            total = total + _curvature.GaussianCells(
                edges[:-1], edges[1:]
            ).bend_of_sums(self.n, *self.apart[0])
        return total

    # -- far out ------------------------------------------------------------
    def beyond(self, t: float, side: int) -> float:
        """A number that ``L`` is nowhere above from ``t`` on (``side`` 1)
        or up to it (-1), for a side without an end; ``inf`` where none is
        shown."""
        far = 0.0
        if self.n:
            far = self._exact_beyond(t, side)
        for r in self.rows:
            if r.kind in ("below", "above") and not r.wide:
                far += self._given_beyond(r, t, side)
            if r.kind not in _QUADRANTS:
                continue
            # A quadrant that grows towards this end is below its limit,
            # and one that shrinks below its value here
            grows = _QUADRANTS[r.kind] * side > 0
            if r.sign < 0 and not grows:
                # The mass of a window falls to its limit, if that is
                # above 0
                mass = r.u0 - r.v0
                if r.kind != "side" or side < 0 or not (mass > 0).all():
                    return np.inf
            elif (r.sign > 0) == grows:
                mass = self._limit(r, side)
            else:
                mass = self._mass(r, np.array([t]))[1][0]
            with np.errstate(divide="ignore"):
                far += r.sign * float(r.n @ np.log(np.minimum(mass, 1.0)))
        return far

    def _given_beyond(self, r: Rows, t: float, side: int) -> float:
        """The same for rows with one series observed: 0, and less for
        those on the side whose chance tends to 0."""
        u, v = (r.u0, r.v0) if r.kind == "below" else (r.v0, r.u0)
        if self.gaussian:
            # Phi(w), w = b cosh z - a sinh z (or -w). Past z, w keeps
            # falling where its slope, b sinh z - a cosh z, is negative from
            # there on.
            a, b = ndtri(r.u0), ndtri(r.v0)
            if r.kind == "above":
                a, b = -a, -b
            a, z = side * a, side * t
            falls = np.maximum(b, b * np.tanh(z)) < a
            w = b * np.cosh(z) - a * np.sinh(z)
            return float(r.n[falls] @ log_ndtr(w[falls])) if z > 0 else 0.0
        if side < 0:
            return 0.0
        n = r.n[v < u]
        if self.name == "Frank":
            return -t * float(n @ (u - v)[v < u])
        low, high = v[v < u], u[v < u]
        if self.name == "Joe":
            d = np.log1p(-low) - np.log1p(-high)
        elif self.name == "Gumbel":
            d = np.log(np.log(low) / np.log(high))
        else:
            d = np.log(high) - np.log(low)
        if r.kind == "below":
            # du <= e^(-(theta - low) d), and for the Clayton one power more
            power = t + 1.0 if self.name == "Clayton" else t - 1.0
            return -power * float(n @ d)
        # 1 - du <= c e^(-theta d)
        if self.name == "Clayton":
            c = np.log1p(1.0 / t)
        elif self.name == "Joe":
            c = np.log(2.0)
        else:
            c = np.log1p(-2.0 * np.log(low) / t)
        return float(n @ np.minimum(c - t * d, 0.0))

    @staticmethod
    def _limit(r: Rows, side: int) -> Any:
        """The mass of a quadrant at the end where it is greatest."""
        if r.kind == "low":
            return np.minimum(r.u1, r.v1)
        if r.kind == "high":
            return np.minimum(1.0 - r.u0, 1.0 - r.v0)
        return np.minimum(r.u1, 1.0 - r.v0)

    def _exact_beyond(self, t: float, side: int) -> float:
        n, d = self.n, self.d
        slack = 1e-9 * (1.0 + abs(self.k) + n)
        if self.gaussian:
            z = side * t
            here, there = (0, 1) if side > 0 else (1, 0)
            p, q = self.apart[0, here], self.apart[1, there]
            if z < 0 or z > 300:
                return np.inf
            falls = 0.25 * (p * np.exp(2 * z) - q * np.exp(-2 * z)) - n
            if not falls > 1e-9 * (n + q):
                return np.inf
            at = -0.125 * p * np.exp(2 * z)
            return n * np.log(np.cosh(z)) + 0.25 * self.squares + at + slack
        if side < 0 or not d > 0:
            return np.inf
        if self.name == "Clayton":
            if n / (1.0 + t) > d:
                return np.inf
            return n * np.log1p(t) - t * d + self.k + slack
        if self.name == "Joe":
            if n / t > d:
                return np.inf
            return n * np.log(t) - (t - 1.0) * d + self.k + slack
        if self.name == "Gumbel":
            if t <= 1.0 or n / (t - 1.0) > d:
                return np.inf
            mean = 2.0 * self.m / n + t - 1.0
            return n * np.log(mean) - (t - 1.0) * d + self.k + slack
        if t <= 0 or n / t > d:
            return np.inf
        return (
            n * (np.log(t) - 2.0 * np.log1p(-np.exp(-0.5 * t))) - t * d + slack
        )


def runs_off(family: Any, dims: list, weights: Any) -> str | None:
    """Which way the likelihood of ``family`` on ``dims``, the margins held,
    is proven to have no maximum: ``"unbounded"`` or ``"limit"``, with
    ``"+"`` or ``"-"`` for the perfect dependence it runs to, or ``None``.

    In the frame of the family (its rotation undone, and one series turned
    for the negative end), towards the comonotone copula ``min(u, v)``:

    - ``"unbounded"``: every row observed in both series has ``u = v``
      exactly, so its density grows without bound, and every other row's
      likelihood tends to a number above 0. (A truncation window's mass is
      at most 1, and it divides.)
    - ``"limit"``: no row is observed in both series, and each row's
      likelihood is below its limit there at every parameter: an
      h-function that tends to 1, or a quadrant that grows with the
      parameter. All of them come near their highest values together, and
      none reaches it.

    It is also "unbounded" where rows only touch the diagonal, or grow while
    others fall, if the sum of their powers is above 0 (:mod:`_powers`).

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval.multivariate import Clayton
    >>> from surpyval.multivariate.parametric.copula._proof import runs_off
    >>> u = np.array([0.2, 0.5, 0.7])
    >>> dim = {"c": np.zeros(3), "u": u, "ulo": u, "uhi": u,
    ...        "ul": 0 * u, "ur": 0 * u + 1, "has_trunc": False}
    >>> runs_off(Clayton, [dim, dim], np.ones(3))
    'unbounded+'
    """
    base = getattr(family, "base", family)
    for sign, mark in ((1, "+"), (-1, "-")):
        if sign not in base.dependence_limits:
            continue
        rows = rows_of(
            dims,
            weights,
            family.rotation in (90, 180),
            (family.rotation in (180, 270)) != (sign < 0),
            order=True,
        )
        if not rows or any(r.wide for r in rows):
            continue
        dense = [r for r in rows if r.kind == "density"]
        if all(_tends_to_a_chance(r, bool(dense)) for r in rows):
            real = sign if family.rotation not in (90, 270) else -sign
            return ("unbounded" if dense else "limit") + "-+"[real > 0]
    for sign in base.dependence_limits:
        if _powers.total(dims, weights, turned_of(family, sign)) > 0:
            real = sign if family.rotation not in (90, 270) else -sign
            return "unbounded" + "-+"[real > 0]
    return None


def turned_of(family: Any, sign: int) -> tuple:
    """The series that ``family`` sees from their other end where its own
    parameter tends to perfect dependence, on the side ``sign``."""
    rotation = family.rotation
    turned = rotation in (90, 180), (rotation in (180, 270)) != (sign < 0)
    return tuple(d for d in (0, 1) if turned[d])


#: How far apart two probabilities have to be to be told apart for certain.
_APART = 1e-12


def _tends_to_a_chance(r: Rows, dense: bool) -> bool:
    """Whether the rows' likelihoods do, towards ``min(u, v)``, what one of
    the two cases of :func:`runs_off` asks: with ``dense``, the first."""
    u, v = r.u0, r.v0
    if r.sign < 0:
        return dense
    if r.kind == "density":
        return r.exact and bool(np.all(u == v))
    # (by more than their rounding: a turned series is at ``1 - v``, whose
    # last digit can put a row that only touches the line inside it)
    if r.kind == "below":
        return bool(np.all(v - u > _APART))
    if r.kind == "above":
        return bool(np.all(u - v > _APART))
    if r.kind == "side":
        return dense and bool(np.all(u - v > _APART))
    return True


class _Higher(Exception):
    """A point with a higher log-likelihood was found."""

    def __init__(self, at: float) -> None:
        self.at = at


def _climb(
    value: Callable[[float], tuple[float, float]],
    bends: Callable[[npt.NDArray], npt.NDArray],
    edges: npt.NDArray,
    K: npt.NDArray,
    top: float,
    slope: float,
    level: float,
    snapped: Callable[[float], float] = float,
) -> tuple[float, float, float]:
    """``(highest, top, slope)``: the highest that a function can be over
    ``edges[0]`` to ``edges[-1]``, at most ``level``, and the most its value
    and its slope can be at the last; :class:`_Stopped` where that is not
    shown.

    ``top`` and ``slope`` are the most its value and its slope can be at
    ``edges[0]``, and ``K`` the most its second derivative can be in each
    cell between edges (``bends`` gives it for others). In a cell that starts
    at ``x`` the function is then at most ``top + slope s + K s^2 / 2`` at
    ``x + s``. Where that goes past ``level`` a new start is made before
    there, from two values."""
    highest = top
    values = splits = j = 0
    x = began = last = float(edges[0])
    while j < K.size:
        end = float(edges[j + 1])
        k, s = float(K[j]), end - x
        ok = np.isfinite(k)
        if ok:
            peak = max(top, top + slope * s + 0.5 * k * s * s)
            if k < 0 < slope < -k * s:
                peak = max(peak, top - 0.5 * slope * slope / k)
        if ok and peak <= level:
            highest = max(highest, peak)
            top = top + slope * s + 0.5 * k * s * s
            slope = slope + k * s
            x, j = end, j + 1
            continue
        # How far the parabola stays below the level
        room = level - top
        reach = 0.0
        if ok and room > 0:
            root = slope * slope + 2.0 * k * room
            reach = 2.0 * room / (slope + np.sqrt(max(root, 0.0)))
        new = x + 0.9 * min(reach, s)
        if (
            ok
            and values < _VALUES
            and new - last > max(0.05 * (last - began), 1e-9 * abs(x))
        ):
            h = 0.02 * (new - last)
            back, new = snapped(new - h), snapped(new)
            h = new - back
            if not (back >= last and x <= new <= x + min(reach, s) and h > 0):
                raise _Stopped
            (a, e0), (b, e1) = value(back), value(new)
            values += 2
            if not np.isfinite(a + b):
                raise _Stopped
            if b - e1 > level:
                raise _Higher(new)
            highest = max(highest, level)
            i = int(np.searchsorted(edges, back, "right")) - 1
            i = max(i, 0)
            bend = max(float(np.max(K[i : j + 1 if new > x else j])), 0.0)
            slope = (b - a + e0 + e1) / h + 0.5 * bend * h
            x, top, last = new, b + e1, new
            continue
        if splits >= _SPLITS:
            # The function may well be higher just ahead
            ahead = np.r_[x + s * 0.25 ** np.arange(5, -1, -1), edges[j + 2 :]]
            for t in ahead[:12]:
                a, e0 = value(float(t))
                if a - e0 > level:
                    raise _Higher(float(t))
            raise _Stopped
        splits += 1
        fine = np.linspace(x, end, _INTO + 1)
        edges = np.concatenate([edges[: j + 1], fine[1:], edges[j + 2 :]])
        K = np.concatenate(
            [K[:j], bends(edges[j : j + _INTO + 1]), K[j + 1 :]]
        )
    return highest, top, slope


class Proof(NamedTuple):
    """What :func:`prove` found."""

    #: The parameter the proof is of: the one given, or one near it that is
    #: likelier.
    theta: float
    #: The most that the log-likelihood there can be below its highest
    #: value; ``None`` where that is not proven to be at most
    #: ``PROVEN_WITHIN``.
    short_by: float | None
    #: Values of the log-likelihood used.
    values: int = 0


def _grid(
    problem: Problem, start: float, end: float, near: float
) -> npt.NDArray:
    """The edges of the first cells from ``near`` to ``end``, on the side of
    ``start`` that ``end`` is on: they widen away from the family's own
    end."""
    if not (end - start) * (end - near) > 0:
        return np.array([end])
    if problem.gaussian:
        return np.linspace(near, end, problem.first)[1:]
    if problem.name == "AMH":
        # (finer towards +-1, where D can come near 0)
        sign = np.sign(end - start)
        left = max(1.0 - sign * near, 1e-2)
        out = sign * (1.0 - np.geomspace(left, 1e-2, problem.first))[1:]
        return np.r_[out, end]
    low = problem.low
    a, b = near - low, end - low
    if b > a:
        if a < 0.02:
            steps = np.geomspace(0.02, max(b, 0.03), problem.first)
            return low + np.r_[0.02, steps[1:]]
        return low + np.geomspace(a, b, problem.first)[1:]
    if a <= 0.01:
        return np.array([end])
    return np.r_[low + np.geomspace(a, 0.01, problem.first)[1:], end]


def _far_end(problem: Problem, t: float, side: int, value: float) -> float:
    """Where on ``side`` of ``t`` every value further out is below
    ``value``."""
    step = 1.0 if problem.gaussian else max(1.0, 0.5 * (t - problem.low))
    for _ in range(40):
        t += side * step
        with np.errstate(all="ignore"):
            if problem.beyond(t, side) < value:
                return t
        step *= 1.2 if problem.gaussian else 1.6
    raise _Stopped


def prove(
    family: Any,
    dims: list,
    weights: Any,
    theta: float,
    within: float = PROVEN_WITHIN,
) -> Proof | None:
    """What is proven of the one-parameter ``family`` fitted to ``dims``
    (its margins held) with the parameter ``theta``, to ``within``; ``None``
    for a family that this module does not cover."""
    base = getattr(family, "base", family)
    if not covers(base):
        return None
    mirrored = base.name == "Frank" and theta < 0
    problem = Problem(family, dims, weights, mirrored)
    if not problem.known or not np.isfinite(theta):
        return Proof(theta, None)
    other = (
        Problem(family, dims, weights, not mirrored, problem.work)
        if base.name == "Frank"
        else None
    )
    return prove_problem(problem, other, theta, within)


def prove_problem(
    problem: Problem, other: Problem | None, theta: float, within: float
) -> Proof:
    """:func:`prove`, for a problem that is set up; ``other`` is its mirror
    image on the other side of 0, for a family that goes on there."""
    if problem.gaussian:
        t = float(np.arctanh(theta))
    else:
        t = -float(theta) if problem.mirrored else float(theta)
    likelier = False
    try:
        with np.errstate(all="ignore"):
            here, error = problem.value(t)
            strained = problem.strain(t) > 10 and 4 * error >= 0.1 * within
            if strained or not np.isfinite(here):
                # Too far out to tell 1e-6, or where the likelihood is not
                # known: a search that stopped there may have stopped early
                other_t = _uphill(problem, _start(problem))
                if problem.value(other_t)[0] > here:
                    t, likelier = other_t, True
            for _ in range(4):
                try:
                    t, short = _prove_at(problem, other, t, within)
                    return Proof(problem.parameter(t), short, problem.calls)
                except _Higher as found:
                    t = found.at
                if other is not None and t < 0:
                    # (the peak is on the other side of 0)
                    problem, other, t = other, problem, -t
                likelier = True
                t = _uphill(problem, t)
    except _Stopped:
        pass
    # Not proven; but a likelier parameter than the one given is not thrown
    # away
    at = problem.parameter(t) if likelier else theta
    return Proof(at, None, problem.calls)


def _start(problem: Problem) -> float:
    """The likeliest point of a coarse grid."""
    if problem.gaussian:
        grid = 3.0 * np.tanh(np.linspace(-3.0, 3.0, 13))
    else:
        grid = problem.low + np.geomspace(0.1, 50.0, 12)
        grid = np.minimum(grid, problem.high)
    values = [problem.value(float(s))[0] for s in grid]
    best = int(np.argmax(values))
    if not np.isfinite(values[best]):
        raise _Stopped
    return float(grid[best])


def _uphill(problem: Problem, t: float) -> float:
    """A point near the peak that ``t`` is on the side of."""

    def down(s: float) -> float:
        value = problem.value(s)[0]
        return -value if np.isfinite(value) else np.inf

    low, high = problem.low, problem.high
    if problem.gaussian:
        # (past this a correlation has a few doubles left before 1)
        low, high = -17.0, 17.0
    size = 1.0 if problem.gaussian else max(t - low, 0.05)
    ends = []
    for side in (-1, 1):
        step, here, best = 0.02 * size, t, down(t)
        for _ in range(40):
            new = min(max(here + side * step, low), high)
            value = down(new)
            here, step = new, 2 * step
            if value > best or new in (low, high):
                break
            best = value
        ends.append(here)
    found = minimize_scalar(
        down, bounds=tuple(ends), method="bounded", options={"xatol": 1e-9}
    )
    points = [found.x, *ends]
    return float(min(points, key=down))


def may_run_off(family: Any) -> bool:
    """Whether :func:`runs_off` holds for ``family``: those covered, and the
    Student-t, whose density and h-functions have the same limits at any
    ``nu``."""
    from surpyval.multivariate.parametric.copula.elliptical import (
        StudentTCopula,
    )

    return covers(family) or type(family) is StudentTCopula


def covers(family: Any) -> bool:
    """Whether the curvature of ``family``'s log-likelihood is bounded in
    :mod:`_curvature` (not a user's own family of the same name)."""
    from surpyval.multivariate.parametric.copula import archimedean, elliptical

    cls = type(getattr(family, "base", family))
    return cls in (
        archimedean.ClaytonCopula,
        archimedean.GumbelCopula,
        archimedean.JoeCopula,
        archimedean.FrankCopula,
        archimedean.AMHCopula,
        elliptical.GaussianCopula,
    )


def _prove_at(
    problem: Problem, other: Problem | None, t: float, within: float
) -> tuple[float, float]:
    """The point next to ``t`` that the proof is of, and how far the
    log-likelihood there can be below its highest value."""
    low, high = problem.low, problem.high
    size = 1.0 if problem.gaussian else max(t - low, 0.05)
    n = max(float(problem.weights.sum()), 1.0)

    def triple(t: float, h: float) -> tuple:
        """Three points a step apart, about ``t`` or at an end of the
        range, and the values there."""
        first = min(max(t - h, low), high - 2 * h)
        points = [first, first + h, first + 2 * h]
        points = [problem.snapped(p) for p in points]
        return points, [problem.value(p) for p in points]

    # The curvature about the fit, and steps to the top of its parabola,
    # until another would gain next to nothing
    h = 0.05 * size / np.sqrt(n)
    for step in range(6):
        points, f = triple(t, h)
        second = (f[0][0] - 2 * f[1][0] + f[2][0]) / h**2
        slope = 0.5 * (f[2][0] - f[0][0]) / h
        gain = np.inf
        if second < 0:
            top = min(max(points[1] - slope / second, low), high)
            gain = -0.5 * second * (top - t) ** 2
            # (rounding makes a parabola of nothing)
            if gain < 1e-3 * within and step:
                break
            if gain < 100:
                t = top
        h = 1e-3 / np.sqrt(max(abs(second), 1e-6 / size**2, 1e-300))
        h = min(h, 1e-3 * size)
    at = 1
    if points[0] == low and t <= low + h:
        at = 0
    if points[2] == high and t >= high - h:
        at = 2
    best, error = f[at]
    if not np.isfinite(f[0][0] + f[1][0] + f[2][0]):
        raise _Stopped
    level = best + 0.5 * within
    if not 4 * error < 0.1 * within:
        raise _Stopped
    middle = points[1]
    # The range to cover, and its cells: from every row next to the fit, and
    # from the boxes the rest of the way
    end = high if np.isfinite(high) else _far_end(problem, points[2], 1, best)
    start = low if np.isfinite(low) else _far_end(problem, points[0], -1, best)
    wide = 0.1 if problem.gaussian else 0.05 * size
    near = [
        max(middle - wide, start),
        points[0],
        middle,
        points[2],
        min(middle + wide, end),
    ]
    if problem.boxed:
        inner = np.unique(near)
        sharp = problem.bends(inner, True)
    else:
        near[1:1] = [max(middle - 0.3 * wide, start)]
        near[-1:-1] = [min(middle + 0.3 * wide, end)]
        inner = np.unique(near)
        sharp = None
    left = _grid(problem, middle, start, float(inner[0]))
    right = _grid(problem, middle, end, float(inner[-1]))
    edges = np.unique(np.concatenate([left, inner, right]))
    K = problem.bends(edges, False)
    if sharp is not None:
        i = int(np.searchsorted(edges, inner[0]))
        K[i : i + sharp.size] = np.minimum(K[i : i + sharp.size], sharp)
    j = int(np.searchsorted(edges, middle))
    beside = max(float(np.max(K[max(j - 1, 0) : j + 1])), 0.0)
    if not np.isfinite(beside):
        raise _Stopped
    back, on = points[1] - points[0], points[2] - points[1]
    if not min(back, on) > 0.5 * h:
        raise _Stopped  # (too few doubles there)
    rise = (f[1][0] - f[0][0] + f[1][1] + f[0][1]) / back + 0.5 * beside * back
    fall = (f[1][0] - f[2][0] + f[1][1] + f[2][1]) / on + 0.5 * beside * on
    top = f[1][0] + f[1][1]
    # Up from the middle point, and then down from it
    up = problem.climb(
        problem.value,
        lambda t: problem.bends(t, False),
        edges[j:],
        K[j:],
        top,
        rise,
        level,
        problem.snapped,
    )
    try:
        down = problem.climb(
            lambda s: problem.value(-s),
            lambda s: problem.bends(-s[::-1], False)[::-1],
            -edges[: j + 1][::-1],
            K[:j][::-1],
            top,
            fall,
            level,
            lambda s: -problem.snapped(-s),
        )
        highest = max(best, up[0], down[0])
        if other is not None:
            # On past 0, where the family is its own mirror image
            end = _far_end(other, 0.0, 1, best)
            edges = np.r_[0.0, _grid(other, 0.0, end, 0.0)]
            beyond = _climb(
                other.value,
                lambda t: other.bends(t, False),
                edges,
                other.bends(edges, False),
                down[1],
                down[2],
                level,
            )
            highest = max(highest, beyond[0])
    except _Higher as found:
        raise _Higher(-found.at) from None
    return points[at], max(highest - best + error, 0.0)


#: What ``m - log m - 1`` is at ``m = 1/2``.
_HALF = float(np.log(2.0)) - 0.5


def prove_correlation(
    z: npt.NDArray, weights: Any, R: npt.NDArray, exchangeable: bool
) -> tuple[npt.NDArray, float | None]:
    """``(R, short_by)`` for a Gaussian copula fitted to rows observed in
    every series, with normal scores ``z``: the correlation matrix, moved to
    the top of its peak, and the most the log-likelihood there can be below
    its highest value, or ``None`` where that is not proven.

    With ``W`` the scores' matrix of mean products, the log-likelihood is
    ``-N/2 f(R)`` and a constant, ``f(R) = log det R + tr(R^-1 W)``, which
    can have several valleys over the correlation matrices. With ``m`` the
    eigenvalues of ``R^-1 W``, ``f(R) = log det W + sum(m - log m)``.

    1. ``f`` is convex where ``2 W - R`` is positive semidefinite, that is
       where every ``m`` is at least 1/2 (Zwiernik, Uhler and Richards,
       2017, JRSS B 79, 1269): a convex set.
    2. Let ``d = sum(m - log m - 1)`` at the fit. A matrix at least as
       likely has a sum no larger, and as no term is negative, no term
       larger than ``d``. If ``d < log 2 - 1/2``, the term's value at 1/2,
       then each of its ``m`` is above 1/2: it is in that set.

    So all that could be better is where the log-likelihood is concave, and
    :func:`~surpyval.utils.maximum_proof.prove` bounds it there. An
    exchangeable matrix depends on ``W`` only through its mean over every
    order of the series, which takes the place of ``W``.

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval.multivariate.parametric.copula._proof import (
    ...     prove_correlation,
    ... )
    >>> z = np.random.default_rng(0).normal(size=(200, 3))
    >>> R, short = prove_correlation(z, np.ones(200), np.eye(3), False)
    >>> short < 1e-6
    True
    """
    z = np.asarray(z, dtype=float)
    w = np.asarray(weights, dtype=float)
    N, D = float(w.sum()), z.shape[1]
    W = (z.T * w) @ z / N
    if exchangeable:
        off = (W.sum() - np.trace(W)) / (D * (D - 1))
        W = np.full((D, D), off)
        np.fill_diagonal(W, np.mean(np.sum(w @ (z * z)) / (N * D)))
        basis = [np.ones((D, D)) - np.eye(D)]
        start = np.array([R[0, 1]])
    else:
        pairs = [(i, j) for i in range(D) for j in range(i + 1, D)]
        basis = []
        for i, j in pairs:
            E = np.zeros((D, D))
            E[i, j] = E[j, i] = 1.0
            basis.append(E)
        start = np.array([R[i, j] for i, j in pairs])
    B = np.array(basis)

    def matrix(r: npt.NDArray) -> npt.NDArray:
        return np.eye(D) + np.tensordot(r, B, axes=1)

    def shares(r: npt.NDArray) -> npt.NDArray | None:
        """The eigenvalues of ``R^-1 W``."""
        S = matrix(r)
        if not np.all(np.isfinite(S)) or np.linalg.eigvalsh(S)[0] < 1e-8:
            return None
        return np.asarray(eigh(W, S, eigvals_only=True))

    def inside(r: npt.NDArray) -> bool:
        m = shares(r)
        return m is not None and bool(m[0] >= 0.5 + 1e-9)

    def fun(r: npt.NDArray) -> tuple[float, npt.NDArray]:
        P = np.linalg.inv(matrix(r))
        Q = P @ W @ P
        value = np.linalg.slogdet(P)[1] - np.sum(P * W)
        return 0.5 * N * float(value), 0.5 * N * np.einsum(
            "aij,ij->a", B, Q - P
        )

    def information(r: npt.NDArray) -> npt.NDArray:
        P = np.linalg.inv(matrix(r))
        Q = P @ W @ P
        PB, QB = P @ B, Q @ B
        cross = np.einsum("aij,bji->ab", PB, QB)
        return 0.5 * N * (cross + cross.T - np.einsum("aij,bji->ab", PB, PB))

    if not inside(start):
        return R, None
    found = maximum_proof.prove(fun, information, start, inside)
    m = shares(found.at)
    if m is None or not found.holds or not m[0] > 0:
        return R, None
    if not float(np.sum(m - np.log(m) - 1.0)) < _HALF - 1e-6:
        return R, None
    return matrix(found.at), found.short_by
