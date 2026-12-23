"""The refit behind ``bound_check`` of a bound on a function (``cb``,
``quantile_cb``, ``mean_cb``): the model's likelihood maximised again with
the function held at a value.

The likelihood-ratio bound on a function ``g`` of the parameters is the
furthest value of ``g`` inside the region ``2 (neg_ll(theta) -
neg_ll(fit)) <= critical value``. So with ``g`` held at the bound and
everything else free, the best fit's drop is the critical value.

``fit(fixed=)`` cannot hold a function, so the constraint is met here:
every step solves for the parameters along the constraint's own gradient
until ``g`` is the value held (:meth:`_Surface.restore`), and the
likelihood is improved along the constraint by Newton steps on its
curvature there (:meth:`_Surface.descend`). The likelihood and the function
are the model's own, evaluated as a user would, and every derivative is a
finite difference. The refit is followed from the estimate out to the value
in steps, and started from other points too; the best is kept.

A result is ``"verified"`` where the Newton step left to take would change
the drop by a small share of what the check tells apart, and no step along
any direction of the constraint, either way, finds a better fit
(:meth:`_Surface.settled`).

Independent of the searches: nothing here calls, or shares a numerical
helper with, ``surpyval._likelihood_ratio`` or the bounds built on it.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.optimize import brentq

from surpyval.utils.warnings import ignoring_warnings

#: The steps from the estimate to the value held.
STEPS = 6
#: The shortest step, as a share of the way.
SHORTEST = 1.0 / 200
#: The Newton steps of one refit, and of each refit on the way to it.
ITERATIONS = 60
ON_THE_WAY = 4
#: The likelihoods one value held may take, over all its refits: one whose
#: best fit is at infinity, and is not reached, would go on after it. What
#: is found by then is judged as it is.
BUDGET = 30_000
#: The change in the drop a settled refit may still have to make.
SETTLED = 1e-6
#: A direction is level where the likelihood's curvature along it is below
#: this (1 along a parameter alone at its scale); the steps out along one,
#: and what a refit from there may gain.
FLAT = 1e-4
OUT_ALONG = (4.0, 32.0, 256.0)
LEVEL = 1e-5
#: How far before the first failure an offset is held in turn to start from,
#: in units of the data's spread.
OFFSETS = (0.01, 0.03, 0.1, 0.2, 0.4, 0.7, 1.2, 2.0, 4.0, 10.0)
#: How near an observation that ends a parameter's range is a hair from it,
#: as a share of the data's spread.
POLE = 1e-6
#: How nearly the constraint is met (on its own scale, a log).
MET = 1e-11
#: The longest step, in units of the parameters' scales.
LONGEST = 4.0
#: The widest scale a parameter is given: one the likelihood hardly knows
#: moves by this at most in a step's unit (a log, for a positive one).
WIDEST = 1e6
#: How far off the estimate the other starts are, in standard errors, and
#: those of a wider look.
NEAR, FAR = (2.0,), (1.0, 4.0, 8.0)
#: The places each of two coordinates is tried at in a look for another
#: maximum (:meth:`_Surface.other_starts`), how far off the estimate the last
#: is (of a log, or of 1e4 scales of another), and how much worse a place may
#: be than the refit it is to better.
PLACES, FARTHEST, WORSE = 41, 14.0, 1.0
#: What is no evidence of a better maximum there: a place whose likelihood is
#: known no better than ``KNOWN`` (:func:`_window_error`), or that is more
#: than ``BEYOND`` from the estimate in a coordinate that is a log (a factor
#: of 1e43), where a family's own formulas can overflow.
KNOWN, BEYOND = 1e-5, 100.0
#: Above this a likelihood's error is no longer a size to compare with: the
#: windows it comes from have next to no digits (:class:`Margins`).
GUESSED = 0.1
#: The finite-difference steps, in the same units: of a gradient and of a
#: second derivative.
FIRST, SECOND = 1e-4, 1e-2


@dataclass(frozen=True)
class Coordinate:
    """One free parameter as the refit moves it: its place in the model's
    vector of parameters, the range it is moved in, and how: as it is, or
    ``log``, by its logarithm (a positive parameter's), or ``logit``, by
    its log odds (a distribution's probability), or, for an offset
    that ends at ``before``, by ``log(1 + distance / unit)``, which is 0
    at that end and grows as a logarithm far from it. ``end`` is the end
    of its range that an observation sets, where there is one, on the
    scale it is moved in, and ``unit`` the spread of the data."""

    index: int
    low: float
    high: float
    log: bool
    before: float = np.inf
    unit: float = 1.0
    end: float | None = None
    logit: bool = False

    def to(self, value: float) -> float:
        if self.logit:
            return float(np.log(value) - np.log1p(-value))
        if self.log:
            return float(np.log(value))
        if np.isfinite(self.before):
            away = max(self.before - value, 0.0)
            return float(np.log1p(away / self.unit))
        return float(value)

    def back(self, z: float) -> float:
        if self.logit:
            return float(1.0 / (1.0 + np.exp(-z)))
        if self.log:
            return float(np.exp(z))
        if np.isfinite(self.before):
            return float(self.before - self.unit * np.expm1(z))
        return float(z)


def coordinate(
    index: int, low: float, high: float, ends: bool = False
) -> Coordinate:
    """How a parameter between ``low`` and ``high`` is moved; ``ends``
    says that an end of its range is a value it can take."""
    if low == 0 and high == np.inf:
        return Coordinate(index, -700.0, 700.0, True)
    if low == 0 and high == 1 and not ends:
        return Coordinate(index, -700.0, 700.0, False, logit=True)
    return Coordinate(index, low, high, False)


#: What a refit that cannot be judged says (:class:`NotKnown`).
NO_DIGITS = (
    "the likelihood of the truncated or interval-censored rows cannot be "
    "computed there: the probability of a row's window is a difference that "
    "has lost its digits, so whether the value is allowed is not known"
)


class NotMet(Exception):
    """No parameters found at which the function is the value held."""


class NotKnown(NotMet):
    """No refit was found with the function at its value where the
    likelihood is known (``KNOWN``)."""


@dataclass
class Margins:
    """Whether the verdict on a refit is safe from the error its likelihood
    can hold. ``levels`` are the ``neg_ll`` a verdict turns on (the model's
    own, and the one at the drop expected), and ``tol`` how near one counts
    as on it. With no levels set, no error above ``KNOWN`` is safe."""

    levels: tuple = ()
    tol: float = 0.0

    def unsafe(self, neg_ll: float, error: float) -> bool:
        """Whether a ``neg_ll`` that can be off by ``error`` may be on the
        other side of a level (twice the error is allowed for)."""
        if error <= KNOWN:
            return False
        if not error <= GUESSED or not self.levels:
            return True
        near = 2.0 * error + self.tol
        return any(abs(neg_ll - level) <= near for level in self.levels)


@dataclass
class Refit:
    """A refit with the function held: the free coordinates it reached,
    its ``neg_ll``, whether it is a verified maximum there, and whether
    the likelihood is ``level`` along some direction from it (a maximum at
    a parameter's infinity, say)."""

    z: npt.NDArray
    neg_ll: float
    verified: bool
    level: bool = False


class _Surface:
    """The likelihood over the free ``coordinates``, and the constraint
    ``gap(theta) == 0`` on them. ``theta`` is the model's whole vector of
    parameters, those not free held at ``at``'s; ``elsewhere()`` gives
    the fits with an offset held at other places."""

    def __init__(
        self,
        neg_ll: Callable[[npt.NDArray], float],
        at: npt.NDArray,
        coordinates: list[Coordinate],
        elsewhere: Callable[[], list] = list,
    ) -> None:
        self.neg_ll = neg_ll
        self.at = np.asarray(at, dtype=float)
        self.coordinates = coordinates
        self.low = np.array([c.low for c in coordinates])
        self.high = np.array([c.high for c in coordinates])
        self.elsewhere = elsewhere
        self.spent, self.level = 0, False
        self._offsets: list | None = None
        self.start = self.moved(self.at)
        self.best = self.value(self.start)
        self.scale = self._scales(self.start)
        self._own_scale = self.scale
        self._spread: npt.NDArray | None = None

    def moved(self, theta: npt.NDArray) -> npt.NDArray:
        """The coordinates of the parameters ``theta``."""
        z = [c.to(theta[c.index]) for c in self.coordinates]
        return np.clip(z, self.low, self.high)

    def theta(self, z: npt.NDArray) -> npt.NDArray:
        out = self.at.copy()
        for c, v in zip(self.coordinates, z):
            out[c.index] = c.back(v)
        return out

    def on_a_pole(self, z: npt.NDArray) -> bool:
        """Whether ``z`` ran off to where the likelihood is unbounded: an
        offset, or an end of the support, a hair from the extreme
        observation (on it, a finite likelihood is an ordinary one: an
        Exponential's offset). No fit is there, so no region either."""
        return any(
            c.end is not None
            and 0
            < abs(v - c.end)
            < POLE * (1.0 if c.before < np.inf else c.unit)
            for c, v in zip(self.coordinates, z)
        )

    def value(self, z: npt.NDArray) -> float:
        """The likelihood at ``z``, ``inf`` where there is none."""
        self.spent += 1
        try:
            out = float(self.neg_ll(self.theta(z)))
        except (ValueError, ArithmeticError, np.linalg.LinAlgError):
            return np.inf
        return out if np.isfinite(out) else np.inf

    def _scales(self, z: npt.NDArray) -> npt.NDArray:
        best = self.value(z)
        return np.array([self._axis_scale(i, z, best) for i in range(z.size)])

    def _axis_scale(self, i: int, z: npt.NDArray, best: float) -> float:
        """How far coordinate ``i`` moves alone from ``z`` for the
        likelihood to fall by about a half: a standard error with the
        others held."""
        own = self.coordinates[i]
        size = 0.1
        if not (own.log or own.logit):
            size *= max(abs(z[i]), 1e-3)
        for _ in range(60):
            rise = []
            for way in (-size, size):
                moved = z.copy()
                moved[i] += way
                if self.low[i] <= moved[i] <= self.high[i]:
                    rise.append(self.value(moved) - best)
            # (off the end of the range or of the likelihood both ways)
            most = max(rise) if rise else np.inf
            if most > 2.0:
                size /= 2.0
            elif most < 0.05:
                size *= 2.0
                if size > 1e6 * max(abs(z[i]), 1.0):
                    break
            else:
                break
        return size

    def fresh(self, scale: npt.NDArray | None = None) -> None:
        """The scales as they are at the estimate, or ``scale``, for a
        refit from a new start (one far out changed them,
        :meth:`_bends`)."""
        self.scale = self._own_scale if scale is None else scale

    def around(self, reaches: tuple) -> Any:
        """Points off the estimate: each coordinate moved both ways by
        each of ``reaches`` of its standard error, the others moving with
        it as the likelihood's curvature says."""
        if self._spread is None:
            self.fresh()
            curve = self.curvature(self.value, self.start)
            if not np.isfinite(curve).all():
                # (a Beta4's fit whose support ends on the data has none)
                return
            w, v = np.linalg.eigh(curve)
            w = np.maximum(np.abs(w), 1e-3)
            spread = (v / w) @ v.T
            spread = spread / np.sqrt(np.diag(spread))
            self._spread = spread * self.scale[:, None]
        for reach in reaches:
            for i in range(self.start.size):
                for way in (-reach, reach):
                    z = self.start + way * self._spread[:, i]
                    yield np.clip(z, self.low, self.high), None

    def other_starts(
        self, gap: Callable[[npt.NDArray], float], than: float
    ) -> list:
        """The best places on the constraint, away from each other, whose
        likelihood is no more than ``WORSE`` above ``than``: with two
        coordinates the constraint is a line, which is looked along from end
        to end. Nothing with any other number of them."""
        if self.start.size != 2:
            return []
        places = []
        for c, z, s in zip(self.coordinates, self.start, self._own_scale):
            most = FARTHEST if c.log or c.logit else 1e4 * s
            u = np.arcsinh(most / s)
            at = z + s * np.sinh(np.linspace(-u, u, PLACES))
            places.append(np.unique(np.clip(at, c.low, c.high)))
        gaps = np.array(
            [[gap(np.array([a, b])) for b in places[1]] for a in places[0]]
        )
        found: list[tuple[float, npt.NDArray]] = []
        for i in (0, 1):
            across, signs = places[1 - i], np.sign(gaps if i == 0 else gaps.T)
            line = []
            for a, row in zip(places[i], signs):

                def held(b: float, a: float = a) -> float:
                    return gap(np.array([a, b] if i == 0 else [b, a]))

                for k in np.flatnonzero(row[:-1] * row[1:] < 0):
                    b = brentq(held, across[k], across[k + 1], xtol=1e-6)
                    z = np.array([a, b] if i == 0 else [b, a])
                    line.append((self.value(z), z))
            ends = [np.inf, *(f for f, _ in line), np.inf]
            found += [
                (f, z)
                for k, (f, z) in enumerate(line)
                if f <= min(ends[k], ends[k + 2]) and f < than + WORSE
            ]
        out: list[npt.NDArray] = []
        for _, z in sorted(found, key=lambda p: p[0]):
            if all(np.max(np.abs(z - o) / self._own_scale) > 1 for o in out):
                out.append(z)
        return out[:3]

    def scan(self, gap: Callable[[npt.NDArray], float]) -> list:
        """The refits on the constraint with an offset held too, at each of
        ``OFFSETS``: those better than their neighbours, to start from,
        with their scales. The likelihood on a constraint can have two
        maxima over an offset, one near the first failure and one far out,
        where the family is its limit (#1926)."""
        which = [
            i for i, c in enumerate(self.coordinates) if c.before < np.inf
        ]
        if not which or len(self.coordinates) < 3:
            return []
        i, low, high = which[0], self.low, self.high
        if self._offsets is None:
            self._offsets = [
                (z, self._scales(z))
                for theta in self.elsewhere()
                for z in [self.moved(theta)]
            ]
        found = []
        for z, scale in self._offsets:
            self.low, self.high = low.copy(), high.copy()
            self.low[i] = self.high[i] = z[i]
            self.scale = scale
            try:
                on = self.restore(gap, z)
                out = self.descend(gap, on, ITERATIONS, False)
                found.append((out.neg_ll, out.z, self.scale))
            except NotMet:
                found.append((np.inf, z, scale))
            finally:
                self.low, self.high = low, high
        ends = [np.inf, *(f for f, _, _ in found), np.inf]
        return [
            (z, scale)
            for k, (f, z, scale) in enumerate(found)
            if np.isfinite(f) and f <= min(ends[k], ends[k + 2])
        ]

    # -- derivatives ------------------------------------------------------

    def gradient(
        self, f: Callable[[npt.NDArray], float], z: npt.NDArray
    ) -> npt.NDArray:
        """The gradient of ``f`` in units of the scales: central
        differences, or one-sided ones of the same order at an end of a
        coordinate's range or of the likelihood."""
        out = np.zeros(z.size)
        middle = None
        for i, s in enumerate(self.scale):
            for shrink in (1.0, 0.1, 0.01):
                h = FIRST * shrink * s
                room = (z[i] - self.low[i] >= h, self.high[i] - z[i] >= h)
                if all(room):
                    up, down = z.copy(), z.copy()
                    up[i] += h
                    down[i] -= h
                    out[i] = (f(up) - f(down)) / (2 * FIRST * shrink)
                    if np.isfinite(out[i]):
                        break
                for way in (-1.0, 1.0):
                    if not room[0 if way < 0 else 1]:
                        continue
                    one, two = z.copy(), z.copy()
                    one[i] += way * h
                    two[i] += 2 * way * h
                    middle = f(z) if middle is None else middle
                    slope = 4 * f(one) - 3 * middle - f(two)
                    out[i] = way * slope / (2 * FIRST * shrink)
                    if np.isfinite(out[i]):
                        break
                if np.isfinite(out[i]):
                    break
        return out

    def curvature(
        self, f: Callable[[npt.NDArray], float], z: npt.NDArray
    ) -> npt.NDArray:
        """The matrix of second derivatives of ``f`` in units of the
        scales, at ``z`` or, by an end of a range, one difference's step
        inside it."""
        m = z.size
        h = SECOND * self.scale
        with np.errstate(invalid="ignore"):
            room = (self.high - self.low) / 4
            h = np.minimum(h, room)
            at = np.clip(z, self.low + h, self.high - h)
        out = np.zeros((m, m))
        # (one held does not move: its rows are not read)
        unit = np.where(h > 0, h / self.scale, 1.0)
        middle = f(at)

        def both_ways(*steps: int) -> float:
            """The second difference along the sum of the steps."""
            d = np.zeros(m)
            d[list(steps)] = h[list(steps)]
            return f(at + d) - 2 * middle + f(at - d)

        for i in range(m):
            out[i, i] = both_ways(i)
        for i in range(m):
            for j in range(i):
                cross = both_ways(i, j) - out[i, i] - out[j, j]
                out[i, j] = out[j, i] = cross / 2
        return out / np.outer(unit, unit)

    # -- the constraint ---------------------------------------------------

    def restore(
        self,
        gap: Callable[[npt.NDArray], float],
        z: npt.NDArray,
        slope: npt.NDArray | None = None,
    ) -> npt.NDArray:
        """The point near ``z`` at which the function is the value held:
        Newton steps along the constraint's gradient, halved where one
        makes it worse. Raises :class:`NotMet`."""
        z = np.clip(z, self.low, self.high)
        c = gap(z)
        if not np.isfinite(c):
            raise NotMet
        fresh = slope is None
        for _ in range(60):
            if abs(c) <= MET:
                return z
            if slope is None:
                slope, fresh = self.gradient(gap, z), True
            step = self._towards(c, z, slope)
            longest = np.max(np.abs(step / self.scale))
            t = min(1.0, LONGEST / longest)
            better = False
            for _ in range(12):
                trial = np.clip(z + t * step, self.low, self.high)
                found = gap(trial)
                if np.isfinite(found) and abs(found) < (1 - t / 4) * abs(c):
                    z, c, better = trial, found, True
                    break
                t /= 2
            if better:
                # (a gradient that serves is used again)
                fresh = False
                if t < 1.0:
                    slope = None
            elif abs(c) <= 100 * MET:
                return z
            elif fresh:
                raise NotMet
            else:
                slope = None
        raise NotMet

    def _towards(
        self, c: float, z: npt.NDArray, slope: npt.NDArray
    ) -> npt.NDArray:
        """The step along the constraint's gradient that takes its value
        ``c`` to 0, with each coordinate it would take past an end of its
        range stopped there and the others making up for it."""
        move = np.zeros(z.size)
        free = np.ones(z.size, dtype=bool)
        for _ in range(z.size):
            size = float(slope[free] @ slope[free])
            left = c + float(slope[~free] @ move[~free])
            move[free] = -left * slope[free] / size if size > 0 else 0.0
            if not np.isfinite(move).all():
                raise NotMet
            to = z + move * self.scale
            past = free & ((to < self.low) | (to > self.high))
            if not past.any():
                break
            ends = np.clip(to, self.low, self.high)
            move[past] = ((ends - z) / self.scale)[past]
            free &= ~past
        if not move.any():
            raise NotMet
        return move * self.scale

    def _stuck(self, z: npt.NDArray, way: npt.NDArray) -> npt.NDArray:
        """The coordinates at an end of their range that ``way`` would
        take past it."""
        return ((z <= self.low) & (way < 0)) | ((z >= self.high) & (way > 0))

    # -- the refit --------------------------------------------------------

    def _system(
        self, gap: Callable, z: npt.NDArray, bends: tuple | None = None
    ) -> tuple:
        """At a point on the constraint: the constraint's gradient, a
        basis of the directions along it, and in that basis the slope and
        the curvature of the likelihood along the constraint. A coordinate
        at an end of its range that the likelihood holds there is out of
        the basis. The second derivatives of the likelihood and of the
        constraint are worked out here, or are ``bends``, those of a point
        nearby, and are given back last."""
        if bends is None:
            bends = self._bends(gap, z)
        df, dc = self.gradient(self.value, z), self.gradient(gap, z)
        m = z.size
        free = np.ones(m, dtype=bool)
        lam = 0.0
        for _ in range(m + 1):
            size = float(dc[free] @ dc[free])
            lam = float(df[free] @ dc[free]) / size if size > 0 else 0.0
            held = self._stuck(z, -(df - lam * dc))
            if (held == ~free).all():
                break
            free = ~held
            if not free.any():
                break
        which = np.flatnonzero(free)
        basis = np.zeros((m, 0))
        if not dc.any():
            basis = np.eye(m)[:, which]
        elif which.size > 1 or (which.size == 1 and dc[which[0]] == 0):
            a = dc[which][:, None]
            q = np.linalg.qr(a, mode="complete")[0]
            basis = np.zeros((m, which.size - 1))
            basis[which] = q[:, 1:]
        if basis.shape[1] == 0:
            return dc, basis, np.zeros(0), np.zeros((0, 0)), bends
        curve = basis.T @ (bends[0] - lam * bends[1]) @ basis
        return dc, basis, basis.T @ (df - lam * dc), curve, bends

    def _bends(self, gap: Callable, z: npt.NDArray) -> tuple:
        """The second derivatives of the likelihood and of the constraint
        at ``z``, with the scales brought to what they are there: far from
        the estimate a parameter can be known a thousand times as closely,
        or as loosely, as at it."""
        for _ in range(4):
            bend = self.curvature(self.value, z)
            own = np.abs(np.diag(bend))
            own = np.where(self.low == self.high, 1.0, own)
            change = np.where(np.isfinite(own), 1 / np.sqrt(own + 1e-4), 0.1)
            if np.all((change > 0.2) & (change < 5.0)):
                break
            change = np.clip(change, 1e-2, 10.0)
            self.scale = np.minimum(self.scale * change, WIDEST)
        return bend, self.curvature(gap, z)

    def descend(
        self, gap: Callable, z: npt.NDArray, iterations: int, loose: bool
    ) -> Refit:
        """The likelihood improved along the constraint from ``z``, which
        is on it."""
        f = self.value(z)
        settled, bends, before = False, None, np.inf
        for _ in range(iterations):
            if self.spent > BUDGET:
                break
            fresh = bends is None
            dc, basis, slope, curve, bends = self._system(gap, z, bends)
            if slope.size == 0:
                settled = True
                break
            if not (np.isfinite(slope).all() and np.isfinite(curve).all()):
                break
            w, v = np.linalg.eigh(curve)
            along = v.T @ slope
            floor = 1e-8 * max(1.0, float(np.max(np.abs(w))))
            step = -along / np.maximum(np.abs(w), floor)
            left = float(np.sum(along**2 / np.maximum(np.abs(w), floor)))
            if left <= (1e-3 if loose else 0.01 * SETTLED):
                settled = True
                break
            if left > 0.1 * before and not fresh:
                # (the curvature of a point nearby serves while the steps
                # left shrink quickly)
                bends, before = None, np.inf
                continue
            before = left
            d = basis @ (v @ step)
            short = min(1.0, LONGEST / np.max(np.abs(d)))
            d *= short
            t, moved = 1.0, False
            start = z
            for _ in range(25):
                try:
                    trial = self.restore(gap, start + t * d * self.scale, dc)
                except NotMet:
                    t /= 3
                    continue
                found = self.value(trial)
                if found < f:
                    gain, moved = f - found, True
                    z, f = trial, found
                    break
                t /= 3
            while moved and t >= 1.0 and short * t < 1.0:
                # (a long way to go in a straight valley, as to a maximum
                # at infinity)
                t = min(3.0 * t, 1.0 / short)
                try:
                    trial = self.restore(gap, start + t * d * self.scale)
                except NotMet:
                    break
                found = self.value(trial)
                if not found < f:
                    break
                gain, z, f = gain + f - found, trial, found
            if t < 1.0 and not fresh:
                bends, before = None, np.inf
                continue
            if t < 1.0:
                bends, before = None, np.inf
            if not moved or gain <= 1e-13 * max(1.0, abs(f)):
                # (rounding ends the descent: ``settled`` judges it)
                settled = left <= SETTLED
                break
        return Refit(z, f, settled)

    def settled(self, gap: Callable, z: npt.NDArray) -> tuple[bool, Any]:
        """Whether ``z`` is a maximum of the likelihood on the constraint:
        the Newton step left is small, and no point a step away along the
        constraint, either way in every direction, is better. Else with
        the better point. Where the likelihood is level along a direction
        (its maximum is at a parameter's infinity, or it does not
        determine them all) the step left is rounding: there it is refitted
        from ever further out both ways, and none may gain ``LEVEL``."""
        self.level = False
        _, basis, slope, curve, _ = self._system(gap, z)
        if slope.size == 0:
            return True, None
        if not (np.isfinite(slope).all() and np.isfinite(curve).all()):
            return False, None
        f = self.value(z)
        w, v = np.linalg.eigh(curve)
        along = v.T @ slope
        firm = np.maximum(np.abs(w), 1e-8 * max(1.0, np.max(np.abs(w))))
        flat = np.abs(w) < FLAT
        self.level = bool(flat.any())
        small = float(np.sum((along**2 / firm)[~flat])) <= SETTLED
        for k in np.flatnonzero(flat):
            for length in OUT_ALONG:
                for way in (-1.0, 1.0):
                    d = way * length * (basis @ v[:, k]) * self.scale
                    scale = self.scale
                    try:
                        far = self.descend(
                            gap, self.restore(gap, z + d), ITERATIONS, False
                        )
                    except NotMet:
                        continue
                    finally:
                        self.scale = scale
                    if far.neg_ll < f - LEVEL:
                        return False, far.z
        for k in np.flatnonzero(~flat):
            for reach in (0.1, 1.0):
                length = min(reach / np.sqrt(firm[k]), LONGEST)
                for way in (-1.0, 1.0):
                    d = way * length * (basis @ v[:, k])
                    try:
                        near = self.restore(gap, z + d * self.scale)
                    except NotMet:
                        continue
                    if self.value(near) < f - SETTLED:
                        return False, near
        return small, None

    def settle(self, gap: Callable, out: Refit) -> Refit:
        """``out`` verified, or gone on from a better point found beside
        it."""
        for _ in range(8):
            fine, better = self.settled(gap, out.z)
            if better is None:
                return Refit(out.z, out.neg_ll, fine, self.level)
            out = self.descend(gap, better, ITERATIONS, False)
        return Refit(out.z, out.neg_ll, False)


def _better(one: Refit, other: Refit) -> bool:
    """Whether ``one`` is the refit to keep: the better fit, or of two as
    good the verified one."""
    near = SETTLED / 10
    return one.neg_ll < other.neg_ll - near or (
        one.neg_ll <= other.neg_ll + near
        and one.verified
        and not other.verified
    )


class FunctionProblem:
    """A bound on a function: the model's ``estimate`` of it, the range
    ``low`` to ``high`` it lies in, and the refits with it held.

    ``holding(value)`` gives the constraint that holds the function at
    ``value``, as a function of the parameters that is 0 there."""

    def __init__(
        self,
        estimate: float,
        low: float,
        high: float,
        surface: Callable[[], _Surface],
        holding: Callable[[float], Callable[[npt.NDArray], float]],
        positive: bool,
    ) -> None:
        self.estimate, self.low, self.high = estimate, low, high
        self._make, self._holding = surface, holding
        self._positive = positive
        self._surface: _Surface | None = None
        #: The same function of the models the family tends to
        self.limits: list[FunctionProblem] = []
        #: The parameters of members far from the fit to start from too,
        #: found when first asked for
        self.far: Callable[[], list] = list
        #: Whether it is the same whatever the parameters are: a function
        #: of a time before the lives start or after they end
        #: (:func:`_known_ends`), but for a share that was estimated
        self.known = False
        #: A value the function has over a range of parameters, not on an
        #: edge: 0, a quantile's all over the mass at 0 where some can fail
        #: before it. To hold it there is no constraint
        self.over_a_range: float | None = None
        #: How far off the likelihood can be at given parameters
        self.error: Callable[[npt.NDArray], float] = lambda theta: 0.0
        #: Whether a refit whose verdict that can change is made again where
        #: the likelihood is known (a regression's, whose windows are taken
        #: from ``ff`` alone, and are lost much nearer the estimate)
        self.guarded = False
        self.margins = Margins()

    @property
    def surface(self) -> _Surface:
        if self._surface is None:
            self._surface = self._make()
        return self._surface

    def _gap(self, value: float) -> Callable[[npt.NDArray], float]:
        surface, held = self.surface, self._holding(value)

        def gap(z: npt.NDArray) -> float:
            try:
                return float(held(surface.theta(z)))
            except (ValueError, ArithmeticError, np.linalg.LinAlgError):
                return np.nan

        return gap

    def hold(self, value: float, near: npt.NDArray | None = None) -> Refit:
        """The best fit with the function held at ``value``: followed
        there from the estimate, and from other starts; or from ``near``
        alone. Raises :class:`NotMet` where the function was not brought
        to the value from any."""
        with ignoring_warnings(), np.errstate(all="ignore"):
            surface, gap = self.surface, self._gap(value)
            surface.spent = 0
            if near is not None:

                def followed() -> Refit:
                    surface.fresh()
                    at = surface.restore(gap, near)
                    return surface.descend(gap, at, ITERATIONS, False)

                best = self._where_known(followed)
            else:
                best = self._where_known(
                    lambda: self._best(gap, self._starts(value, gap))
                )
        if best is None:
            raise NotMet
        return best

    def _where_known(self, search: Callable[[], Refit | None]) -> Refit | None:
        """The refit that ``search`` finds; where the error of the
        likelihood there can change the verdict (``margins``), of a
        ``guarded`` problem, the one it finds with no likelihood at places
        where it is not known (``KNOWN``). That one is no verified maximum,
        as a better can be among them."""
        surface, found = self.surface, search()

        def lost(theta: npt.NDArray) -> bool:
            return not self.error(theta) <= KNOWN

        if not self.guarded or found is None:
            return found
        error = self.error(surface.theta(found.z))
        if not self.margins.unsafe(found.neg_ll, error) or lost(
            surface.theta(surface.start)
        ):
            return found
        plain = surface.neg_ll
        surface.spent = 0
        surface.neg_ll = lambda theta: np.inf if lost(theta) else plain(theta)
        try:
            found = search()
        except NotMet:
            found = None
        finally:
            surface.neg_ll = plain
        if found is None or not np.isfinite(found.neg_ll):
            raise NotKnown
        found.verified = False
        return found

    def highest(self, times: int = 1) -> Refit | None:
        """The likelihood's own maximum with nothing held, or the level it
        rises to on the way to a parameter's infinity, refitted from the
        model's fit; ``None`` where a refit from it settles on neither. One
        that stops on the way is gone on from while that finds a better, up
        to ``times`` in all."""
        surface = self.surface

        def nothing_held(z: npt.NDArray) -> float:
            return 0.0

        with ignoring_warnings(), np.errstate(all="ignore"):
            surface.fresh()
            out = surface.descend(
                nothing_held, surface.start, ITERATIONS, False
            )
            out = surface.settle(nothing_held, out)
            for _ in range(times - 1):
                if out.verified:
                    break
                more = surface.descend(nothing_held, out.z, ITERATIONS, False)
                more = surface.settle(nothing_held, more)
                if not more.neg_ll < out.neg_ll - SETTLED:
                    break
                out = more
        return out if out.verified and not surface.on_a_pole(out.z) else None

    def hold_wide(self, value: float) -> Refit | None:
        """The best of the refits started further out."""
        with ignoring_warnings(), np.errstate(all="ignore"):
            return self._where_known(
                lambda: self._best(self._gap(value), self.surface.around(FAR))
            )

    def hold_elsewhere(
        self,
        value: float,
        than: float,
        gap: Callable[[npt.NDArray], float] | None = None,
    ) -> Refit | None:
        """The best of the refits started at the other places on the
        constraint, by a look along it (:meth:`_Surface.other_starts`), where
        the refit so far has the ``neg_ll`` ``than``. ``gap`` is another
        constraint to hold in place of the function. A place where the
        likelihood is not known (``KNOWN``, ``BEYOND``) counts as one with
        none: far from the estimate the rounding of a window's probability
        can pass for a better fit."""
        surface = self.surface
        plain = surface.neg_ll
        logs = [c.log or c.logit for c in surface.coordinates]

        def known(theta: npt.NDArray) -> float:
            off = np.abs(surface.moved(theta) - surface.start)[logs]
            if np.any(off > BEYOND) or not self.error(theta) <= KNOWN:
                return np.inf
            return plain(theta)

        with ignoring_warnings(), np.errstate(all="ignore"):
            gap = gap or self._gap(value)
            surface.spent, surface.neg_ll = 0, known
            try:
                starts = surface.other_starts(gap, than)
                return self._best(gap, [(z, None) for z in starts])
            finally:
                surface.neg_ll = plain

    def _best(self, gap: Callable, starts: Any) -> Refit | None:
        """The best of the refits from each of ``starts``."""
        surface = self.surface
        best: Refit | None = None
        for z, scale in starts:
            surface.fresh(scale)
            try:
                out = surface.descend(
                    gap, surface.restore(gap, z), ITERATIONS, False
                )
                # (one that is no better adds nothing to a verified one)
                if (
                    best is None
                    or out.neg_ll < best.neg_ll - SETTLED
                    or not best.verified
                    and out.neg_ll < best.neg_ll + LEVEL
                ):
                    out = surface.settle(gap, out)
                    if surface.on_a_pole(out.z):
                        continue
                    if best is None or _better(out, best):
                        best = out
            except NotMet:
                continue
        return best

    def _starts(self, value: float, gap: Callable) -> Any:
        """The points the refit is started from."""
        surface = self.surface
        followed = self._follow(value)
        if followed is not None:
            yield followed, None
        yield surface.start, None
        yield from surface.scan(gap)
        yield from surface.around(NEAR)
        for theta in self.far():
            yield surface.moved(theta), None

    def _follow(self, value: float) -> npt.NDArray | None:
        """The refit followed from the estimate to ``value``: in even
        steps, each halved where the function was not brought to its
        end."""
        if not np.isfinite(self.estimate) or self.estimate == value:
            return None
        if self._positive and not (self.estimate > 0 and value > 0):
            return None
        surface = self.surface
        surface.fresh()
        z, done, step = surface.start, 0.0, 1.0 / STEPS
        while done < 1.0:
            share = min(done + step, 1.0)
            if share > 1.0 - 1e-9:
                share, at = 1.0, value
            elif self._positive:
                at = self.estimate * (value / self.estimate) ** share
            else:
                at = self.estimate + share * (value - self.estimate)
            gap = self._gap(float(at))
            try:
                near = surface.restore(gap, z)
            except NotMet:
                step /= 2.0
                if step < SHORTEST:
                    return None
                continue
            z = surface.descend(gap, near, ON_THE_WAY, True).z
            done = share
        return z


# -- the models --------------------------------------------------------------


def _at(model: Any) -> Any:
    """A copy of ``model`` whose parameters can be set, without what its
    likelihood-ratio searches keep on it."""
    out = object.__new__(type(model))
    out.__dict__.update(
        (k, v)
        for k, v in vars(model).items()
        if not k.startswith("_lr_") and k != "_mean"
    )
    return out


def _log_hazard(H: Any) -> float:
    """The log of a cumulative hazard."""
    H = float(np.ravel(np.asarray(H, dtype=float))[0])
    return float(np.log(H)) if H > 0 else np.nan


#: The mean's integral: its first step, on the log of the time, and how
#: nearly two steps must agree.
MEAN_STEP, MEAN_AGREES = 0.1, 1e-11


def _mean_by_sum(
    sf: Callable, ff: Callable, origin: float, whole: bool
) -> Any:
    """The mean as a sum: ``origin`` and the area under ``sf`` past it,
    less that under ``ff`` before it on the ``whole`` line. Each is the
    trapezium rule on the log of the distance from ``origin``, where it
    converges faster than any power of the step, halved until two agree;
    ``None`` where they do not. (A regression's own mean is an adaptive
    integral, a hundred times the time.)"""

    def area(f: Callable, way: float) -> float | None:
        top = 0.0
        while f(origin + way * np.exp(np.array([top])))[0] > 0:
            if (
                f(origin + way * np.exp(np.array([top])))[0] * np.exp(top)
                < 1e-17
            ):
                break
            top += 2.0
            if top > 200.0:
                return None
        low, step = min(top, 0.0) - 40.0, MEAN_STEP
        last = np.nan
        for _ in range(6):
            u = np.arange(low, top + step, step)
            t = np.exp(u)
            now = float(step * np.sum(f(origin + way * t) * t))
            if abs(now - last) <= MEAN_AGREES * abs(now):
                return now
            last, step = now, step / 2
        return None

    after = area(sf, 1.0)
    before = area(ff, -1.0) if whole else 0.0
    if after is None or before is None:
        return None
    return origin + after - before


def _held_function(
    on: str, x: Any, call: Callable[[npt.NDArray], Any], positive: bool
) -> Callable[[float], Callable[[npt.NDArray], float]]:
    """``holding`` of a function: ``call(theta)`` is the model at
    ``theta``, whose ``of(name, x)`` is one of its functions there.

    ``sf``, ``ff`` and ``Hf`` are one constraint, on the log of the
    cumulative hazard, and so is a quantile: the ``p`` quantile is ``v``
    where ``Hf(v) = -log(1 - p)``. The others are held on their own log
    where they are positive."""

    def holding(value: float) -> Callable[[npt.NDArray], float]:
        if on in ("sf", "ff", "Hf", "quantile"):
            level = {
                "sf": lambda: -np.log(value),
                "ff": lambda: -np.log1p(-value),
                "Hf": lambda: value,
                "quantile": lambda: -np.log1p(-x),
            }[on]()
            at, target = value if on == "quantile" else x, np.log(level)
            return lambda theta: _log_hazard(call(theta)("Hf", at)) - target
        if positive:
            return lambda theta: _log_hazard(call(theta)(on, x)) - np.log(
                value
            )
        return lambda theta: (
            float(np.ravel(np.asarray(call(theta)(on, x), float))[0]) - value
        )

    return holding


def _range(on: str, low: float) -> tuple[float, float]:
    """The values a function can take."""
    if on in ("sf", "ff"):
        return 0.0, 1.0
    if on in ("quantile", "mean"):
        return low, np.inf
    return 0.0, np.inf


def _known_ends(
    dist: Any, held: Callable[[int], float]
) -> tuple[float, float]:
    """Where the lives of ``dist`` start and where they end (0 and 1, a
    Beta's), each ``nan`` where a parameter that was estimated sets it:
    ``held(j)`` is the value the ``j``-th was fixed at, or ``nan``."""
    support = getattr(dist, "support", (-np.inf, np.inf))
    set_by = getattr(dist, "support_param_index", (None, None))
    start, end = (
        held(j) if np.isnan(float(at)) and j is not None else float(at)
        for at, j in zip(support, set_by)
    )
    return start, end


def _window_error(
    dist: Any, data: Any, theta: npt.NDArray, gamma: float
) -> float:
    """How far off the negative log-likelihood of ``data`` can be at the
    distribution's parameters ``theta`` by rounding in the probabilities of
    the windows the lives were seen in or are known to be in: each is the
    difference of two values of ``ff``, or of ``sf``, whichever are the
    smaller, and has lost the digits that the two share."""
    total = 0.0
    for low, high, n in (
        (data.tl_unique, data.tr_unique, data.n_t_unique),
        (data.x_il, data.x_ir, data.n_i),
    ):
        if not len(n):
            continue
        low, high = (np.asarray(v, dtype=float) - gamma for v in (low, high))
        a, b = np.isfinite(low), np.isfinite(high)
        # (an end that is missing: nothing before it, or after it)
        F0, S0 = np.zeros(len(low)), np.ones(len(low))
        F1, S1 = np.ones(len(low)), np.zeros(len(low))
        F0[a], S0[a] = dist.ff(low[a], *theta), dist.sf(low[a], *theta)
        F1[b], S1[b] = dist.ff(high[b], *theta), dist.sf(high[b], *theta)
        by_sf = S0 < F1
        size = np.where(by_sf, S0, F1)
        apart = np.where(by_sf, S0 - S1, F1 - F0)
        lost = 4.0 * np.finfo(float).eps * size / np.abs(apart)
        total += float(np.sum(np.asarray(n) * np.where(a & b, lost, 0.0)))
    return total


def rows_error(model: Any, data: Any, theta: npt.NDArray) -> float:
    """:func:`_window_error` of a regression: how far off its negative
    log-likelihood of ``data`` can be at ``theta``. Its likelihood takes a
    window as the difference of two values of ``ff``, whichever is the
    smaller."""
    total = 0.0
    for low, high, n, Z in (
        (data.x_tl, data.x_tr, data.n_t, data.Z_t),
        (data.x_il, data.x_ir, data.n_i, data.Z_i),
    ):
        both = np.isfinite(low) & np.isfinite(high)
        if not both.any():
            continue
        with ignoring_warnings(), np.errstate(all="ignore"):
            F0, F1 = (
                np.asarray(model.ff(v[both], Z[both], *theta), dtype=float)
                for v in (low, high)
            )
            lost = 4.0 * np.finfo(float).eps * F1 / np.abs(F1 - F0)
        total += float(np.sum(np.asarray(n)[both] * lost))
    return total if total >= 0 else np.inf


def plain_problem(model: Any, on: str, x: Any) -> FunctionProblem:
    """The held refits of a function of a ``Parametric`` model, over every
    parameter that was estimated: the distribution's, the offset, the
    limited-failure proportion and the zero inflation."""
    from . import _bootstrap

    dist = model.dist
    model._ensure_surv_data()
    data = model.surv_data
    k = len(model.params)
    at = np.array(_bootstrap._point(model), dtype=float)
    estimate = _estimate(lambda _: _named(model), at, on, x)
    i_p = 1 + k if model.lfp else None
    i_0 = 1 + k + int(bool(model.lfp)) if model.zi else None
    fixed = {
        _bootstrap._point_index(model, name)
        for name in _bootstrap._fixed(model)
    }
    if on == "mean" and i_p is not None:
        # The mean is infinite with any unit that never fails, so a finite
        # one is held among the models with none
        at[i_p] = 1.0
        fixed.add(i_p)
    seen = np.asarray(data.x, dtype=float)
    seen = seen[np.isfinite(seen)]
    spread = max(float(np.ptp(seen)), 1e-300)
    support = [float(v) for v in getattr(dist, "support", (-np.inf, np.inf))]
    coordinates = []
    first = np.inf
    if model.offset and 0 not in fixed:
        # The offset is before every observation that is a failure
        c = np.asarray(data.c)
        failed = np.asarray(data.x, dtype=float)
        ends = failed[:, 1] if failed.ndim == 2 else failed
        failures = ends[(c != 1) & np.isfinite(ends)]
        first = float(failures.min()) if failures.size else np.inf
        if np.isfinite(first):
            coordinates.append(
                Coordinate(0, 0.0, 700.0, False, first, spread, end=0.0)
            )
        else:
            coordinates.append(coordinate(0, -np.inf, first))
    for j, (low, high) in enumerate(dist.bounds):
        if 1 + j in fixed:
            continue
        lo = -np.inf if low is None else float(low)
        hi = np.inf if high is None else float(high)
        # An end of the support that is a parameter: past every observation
        ends_at = getattr(dist, "support_param_index", (None, None))
        end = None
        if np.isnan(support[0]) and j == ends_at[0]:
            end = hi = min(hi, float(seen.min()))
        if np.isnan(support[1]) and j == ends_at[1]:
            end = lo = max(lo, float(seen.max()))
        if end is None:
            coordinates.append(coordinate(1 + j, lo, hi))
        else:
            coordinates.append(
                Coordinate(1 + j, lo, hi, False, unit=spread, end=end)
            )
    if i_p is not None and i_p not in fixed:
        coordinates.append(coordinate(i_p, 0.0, 1.0, ends=True))
    if i_0 is not None and i_0 not in fixed:
        # (with units that failed at 0 the mass there is above 0: at 0 they
        # would count by their density, another likelihood)
        least = 1e-300 if (seen == 0).any() else 0.0
        coordinates.append(coordinate(i_0, least, 1.0, ends=True))
    hr = getattr(model, "hr", 1.0)

    def neg_ll(theta: npt.NDArray) -> float:
        p = 1.0 if i_p is None else theta[i_p]
        f0 = 0.0 if i_0 is None else theta[i_0]
        return float(
            dist._neg_ll_func(data, *theta[1 : 1 + k], theta[0], f0, p, hr=hr)
        )

    moved = _at(model)

    def call(theta: npt.NDArray) -> Callable[[str, Any], Any]:
        moved.gamma = float(theta[0])
        moved.params = np.array(theta[1 : 1 + k])
        if i_p is not None:
            moved.lfp_p = float(theta[i_p])
        if i_0 is not None:
            moved.f0 = float(theta[i_0])
        moved.__dict__.pop("_mean", None)
        return _named(moved)

    # (with a negative offset some fail before the mass at 0: a refit's own,
    # where the offset is estimated)
    early = bool(model.offset) and (0 not in fixed or model.gamma < 0)
    from_0 = bool(model.zi) and not early
    low = 0.0 if from_0 else support[0]
    if np.isnan(low) or model.offset and not from_0:
        low = -np.inf
    start, end = _known_ends(
        dist, lambda j: at[1 + j] if 1 + j in fixed else np.nan
    )
    if model.offset:
        moved_by = at[0] if 0 in fixed else np.nan
        start, end = start + moved_by, end + moved_by
    if from_0:
        start = 0.0
        if i_0 not in fixed:
            # (at 0 itself every function is of the share that fails there)
            start = float(np.nextafter(0.0, -np.inf))
    if model.lfp and i_p not in fixed and on in ("sf", "ff", "Hf"):
        end = np.nan  # (the share that ever fails, from there on)

    def other_offsets() -> list:
        """The ordinary fits with the offset held at each of ``OFFSETS``."""
        from ._bound_check import _plain_problem

        held, out = _plain_problem(model, "gamma"), []
        for share in OFFSETS:
            try:
                fit = held.fit(first - share * spread, None)
            except (ValueError, ArithmeticError, np.linalg.LinAlgError):
                continue
            out.append(np.array(_bootstrap._point(fit), dtype=float))
        return out

    out = _problem(
        on,
        x,
        estimate,
        low,
        (start, end),
        neg_ll,
        at,
        coordinates,
        call,
        other_offsets,
    )
    out.error = lambda theta: _window_error(
        dist, data, theta[1 : 1 + k], float(theta[0])
    )
    if on == "quantile" and model.zi and early:
        out.over_a_range = 0.0
    return out


def _named(model: Any) -> Callable[[str, Any], Any]:
    """A plain model's functions by name: ``of(name, x)``."""
    return lambda name, v: (
        model.mean() if name == "mean" else getattr(model, name)(v)
    )


def _estimate(call: Callable, at: npt.NDArray, on: str, x: Any) -> float:
    name = "qf" if on == "quantile" else on
    with ignoring_warnings(), np.errstate(all="ignore"):
        out = call(at)(name, x)
    return float(np.ravel(np.asarray(out, dtype=float))[0])


def _problem(
    on: str,
    x: Any,
    estimate: float,
    low: float,
    ends: tuple[float, float],
    neg_ll: Callable,
    at: npt.NDArray,
    coordinates: list[Coordinate],
    call: Callable,
    elsewhere: Callable[[], list] = list,
) -> FunctionProblem:
    lo, hi = _range(on, low)
    positive = lo >= 0
    problem = FunctionProblem(
        estimate,
        lo,
        hi,
        lambda: _Surface(neg_ll, at, coordinates, elsewhere),
        _held_function(on, x, call, positive),
        positive,
    )
    if on not in ("quantile", "mean"):
        problem.known = bool(x <= ends[0] or x >= ends[1])
    return problem


def regression_problem(
    model: Any, on: str, x: Any, row: npt.NDArray
) -> FunctionProblem:
    """The held refits of a function of a parametric regression model at
    the covariate ``row``, over every parameter that was estimated, on its
    own rows (its start-stop rows for a time-varying-covariate fit)."""
    from surpyval.univariate.regression._fit_skeleton import centred_copy
    from surpyval.univariate.regression.kinds import TIME_SCALING

    data = model.data
    if model._has_center():
        data = centred_copy(data, model.center)
    at = np.array(model._eval_params(), dtype=float)
    held = {*model._held(), model.life_parameter}
    coordinates = [
        coordinate(
            i,
            -np.inf if low is None else float(low),
            np.inf if high is None else float(high),
        )
        for i, (name, (low, high)) in enumerate(
            zip(model.parameter_names, model.parameter_bounds)
        )
        if name not in held
    ]
    moved = _at(model)

    def neg_ll(theta: npt.NDArray) -> float:
        return float(model.model.neg_ll(data, *theta))

    def call(theta: npt.NDArray) -> Callable[[str, Any], Any]:
        moved.params = np.array(theta)
        return lambda name, v: (
            moved.mean(row)
            if name == "mean"
            else getattr(moved, name)(np.atleast_1d(v), row)
        )

    low = float(model.distribution.support[0])
    low = -np.inf if np.isnan(low) else low
    names, fixed = model.parameter_names, model._held()
    start, end = _known_ends(
        model.distribution, lambda j: at[j] if names[j] in fixed else np.nan
    )
    if model.kind in TIME_SCALING:
        # (what scales time moves both ends, but for 0)
        start, end = start if start == 0 else np.nan, np.nan
    estimate = _estimate(call, at, on, x)
    if on == "mean":
        call = _with_quick_mean(call, at, low, row)
    out = _problem(
        on, x, estimate, low, (start, end), neg_ll, at, coordinates, call
    )
    out.error = lambda theta: rows_error(model.model, data, theta)
    out.guarded = True
    return out


def _with_quick_mean(
    call: Callable, at: npt.NDArray, low: float, row: npt.NDArray
) -> Callable:
    """``call`` whose mean is :func:`_mean_by_sum`, where that is the
    model's own at the estimate."""
    own = _estimate(call, at, "mean", None)
    if not np.isfinite(own):
        return call
    whole = not np.isfinite(low)
    origin = own if whole else low

    def quick(theta: npt.NDArray) -> Any:
        of = call(theta)
        return _mean_by_sum(
            lambda t: np.asarray(of("sf", t), dtype=float),
            lambda t: np.asarray(of("ff", t), dtype=float),
            origin,
            whole,
        )

    with ignoring_warnings(), np.errstate(all="ignore"):
        first = quick(at)
    if first is None or abs(first - own) > 1e-8 * max(abs(own), 1e-300):
        return call

    def with_mean(theta: npt.NDArray) -> Callable[[str, Any], Any]:
        def of(name: str, v: Any) -> Any:
            if name != "mean":
                return call(theta)(name, v)
            out = quick(theta)
            return call(theta)("mean", v) if out is None else out

        return of

    return with_mean
