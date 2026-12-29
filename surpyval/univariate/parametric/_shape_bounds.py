r"""Likelihood-ratio bounds of an ExpoWeibull and a GeneralizedGamma from the
ceiling of their likelihood over every shape.

The members that a likelihood-ratio bound allows are those whose
log-likelihood ``l`` is at least a level. Let ``psi`` be the log of the
chance to be alive at an age ``t``. For any number ``m > 0``

    ``l + m psi`` is the log-likelihood of the same rows and one more: a unit
    of the weight ``m``, still running at ``t``.

So if no member at all has that above ``C``, no allowed member has ``psi``
above ``(C - level) / m`` (``docs/proofs/quick_shapes.rst``, Theorem 1).
With the log of the chance to have failed by ``t`` the extra unit is one found
failed at ``t``. The ceilings ``C`` are those of
``_generalized_gamma_censored`` and
``_expo_weibull_maximum``, which hold for rows of these kinds with any
weights. The best ``m`` is the multiplier at the end itself: there the two
sides meet.

**An end** is found by Newton's method on the conditions for it: the slope of
``l + m psi`` is 0, and ``l`` is the level. Or it is that of a law that the
family tends to, which no member has but some come as near to as one likes
(a power law cut off, Theorem 3). It is then shown to be the furthest: no
allowed member is beyond it by more than :data:`SURE` of its distance from the
estimate. Where one ``m`` does not show that for every shape, the shapes are
cut in two and the others are given an ``m`` of their own (Theorem 2). What is
not shown is ``nan``, and left to the searches.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt
from scipy.optimize import brentq

from . import _expo_weibull_maximum as _expo
from . import _generalized_gamma_censored as _gamma
from ._power_law_limit import EXPO_WEIBULL, GENERALIZED_GAMMA, Cut, cut_off
from ._shape_profile import Law, Rows, Scaled, climb, scaled, terms

Array = npt.NDArray

#: How far beyond an end the true one can be, over its distance from the
#: estimate, and how much of that the ceiling is to leave
SURE = 1e-6
#: The step of the differences in the shape
_STEP = 1e-4
#: Newton's steps, the rounds of a better start, how often the shapes are
#: cut, and the most shapes in a ceiling
_NEWTON, _STARTS, _CUTS, _MOST = 40, 4, 8, 15_000
#: The most shapes times rows, the most rows (a ceiling takes some hundred
#: shapes on any data, and with more rows the searches are as quick), and the
#: rounds for an age at a limit law
_WORK, _ROWS, _ROUNDS = 2_000_000, 1_000, 16
#: The largest weight of the unit that is added
_HEAVIEST = 1e200


class _Family(NamedTuple):
    law: Law
    member: Callable[..., tuple[float, float, float]]
    ceiling: Callable[..., Any]
    #: For each of the power laws cut off that the family tends to: whether it
    #: is that of the reversed ages, and the numbers of its small shapes
    limits: tuple[tuple[bool, Any], ...]
    #: ``settled`` of the ceiling, from one number for each of these
    settled: Callable[[list[float]], Any]
    #: The shape of the ceiling at a small ``k``, for each of these
    small: tuple[Callable[[float], float], ...]
    #: More for the ceiling
    more: dict[str, Any]
    #: Shapes to look for an end at
    shapes: Array


_SIZES = np.r_[np.arange(0.2, 3, 0.2), 3.0 * 1.4 ** np.arange(13)]
_FAMILIES = {
    "ExpoWeibull_": _Family(
        _expo.LAW,
        _expo.member,
        _expo.ceiling,
        ((False, EXPO_WEIBULL),),
        lambda k: k[0],
        (lambda k: float(np.log(k)),),
        {},
        np.r_[np.arange(-12, 6, 0.5), 6, 7, 8, 10, 13, 17, 22, 30, 45, 70],
    ),
    "GeneralizedGamma_": _Family(
        _gamma._LAW,
        _gamma.member,
        _gamma.ceiling,
        ((False, GENERALIZED_GAMMA), (True, GENERALIZED_GAMMA)),
        lambda k: (k[0], k[1]),
        (lambda k: float(k**-0.5), lambda k: -float(k**-0.5)),
        {"furthest": 1e5},
        np.r_[-_SIZES[::-1], 0.0, _SIZES],
    ),
}


class _End(NamedTuple):
    """Ends: the ``(shape, rho, a)``, the multipliers, the ages, and the
    values of what is bounded."""

    at: Array
    m: Array
    y: Array
    psi: Array


class Region:
    """The members of a family whose log-likelihood is at least ``level``, on
    ``data``; ``hat`` is the estimate."""

    def __init__(
        self, family: _Family, data: Scaled, hat: Array, value: float
    ) -> None:
        self.family, self.data, self.hat = family, data, hat
        #: The log-likelihood at the estimate, in the terms used here
        self.value = value
        #: The best of the laws that the family tends to
        with np.errstate(all="ignore"):
            self.laws = [
                self._law(data.rows, i) for i in range(len(family.limits))
            ]
        #: The shapes that may still be looked at for the end in hand
        self.left = 0

    # -- the likelihood and what is bounded, with slopes in every parameter

    def _look(self, at: Array) -> tuple[Array, Array, Array]:
        """The log-likelihood at each ``(shape, rho, a)``, its slope and its
        second derivative."""
        n = len(at)
        moved = np.concatenate([at, at, at])
        moved[:n, 0] -= _STEP
        moved[2 * n :, 0] += _STEP
        t = terms(self.family.law, self.data.rows, *moved.T)
        return _joined(t.value, t.slope, t.curve)

    def _psi(self, alive: bool, at: Array, y: Array) -> tuple:
        """The same of what is bounded at the ages ``y``; and its slope in
        ``y``, with that of the slopes."""
        n = len(at)
        shape = np.concatenate([at[:, 0] + d for d in (-_STEP, 0, _STEP)])
        rho, a, y3 = np.tile(at[:, 1], 3), np.tile(at[:, 2], 3), np.tile(y, 3)
        law = self.family.law
        log, d1, d2 = (law.past if alive else law.up_to)(rho * y3 - a, shape)
        curve = np.empty((3 * n, 2, 2))
        curve[:, 0, 0], curve[:, 1, 1] = d2 * y3 * y3, d2
        curve[:, 0, 1] = curve[:, 1, 0] = -d2 * y3
        value, slope, bend = _joined(log, np.c_[d1 * y3, -d1], curve)
        first, second = d1.reshape(3, n), d2.reshape(3, n)[1]
        in_y = first[1] * at[:, 1]
        cross = np.c_[
            at[:, 1] * (first[2] - first[0]) / (2 * _STEP),
            first[1] + second * at[:, 1] * y,
            -second * at[:, 1],
        ]
        return value, slope, bend, in_y, cross

    # -- an end

    def _start(self, alive: bool, level: float, y: Array) -> tuple:
        """Where the ends would be if the region were an ellipse, or a part
        of the way there."""
        at = np.tile(self.hat, (len(y), 1))
        _, _, bend = self._look(at[:1])
        slope = self._psi(alive, at, y)[1]
        cov = np.linalg.inv(-bend[0])
        way = slope @ cov
        size = np.sqrt((way * slope).sum(1))
        m = np.sqrt(2 * (self.value - level)) / size
        at = at + 0.7 * m[:, None] * way
        at[:, 1] = np.maximum(at[:, 1], 0.3 * self.hat[1])
        return at, m, np.sqrt(np.diag(cov))

    def _newton(
        self,
        alive: bool,
        level: float,
        start: tuple,
        y: Array,
        value: float | None = None,
        held: bool = False,
    ) -> _End:
        """The ends from ``start``, by Newton's method on the conditions:
        the slope of ``l + m psi`` is 0 and ``l`` is ``level``. With
        ``value`` the ages are found too, those where ``psi`` is it. With
        ``held`` the shape stays as it is. An end that was not reached is
        ``nan``."""
        at, m, sd = (np.array(v, dtype=float) for v in start)
        y, n = np.array(y, dtype=float), len(at)
        size = 4 if value is None else 5
        big = np.full(n, np.inf)
        for _ in range(_NEWTON):
            v, g, B = self._look(at)
            psi, dpsi, bend, in_y, cross = self._psi(alive, at, y)
            F = np.zeros((n, size))
            J = np.zeros((n, size, size))
            F[:, :3], F[:, 3] = g + m[:, None] * dpsi, v - level
            J[:, :3, :3] = B + m[:, None, None] * bend
            J[:, :3, 3], J[:, 3, :3] = dpsi, g
            if value is not None:
                F[:, 4], J[:, 4, :3], J[:, 4, 4] = psi - value, dpsi, in_y
                J[:, :3, 4] = m[:, None] * cross
            if held:
                F[:, 0], J[:, 0], J[:, :, 0] = 0.0, 0.0, 0.0
                J[:, 0, 0] = 1.0
            sound = np.isfinite(J).all((1, 2)) & np.isfinite(F).all(1)
            step = np.full((n, size), np.nan)
            for i in np.flatnonzero(sound):
                try:
                    step[i] = np.linalg.solve(J[i], -F[i])
                except np.linalg.LinAlgError:
                    pass
            big = (np.abs(step[:, :3]) / sd).max(1)
            part = np.minimum(1.0, 1.0 / big)
            for now, change, most in (
                (at[:, 1], step[:, 1], 0.5),
                (m, step[:, 3], 0.7),
            ):
                falls = change < 0
                room = most * now / np.where(falls, -change, 1.0)
                part = np.where(falls, np.minimum(part, room), part)
            at += part[:, None] * step[:, :3]
            m += part * step[:, 3]
            if value is not None:
                y += part * step[:, 4]
            if np.all((big < 1e-7) | ~np.isfinite(big)):
                break
        v = terms(self.family.law, self.data.rows, *at.T).value
        psi = self._psi(alive, at, y)[0]
        on = (big < 1e-5) & (m > 0) & (np.abs(v - level) < 1e-8)
        # (a unit of a weight past this: the chance is 1 to every digit)
        on &= m < _HEAVIEST
        if value is not None:
            on &= np.abs(psi - value) < 1e-9 * (1 + abs(value))
        psi = np.where(on, psi, np.nan)
        return _End(at, m, y, psi)

    # -- that nothing is beyond it

    def _with(self, alive: bool, y: float, m: float) -> Rows:
        """The rows, with a unit of the weight ``m`` at ``y``."""
        rows = self.data.rows
        if alive:
            return rows._replace(r=np.r_[rows.r, y], n_r=np.r_[rows.n_r, m])
        return rows._replace(l=np.r_[rows.l, y], n_l=np.r_[rows.n_l, m])

    def _none_above(
        self,
        alive: bool,
        y: float,
        top: float,
        level: float,
        start: tuple[Array, float],
        between: tuple[float, float],
        limits: bool = False,
        cuts: int = _CUTS,
    ) -> tuple[bool, tuple[Array, float] | None]:
        """Whether no allowed member with a shape in ``between`` has ``psi``
        at or above ``top`` at the age ``y``, shown from the member and the
        multiplier of ``start``; and where one has, that member and its
        multiplier. With ``limits`` the small shapes are bounded by the laws
        that the family tends to there (Theorem 3)."""
        at, m = start
        family = self.family
        if m > 0:
            rows, target = self._with(alive, y, m), level + m * top
        else:
            rows, target = self.data.rows, level
        t = terms(family.law, rows, *(np.array([v]) for v in at))
        within = target - float(t.value[0] + t.error[0])
        if not within > 0:
            return False, None
        more = dict(family.more)
        if limits:
            laws = [self._law(rows, i) for i in range(len(family.limits))]
            more["settled"] = family.settled(
                [
                    v.settled if v is not None and v.high < target else 0.0
                    for v in laws
                ]
            )
        most = min(self.left, _WORK // (sum(map(len, rows)) // 2 + 1))
        found = family.ceiling(
            rows, tuple(at), target, within, most, between=between, **more
        )
        self.left -= found.shapes
        if found.highest is not None:
            return True, None
        other = np.array(found.member, dtype=float)
        if (
            not (cuts and self.left > 0)
            or not found.best > target
            or other[0] == at[0]
        ):
            return False, None
        # The end among the members of that shape alone, and its multiplier
        q = other[:1]
        free = climb(family.law, self.data.rows, q, other[1:2], other[2:])
        peak = np.array([[q[0], free.rho[0], free.a[0]]])
        if not free.value[0] > level:
            own = peak[0], 0.0
        else:
            sd = _spreads(free.curve[0])
            here = np.array([y])
            first = peak
            slope = self._psi(alive, peak, here)[1][0, 1:]
            cov = np.linalg.inv(-free.curve[0])
            size = np.sqrt(slope @ cov @ slope)
            guess = np.sqrt(2 * (free.value[0] - level)) / size
            first = peak.copy()
            first[0, 1:] += 0.7 * guess * (cov @ slope)
            first[0, 1] = max(first[0, 1], 0.3 * peak[0, 1])
            end = self._newton(
                alive, level, (first, [guess], sd), here, held=True
            )
            if np.isnan(end.psi[0]):
                return False, None
            own = end.at[0], float(end.m[0])
            if not end.psi[0] < top:
                return False, own
        # Each half of the shapes with its own multiplier (Theorem 2)
        cut = float(np.sinh(0.5 * (np.arcsinh(q[0]) + np.arcsinh(at[0]))))
        if not between[0] < cut < between[1]:
            return False, None
        halves = [(start, (cut, between[1])), (own, (between[0], cut))]
        if q[0] > at[0]:
            halves = [(start, (between[0], cut)), (own, (cut, between[1]))]
        for one, part in halves[::-1]:
            shown, better = self._none_above(
                alive, y, top, level, one, part, limits, cuts - 1
            )
            if not shown:
                return False, better
        return True, None

    def ends(
        self, alive: bool, level: float, y: Array, value: float | None = None
    ) -> Array:
        """The greatest ``psi`` at each of the ages ``y``; or with ``value``
        the furthest age (from ``y``, that of the estimate) at which an
        allowed member has that ``psi``. ``nan`` where it was not shown, and
        where the level leaves the estimate out."""
        out = np.full(len(y), np.nan)
        if not self.value > level:
            return out
        for i in range(len(y)):
            # (each alone, so that a bound doesn't hang on the others asked
            # for with it)
            try:
                out[i] = self._end(alive, level, y[i : i + 1], value)
            except (ValueError, ArithmeticError, np.linalg.LinAlgError):
                # A step on rows that no data have, with the unit at an age
                # and of a weight of any size: not shown
                pass
        return out

    def _end(
        self, alive: bool, level: float, one: Array, value: float | None
    ) -> float:
        """:meth:`ends` at the one age of ``one``."""
        with np.errstate(all="ignore"):
            here = float(one[0])
            hats = float(self._psi(alive, self.hat[None], one)[0][0])
            start = self._start(alive, level, one)
            sd = start[2]
            end = self._newton(alive, level, start, one, value)
            out = self._shown(alive, level, end, sd, here, hats, value)
            if np.isnan(out):
                out = self._at_a_limit(alive, level, here, hats, value)
            if np.isnan(out):
                end = self._over_the_shapes(alive, level, here, value)
                out = self._shown(alive, level, end, sd, here, hats, value)
        return out

    def _shown(
        self,
        alive: bool,
        level: float,
        end: _End,
        sd: Array,
        y: float,
        of_hat: float,
        value: float | None,
    ) -> float:
        """``end``, or a better one that was met on the way, where it is
        shown to be the furthest; else ``nan``."""
        self.left = _MOST
        for _ in range(_STARTS):
            if np.isnan(end.psi[0]):
                break
            shown, better = self._furthest(alive, level, end, y, of_hat, value)
            last = float(end.psi[0] if value is None else end.y[0])
            at = float(end.at[0, 0])
            if shown and self._joined(alive, level, y, value, at, last):
                return last
            if shown or better is None:
                break
            first = better[0][None], [better[1]], sd
            end = self._newton(alive, level, first, end.y, value)
        return np.nan

    def _joined(
        self,
        alive: bool,
        level: float,
        y: float,
        value: float | None,
        shape: float,
        end: float,
    ) -> bool:
        """Whether the level allows every value between the estimate's and the
        end ``end``, met at ``shape`` or tended to from there. The allowed
        members of one shape are a convex set, and what is bounded has every
        value between those of any two of them: so it is asked whether the
        stretches of some shapes overlap all the way (Theorem 5). Where they
        do not, the bound is the end of the range about the estimate, and left
        to the searches."""
        between = np.linspace(np.arcsinh(self.hat[0]), np.arcsinh(shape), 24)
        shapes = np.unique(
            np.r_[self.family.shapes, np.sinh(between), self.hat[0], shape]
        )

        def on_one_scale(psi: Any, alive: bool) -> Any:
            # The log odds to be alive
            far = psi - np.log(-np.expm1(psi))
            return far if alive else -far

        # From the best member of a shape to one end (from the chance alive)
        # and the other (from that to have failed; for a quantile the same
        # share of both)
        reach = []
        for one in (True, False):
            share = value
            if value is not None and one != alive:
                share = float(np.log(-np.expm1(value)))
            found, peaks = self._slices(one, level, y, share, shapes)
            if value is None:
                reach.append(on_one_scale(found.psi, one))
            else:
                reach.append(np.where(np.isnan(found.psi), np.nan, found.y))
        if not len(peaks):
            return False
        if value is None:
            middle = on_one_scale(
                self._psi(True, peaks, np.full(len(peaks), y))[0], True
            )
            last = on_one_scale(end, alive)
        else:
            middle, last = self._ages_of(peaks, value, alive), end
        parts = np.array([middle, *reach])
        low, high = np.nanmin(parts, axis=0), np.nanmax(parts, axis=0)
        at_end = peaks[:, 0] == shape
        low = np.where(at_end, np.fmin(low, last), low)
        high = np.where(at_end, np.fmax(high, last), high)
        wanted = at_end | (peaks[:, 0] == self.hat[0])
        # (the estimate's shape and the end's, or one that is both)
        missing, so_far, held = int(wanted.sum()), -np.inf, 0
        if not at_end.any() or not (peaks[:, 0] == self.hat[0]).any():
            return False
        for k in np.argsort(low):
            if low[k] > so_far and held:
                return False
            so_far = max(so_far, high[k])
            held += int(wanted[k])
            if held == missing:
                return True
        return False

    def _ages_of(self, at: Array, value: float, alive: bool) -> Array:
        """The age at which each member ``at`` has ``psi`` of ``value``, by
        halving."""
        shape, rho, a = at.T
        low, high = np.full(len(at), -1e6), np.full(len(at), 1e6)
        for _ in range(80):
            w = 0.5 * (low + high)
            log = self.family.law.tails(w, shape)[0 if alive else 1]
            past = log <= value if alive else log > value
            past = np.where(np.isnan(log), w > 0, past)
            low, high = np.where(past, low, w), np.where(past, w, high)
        out: Array = (0.5 * (low + high) + a) / rho
        return out

    def _near(self, shapes: Array) -> tuple[Array, Array, Array]:
        """``shapes`` with a ``rho`` and ``a`` to start from: those of the
        estimate on the scale of each shape, or of the law that the family
        tends to on that side where the likelihood is higher."""
        rows, family = self.data.rows, self.family
        size = np.ones(len(shapes))
        if len(family.limits) > 1:
            size = np.maximum(np.abs(shapes), 0.7)
            size /= max(abs(self.hat[0]), 0.7)
        rho, a = self.hat[1] * size, self.hat[2] * size
        best = terms(family.law, rows, shapes, rho, a).value
        for i, (mirrored, _) in enumerate(family.limits):
            law = self.laws[i]
            if law is None:
                continue
            size = np.abs(shapes) if len(family.limits) > 1 else 1.0 + 0 * a
            r1 = law.rate * size
            a1 = (-1.0 if mirrored else 1.0) * law.cut * r1
            there = terms(family.law, rows, shapes, r1, a1).value
            better = np.isfinite(there) & ~(best >= there)
            best = np.where(better, there, best)
            rho, a = np.where(better, r1, rho), np.where(better, a1, a)
        return shapes, rho, a

    def _slices(
        self,
        alive: bool,
        level: float,
        y: float,
        value: float | None,
        shapes: Array,
    ) -> tuple[_End, Array]:
        """The ends among the allowed members of one shape alone, for each
        of ``shapes`` that has any, and the best of those members. At one
        shape they are a convex set, and Newton's method finds its end."""
        top = climb(self.family.law, self.data.rows, *self._near(shapes))
        on = np.isfinite(top.value) & (top.value > level)
        at = np.c_[shapes, top.rho, top.a][on]
        ages = np.full(len(at), y)
        if not len(at):
            return _End(at, ages, ages, ages), at
        slope = self._psi(alive, at, ages)[1][:, 1:]
        cov = np.linalg.inv(-top.curve[on])
        way = np.einsum("nij,nj->ni", cov, slope)
        spread = np.sqrt((way * slope).sum(1))
        m = np.sqrt(2 * (top.value[on] - level)) / spread
        first = at.copy()
        first[:, 1:] += 0.6 * m[:, None] * way
        first[:, 1] = np.maximum(first[:, 1], 0.3 * at[:, 1])
        sd = np.c_[np.ones(len(at)), np.sqrt(cov[:, [0, 1], [0, 1]])]
        return (
            self._newton(alive, level, (first, m, sd), ages, value, held=True),
            at,
        )

    def _over_the_shapes(
        self, alive: bool, level: float, y: float, value: float | None
    ) -> _End:
        """The furthest of the ends of :meth:`_slices` over many shapes, and
        more and more of them about the best."""
        shapes = self.family.shapes
        best = _End(*(np.full(k, np.nan) for k in ((1, 3), 1, 1, 1)))
        far = -np.inf
        for _ in range(6):
            found, _ = self._slices(alive, level, y, value, shapes)
            if not len(found.psi):
                break
            out = found.psi
            if value is not None:
                sign = 1.0 if alive else -1.0
                out = np.where(np.isnan(out), np.nan, sign * (found.y - y))
            out = np.where(np.isnan(out), -np.inf, out)
            i = int(np.argmax(out))
            if out[i] > far:
                far, best = out[i], _End(*(v[i : i + 1] for v in found))
            if not np.isfinite(far):
                break
            j = int(np.searchsorted(shapes, best.at[0, 0]))
            low = shapes[max(j - 1, 0)]
            high = shapes[min(j + 1, len(shapes) - 1)]
            shapes = np.unique(
                np.r_[best.at[0, 0], np.linspace(low, high, 11)]
            )
        return best

    # -- where a law that the family tends to is the end

    def _law(self, rows: Rows, i: int) -> Cut | None:
        """The best of the power laws cut off, of the ``i``-th kind."""
        mirrored, small = self.family.limits[i]
        return cut_off(rows.mirrored() if mirrored else rows, small)

    def _of_law(self, alive: bool, i: int, law: Cut, y: float) -> tuple:
        """What is bounded, at the age ``y``, and its slope in ``y``."""
        mirrored = self.family.limits[i][0]
        w = law.rate * ((-y if mirrored else y) - law.cut)
        way = -law.rate if mirrored else law.rate
        if not w < 0:
            return (-np.inf if alive != mirrored else 0.0), 0.0
        if alive == mirrored:
            return w, way
        return float(np.log(-np.expm1(w))), way / float(np.expm1(-w)) * -1.0

    def _limit_end(
        self,
        alive: bool,
        level: float,
        y: float,
        i: int,
        about: float | None = None,
    ) -> tuple[float, float, Cut] | None:
        """The greatest ``psi`` at ``y`` of the power laws of the ``i``-th
        kind that the level allows, its multiplier (``about`` this, if it is
        given) and its law."""
        kept: dict[float, Any] = {}

        def over(log_m: float) -> float:
            m = float(np.exp(log_m))
            law = self._law(self._with(alive, y, m), i)
            if law is None:
                return np.nan
            psi = self._of_law(alive, i, law, y)[0]
            kept[log_m] = psi, m, law
            return law.value - m * psi - level

        low, high = -6.0, 6.0
        if about is not None:
            near = float(np.log(about))
            low, high = near - 0.3, near + 0.3
        if not over(low) > 0 > over(high):
            if about is None:
                if over(low) > 0 and high in kept and kept[high][0] == 0:
                    return kept[high]
                return None
            return self._limit_end(alive, level, y, i)
        # (one that has not settled is told by ``off``)
        root = brentq(over, low, high, xtol=1e-11, rtol=1e-14, disp=False)
        if root not in kept:
            over(root)
        psi, m, law = kept[root]
        # The best law's cut is found to about its square root's digits, so it
        # can be a little off the level: what that is worth is added, which
        # leaves its square. (A best law that jumps with m, past the level, is
        # no end.)
        off = law.value - m * psi - level
        if not abs(off) < 1e-4 or (psi < 0 and not psi + off / m < 0):
            return None
        return psi + off / m, m, law

    def _at_a_limit(
        self,
        alive: bool,
        level: float,
        y: float,
        of_hat: float,
        value: float | None,
    ) -> float:
        """The end where a power law cut off is the furthest that the level
        allows; ``nan`` where it is not shown to be."""
        best = None
        for i in range(len(self.family.limits)):
            plain = self.laws[i]
            if plain is None or not plain.value > level:
                continue
            age, end = y, None
            for _ in range(_ROUNDS):
                about = None if end is None else end[1]
                end = self._limit_end(alive, level, age, i, about)
                if end is None or value is None:
                    break
                # (the slope of the greatest is that of its law; where that is
                # 0 the chance is 1, and the age further on)
                slope = self._of_law(alive, i, end[2], age)[1]
                step = 0.25 if alive else -0.25
                if slope:
                    step = (value - end[0]) / slope
                age += float(np.clip(step, -1.0, 1.0))
                if abs(step) < 1e-10:
                    break
            else:
                continue
            if end is None:
                continue
            out = end[0] - of_hat if value is None else (age - y)
            if value is not None and not alive:
                out = -out
            if out > 0 and (best is None or out > best[0]):
                best = out, i, age, end
        if best is None:
            return np.nan
        out, i, age, (psi, m, law) = best
        edge = self.family.small[i](1e-5)
        last = psi if value is None else age
        if not self._joined(alive, level, y, value, edge, last):
            return np.nan
        if value is None and psi == 0:
            # (no chance is above 1)
            return 0.0
        self.left = _MOST
        top, at_age = psi + SURE * out, age
        if value is not None:
            top, at_age = value, age + SURE * (age - y)
        # A member next to the law
        k = np.r_[max(law.settled, 1e-5), 1e-4, 1e-3, 1e-2, 0.1]
        shape = np.array([self.family.small[i](v) for v in k])
        sign = -1.0 if self.family.limits[i][0] else 1.0
        size = np.abs(shape) if len(self.family.limits) > 1 else np.ones(5)
        near = climb(
            self.family.law,
            self._with(alive, at_age, m),
            shape,
            law.rate * size,
            sign * law.rate * law.cut * size,
        )
        j = int(
            np.argmax(np.where(np.isfinite(near.value), near.value, -np.inf))
        )
        at = np.array([shape[j], near.rho[j], near.a[j]])
        whole = (-np.inf, np.inf)
        shown, _ = self._none_above(
            alive, at_age, top, level, (at, m), whole, True
        )
        if not shown:
            return np.nan
        return psi if value is None else age

    def _furthest(
        self,
        alive: bool,
        level: float,
        end: _End,
        y: float,
        of_hat: float,
        value: float | None,
    ) -> tuple[bool, tuple[Array, float] | None]:
        """Whether no allowed member is beyond ``end`` by more than
        :data:`SURE` of its distance from the estimate."""
        at, m, psi = end.at[0], float(end.m[0]), float(end.psi[0])
        whole = (-np.inf, np.inf)
        if value is None:
            out = psi - of_hat
            top, age = psi + SURE * out, float(end.y[0])
        else:
            # (psi falls with the age where it is that of a unit alive)
            out = (float(end.y[0]) - y) * (1 if alive else -1)
            top = value
            age = float(end.y[0]) + SURE * (float(end.y[0]) - y)
        if not out > 0:
            return False, None
        return self._none_above(alive, age, top, level, (at, m), whole)


def _joined(value: Array, slope: Array, curve: Array) -> tuple:
    """The value, slope and second derivative in ``(shape, rho, a)``, from
    those in ``(rho, a)`` at a step below each shape, there, and above."""
    n = len(value) // 3
    v, s = value.reshape(3, n), slope.reshape(3, n, 2)
    g = np.empty((n, 3))
    g[:, 0], g[:, 1:] = (v[2] - v[0]) / (2 * _STEP), s[1]
    B = np.empty((n, 3, 3))
    B[:, 0, 0] = ((v[2] - v[1]) - (v[1] - v[0])) / _STEP**2
    B[:, 0, 1:] = B[:, 1:, 0] = (s[2] - s[0]) / (2 * _STEP)
    B[:, 1:, 1:] = curve.reshape(3, n, 2, 2)[1]
    return v[1], g, B


def _spreads(curve: Array) -> Array:
    """The standard errors of ``(shape, rho, a)`` at a held shape."""
    return np.r_[1.0, np.sqrt(np.diag(np.linalg.inv(-curve)))]


class Direct:
    """A fitted model's bounds, asked for as those of
    ``surpyval.univariate._direct_lr``."""

    def __init__(self, region: Region, below_top: float) -> None:
        self.region, self.below_top = region, below_top

    def _level(self, crit: float) -> float:
        return self.region.value + self.below_top - 0.5 * crit

    def _ages(self, t: Array) -> Array:
        data = self.region.data
        return (np.log(t) - data.least - data.centre) / data.spread

    def band(
        self,
        t: Array,
        Z: Array,
        on: str,
        crit: float,
        want: tuple[bool, bool],
    ) -> tuple[Array, Array]:
        """The least and the greatest ``on`` (``"sf"``, ``"ff"`` or ``"Hf"``)
        at each time; ``nan`` where one was not shown."""
        t = np.asarray(t, dtype=float)
        start, end = t <= 0, np.isposinf(t)
        inside = np.isfinite(t) & ~start
        first = {"sf": 1.0, "ff": 0.0, "Hf": 0.0}[on]
        last = {"sf": 0.0, "ff": 1.0, "Hf": np.inf}[on]
        level = self._level(crit)
        out = []
        for greatest, asked in zip((False, True), want):
            ends = np.full(len(t), np.nan)
            if asked:
                ends[start], ends[end] = first, last
                alive = greatest == (on == "sf")
                y = self._ages(t[inside])
                psi = self.region.ends(alive, level, y)
                if on == "Hf":
                    with np.errstate(divide="ignore"):
                        v = -psi if alive else -np.log(-np.expm1(psi))
                elif (on == "sf") == alive:
                    v = np.exp(psi)
                else:
                    v = 0.0 - np.expm1(psi)
                ends[inside] = v
            out.append(ends)
        return out[0], out[1]

    def quantiles(
        self, p: Array, Z: Array, crit: float, want: tuple[bool, bool]
    ) -> tuple[Array, Array]:
        """The least and the greatest age by which the share ``p[k]`` has
        failed."""
        p = np.asarray(p, dtype=float)
        level, data = self._level(crit), self.region.data
        ends = []
        for alive, asked in zip((False, True), want):
            y = np.full(len(p), np.nan)
            for i in np.flatnonzero((p > 0) & (p < 1) & asked):
                value = float(np.log1p(-p[i]) if alive else np.log(p[i]))
                y[i] = self._quantile(value, alive, level)
            with np.errstate(over="ignore"):
                ends.append(np.exp(data.least + data.centre + data.spread * y))
        return ends[0], ends[1]

    def _quantile(self, value: float, alive: bool, level: float) -> float:
        region = self.region
        with np.errstate(all="ignore"):
            y = region._ages_of(region.hat[None], value, alive)
        return float(region.ends(alive, level, y, value)[0])

    def parameter(
        self, name: str, crit: float, want: tuple[bool, bool]
    ) -> tuple[float, float] | None:
        """``None``: the interval on a parameter is left to the searches."""
        return None


def for_model(model: Any, neg_ll: Callable[[Array], float]) -> Direct | None:
    """The bounds of a fitted ``Parametric`` model, or ``None`` where they are
    the searches'. ``neg_ll`` is its negative log-likelihood."""
    from ._maximum_exists import failure_ranges

    family = _FAMILIES.get(type(model.dist).__name__)
    if family is None or model.method != "MLE":
        return None
    if model.offset or model.lfp or model.zi or model._user_fixed_idx():
        return None
    if getattr(model, "hr", 1.0) != 1:
        return None
    rows = model.surv_data
    if np.any(np.asarray(rows.tl) > 0) or np.any(np.asarray(rows.tr) < np.inf):
        return None
    data = scaled(*failure_ranges(model.dist, rows)[:3])
    if data is None or sum(map(len, data.rows)) // 2 > _ROWS:
        return None
    params = np.asarray(model.params, dtype=float)
    with np.errstate(all="ignore"):
        hat = np.array(family.member(data, params))
        t = terms(family.law, data.rows, *(np.array([v]) for v in hat))
        value = float(t.value[0])
        theirs = -float(neg_ll(params))
    # (the same likelihood, to rounding: what follows is about this one)
    if not abs(data.on_the_ages(value) - theirs) <= 1e-9 * (1 + abs(theirs)):
        return None
    best = -float(model._lr_searches()._lr_reference_nll())
    return Direct(Region(family, data, hat, value), best - theirs)
