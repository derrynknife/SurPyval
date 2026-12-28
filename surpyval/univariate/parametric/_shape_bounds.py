r"""Likelihood-ratio bounds of an ExpoWeibull and a GeneralizedGamma from the
ceiling of their likelihood over every shape.

The members that a likelihood-ratio bound allows are those whose
log-likelihood ``l`` is at least a level. Let ``psi`` be the log of the
chance to be alive at an age ``t``. For any number ``m >= 0``

    ``l + m psi`` is the log-likelihood of the same rows and one more: a unit
    of the weight ``m``, still running at ``t``.

So if the highest value of that over *every* member is at most ``C``, no
allowed member has ``psi`` above ``(C - level) / m`` (``docs/proofs/
quick_shapes.rst``, Theorem 1). With the log of the chance to have failed by
``t`` the extra unit is one found failed at ``t``. The ceilings ``C`` are those
of ``_generalized_gamma_censored`` and ``_expo_weibull_maximum``, which hold for
rows of these kinds with any weights. The best ``m`` is the multiplier at the
end itself: there the two sides meet.

**An end** is found by Newton's method on the conditions for it (the slope of
``l + m psi`` is 0, and ``l`` is the level), and then shown to be the
furthest: no allowed member is beyond it by more than :data:`SURE` of its
distance from the estimate. Where one ``m`` does not show that for every shape,
the shapes are cut in two and the others are given an ``m`` of their own
(Theorem 2). What is not shown is ``nan``, and left to the searches.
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
#: The most shapes times rows, and the rounds for an age at a limit law
_WORK, _ROUNDS = 2_000_000, 12


class _Family(NamedTuple):
    law: Law
    member: Callable[..., tuple[float, float, float]]
    ceiling: Callable[..., Any]
    #: The place of the shape among the parameters, its name, and the
    #: parameter from the shape of the ceiling
    shape: int
    of_shape: Callable[[float], float]
    #: For each of the power laws cut off that the family tends to: whether it
    #: is that of the reversed ages, and the numbers of its small shapes
    limits: tuple[tuple[bool, Any], ...]
    #: ``settled`` of the ceiling, from one number for each of these
    settled: Callable[[list[float]], Any]
    #: The shape of the ceiling at a small ``k``, for each of these
    small: tuple[Callable[[float], float], ...]
    #: More for the ceiling
    more: dict[str, Any]


_FAMILIES = {
    "ExpoWeibull_": _Family(
        _expo.LAW,
        _expo.member,
        _expo.ceiling,
        2,
        lambda s: float(np.exp(s)),
        ((False, EXPO_WEIBULL),),
        lambda k: k[0],
        (lambda k: float(np.log(k)),),
        {},
    ),
    "GeneralizedGamma_": _Family(
        _gamma._LAW,
        _gamma.member,
        _gamma.ceiling,
        2,
        float,
        ((False, GENERALIZED_GAMMA), (True, GENERALIZED_GAMMA)),
        lambda k: (k[0], k[1]),
        (lambda k: float(k**-0.5), lambda k: -float(k**-0.5)),
        {"furthest": 1e5},
    ),
}


class _Asked(NamedTuple):
    """What is bounded, at each of some ages (centred logs): the log of the
    chance to be alive then (``alive``), or to have failed. ``y`` is ``None``
    for the shape itself, the greatest where ``alive``."""

    y: Array | None
    alive: bool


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
        self.names: tuple[str, ...] = ()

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

    def _psi(self, asked: _Asked, at: Array, y: Array) -> tuple:
        """The same of what is bounded at the ages ``y``; and its slope in
        ``y``, with that of the slopes."""
        n = len(at)
        if asked.y is None:
            sign = 1.0 if asked.alive else -1.0
            slope = np.zeros((n, 3))
            slope[:, 0] = sign
            none = np.zeros((n, 3))
            return (
                sign * at[:, 0],
                slope,
                np.zeros((n, 3, 3)),
                none[:, 0],
                none,
            )
        shape = np.concatenate([at[:, 0] + d for d in (-_STEP, 0, _STEP)])
        rho, a, y3 = np.tile(at[:, 1], 3), np.tile(at[:, 2], 3), np.tile(y, 3)
        law = self.family.law
        log, d1, d2 = (law.past if asked.alive else law.up_to)(
            rho * y3 - a, shape
        )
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

    def _start(self, asked: _Asked, level: float, y: Array) -> tuple:
        """Where the ends would be if the region were an ellipse, or a part
        of the way there."""
        at = np.tile(self.hat, (len(y), 1))
        _, _, bend = self._look(at[:1])
        slope = self._psi(asked, at, y)[1]
        cov = np.linalg.inv(-bend[0])
        way = slope @ cov
        size = np.sqrt((way * slope).sum(1))
        m = np.sqrt(2 * (self.value - level)) / size
        at = at + 0.7 * m[:, None] * way
        at[:, 1] = np.maximum(at[:, 1], 0.3 * self.hat[1])
        return at, m, np.sqrt(np.diag(cov))

    def _newton(
        self,
        asked: _Asked,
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
            psi, dpsi, bend, in_y, cross = self._psi(asked, at, y)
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
        psi = self._psi(asked, at, y)[0]
        on = (big < 1e-5) & (m > 0) & (np.abs(v - level) < 1e-8)
        if value is not None:
            on &= np.abs(psi - value) < 1e-9 * (1 + abs(value))
        psi = np.where(on, psi, np.nan)
        return _End(at, m, y, psi)

    # -- that nothing is beyond it

    def _with(self, asked: _Asked, y: float, m: float) -> Rows:
        """The rows, with a unit of the weight ``m`` at ``y``."""
        rows = self.data.rows
        if asked.alive:
            return rows._replace(r=np.r_[rows.r, y], n_r=np.r_[rows.n_r, m])
        return rows._replace(l=np.r_[rows.l, y], n_l=np.r_[rows.n_l, m])

    def _none_above(
        self,
        asked: _Asked,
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
        that the family tends to there."""
        at, m = start
        family = self.family
        if m > 0:
            rows, target = self._with(asked, y, m), level + m * top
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
        most = min(_MOST, _WORK // (sum(map(len, rows)) // 2 + 1))
        found = family.ceiling(
            rows, tuple(at), target, within, most, between=between, **more
        )
        if found.highest is not None:
            return True, None
        other = np.array(found.member, dtype=float)
        if not cuts or not found.best > target or other[0] == at[0]:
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
            slope = self._psi(asked, peak, here)[1][0, 1:]
            cov = np.linalg.inv(-free.curve[0])
            size = np.sqrt(slope @ cov @ slope)
            guess = np.sqrt(2 * (free.value[0] - level)) / size
            first = peak.copy()
            first[0, 1:] += 0.7 * guess * (cov @ slope)
            first[0, 1] = max(first[0, 1], 0.3 * peak[0, 1])
            end = self._newton(
                asked, level, (first, [guess], sd), here, held=True
            )
            if np.isnan(end.psi[0]):
                return False, None
            own = end.at[0], float(end.m[0])
            if not end.psi[0] < top:
                return False, own
        # Each half of the shapes with its own multiplier
        cut = float(np.sinh(0.5 * (np.arcsinh(q[0]) + np.arcsinh(at[0]))))
        if not between[0] < cut < between[1]:
            return False, None
        halves = [(start, (cut, between[1])), (own, (between[0], cut))]
        if q[0] > at[0]:
            halves = [(start, (between[0], cut)), (own, (cut, between[1]))]
        for one, part in halves[::-1]:
            shown, better = self._none_above(
                asked, y, top, level, one, part, limits, cuts - 1
            )
            if not shown:
                return False, better
        return True, None

    def ends(
        self, asked: _Asked, level: float, y: Array, value: float | None = None
    ) -> Array:
        """The greatest ``psi`` at each of the ages ``y``; or with ``value``
        the furthest age (from ``y``, that of the estimate) at which an
        allowed member has that ``psi``. ``nan`` where it was not shown."""
        n = len(y)
        out = np.full(n, np.nan)
        with np.errstate(all="ignore"):
            hat = np.tile(self.hat, (n, 1))
            of_hat = self._psi(asked, hat, y)[0]
            at, m, sd = self._start(asked, level, y)
            found = self._newton(asked, level, (at, m, sd), y, value)
            for i in range(n):
                end = _End(*(v[i : i + 1] for v in found))
                for _ in range(_STARTS):
                    if np.isnan(end.psi[0]):
                        break
                    shown, better = self._furthest(
                        asked, level, end, float(y[i]), float(of_hat[i]), value
                    )
                    if shown:
                        out[i] = end.psi[0] if value is None else end.y[0]
                    if shown or better is None:
                        break
                    first = better[0][None], [better[1]], sd
                    end = self._newton(asked, level, first, end.y, value)
                if np.isnan(out[i]) and asked.y is not None:
                    out[i] = self._at_a_limit(
                        asked, level, float(y[i]), float(of_hat[i]), value
                    )
        return out

    # -- where a law that the family tends to is the end

    def _law(self, rows: Rows, i: int) -> Cut | None:
        """The best of the power laws cut off, of the ``i``-th kind."""
        mirrored, small = self.family.limits[i]
        return cut_off(rows.mirrored() if mirrored else rows, small)

    def _of_law(self, asked: _Asked, i: int, law: Cut, y: float) -> tuple:
        """What is bounded, at the age ``y``, and its slope in ``y``."""
        mirrored = self.family.limits[i][0]
        w = law.rate * ((-y if mirrored else y) - law.cut)
        way = -law.rate if mirrored else law.rate
        if not w < 0:
            return (-np.inf if asked.alive != mirrored else 0.0), 0.0
        if asked.alive == mirrored:
            return w, way
        return float(np.log(-np.expm1(w))), way / float(np.expm1(-w)) * -1.0

    def _limit_end(
        self,
        asked: _Asked,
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
            law = self._law(self._with(asked, y, m), i)
            if law is None:
                return np.nan
            psi = self._of_law(asked, i, law, y)[0]
            kept[log_m] = psi, m, law
            return law.value - m * psi - level

        low, high = -6.0, 6.0
        if about is not None:
            near = float(np.log(about))
            low, high = near - 0.3, near + 0.3
        if not over(low) > 0 > over(high):
            if about is None:
                return None
            return self._limit_end(asked, level, y, i)
        root = brentq(over, low, high, xtol=1e-11, rtol=1e-14)
        if root not in kept:
            over(root)
        return kept[root]

    def _at_a_limit(
        self,
        asked: _Asked,
        level: float,
        y: float,
        of_hat: float,
        value: float | None,
    ) -> float:
        """The end where a power law cut off is the furthest that the level
        allows; ``nan`` where it is not shown to be."""
        best = None
        for i in range(len(self.family.limits)):
            plain = self._law(self.data.rows, i)
            if plain is None or not plain.value > level:
                continue
            age, end = y, None
            for _ in range(_ROUNDS):
                about = None if end is None else end[1]
                end = self._limit_end(asked, level, age, i, about)
                if end is None or value is None:
                    break
                # (the slope of the greatest is that of its law)
                step = (value - end[0]) / self._of_law(asked, i, end[2], age)[
                    1
                ]
                age += float(np.clip(step, -1.0, 1.0))
                if abs(step) < 1e-10:
                    break
            else:
                continue
            if end is None:
                continue
            out = end[0] - of_hat if value is None else (age - y)
            if value is not None and not asked.alive:
                out = -out
            if out > 0 and (best is None or out > best[0]):
                best = out, i, age, end
        if best is None:
            return np.nan
        out, i, age, (psi, m, law) = best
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
            self._with(asked, at_age, m),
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
            asked, at_age, top, level, (at, m), whole, True
        )
        if not shown:
            return np.nan
        return psi if value is None else age

    def _furthest(
        self,
        asked: _Asked,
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
        if asked.y is None:
            # (the shapes beyond it, without an extra unit)
            out = psi - of_hat
            if not out > 0:
                return False, None
            past = at.copy()
            past[0] = (1 if asked.alive else -1) * (psi + SURE * out)
            if asked.alive:
                part = (float(past[0]), np.inf)
            else:
                part = (-np.inf, float(past[0]))
            best = climb(
                self.family.law, self.data.rows, *(v[None] for v in past)
            )
            past = np.array([past[0], best.rho[0], best.a[0]])
            return self._none_above(asked, 0.0, 0.0, level, (past, 0.0), part)
        if value is None:
            out = psi - of_hat
            top, age = psi + SURE * out, float(end.y[0])
        else:
            # (psi falls with the age where it is that of a unit alive)
            out = (float(end.y[0]) - y) * (1 if asked.alive else -1)
            top = value
            age = float(end.y[0]) + SURE * (float(end.y[0]) - y)
        if not out > 0:
            return False, None
        return self._none_above(asked, age, top, level, (at, m), whole)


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

    def __init__(self, region: Region, below_top: float, names: list) -> None:
        self.region, self.below_top, self.names = region, below_top, names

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
                psi = self.region.ends(_Asked(y, alive), level, y)
                if (on == "sf") == alive:
                    v = np.exp(psi)
                elif on == "Hf":
                    v = -psi if alive else -np.log(-np.expm1(psi))
                else:
                    v = -np.expm1(psi)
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
        # The age of the estimate, by halving
        region = self.region
        shape, rho, a = (np.full(64, v) for v in region.hat)
        low, high = -60.0, 60.0
        k = 0 if alive else 1
        with np.errstate(all="ignore"):
            for _ in range(10):
                w = np.linspace(low, high, 64)
                log = region.family.law.tails(w, shape)[k]
                past = log <= value if alive else log >= value
                i = int(np.argmax(past))
                if not past[i] or i == 0:
                    return np.nan
                low, high = w[i - 1], w[i]
        y = np.array([(0.5 * (low + high) + a[0]) / rho[0]])
        return float(region.ends(_Asked(y, alive), level, y, value)[0])

    def parameter(
        self, name: str, crit: float, want: tuple[bool, bool]
    ) -> tuple[float, float] | None:
        """The least and the greatest value of the shape; ``None`` for the
        other parameters."""
        family = self.region.family
        if self.names.index(name) != family.shape:
            return None
        ends = [np.nan, np.nan]
        for i, asked in enumerate(want):
            if asked:
                one = self.region.ends(
                    _Asked(None, i == 1), self._level(crit), np.zeros(1)
                )[0]
                ends[i] = family.of_shape(one if i else -one)
        return ends[0], ends[1]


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
    if data is None:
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
    names = list(model.dist.parameter_names)
    return Direct(Region(family, data, hat, value), best - theirs, names)
