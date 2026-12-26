"""The cure models with a Weibull latency, one shape at a time: a ceiling on
the log-likelihood over every parameter value, or a proof that data have no
maximum. For failures at known ages and units still running, watched from new.

With ``w = x ** b`` a Weibull of the shape ``b`` is an Exponential, whose
log-likelihood is concave in the other parameters (:mod:`._concave`). So
``P(b)``, the highest log-likelihood at the shape ``b``, is known at any ``b``,
and what is left is one number:

1. *A range of shapes.* ``P(b) = R log b + b sum(y) + Q(w) - ...``, with ``R``
   failures and ``y`` the log ages, and ``Q`` falls in every ``w`` and is
   convex in them together: each unit's part is, at any parameters, as the
   hazard in ``w`` never rises where no share is above 1 and no rate below 0.
   ``exp(b y)`` is above its tangent in ``b``. So over a range of ``b``, ``Q``
   is at most the straight line between its values for the tangents at the two
   ends. That ceiling is above ``P`` by the square of the range's width.
2. *Far shapes.* A mixture is no likelier than its failures alone under their
   best Weibull, concave in ``b``. A promotion-time model has a bound of the
   form ``c + R log b - D b`` (:meth:`Problem.far`), and ``R (log b - 1)``.
3. *The edges.* Where the ceiling is not below the fit, it is of the models
   without a cured share: they cannot be the maximum, being no members.

There is no maximum if, at every shape where ``P`` can reach its highest
value, some group is likelier the smaller its cured share (its *multiplier*,
:mod:`._ways_out`).
"""

from __future__ import annotations

import math
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt

from surpyval.univariate.parametric.fitters.concave import (
    family_of,
    kinds_of_data,
)
from surpyval.utils.linalg import finite_lstsq
from surpyval.utils.maximum_proof import PROVEN_WITHIN

from . import _links
from ._concave import groups_of, layout_of

#: The most ranges of shapes looked at, in all, before giving up. (A proof
#: that succeeds takes 50 to 200, as a rule.)
_MOST = 1000
#: A range is not halved below this share of its shape.
_NARROW = 1e-7
#: A number this near the end of its range is taken there: beside it a step
#: that the end cuts short goes nowhere.
_AT_END = 1e-12
#: A multiplier has to be this much above 0, per unit.
_CLEAR = 1e-6


def _moments(u: npt.NDArray) -> tuple[npt.NDArray, ...]:
    """The integrals of ``t ** j exp(-u t)`` over (0, 1), ``j`` 0 to 2."""
    small = np.abs(u) < 0.05
    v = np.where(small, 1.0, u)
    e = np.exp(-v)
    e0 = -np.expm1(-v) / v
    e1 = (e0 - e) / v
    e2 = (2.0 * e1 - e) / v
    s = np.where(small, u, 0.0)
    out = []
    for j, exact in enumerate((e0, e1, e2)):
        term, total = np.ones_like(s), np.zeros_like(s)
        for i in range(9):
            total = total + term / (i + j + 1)
            term = term * -s / (i + 1)
        out.append(np.where(small, total, exact))
    return tuple(out)


class Inner(NamedTuple):
    """The best of the other parameters at some ``w``, one row for each."""

    #: The highest log-likelihood (without the terms in the shape), and how
    #: far below it the value found can be.
    value: npt.NDArray
    short: npt.NDArray
    #: The parameters: the share's, then the rate of each life (its log, for
    #: a mixture).
    at: npt.NDArray


class Problem:
    """A cure regression with a Weibull latency on some data, as a function
    of the shape."""

    def __init__(
        self,
        y: npt.NDArray,
        n: npt.NDArray,
        failed: npt.NDArray,
        X: npt.NDArray,
        life: npt.NDArray,
        mixture: bool,
    ) -> None:
        rows = np.column_stack([y, failed, life, X])
        rows, of = np.unique(rows, axis=0, return_inverse=True)
        self.n = np.bincount(np.asarray(of).reshape(-1), weights=n)
        self.failed, self.life = rows[:, 1] > 0, rows[:, 2].astype(int)
        self.X = rows[:, 3:]
        self.mixture = mixture
        self.lives = int(self.life.max()) + 1
        self.of_life = np.eye(self.lives)[self.life]
        self.d = np.where(self.failed, self.n, 0.0)
        self.R = float(self.d.sum())
        # Ages from the failures' middle, a unit of time
        self.middle = float(self.d @ rows[:, 0]) / self.R
        self.y = rows[:, 0] - self.middle
        #: The part of the log-likelihood with neither parameters nor shape.
        self.constant = -float(self.d @ rows[:, 0])
        self.c = self.X.shape[1]
        self.edges = self.c if mixture else self.lives
        #: The products of the columns, row by row, for the second derivative.
        self.square = np.einsum("ij,ik->ijk", self.X, self.X).reshape(
            len(self.X), -1
        )
        self.cross = np.einsum("ij,ik->ijk", self.X, self.of_life).reshape(
            len(self.X), -1
        )
        #: Where the answers lie from :meth:`_guess`, once one is known.
        self.turn: "npt.NDArray | None" = None

    # -- at given w ---------------------------------------------------------

    def _guess(self, W: npt.NDArray) -> npt.NDArray:
        rate = (self.d @ self.of_life) / ((W * self.n) @ self.of_life)
        out = np.zeros((len(W), self.c + self.lives))
        if self.mixture:
            out[:, : self.c] = math.log(0.7)
            out[:, self.c :] = np.log(rate) + 0.5
            return out
        # Rates such that the failures' ages are in the middle, and theta as
        # it is best with them in each life (whose constants are mixes of the
        # columns)
        rate = 0.5 * (self.d @ self.of_life) / ((W * self.d) @ self.of_life)
        part = W * _moments((rate @ self.of_life.T) * W)[0]
        total = (self.d @ self.of_life) / ((part * self.n) @ self.of_life)
        mix = finite_lstsq(self.X, self.of_life, rcond=None)[0]
        out[:, : self.c] = np.log(total) @ mix.T
        out[:, self.c :] = rate
        return out

    def _start(self, W: npt.NDArray) -> npt.NDArray:
        """:meth:`_guess`, corrected by how far off it was at the fit."""
        out = self._guess(W)
        if self.turn is None:
            return out
        if self.mixture:
            return self._within(out + self.turn)
        out[:, : self.c] += self.turn[: self.c]
        out[:, self.c :] *= self.turn[self.c :]
        return out

    def near(self, b: float) -> None:
        """Take the best parameters at the shape ``b`` as a guide to those at
        others: it only saves steps."""
        w = np.exp(b * (self.y - self.y.max()))[None]
        self.turn = None
        found, guess = self.best(w).at[0], self._guess(w)[0]
        turn = found - guess
        if not self.mixture:
            turn[self.c :] = np.clip(
                found[self.c :] / guess[self.c :], 0.02, 50.0
            )
        if np.all(np.isfinite(turn)):
            self.turn = turn

    def _parts(self, W: npt.NDArray, at: npt.NDArray, second: bool) -> tuple:
        """The value, the slope and minus the second derivative."""
        k = at[:, : self.c] @ self.X.T
        rate = at[:, self.c :] @ self.of_life.T
        d, n = self.d, self.n
        if self.mixture:
            run = n - d
            u = np.exp(rate) * W
            p, tail = np.exp(k), np.exp(-u)
            A = p * -np.expm1(-u)
            D = np.where(p < 1.0, 1.0 - A, tail)
            log_D = np.where(p < 1.0, np.log1p(-A), -u)
            value = (d * (k + rate - u) + run * log_D).sum(axis=1)
            B = p * u * tail
            # Without a cured share the survival, D, can underflow beside a
            # unit far past the life: F / S, kept to what a double can
            # square, and the hazard as it is
            whole = p >= 1.0
            odds = np.expm1(np.minimum(u, 300.0))
            A = np.where(whole, odds, A / D)
            B = np.where(whole, u, B / D)
            D = np.where(whole, np.maximum(tail, 1e-130), D)
            gk = d - run * A
            gr = d * (1.0 - u) - run * B
            if not second:
                return value, gk, gr
            kk = run * A / D
            kr = run * B / D
            rr = d * u + run * (B * (1.0 - u) + B * B)
        else:
            u = rate * W
            e0, e1, e2 = _moments(u)
            m = n * np.exp(k) * W
            value = (d * (k - u) - m * e0).sum(axis=1)
            gk = d - m * e0
            gr = W * (m * e1 - d)
            if not second:
                return value, gk, gr
            kk, kr, rr = m * e0, -m * W * e1, m * W * W * e2
        c, size = self.c, self.c + self.lives
        H = np.empty((len(W), size, size))
        H[:, :c, :c] = (kk @ self.square).reshape(-1, c, c)
        H[:, :c, c:] = (kr @ self.cross).reshape(-1, c, self.lives)
        H[:, c:, :c] = np.swapaxes(H[:, :c, c:], 1, 2)
        H[:, c:, c:] = (rr @ self.of_life)[:, :, None] * np.eye(self.lives)
        return value, gk, gr, H

    def _on_edge(self, at: npt.NDArray) -> npt.NDArray:
        """Which numbers are at the end of their range: a share of 1 (its
        log at 0), a rate of 0."""
        edge = np.zeros(at.shape, dtype=bool)
        if self.mixture:
            edge[:, : self.c] = at[:, : self.c] >= 0.0
        else:
            edge[:, self.c :] = at[:, self.c :] <= 0.0
        return edge

    def _within(self, at: npt.NDArray) -> npt.NDArray:
        out = at.copy()
        if self.mixture:
            part = out[:, : self.c]
            out[:, : self.c] = np.where(part > -_AT_END, 0.0, part)
        else:
            part = out[:, self.c :]
            out[:, self.c :] = np.where(part < _AT_END, 0.0, part)
        return out

    def _room(self, x: npt.NDArray, step: npt.NDArray) -> npt.NDArray:
        """How much of each ``step`` it takes until a number inside its range
        meets the end: cut short there, the step still goes up, where one
        with that number alone held back need not."""
        some = slice(None, self.c) if self.mixture else slice(self.c, None)
        x, step = x[:, some], step[:, some]
        meets = (x < 0) & (step > 0) if self.mixture else (x > 0) & (step < 0)
        safe = np.where(meets, step, 1.0)
        return np.where(meets, -x / safe, np.inf).min(axis=1)

    def _step(
        self,
        x: npt.NDArray,
        v: npt.NDArray,
        gk: npt.NDArray,
        gr: npt.NDArray,
        H: npt.NDArray,
        hold: npt.NDArray,
    ) -> tuple[npt.NDArray, npt.NDArray, npt.NDArray]:
        """Newton's step at each row of ``x``, what it promises (a nan where
        that is not known), and whether the row is at its best."""
        g = np.concatenate([gk @ self.X, gr @ self.of_life], axis=1)
        edge = self._on_edge(x)
        outward = g > 0 if self.mixture else g < 0
        still = (edge & outward) | hold
        if self.mixture:
            # The second derivative in the coordinates the likelihood is
            # concave in, log(share x rate) and the rate, carried over: the
            # two differ by the slope, 0 at the best
            on = still[:, : self.c] @ self.X.T > 0
            extra = np.where(on, gr, gr - gk) @ self.of_life
            j = np.arange(self.c, H.shape[1])
            H = H.copy()
            H[:, j, j] += extra
        H = np.where(still[:, :, None] | still[:, None, :], 0.0, H)
        H = H + np.eye(H.shape[1]) * still[:, :, None]
        g = np.where(still, 0.0, g)
        good = np.isfinite(H).all(axis=(1, 2)) & np.isfinite(g).all(axis=1)
        good &= np.isfinite(v)
        H = np.where(good[:, None, None], H, np.eye(H.shape[1]))
        unit = np.sqrt(np.abs(np.einsum("mii->mi", H)))
        unit = np.where(unit > 0, unit, 1.0)
        lam, V = np.linalg.eigh(H / (unit[:, :, None] * unit[:, None, :]))
        curved = lam[:, 0] > 1e-13
        lam = np.maximum(np.abs(lam), 1e-10)
        gs = np.einsum("mij,mi->mj", V, g / unit)
        step = np.einsum("mij,mj->mi", V, gs / lam) / unit
        rise = np.where(good, (gs * gs / lam).sum(axis=1), np.nan)
        return step, rise, good & curved & (rise < 1e-13)

    def best(
        self,
        W: npt.NDArray,
        start: "npt.NDArray | None" = None,
        held: "int | None" = None,
    ) -> Inner:
        """The highest log-likelihood at each row of ``W``, by Newton's
        method on the numbers not at the end of their range; ``held`` keeps
        the edge with that number."""
        # The largest age as the unit
        size = W.max(axis=1, keepdims=True)
        W = W / size
        at = self._start(W) if start is None else start.copy()
        hold = np.zeros(at.shape[1], dtype=bool)
        if held is not None:
            place = held + (0 if self.mixture else self.c)
            hold[place] = True
            at[:, place] = 0.0
        at = self._within(at)
        short = np.full(len(W), np.inf)
        value = np.full(len(W), -np.inf)
        busy = np.arange(len(W))
        with np.errstate(all="ignore"):
            parts = self._parts(W, at, True)
            for _ in range(80):
                if not busy.size:
                    break
                w, x = W[busy], at[busy]
                v, gk, gr, H = parts
                step, rise, done = self._step(x, v, gk, gr, H, hold)
                value[busy[done]] = v[done]
                short[busy[done]] = rise[done]
                on = ~done & np.isfinite(rise)
                busy, w, x, step = busy[on], w[on], x[on], step[on]
                v, old = v[on], [part[on] for part in parts]
                if not busy.size:
                    break
                level = 1e-13 * (1.0 + np.abs(v))
                part = np.ones(len(busy))
                if self.mixture:
                    # (in logs: not further than e ** 3 at once)
                    limit = np.abs(step).max(axis=1)
                    part = np.minimum(1.0, 3.0 / np.maximum(limit, 1.0))
                part = np.minimum(part, self._room(x, step))
                todo = np.arange(len(busy))
                for _ in range(40):
                    trial = self._within(
                        x[todo] + part[todo, None] * step[todo]
                    )
                    trial[:, hold] = 0.0
                    there = self._parts(w[todo], trial, True)
                    fine = there[0] >= v[todo] - level[todo]
                    for into, new in zip(old, there):
                        into[todo[fine]] = new[fine]
                    at[busy[todo[fine]]] = trial[fine]
                    todo = todo[~fine]
                    if not todo.size:
                        break
                    part[todo] *= 0.5
                parts = tuple(old)
        # back to the unit of W
        shift = np.log(size[:, 0])
        value = value - self.R * shift
        return Inner(value, short + 1e-14 * np.abs(value), at)

    # -- as a function of the shape -----------------------------------------

    def rest(self, b: Any) -> Any:
        """The terms of the shape alone (``sum(d y)`` is 0 from the middle)."""
        return self.R * np.log(b) + self.constant

    def at_shapes(self, b: npt.ArrayLike, held: "int | None" = None) -> Inner:
        """``P`` at each of the shapes ``b``."""
        b = np.atleast_1d(np.asarray(b, dtype=float))
        found = self.best(np.exp(b[:, None] * self.y), held=held)
        return found._replace(value=found.value + self.rest(b))

    def ceilings(
        self, low: npt.NDArray, high: npt.NDArray, held: "int | None" = None
    ) -> npt.NDArray:
        """A ceiling on ``P`` over each range of shapes."""
        middle, half = 0.5 * (low + high), 0.5 * (high - low)
        # The tangent at the middle; at the end where it is above 0 all over
        # the range, for an age too far off
        wide = half[:, None] * np.abs(self.y) > 0.5
        touch = np.where(
            wide,
            np.where(self.y > 0, low[:, None], high[:, None]),
            middle[:, None],
        )
        base = np.exp(touch * self.y)
        ends = [
            self.best(
                base * (1.0 + (end[:, None] - touch) * self.y), held=held
            )
            for end in (low, high)
        ]
        q = [end.value + end.short for end in ends]
        slope = (q[1] - q[0]) / (high - low)
        # the top of R log b + slope b on the range
        with np.errstate(divide="ignore"):
            top = np.where(slope < 0, -self.R / slope, high)
        top = np.clip(top, low, high)
        out = self.rest(top) + q[0] + slope * (top - low)
        return np.where(np.isfinite(out), out, np.inf)

    # -- shapes far off -----------------------------------------------------

    def far(self, target: float) -> "tuple[float, float] | None":
        """Shapes below and above which ``P`` is below ``target``; ``None``
        where they are not known."""
        if self.mixture:
            return self._far_mixture(target)
        # Each failure alone: log(theta f) - theta F <= log b - 1 - y
        low = math.exp((target - self.constant) / self.R + 1.0)
        found = [self._far_sets(target)]
        # (all units as one set need one life: a life that ended early has a
        # rate of its own, that nothing at another's last age holds down)
        ages = np.unique(self.y[self.failed])
        for q in (1.0, 0.95, 0.9, 0.75, 0.5) if self.lives == 1 else ():
            found.append(
                self._far_from(target, ages[int(q * (ages.size - 1))])
            )
        known = [high for high in found if high is not None]
        return (min(low, 0.5 * min(known)), min(known)) if known else None

    def _last_below(self, fixed: float, D: float, target: float) -> float:
        """The shape above which ``fixed + R log b - D b`` is below
        ``target``."""
        b = self.R / D

        def above(b: float) -> bool:
            return fixed + self.R * math.log(b) - D * b >= target - 1e-9

        while above(b):
            b *= 2.0
        return b

    def _far_mixture(self, target: float) -> "tuple[float, float] | None":
        """The failures of each life alone, all of a share of 1."""
        sets = [
            (self.d[at], self.y[at])
            for at in (
                self.failed & (self.life == g) for g in range(self.lives)
            )
            if at.any()
        ]
        if not any(np.ptp(y) > 0 for _, y in sets):
            return None

        def T(b: float) -> tuple[float, float]:
            value, slope = float(self.rest(b)), self.R / b
            for d, y in sets:
                r, top = d.sum(), y.max()
                e = d * np.exp(b * (y - top))
                total = e.sum()
                value += (
                    b * float(d @ y) - r - r * (b * top + math.log(total / r))
                )
                slope += float(d @ y) - r * float(e @ y) / total
            return value, slope

        low = high = 1.0
        for _ in range(400):
            value, slope = T(high)
            if value < target - 1e-9 and slope < 0:
                break
            high *= 1.3
        else:
            return None
        for _ in range(400):
            value, slope = T(low)
            if value < target - 1e-9 and slope > 0:
                break
            low /= 1.3
        else:
            return None
        return low, high

    def _far_sets(self, target: float) -> "float | None":
        """The units of the same covariates as a set of its own: seen to
        their last failure ``Y``, with ``K = theta F(Y)``, a set adds at most
        ``r log K - K N`` and its failures' ``log(f / F(Y))``."""
        _, of = np.unique(self.X, axis=0, return_inverse=True)
        of = np.asarray(of).reshape(-1)
        fixed, D = self.constant, 0.0
        for g in range(int(of.max()) + 1):
            at = (of == g) & self.failed
            if not at.any():
                continue
            Y, r = self.y[at].max(), float(self.d[at].sum())
            N = float(self.n[(of == g) & (self.y >= Y)].sum())
            last = float(self.d[at & (self.y == Y)].sum())
            fixed += r * math.log(r / N) - r
            fixed += r * math.log(r / last) - r + last
            D += float(self.d[at] @ (Y - self.y[at]))
        return self._last_below(fixed, D, target) if D > 0 else None

    def _far_from(self, target: float, Y: float) -> "float | None":
        """All units as one set, with an age ``Y`` at which some failed in
        place of the last failure; one that failed later is bounded alone."""
        late = self.failed & (self.y > Y)
        early = self.failed & ~late
        r = float(self.d[early].sum())
        last = float(self.d[early & (self.y == Y)].sum())
        D = float(self.d[early] @ (Y - self.y[early]))
        if not D > 0:
            return None
        seen = (self.y >= Y) & ~late
        most = _poisson(self.X, self.d * early, self.n * seen)
        if most is None:
            return None
        fixed = self.constant + most
        fixed += r * math.log(r / last) - r + last
        fixed -= float(self.d[late].sum())
        return self._last_below(fixed, D, target)

    # -- the multipliers ----------------------------------------------------

    def multipliers(
        self, low: npt.NDArray, high: npt.NDArray, clear: float = _CLEAR
    ) -> npt.NDArray:
        """Which lives (columns) are likelier with no cured share than with
        any, at every shape of each range (rows), whatever the others'
        parameters: those whose multiplier is above ``clear`` per unit."""
        if not self.mixture:
            first = self._multiplier_of_theta(low, high, clear)
            return np.repeat(first[:, None], self.lives, axis=1)
        middle, half = 0.5 * (low + high), 0.5 * (high - low)
        out = np.ones((len(low), self.lives), dtype=bool)
        run = self.n - self.d
        for g in range(self.lives):
            at = self.life == g
            y, n = self.y[at], self.n[at]
            r = float(self.d[at].sum())
            e = np.exp(middle[:, None] * (y - y.max()))
            total = e @ n
            mean = (e * n) @ y / total
            # the plain fit's cumulative hazard at each age, r w / sum(w):
            # minus its log is convex in the shape
            log_H = math.log(r) + np.log(e) - np.log(total)[:, None]
            log_H = log_H + half[:, None] * np.abs(y - mean[:, None])
            with np.errstate(over="ignore"):
                odds = np.expm1(np.exp(log_H))
            for j in range(self.c):
                of = self.X[at, j] > 0
                if not of.any():
                    continue
                m = float(self.d[at][of].sum()) - odds[:, of] @ run[at][of]
                out[:, g] &= m > clear * float(n[of].sum())
        return out

    def _multiplier_of_theta(
        self, low: npt.NDArray, high: npt.NDArray, clear: float
    ) -> npt.NDArray:
        """For promotion time: ``sum(d w) - sum(n H w) / 2`` above 0, with
        ``H`` the cumulative hazards of the best proportional hazards fit at
        each shape. That fit moves within a range by a bound from its Newton
        step at the middle."""
        out = np.zeros(len(low), dtype=bool)
        if self.lives > 1:
            return out
        middle, half = 0.5 * (low + high), 0.5 * (high - low)
        top = self.y.max()
        W = np.exp(middle[:, None] * (self.y - top))
        found = self.best(W, held=0)
        with np.errstate(all="ignore"):
            size = W.max(axis=1, keepdims=True)
            H = np.exp(found.at[:, : self.c] @ self.X.T) * W / size
            for i in np.flatnonzero(np.isfinite(found.value)):
                turn = half[i] * np.abs(self.y - top)
                nH = self.n * H[i]
                try:
                    S = np.linalg.inv(
                        np.linalg.cholesky(self.X.T @ (nH[:, None] * self.X))
                    )
                except np.linalg.LinAlgError:
                    continue
                spread = math.exp(0.5 * float(turn.max()))
                # one step in the information's own units, at any shape of
                # the range, and how far a unit's log hazard goes with it
                step = spread * math.sqrt(float(nH @ np.expm1(turn) ** 2))
                R = spread * np.sqrt(np.sum((self.X @ S.T) ** 2, axis=1))
                if not step * R.max() < 0.5:
                    continue
                far = -math.log1p(-step * R.max()) / R.max()
                up = nH * np.exp(2.0 * turn + R * far) * W[i]
                down = self.d * np.exp(-turn) * W[i]
                m = down.sum() - 0.5 * up.sum()
                out[i] = m > clear * (down.sum() + up.sum())
        return out


# -- the proofs ---------------------------------------------------------------


class Found(NamedTuple):
    """What :func:`prove` finds of a fit."""

    #: The most the fit can be below the maximum; ``None`` where that, or
    #: that there is one, is not proven.
    gap: "float | None"
    #: A shape at which some parameters are likelier than the fit's.
    better: "float | None" = None


def prove(problem: Problem, b: float, ll: float) -> Found:
    """Whether a fit with the shape ``b`` and the log-likelihood ``ll`` is
    the maximum over every parameter value."""
    problem.near(b)
    far = problem.far(ll)
    if far is None or not far[0] < b < far[1]:
        return Found(None)
    spread = float(problem.n @ problem.y**2) + problem.R / b**2
    first = 3e-4 / math.sqrt(spread)
    ends = [np.array([b])]
    for sign, end in ((-1.0, far[0]), (1.0, far[1])):
        width = abs(end - b)
        count = max(int(math.log(max(width / first, 1.0)) / math.log(1.7)), 1)
        steps = np.minimum(first * 1.7 ** np.arange(count + 1), width)
        ends.append(b + sign * np.unique(np.r_[steps, width]))
    edges = np.unique(np.concatenate(ends))
    low, high = edges[:-1], edges[1:]
    allowed = ll + 0.9 * PROVEN_WITHIN
    top, looked = -np.inf, 0
    close: list = []
    while low.size:
        looked += low.size
        if looked > _MOST:
            return Found(None)
        found = problem.ceilings(low, high)
        fine = found <= allowed
        top = max(top, float(np.max(found[fine], initial=-np.inf)))
        near = fine & (found >= ll - 1e-9 * (1.0 + abs(ll)))
        close += list(zip(low[near], high[near]))
        low, high = low[~fine], high[~fine]
        if not low.size:
            break
        middle = 0.5 * (low + high)
        there = problem.at_shapes(middle).value
        if np.any(there > ll + PROVEN_WITHIN):
            return Found(None, float(middle[int(np.nanargmax(there))]))
        if np.any(high - low < _NARROW * middle):
            return Found(None)
        low, high = np.r_[low, middle], np.r_[middle, high]
    if not close:
        # (the fit's own shape has a ceiling as high as the fit: not a
        # likelihood of these data, then)
        return Found(None)
    if not _off_the_edges(problem, np.array(close).reshape(-1, 2), ll):
        return Found(None)
    return Found(max(top - ll, 0.0))


def _off_the_edges(problem: Problem, ranges: npt.NDArray, ll: float) -> bool:
    """Whether no model without a cured share in some group is as likely as
    ``ll`` at the shapes in ``ranges``."""
    if not len(ranges):
        return True
    for edge in range(problem.edges):
        low, high = ranges.T
        looked = 0
        for _ in range(12):
            looked += low.size
            if looked > _MOST:
                return False
            left = problem.ceilings(low, high, held=edge) >= ll
            if not left.any():
                break
            low, high = low[left], high[left]
            middle = 0.5 * (low + high)
            if np.any(problem.at_shapes(middle, held=edge).value >= ll):
                return False
            low, high = np.r_[low, middle], np.r_[middle, high]
        else:
            return False
    return True


def no_maximum(problem: Problem) -> "npt.NDArray | None":
    """The lives (``True`` for each) likelier with no cured share than with
    any at every shape where the likelihood can be at its highest: there is
    then no maximum. ``None`` where that is not proven."""
    best = _highest(problem)
    if best is None:
        return None
    b, ll = best
    far = problem.far(ll)
    if far is None:
        return None
    problem.turn = None
    edges = np.geomspace(far[0], far[1], 40)
    lives = [_never_with(problem, g, edges, ll) for g in range(problem.lives)]
    return np.array(lives) if any(lives) else None


def tied(problem: Problem) -> bool:
    """Whether, at the best shape, some life is as likely with no cured share
    as with a small one, to rounding, and none clearly likelier: whether there
    is a maximum is then a matter of the last digits."""
    best = _highest(problem)
    if best is None:
        return False
    b = np.array([best[0]])
    if problem.multipliers(b, b).any():
        return False
    return bool(problem.multipliers(b, b, -_CLEAR).any())


def _never_with(
    problem: Problem, life: int, edges: npt.NDArray, ll: float
) -> bool:
    """Whether, at every shape between the first and the last of ``edges``,
    the likelihood is below ``ll`` or ``life`` is likelier with no cured
    share than with any."""
    low, high = edges[:-1], edges[1:]
    looked = 0
    while low.size:
        looked += low.size
        if looked > _MOST:
            return False
        done = problem.ceilings(low, high) < ll - 1e-9 * (1.0 + abs(ll))
        done |= problem.multipliers(low, high)[:, life]
        low, high = low[~done], high[~done]
        if np.any(high - low < 1e-4 * low):
            return False
        middle = 0.5 * (low + high)
        low, high = np.r_[low, middle], np.r_[middle, high]
    return True


def _highest(problem: Problem) -> "tuple[float, float] | None":
    """The shape with the highest ``P``, near enough, and ``P`` there."""
    b = np.geomspace(0.02, 50.0, 60)
    for _ in range(9):
        value = np.nan_to_num(problem.at_shapes(b).value, nan=-np.inf)
        i = int(np.argmax(value))
        if not np.isfinite(value[i]):
            return None
        best = float(b[i]), float(value[i])
        b = np.linspace(b[max(i - 1, 0)], b[min(i + 1, b.size - 1)], 13)
    return best


# -- of a fitter --------------------------------------------------------------


class Shapes(NamedTuple):
    """A fit as a function of its shape."""

    problem: Problem
    #: The free parameters that are best at a shape, ``None`` where they are
    #: at the end of their range.
    params_at: Any
    #: Each unit's group of the share, and each such group's life (for a
    #: mixture).
    of: npt.NDArray
    life: npt.NDArray


def shapes_of(
    bound: Any, data: Any, held: dict, mixture: bool
) -> "Shapes | None":
    """The :class:`Shapes` of a cure regression ``bound``, or ``None`` for one
    of another latency than a Weibull, for units seen through windows or known
    to have failed by an age, or where its covariates are more than groups
    where they have to be (:func:`._concave.cure`)."""
    kinds = kinds_of_data(data, bound.latency.support)
    if (
        family_of(bound.latency) != "Weibull_"
        or not kinds <= {"exact", "right"}
        or not (mixture or bound.links[-1] == "log")
    ):
        return None
    layout = layout_of(bound, np.asarray(data.Z, dtype=float), held)
    if layout is None:
        return None
    n = np.asarray(data._likelihood_counts(), dtype=float)
    lives = groups_of(layout.Z_life)
    if lives is None:
        return None
    X = layout.Z_share
    named = np.eye(len(lives.rows))[lives.of]
    B = finite_lstsq(X, named, rcond=None)[0]
    if np.max(np.abs(X @ B - named)) > 1e-8:
        return None
    share = None
    if mixture:
        share = groups_of(X)
        if share is None:
            return None
        X = np.eye(len(share.rows))[share.of]
    failed = np.asarray(data.mask_o, dtype=bool)
    # (a unit running at age 0 says nothing, and its age has no log)
    x = np.asarray(data.x, dtype=float)
    keep = (n > 0) & (x > 0)
    if np.linalg.matrix_rank(X[keep]) < X.shape[1]:
        return None
    for g in range(len(lives.rows)):
        if not np.any(failed & keep & (lives.of == g)):
            return None
    problem = Problem(
        np.log(x[keep]),
        n[keep],
        failed[keep],
        X[keep],
        lives.of[keep],
        mixture,
    )
    link, c = bound.links[-1], X.shape[1]

    def params_at(b: float) -> "npt.NDArray | None":
        at = problem.at_shapes([b]).at
        if problem._on_edge(at).any() or not np.all(np.isfinite(at)):
            return None
        # (the rates are in the unit of the largest age)
        rate = at[0, c:] if mixture else np.log(at[0, c:])
        rate = rate - b * problem.y.max()
        size = np.linalg.solve(lives.rows, problem.middle - rate / b)
        if share is not None:
            p = np.exp(at[0, :c])
            coefs = np.linalg.solve(share.rows, _links.link(link, p))
        else:
            one = finite_lstsq(X, np.ones(len(X)), rcond=None)[0]
            theta = at[0, :c] - b * problem.y.max() * one
            coefs = theta - B @ rate
        out = np.zeros(3 + layout.life.size + layout.share.size)
        out[0], out[1] = np.exp(size[0]), b
        out[layout.life] = size[1:]
        out[2] = _links.inverse(link, coefs[0])
        out[layout.share] = coefs[1:]
        return out if np.all(np.isfinite(out)) else None

    if share is None:
        return Shapes(problem, params_at, lives.of, np.arange(problem.lives))
    first = [int(np.argmax(share.of == g)) for g in range(c)]
    return Shapes(problem, params_at, share.of, lives.of[first])


def _poisson(X: npt.NDArray, d: npt.NDArray, n: npt.NDArray) -> "float | None":
    """The highest ``d @ X c - n @ exp(X c)`` over ``c``, or ``None`` where
    it is not found to have one."""
    keep = (d > 0) | (n > 0)
    X, d, n = X[keep], d[keep], n[keep]
    one = finite_lstsq(X, np.ones(len(X)), rcond=None)[0]
    if not n.sum() > 0:
        return None
    c = one * math.log(d.sum() / n.sum())

    def value(c: npt.NDArray) -> float:
        with np.errstate(over="ignore"):
            return float(d @ (X @ c) - n @ np.exp(X @ c))

    v = value(c)
    for _ in range(60):
        mean = n * np.exp(X @ c)
        g, H = X.T @ (d - mean), X.T @ (mean[:, None] * X)
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            return None
        rise = float(g @ step)
        if not np.isfinite(rise) or rise < 0:
            return None
        if rise < 1e-12:
            if np.linalg.cond(H) > 1e10:
                return None
            return v + 1e-6
        t = 1.0
        while t > 1e-9 and not value(c + t * step) >= v:
            t *= 0.5
        c = c + t * step
        v = value(c)
    return None
