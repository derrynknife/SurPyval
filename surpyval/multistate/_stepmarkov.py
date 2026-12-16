"""A semi-Markov process whose hazards are step functions of the time
spent in a state: the state occupation probabilities, exactly.

This is the prediction of a Cox model per transition on the reset clock
(:class:`~surpyval.multistate.MultiStateProportionalHazards` with
``clock="reset"``). Each transition's predicted cumulative hazard jumps
at the durations of its observed moves, so the time spent in a state is
a discrete random variable on those durations, and the time a state is
entered at is a sum of them. The probability of being in a state at a
time is then a finite sum over the times it can have been entered at
(the renewal equation of a semi-Markov process, with sums for its
integrals), which R ``mstate`` approximates by simulating paths
(``mssample``).

Where every duration is a multiple of one resolution (times recorded in
whole days, say, in whatever unit they are given) the entry times fall
on its multiples and are kept as whole numbers, so equal ones merge
exactly; otherwise they are kept as they are, and their number grows
with every move.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

#: The most products of one step (entry times by durations).
MAX_WORK = 10_000_000
#: A round of moves whose whole chance is below this adds nothing to a
#: probability in double precision.
MASS_FLOOR = 1e-17
#: Times closer than this share of their mean size are one recorded
#: time: the square root of the machine's precision, the relative
#: tolerance of R survival's ``timefix`` (``aeqSurv``).
TIE_TOLERANCE = float(np.sqrt(np.finfo(float).eps))
#: A common resolution finer than this share of the longest time is none
#: (more grid points than a prediction holds).
_FINEST = 1e-7


class TooManyEntryTimes(ValueError):
    """A step holds more entry times than :data:`MAX_WORK` allows."""

    def __init__(self, state: int, transition: int, entries: int, moves: int):
        super().__init__(state, transition, entries, moves)
        self.state = state
        self.transition = transition
        self.entries = entries
        self.moves = moves


def resolution(t: npt.NDArray) -> float | None:
    """The largest resolution every time in ``t`` is a whole multiple
    of (times recorded in whole days, or to a tenth of a month, whatever
    their unit), or ``None``: their greatest common divisor, found by
    Euclid's steps with a remainder below a billionth of the longest
    time taken as none. Times in another unit have the same resolution
    in that unit."""
    u = np.unique(np.abs(np.asarray(t, dtype=float)))
    u = u[u > 0]
    if u.size == 0 or not np.all(np.isfinite(u)):
        return None
    top = float(u[-1])
    tol = 1e-9 * top
    g = 0.0
    for v in u.tolist():
        a, b = v, g
        while b > tol:
            r = a % b
            if b - r <= tol:
                r = 0.0
            a, b = b, r
        g = a
        if g < _FINEST * top:
            return None
    # the divisor that fits every time best, and whether it fits them
    whole = np.rint(u / g)
    g = float(np.sum(u * whole) / np.sum(whole * whole))
    if np.any(np.abs(u / g - whole) > 1e-6):
        return None
    return g


def snapped(t: npt.NDArray) -> npt.NDArray:
    """``t`` with times that are one recorded time made equal: the
    lengths of stays are differences of two recorded times, and ``6.9 -
    2.3`` and ``4.6`` differ in their last digit, which would break
    their tie. Each distinct time within :data:`TIE_TOLERANCE` of the
    mean size of the times from the one below it joins that one's group,
    and a group takes its smallest time: R survival's ``timefix``
    (``aeqSurv``), with its relative tolerance alone, so that the ties
    do not depend on the unit of time."""
    t = np.asarray(t, dtype=float)
    if t.size == 0 or not np.all(np.isfinite(t)):
        return t
    u = np.unique(t)
    tied = np.diff(u) <= TIE_TOLERANCE * float(np.mean(np.abs(u)))
    first = np.concatenate([[True], ~tied])
    group = u[first][np.cumsum(first) - 1]
    return np.asarray(group[np.searchsorted(u, t)])


def _merge(keys: list, mass: list) -> tuple[npt.NDArray, npt.NDArray]:
    """Entry times and their chances, equal times added together."""
    k = np.concatenate(keys)
    m = np.concatenate(mass)
    if k.dtype.kind == "i" and k.size:
        # On a grid: counted cell by cell where the cells are few.
        low = int(k.min())
        width = int(k.max()) - low + 1
        if width <= 8 * k.size + 1024:
            total = np.bincount(k - low, weights=m, minlength=width)
            hit = np.bincount(k - low, minlength=width) > 0
            return np.flatnonzero(hit) + low, total[hit]
    uniq, inverse = np.unique(k, return_inverse=True)
    return uniq, np.bincount(np.ravel(inverse), weights=m, minlength=uniq.size)


@dataclass
class _State:
    #: The durations at which the state can be left, and the chance of
    #: still being in it just after each.
    keys: npt.NDArray
    surv: npt.NDArray


class StepProcess:
    """The process of one covariate row.

    Parameters
    ----------
    t : (m,) the durations the hazards jump at, increasing.
    dH : (n_trans, m) each transition's hazard increment at each.
    frm, to : (n_trans,) each transition's states, as positions.
    k : the number of states.
    """

    def __init__(
        self,
        t: npt.NDArray,
        dH: npt.NDArray,
        frm: npt.NDArray,
        to: npt.NDArray,
        k: int,
    ) -> None:
        self.k = k
        self.frm = np.asarray(frm, dtype=np.intp)
        self.to = np.asarray(to, dtype=np.intp)
        self.step = resolution(t)
        keys = self._keys(np.asarray(t, dtype=float))
        dH = np.asarray(dH, dtype=float)
        self.exits: list[list[int]] = [[] for _ in range(k)]
        for h, g in enumerate(self.frm):
            self.exits[int(g)].append(h)
        self.states: list[_State] = []
        self.moves: list[tuple[npt.NDArray, npt.NDArray]] = [
            (keys[:0], np.zeros(0)) for _ in range(len(self.frm))
        ]
        for g in range(k):
            out = self.exits[g]
            total = dH[out].sum(axis=0) if out else np.zeros(keys.size)
            # Where the hazards of leaving add up to more than 1, every
            # unit still in the state leaves (the model's fit says where).
            leave = np.minimum(total, 1.0)
            after = np.cumprod(1.0 - leave)
            before = np.concatenate([[1.0], after[:-1]])
            jumps = total > 0
            self.states.append(_State(keys[jumps], after[jumps]))
            for h in out:
                share = np.divide(
                    dH[h], total, out=np.zeros(keys.size), where=jumps
                )
                mass = before * leave * share
                moved = mass > 0
                self.moves[h] = (keys[moved], mass[moved])
        self.cyclic = self._cyclic()
        self._solved: dict = {}

    def _keys(self, t: npt.NDArray) -> npt.NDArray:
        if self.step is None:
            return t
        return np.rint(t / self.step).astype(np.int64)

    def _query_keys(self, tau: npt.NDArray) -> npt.NDArray:
        """Elapsed times as keys: the last multiple of the resolution at
        or before each."""
        if self.step is None:
            return tau
        with np.errstate(invalid="ignore"):
            q = np.floor(tau / self.step * (1.0 + 1e-12) + 1e-9)
        return np.where(np.isfinite(q), q, 0).astype(np.int64)

    def _cyclic(self) -> bool:
        reach = np.zeros((self.k, self.k), dtype=bool)
        reach[self.frm, self.to] = True
        for mid in range(self.k):
            reach |= reach[:, [mid]] & reach[[mid], :]
        return bool(np.any(np.diagonal(reach)))

    def entries(
        self, start: int, horizon: float
    ) -> list[tuple[npt.NDArray, npt.NDArray]]:
        """For a unit that has just entered ``start``: the times at which
        it can enter each state up to ``horizon`` (as keys), and the
        chance of each. Without a way back every entry time is found,
        whatever ``horizon``."""
        limit = None
        if self.cyclic:
            limit = self._query_keys(np.array([horizon]))[0]
        memo = (start, limit)
        if memo in self._solved:
            return self._solved[memo]
        zero = self._keys(np.zeros(1))
        found: list[tuple[list, list]] = [([], []) for _ in range(self.k)]
        new = {start: (zero, np.ones(1))}
        while new:
            nxt: dict = {}
            for g, (keys, mass) in new.items():
                found[g][0].append(keys)
                found[g][1].append(mass)
                for h in self.exits[g]:
                    for when, chance in self._moved(g, h, keys, mass, limit):
                        parts = nxt.setdefault(int(self.to[h]), ([], []))
                        parts[0].append(when)
                        parts[1].append(chance)
            new = {}
            for g, (keys_, mass_) in nxt.items():
                merged = _merge(keys_, mass_)
                if merged[1].sum() >= MASS_FLOOR:
                    new[g] = merged
        out = [
            _merge(*parts) if parts[0] else (zero[:0], np.zeros(0))
            for parts in found
        ]
        self._solved[memo] = out
        return out

    def _moved(
        self,
        g: int,
        h: int,
        keys: npt.NDArray,
        mass: npt.NDArray,
        limit: Any,
    ) -> Iterator[tuple[npt.NDArray, npt.NDArray]]:
        """The times the transition ``h`` is made at by units entering
        ``g`` at ``keys`` (with chances ``mass``), up to ``limit``, with
        their chances, in pieces; refused where there are more than
        :data:`MAX_WORK` of them."""
        u, f = self.moves[h]
        if limit is None:
            count = keys.size * u.size
        else:
            # (u is increasing: those of each entry at or before the limit)
            count = int(np.searchsorted(u, limit - keys, side="right").sum())
        if count > MAX_WORK:
            raise TooManyEntryTimes(g, h, keys.size, u.size)
        if count == 0:
            return
        rows = max(1, 2_000_000 // u.size)
        for lo in range(0, keys.size, rows):
            when = (keys[lo : lo + rows, None] + u[None, :]).ravel()
            chance = (mass[lo : lo + rows, None] * f[None, :]).ravel()
            if limit is not None:
                keep = when <= limit
                when, chance = when[keep], chance[keep]
            if when.size:
                yield when, chance

    def occupancy(
        self, start: int, tau: npt.NDArray, horizon: float
    ) -> npt.NDArray:
        """``(tau.size, k)``: the chance of being in each state a time
        ``tau`` after entering ``start`` (``tau >= 0``, at most
        ``horizon``)."""
        tau = np.asarray(tau, dtype=float)
        q = self._query_keys(tau)
        out = np.zeros((tau.size, self.k))
        for b, (keys, mass) in enumerate(self.entries(start, horizon)):
            if keys.size == 0:
                continue
            state = self.states[b]
            if state.keys.size == 0:
                # An absorbing state: every unit that has entered it.
                total = np.concatenate([[0.0], np.cumsum(mass)])
                out[:, b] = total[np.searchsorted(keys, q, side="right")]
                continue
            rows = max(1, 2_000_000 // keys.size)
            for lo in range(0, tau.size, rows):
                since = q[lo : lo + rows, None] - keys[None, :]
                idx = np.searchsorted(state.keys, since, side="right") - 1
                stay = np.where(idx < 0, 1.0, state.surv[np.maximum(idx, 0)])
                out[lo : lo + rows, b] = np.sum(
                    np.where(since >= 0, mass[None, :] * stay, 0.0), axis=1
                )
        return out
