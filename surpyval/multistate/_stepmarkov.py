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
whole days, say) the entry times fall on its multiples and are kept as
whole numbers, so equal ones merge exactly; otherwise they are kept as
they are, and their number grows with every move.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

#: The most products of one step (entry times by durations).
MAX_WORK = 10_000_000
#: A round of moves whose whole chance is below this adds nothing to a
#: probability in double precision.
MASS_FLOOR = 1e-17
#: The decimal places tried for a common resolution of the durations.
_DECIMALS = 6


class TooManyEntryTimes(ValueError):
    """A step holds more entry times than :data:`MAX_WORK` allows."""

    def __init__(self, state: int, transition: int, entries: int, moves: int):
        super().__init__(state, transition, entries, moves)
        self.state = state
        self.transition = transition
        self.entries = entries
        self.moves = moves


def _ticks(t: npt.NDArray) -> tuple[npt.NDArray, int, int] | None:
    """``t`` as whole numbers of ``10 ** -places``, with their greatest
    common divisor: ``(whole, divisor, places)``, for the fewest decimal
    places (to six) every time is recorded to, or ``None``. A time
    within a millionth of the last place counts as on it (a difference
    of two recorded times carries their rounding)."""
    t = np.asarray(t, dtype=float)
    if t.size == 0 or not np.all(np.isfinite(t)):
        return None
    for places in range(_DECIMALS + 1):
        scaled = t * 10.0**places
        whole = np.rint(scaled)
        if np.any(np.abs(whole) > 2.0**52):
            return None
        if np.all(np.abs(scaled - whole) <= 1e-6):
            whole = whole.astype(np.int64)
            g = int(np.gcd.reduce(whole))
            return None if g == 0 else (whole, g, places)
    return None


def resolution(t: npt.NDArray) -> float | None:
    """The largest resolution every time in ``t`` is a whole multiple of,
    among the decimal fractions (to six places), or ``None``."""
    found = _ticks(t)
    if found is None:
        return None
    return found[1] / 10.0 ** found[2]


def snapped(t: npt.NDArray) -> npt.NDArray:
    """``t`` with each time put on the decimal place they are all
    recorded to (as they are where there is none), so that times recorded
    as equal are equal: the lengths of stays, differences of two recorded
    times, otherwise differ in their last digits, which breaks their
    ties."""
    found = _ticks(t)
    if found is None:
        return np.asarray(t, dtype=float)
    return found[0] / 10.0 ** found[2]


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
                    u, f = self.moves[h]
                    if keys.size * u.size > MAX_WORK:
                        raise TooManyEntryTimes(g, h, keys.size, u.size)
                    when = (keys[:, None] + u[None, :]).ravel()
                    chance = (mass[:, None] * f[None, :]).ravel()
                    if limit is not None:
                        keep = when <= limit
                        when, chance = when[keep], chance[keep]
                    if when.size:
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
