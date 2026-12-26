r"""The likelihood of spells whose move out of a state is known only to
lie between two times (interval censored).

A unit seen in state :math:`a` at :math:`x_l` and in :math:`b` at
:math:`x_r` moved at an unknown time :math:`u` in :math:`(x_l, x_r]`
(directly: a model that may pass through other states unseen between
two looks is a panel model). Its likelihood integrates over :math:`u`:

.. math::
    \int_{x_l}^{x_r} S_a(u)\, h_{ab}(u)\; L_b(u)\, du,

:math:`S_a` the chance of staying in :math:`a` from its entry,
:math:`h_{ab}` the hazard of the move and :math:`L_b(u)` the likelihood
of what was seen of the unit after it, given that it entered :math:`b`
at :math:`u` -- its next spell (which may end in another
interval-censored move, and so on), or, where it has none, the chance of
staying in :math:`b` until :math:`x_r`. On the forward clock the hazards
are functions of the time since the start; on the reset clock, of the
time since entering the state, so that :math:`L_b(u)` depends on
:math:`u` through the next spell's duration (the sojourn densities are
convolved).

Where there is one way out of :math:`a` and none out of :math:`b`,
:math:`L_b` is 1 and the integral is the chance :math:`S_a(x_l) -
S_a(x_r)`, which is what is computed. The others are integrals: each
unit's chain of spells is a product of matrices, one per spell, whose
rows are the nodes of its entry time and whose columns are those of its
exit time (a single one where a time is known), by tanh-sinh quadrature,
which is accurate where a hazard is infinite at an end of the interval (a
Weibull with a shape below 1, at the start).

A steep hazard puts its moves into a small part of the interval, which
nodes spread over the whole of it miss. So every matrix is held to what
its integrals are known to be: the chance of leaving a state, by any
move, between two times is the difference of its :math:`S`. An interval
where they differ is cut into panels, each with nodes of its own, until
they agree (:class:`_Spell`); :meth:`IntervalLikelihood.checked` says
whether they do.

An additive hazard can be below 0 inside an interval (but not where the unit
was seen, ``_support``), and the integral is then a sum of terms of both
signs: the logs of those below 0 carry their sign (:func:`_log`).
"""

from __future__ import annotations

import copy
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt
from scipy.special import expit

from surpyval.multistate._data import SpellData
from surpyval.multistate._support import Seen, is_additive


def tanh_sinh(
    h: float = 1.0 / 8.0, reach: float = 3.25
) -> tuple[npt.NDArray, npt.NDArray, npt.NDArray]:
    """The nodes of the tanh-sinh rule on (0, 1): each node's distance
    from 0 (``f``) and from 1 (``1 - f``, computed on its own so that it
    is accurate near 1), and the weights."""
    t = np.arange(-reach, reach + h / 2.0, h)
    g = 0.5 * np.pi * np.sinh(t)
    f = expit(2.0 * g)
    fr = expit(-2.0 * g)
    w = h * 0.5 * np.pi * np.cosh(t) * 2.0 * f * fr
    keep = (w > 0) & (f > 0) & (fr > 0)
    return f[keep], fr[keep], w[keep]


#: The nodes of an interval read whole, and those of a panel at either end
#: of one that was cut: they reach 1e-275 of its width from its ends, for a
#: hazard that is infinite there with a shape near 0.
_WHOLE, _END = tanh_sinh(), tanh_sinh(reach=6.0)

#: The part of a unit's likelihood by which a panel may miss what it is
#: known to hold, and by which it may change with half of its nodes left out
#: (the error of a tanh-sinh rule is about the square of that change).
_MISSED, _HALVED = 1e-10, 1e-6
#: The rounding of a time or a cumulative hazard, as a part of it
_ROUNDING = 8.0 * float(np.finfo(float).eps)
#: How far past 1 a chance can be by the rounding of its sum
_ROUNDED = 1e-9
#: The panels of an interval at most, the parts that one is cut into at a
#: time and how many times, and the points of all the chains at most.
_PANELS, _PARTS, _TIMES, _POINTS = 64, 4, 16, 4_000_000

#: How near a model's parameters are to ones whose integrals are right,
#: relative, to share their panels without a check: the step of a numerical
#: gradient, which moves a hazard of shape 1000 by a tenth of its width, and
#: where no interval had to be cut (no hazard is steep) that of a Hessian.
_NEAR, _NEAR_WHOLE = 1e-4, 3e-4
#: How near they are for those panels to be the first ones tried
_CLOSE = 0.1

#: The ends of an interval's panels, as parts of its width
_Cuts = tuple[float, ...]
_WHOLE_INTERVAL: _Cuts = (0.0, 1.0)


class _Mesh(NamedTuple):
    """The nodes of an interval of width 1 cut into panels."""

    cuts: npt.NDArray  # the ends of the panels
    left: npt.NDArray  # each node's distance from the start
    right: npt.NDArray  # and from the end
    weight: npt.NDArray
    share: npt.NDArray  # its weight in its panel
    first: npt.NDArray  # each panel's first node
    size: npt.NDArray  # and its width
    half: npt.NDArray  # twice every second node of a panel, none of the rest

    @classmethod
    def of(cls, cuts: _Cuts) -> _Mesh:
        rules = [
            _END if len(cuts) > 2 and (a == 0.0 or b == 1.0) else _WHOLE
            for a, b in zip(cuts[:-1], cuts[1:])
        ]
        nodes = np.array([f.size for f, _, _ in rules])
        a = np.repeat(np.array(cuts[:-1]), nodes)
        b = np.repeat(np.array(cuts[1:]), nodes)
        f, fr, w = (np.concatenate(parts) for parts in zip(*rules))
        first = np.r_[0, np.cumsum(nodes)[:-1]]
        place = np.arange(f.size) - np.repeat(first, nodes)
        return cls(
            cuts=np.array(cuts),
            left=a + (b - a) * f,
            right=(1.0 - b) + (b - a) * fr,
            weight=(b - a) * w,
            share=w,
            first=first,
            size=np.diff(cuts),
            half=np.where(place % 2 == 0, 2.0, 0.0),
        )

    def log_sums(self, terms: npt.NDArray) -> npt.NDArray:
        """The log of the sum over each panel's nodes (the last axis) of
        what ``terms`` are the logs of."""
        top = np.maximum.reduceat(terms.real, self.first, axis=-1)
        top = np.where(np.isneginf(top), 0.0, top)
        nodes = np.diff(np.append(self.first, self.left.size))
        scaled = np.exp(terms - np.repeat(top, nodes, axis=-1)).real
        return top + _log(np.add.reduceat(scaled, self.first, axis=-1))


def _log(values: npt.NDArray) -> npt.NDArray:
    r"""The logs of ``values``, those below 0 as complex numbers,
    :math:`\ln |v| + i \pi`, so that their exponential has the sign. An
    additive hazard can be negative inside an interval, where nothing was
    seen of the unit, and its integral is then a sum of terms of both
    signs. (A real array where none is, as they are but for those.)"""
    if np.any(values < 0):
        return np.log(values.astype(complex))
    return np.log(values)


def _none(logs: npt.NDArray) -> npt.NDArray:
    """Where what ``logs`` are the logs of is 0."""
    return np.isneginf(logs.real)


def _of_a_chance(logs: npt.NDArray) -> npt.NDArray:
    """``logs``, ``nan`` where what they are the logs of is below 0."""
    if np.iscomplexobj(logs):
        return np.where(np.exp(1j * logs.imag).real < 0, np.nan, logs.real)
    return logs


def _log_sum(terms: npt.NDArray, axis: int) -> npt.NDArray:
    """The log of the sum along ``axis`` of what ``terms`` are the logs
    of."""
    if terms.shape[axis] == 1:
        return np.squeeze(terms, axis=axis)
    top = np.max(terms.real, axis=axis, keepdims=True)
    top = np.where(np.isneginf(top), 0.0, top)
    total = np.sum(np.exp(terms - top).real, axis=axis)
    return np.squeeze(top, axis=axis) + _log(total)


class _Read(NamedTuple):
    """The hazards of the transitions out of a state at :class:`_Points`."""

    exit: npt.NDArray  # their cumulative hazards at the exit, summed
    entry: npt.NDArray  # and at the entry (0 where it truncates nothing)
    move: npt.NDArray  # the hazard of the move made, at the exit
    any_move: npt.NDArray  # those of every move, summed
    signed: bool = False  # whether one is below 0

    def log_stay(self, at: npt.NDArray) -> npt.NDArray:
        """The log chance of staying from the entry to the exit."""
        end = self.exit[at]
        # (none where the cumulative hazard is past the largest number)
        return np.where(np.isposinf(end), -np.inf, self.entry[at] - end)

    def log_move(self, at: npt.NDArray) -> npt.NDArray:
        """The log density of the move made at the exit."""
        return self._log_density(at, self.move)

    def log_any_move(self, at: npt.NDArray) -> npt.NDArray:
        """That of any move."""
        return self._log_density(at, self.any_move)

    def _log_density(
        self, at: npt.NDArray, hazard: npt.NDArray
    ) -> npt.NDArray:
        stay = self.log_stay(at)
        rate = _log(hazard[at])
        # (a hazard past the largest number, log 709, after a cumulative
        # hazard past 1000: no unit is left)
        none = np.isposinf(rate.real) & (stay < -1000.0)
        return np.where(none, -np.inf, stay + rate)

    def log_leave(
        self, at: npt.NDArray, until: npt.NDArray | None = None
    ) -> npt.NDArray:
        """The log chance, from the entry, of leaving between the exits
        ``at`` and ``until``: by default those of each column and of the
        next."""
        if until is None:
            at, until = at[..., :-1], at[..., 1:]
        stay = self.log_stay(at)
        left = -np.expm1(-(self.exit[until] - self.exit[at]))
        # (below 0 by rounding, where no hazard is, it is no chance)
        log = _log if self.signed else np.log
        return np.where(np.isneginf(stay), -np.inf, stay + log(left))

    def log_term(self, kind: str, at: npt.NDArray) -> npt.NDArray:
        """What a spell whose end is of this ``kind`` (:class:`_Spell`)
        adds at each of its entries (the row) and exits."""
        if kind == "censored":
            return self.log_stay(at)
        if kind == "between":
            return self.log_leave(at)
        return self.log_move(at)


class _Points:
    """Pairs of the time a spell began and a later one, at which the
    hazards out of its state are read, a transition at a time."""

    def __init__(self, lik: IntervalLikelihood) -> None:
        self.lik = lik
        self.size = 0
        self.blocks: list = []

    def add(
        self,
        k: int,
        state: int,
        entry: tuple[float, npt.NDArray],
        exit: tuple[float, npt.NDArray],
        start: bool = False,
        move: int = -1,
        every: bool = False,
        only_check: bool = False,
    ) -> npt.NDArray:
        """The places of a matrix of pairs: a row for each entry into
        ``state``, at ``entry[0] - entry[1]``, and a column for each exit,
        at ``exit[0] + exit[1]``. ``k`` is the spell whose covariates they
        have, ``start`` whether it began at the start of the clock,
        ``move`` the state whose move's hazard is read, ``every`` whether
        every move's is, for the check of the integrals, and ``only_check``
        whether the pairs are only there for that."""
        shape = (entry[1].size, exit[1].size)
        self.blocks.append(
            (k, state, entry, exit, start, move, every, only_check)
        )
        at = np.arange(self.size, self.size + shape[0] * shape[1])
        self.size += at.size
        return at.reshape(shape)

    def close(self) -> None:
        """No more pairs: what to read each transition at."""
        lik, blocks = self.lik, self.blocks
        self.blocks = []
        sizes = [b[2][1].size * b[3][1].size for b in blocks]

        def each(values: list, dtype: Any) -> npt.NDArray:
            return np.repeat(np.array(values, dtype=dtype), sizes)

        spell = each([b[0] for b in blocks], np.intp)
        state = each([b[1] for b in blocks], np.intp)
        entry = each([b[2][0] for b in blocks], float)
        exit = each([b[3][0] for b in blocks], float)
        start = each([b[4] for b in blocks], bool)
        move = each([b[5] for b in blocks], np.intp)
        every = each([b[6] for b in blocks], bool)
        only_check = each([b[7] for b in blocks], bool)
        none = [np.zeros(0)]
        before = np.concatenate(
            [np.repeat(b[2][1], b[3][1].size) for b in blocks] or none
        )
        after = np.concatenate(
            [np.tile(b[3][1], b[2][1].size) for b in blocks] or none
        )
        forward = lik.clock == "forward"
        # (a time in the state is added up from its parts, so that a short
        # one is accurate)
        time = exit + after if forward else (exit - entry) + after + before
        began = entry - before
        #: What to read each transition at, for the likelihood and its
        #: check, and for the likelihood alone
        self.reads: dict = {True: [], False: []}
        for check, reads in self.reads.items():
            wanted = np.ones(state.size, dtype=bool) if check else ~only_check
            for h in range(lik.frm.size):
                here = np.flatnonzero(wanted & (state == lik.frm[h]))
                late = here[:0]
                if forward:
                    late = here[~start[here] & (began[here] > lik.lows[h])]
                moved = move[here] == lik.to[h]
                rate = here[moved | every[here]] if check else here[moved]
                reads.append(
                    (
                        (here, time[here], spell[here]),
                        (late, began[late], spell[late]),
                        (rate, time[rate], spell[rate]),
                        move[rate] == lik.to[h],
                    )
                )

    def read(self, models: list, check: bool = True) -> _Read:
        """The hazards of ``models``; without ``check`` only those of the
        likelihood itself."""
        ends, entries, move, any_move = np.zeros((4, self.size))
        out = _Read(ends, entries, move, any_move)
        signed = False

        def value(m: Any, at: tuple, rate: bool) -> npt.NDArray:
            return np.ravel(self.lik.hazard(m, at[1], at[2], rate))

        for m, (end, begin, rate, moved) in zip(models, self.reads[check]):
            if end[0].size:
                out.exit[end[0]] += value(m, end, False)
            if begin[0].size:
                out.entry[begin[0]] += value(m, begin, False)
            if rate[0].size:
                r = value(m, rate, True)
                signed = signed or bool(np.any(r < 0))
                out.any_move[rate[0]] += r
                out.move[rate[0][moved]] = r[moved]
        return out._replace(signed=signed)


class _Spell(NamedTuple):
    """One spell of every chain of a group: its places in
    :class:`_Points`, one matrix for each chain."""

    #: The pairs of its entry and exit times: a column for each node of
    #: the exit ("nodes"), its interval's two ends ("between") or its one
    #: known time ("move", "censored")
    pairs: npt.NDArray
    #: Of its entries and the ends of the panels of its exit ("nodes")
    ends: npt.NDArray | None
    #: Of the ends of the panels of its entry and its exits, where the
    #: hazard is of the time between them
    starts: npt.NDArray | None
    kind: str
    mesh: _Mesh | None
    width: npt.NDArray
    #: The rounding of its interval's times
    rounding: npt.NDArray

    def log_weights(self) -> npt.NDArray:
        """The log weight of each node of the exit."""
        assert self.mesh is not None
        return np.log(self.width[:, None] * self.mesh.weight)

    def off(
        self,
        found: npt.NDArray,
        known: npt.NDArray,
        gone: npt.NDArray,
        size: npt.NDArray,
    ) -> npt.NDArray:
        """The part of the likelihood by which the log chances ``found`` of
        leaving in each panel of the exit (the last axis) miss those
        ``known``, which make up ``size`` (log) of it, past the rounding of
        these: of the panel's two times, a part of its width, and of
        ``gone``, the cumulative hazard at its start."""
        assert self.mesh is not None
        size = size.real
        times = self.rounding[:, None] / (self.width[:, None] * self.mesh.size)
        miss = np.abs(np.expm1(found - known)) - times[:, None, :]
        miss = miss - _ROUNDING * np.abs(gone)
        # (no chance is known: none may be found)
        miss = np.where(_none(known), ~_none(found), miss)
        # (a hazard that adds up to less than 0 is no chance to compare)
        miss = np.where(np.isnan(miss) | (miss <= 0), 0.0, miss)
        return np.exp(size + np.log(miss))

    def off_after(
        self,
        read: _Read,
        before: npt.NDArray,
        after: npt.NDArray,
        whole: npt.NDArray,
    ) -> npt.NDArray:
        """The panels of the exit whose nodes do not add up to the chance
        of leaving the state, by any move, in them (a peak they miss, or a
        part of it past their reach), by more than ``_MISSED`` of the
        ``whole`` likelihood. That is ``before`` each entry, times what is
        ``after`` each exit; all are logs."""
        mesh = self.mesh
        assert mesh is not None and self.ends is not None
        leave = read.log_any_move(self.pairs) + self.log_weights()[:, None, :]
        found = mesh.log_sums(leave)
        known = read.log_leave(self.ends)
        came = before[:, :, None] + known
        follows = mesh.log_sums(np.log(mesh.share) + after)
        size = came + (follows - whole)[:, None, :]
        gone = read.exit[self.ends[..., :-1]]
        miss = np.sum(self.off(found, known, gone, size), axis=1)
        # (nothing found at all: wherever there is something to find)
        some = np.any(~_none(came), axis=1)
        return np.where(np.isneginf(whole), some, miss > _MISSED)

    def lost_after(
        self,
        read: _Read,
        before: npt.NDArray,
        after: npt.NDArray,
        whole: npt.NDArray,
    ) -> bool:
        """Whether more than ``_MISSED`` of the likelihood is of moves made
        before the first node of an interval that was cut: a hazard so flat
        (a shape below 0.04) that no number is near enough to the start."""
        assert self.ends is not None
        if self.mesh is None or self.mesh.size.size == 1:
            return False
        early = read.log_leave(self.ends[..., :1], self.pairs[..., :1])
        part = np.sum(np.exp(before + early[..., 0] - whole).real, axis=1)
        part = np.abs(part * np.exp(after[:, 0].real))
        return bool(np.any(part > _MISSED))

    def off_halved(
        self, terms: npt.NDArray, whole: npt.NDArray
    ) -> npt.NDArray:
        """The panels of the exit whose part of the likelihood, the sum of
        ``terms`` (logs), changes by more than ``_HALVED`` of the whole, and
        by more than its rounding, with half of their nodes."""
        assert self.mesh is not None
        parts = np.exp(terms - whole).real * (1.0 - self.mesh.half)
        change = np.add.reduceat(parts, self.mesh.first, axis=1)
        return np.abs(change) > _HALVED + _ROUNDING * np.abs(whole)

    def off_before(
        self,
        read: _Read,
        last: _Spell,
        before: npt.NDArray,
        after: npt.NDArray,
        whole: npt.NDArray,
    ) -> npt.NDArray:
        """The panels of the entry (the exit of the spell before,
        ``last``) whose nodes do not add up to what the hazard of the time
        since says: the density of leaving at a given time, added up over
        the times of entry, is a difference of the chances of staying."""
        mesh = last.mesh
        assert mesh is not None and self.starts is not None
        leave = read.log_any_move(self.pairs) + last.log_weights()[:, :, None]
        found = mesh.log_sums(np.swapaxes(leave, 1, 2))
        # (the later the entry, the shorter the time since)
        late, early = self.starts[:, 1:], self.starts[:, :-1]
        known = np.swapaxes(read.log_leave(late, early), 1, 2)
        if self.kind == "nodes":
            to = self.log_weights() + after
        else:
            # (between two times: the density at each, over the interval)
            to = np.zeros(known.shape[:2])
            if self.kind == "between":
                to += np.log(self.width)[:, None]
        comes = mesh.log_sums(before) - np.log(last.width[:, None] * mesh.size)
        size = known + to[:, :, None] + (comes - whole)[:, None, :]
        gone = np.swapaxes(read.exit[late], 1, 2)
        miss = np.sum(last.off(found, known, gone, size), axis=1)
        return np.where(np.isneginf(whole), False, miss > _MISSED)


class _Terms:
    """The terms of an :class:`IntervalLikelihood`: the spells on their own,
    and the chains of those tied together by moves of unknown time, with
    the panels ``cuts[c][j]`` of the exit of the ``j``-th spell of the
    ``c``-th chain. All are read at once."""

    def __init__(
        self, lik: IntervalLikelihood, cuts: list[list[_Cuts]]
    ) -> None:
        self.lik, self.cuts = lik, cuts
        self.points = _Points(lik)
        self.alone = self._place_alone()
        meshes = {c: _Mesh.of(c) for chain in cuts for c in chain}
        groups: dict = {}
        for c, chain in enumerate(lik.chains):
            kinds = tuple(lik.kind[k] for k in chain)
            key = (kinds, tuple(cuts[c]), bool(lik.tail[chain[-1]]))
            groups.setdefault(key, []).append(c)
        # Chains of the same shape together, so that their products are
        # taken at once
        self.groups = []
        for (kinds, panels, tail), members in groups.items():
            placed = [
                self._place(lik.chains[c], [meshes[p] for p in panels], tail)
                for c in members
            ]
            spells = []
            for j, kind in enumerate(kinds):
                pairs, ends, starts = (
                    None if one[0] is None else np.stack(one)
                    for one in zip(*(p[0][j] for p in placed))
                )
                assert pairs is not None
                rows = [lik.chains[c][j] for c in members]
                latest = np.maximum(np.abs(lik.xl[rows]), np.abs(lik.xr[rows]))
                spells.append(
                    _Spell(
                        pairs,
                        ends,
                        starts,
                        kind,
                        meshes[panels[j]] if kind == "nodes" else None,
                        lik.width[rows],
                        _ROUNDING * latest,
                    )
                )
            tails = np.stack([p[1] for p in placed]) if tail else None
            self.groups.append((np.array(members), spells, tails))
        self.points.close()

    def _place_alone(self) -> list:
        """The kind, places and counts of the spells on their own."""
        lik = self.lik
        alone = lik.rows & (lik.prev < 0)
        out = []
        for kind in ("move", "censored", "between"):
            ks = np.flatnonzero(alone & (lik.kind == kind))
            width = np.array([0.0, 1.0][: 2 if kind == "between" else 1])
            at = np.zeros((ks.size, width.size), dtype=np.intp)
            for i, k in enumerate(ks.tolist()):
                at[i] = self.points.add(
                    k,
                    int(lik.g[k]),
                    (float(lik.entry[k]), np.zeros(1)),
                    (float(lik.xl[k]), lik.width[k] * width),
                    bool(lik.start[k]),
                    int(lik.h[k]),
                    every=kind == "between",
                )
            if ks.size:
                out.append((kind, at, lik.n[ks]))
        return out

    def _place(self, chain: list, meshes: list, tail: bool) -> tuple:
        """The places of a chain's pairs: ``(pairs, ends, starts)`` of
        each spell (:class:`_Spell`), and those of its tail."""
        lik, add = self.lik, self.points.add
        spells: list = []
        known = np.zeros(1)
        # The times it entered the state, and the ends of the panels of
        # the interval that they are nodes of
        entry = (float(lik.entry[chain[0]]), known)
        edges: npt.NDArray | None = None
        for k, mesh in zip(chain, meshes):
            kind, state = lik.kind[k], int(lik.g[k])
            left, right = float(lik.xl[k]), float(lik.xr[k])
            width, start = float(lik.width[k]), bool(lik.start[k])
            timed = edges is not None and lik.clock == "reset"
            at = known
            if kind == "nodes":
                at = width * mesh.left
            elif kind == "between":
                at = np.array([0.0, width])
            pairs = add(
                k,
                state,
                entry,
                (left, at),
                start,
                int(lik.h[k]),
                every=kind in ("nodes", "between") or timed,
            )
            ends = starts = None
            if kind == "nodes":
                ends = add(
                    k,
                    state,
                    entry,
                    (left, width * mesh.cuts),
                    start,
                    only_check=True,
                )
            if timed and edges is not None and kind != "censored":
                starts = add(
                    k,
                    state,
                    (entry[0], edges),
                    (left, at),
                    start,
                    only_check=True,
                )
            spells.append((pairs, ends, starts))
            if kind == "nodes":
                entry = (right, width * mesh.right)
                edges = width * (1.0 - mesh.cuts)
        stay = None
        if tail:
            last = chain[-1]
            stay = add(last, int(lik.h[last]), entry, (entry[0], known))
        return spells, stay

    def log_likelihood(
        self, models: list, check: bool = True
    ) -> tuple[float, npt.NDArray, list[list[npt.NDArray | None]], bool]:
        """The log-likelihood of the spells on their own, that of each
        chain, which panels of each of its spells' exits the integrals are
        not right on (none are said to be without ``check``), and whether
        no panels can make it a number, or some of them right. NaN where a
        chance is below 0, or above
        1."""
        read = self.points.read(models, check)
        total = 0.0
        for kind, at, n in self.alone:
            term = _of_a_chance(read.log_term(kind, at)[:, 0])
            total += float(np.sum(n * term))
        values = np.empty(len(self.lik.chains))
        wrong: list = [[]] * values.size
        lost = False
        for members, spells, tail in self.groups:
            values[members], off, gone = self._group(read, spells, tail, check)
            lost |= gone
            for i, c in enumerate(members):
                wrong[c] = [None if w is None else w[i] for w in off]
        if not read.signed:
            # (a sum of terms of both signs can be below 0 on too few nodes)
            lost |= bool(np.isnan(total) or np.any(np.isnan(values)))
        return total, values, wrong, lost

    @staticmethod
    def _group(read: _Read, spells: list, tail: Any, check: bool) -> tuple:
        """:meth:`log_likelihood` of a group's chains, and whether no panels
        can make it right (:meth:`_Spell.lost_after`). The product is
        taken forward (``before[j]``: the likelihood of a chain up to each
        entry into its ``j``-th spell, times the node's weight), and then
        back (``after``: that of what follows each exit). It is taken in
        logs: what is all but impossible before a time can be all but
        certain after it."""
        before = [np.zeros((spells[0].pairs.shape[0], 1))]
        kernels = []
        for s in spells:
            log_k = read.log_term(s.kind, s.pairs)
            if s.mesh is not None:
                log_k = log_k + s.log_weights()[:, None, :]
            kernels.append(log_k)
            before.append(_log_sum(before[-1][:, :, None] + log_k, axis=1))
        after = np.zeros_like(before[-1])
        if tail is not None:
            after = read.log_stay(tail)[..., 0]
        found = _log_sum(before[-1] + after, axis=1)
        whole = found.real[:, None]
        value = _of_a_chance(found)
        if read.signed and all(s.kind != "move" for s in spells):
            # (a chance, not a density: at most 1)
            value = np.where(value > _ROUNDED, np.nan, value)
        wrong: list = [None] * len(spells)
        lost = False
        if not check:
            return value, wrong, lost
        for j in reversed(range(len(spells))):
            s = spells[j]
            if s.mesh is not None:
                off = s.off_after(read, before[j], after, whole)
                off |= s.off_halved(before[j + 1] + after, whole)
                lost |= s.lost_after(read, before[j], after, whole)
                wrong[j] = off if wrong[j] is None else wrong[j] | off
            if s.starts is not None:
                wrong[j - 1] = s.off_before(
                    read, spells[j - 1], before[j], after, whole
                )
            after = _log_sum(kernels[j] + after[:, None, :], axis=2)
        return value, wrong, lost


class IntervalLikelihood:
    """The negative log-likelihood of spells, some with interval-censored
    exits, as a function of the transitions' models.

    ``hazard(model, t, rows, rate)`` gives a transition's cumulative
    hazard (its hazard with ``rate``) at the times ``t`` for the spells
    ``rows`` (their covariates); ``lows`` the start of each transition's
    support (an entry at or before it truncates nothing)."""

    def __init__(
        self,
        data: SpellData,
        clock: str,
        hazard: Any,
        lows: list,
    ) -> None:
        self.clock = clock
        self.hazard = hazard
        self.lows = np.asarray(lows, dtype=float)
        tm = data.tm
        self.frm, self.to = tm.from_index(), tm.to_index()
        size = data.x.size
        xl = data.x if data.xl is None else data.xl
        xr = data.x
        interval = xl < xr
        self.n = data.n

        # Link each interval-censored move to the spell it began: the
        # unit's spell in the state moved into that starts within the
        # interval.
        succ = np.full(size, -1, dtype=np.intp)
        prev = np.full(size, -1, dtype=np.intp)
        if data.ids_given:
            for k in np.flatnonzero(interval).tolist():
                cand = np.flatnonzero(
                    (data.cluster == data.cluster[k])
                    & (data.g == data.h[k])
                    & (data.tl >= xl[k])
                    & (data.tl <= xr[k])
                )
                cand = cand[cand != k]
                if cand.size > 1:
                    raise ValueError(
                        f"Row {k}'s move into {tm.states[data.h[k]]!r} in "
                        f"({xl[k]:g}, {xr[k]:g}] is followed by "
                        f"{cand.size} spells of its unit in that state "
                        "starting within the interval: give the spell it "
                        "began once."
                    )
                if cand.size == 1:
                    s = int(cand[0])
                    if xl[s] < xr[k]:
                        raise ValueError(
                            f"Row {s} enters {tm.states[data.g[s]]!r} by "
                            f"a move in ({xl[k]:g}, {xr[k]:g}] and leaves "
                            f"it by {xl[s]:g}, inside that interval: the "
                            "move out of a state cannot be before the "
                            "move into it. The next move's interval "
                            "starts at or after the end of the one "
                            "before."
                        )
                    succ[k] = s
                    prev[s] = k
        self.succ, self.prev = succ, prev

        self.g, self.h = data.g, data.h
        self.xl, self.xr = xl.astype(float), xr.astype(float)
        self.width = self.xr - self.xl

        # Each spell's entry, where it is known; "start" where it entered
        # at the start of the clock (no truncation)
        entered = np.isfinite(data.tl)
        self.entry = np.where(entered, data.tl, 0.0)
        self.start = ~entered & (prev < 0)
        # What is seen of its end
        ways_out = np.bincount(self.frm, minlength=tm.n_states)
        alone = (ways_out[data.g] == 1) & (ways_out[data.h] == 0)
        self.kind = np.where(
            interval,
            np.where(alone & (succ < 0), "between", "nodes"),
            np.where(data.h >= 0, "move", "censored"),
        )
        # Whether it moved into a state that it could have left by xr, and
        # no spell after it says that it did not
        self.tail = (self.kind == "nodes") & (succ < 0)
        self.tail &= ways_out[data.h] > 0

        # The chains: the spells linked from one whose move is integrated
        # over and whose entry is known; a spell on its own is one term.
        self.chains = []
        first = np.flatnonzero((self.kind == "nodes") & (prev < 0))
        for k in first.tolist():
            chain = [k]
            while succ[chain[-1]] >= 0:
                chain.append(int(succ[chain[-1]]))
            self.chains.append(chain)
        self.n_chains = self.n[[c[0] for c in self.chains]]
        #: The spells whose own terms are taken (:meth:`without`)
        self.rows = np.ones(size, dtype=bool)
        #: The right truncation times, ``inf`` where there is none
        self.closes = np.full(size, np.inf)
        if data.tr is not None:
            self.closes = np.where(np.isfinite(data.tr), data.tr, np.inf)
        #: The times at which an additive hazard may not be below 0
        self.seen: Seen | None = None
        self.whole = _Terms(
            self, [[_WHOLE_INTERVAL] * len(c) for c in self.chains]
        )
        #: The last parameters whose integrals were checked, and the panels
        #: that they were read with
        self.last: tuple[npt.NDArray, _Terms] | None = None

    def apart(self) -> npt.NDArray:
        """Whether each transition has a likelihood of its own, a factor
        of the whole: that of an interval-censored distribution. The
        integral over a move's unknown time ties together the transitions
        out of the state it left and out of the one it entered, where
        there is one (``"nodes"``)."""
        ties = self.kind == "nodes"
        tied = np.union1d(self.g[ties], self.h[ties])
        return ~np.isin(self.frm, tied)

    def without(self, transitions: npt.NDArray) -> IntervalLikelihood:
        """The likelihood without the factors of ``transitions`` (bool),
        which are :meth:`apart`."""
        out = copy.copy(self)
        out.rows = ~np.isin(self.g, self.frm[transitions])
        out.whole = _Terms(out, self.whole.cuts)
        out.last = out.seen = None
        return out

    def outside(self, models: list) -> bool:
        """Whether an additive hazard is below 0 at a time at which a unit
        was seen (:class:`~surpyval.multistate._support.Seen`)."""
        if not any(is_additive(m) for m in models):
            return False
        return bool(np.any(self._seen().values(models) < 0))

    def room(self, models: list) -> npt.NDArray:
        """What the covariates leave of each hazard that may not be below 0
        (:meth:`outside`), as a share of its baseline's."""
        return self._seen().values(models, share=True)

    def _seen(self) -> Seen:
        if self.seen is None:
            self.seen = Seen(self)
        return self.seen

    # -- evaluation -----------------------------------------------------------

    def neg_ll(self, models: list, inside: bool = True) -> float:
        """The negative log-likelihood, infinite where it is not defined;
        without ``inside`` also where an additive hazard is below 0 at a
        time at which a unit was seen (:meth:`outside`)."""
        at = np.concatenate([np.ravel(m._estimates()) for m in models])
        starts = [self.whole]
        with np.errstate(all="ignore"):
            if inside and self.outside(models):
                return np.inf
            if self.last is not None:
                was, last = self.last
                moved = _change(was, at)
                if moved <= (_NEAR_WHOLE if last is self.whole else _NEAR):
                    total = self._total(last, models, False)[0]
                    return -total if np.isfinite(total) else np.inf
                if moved <= _CLOSE and last is not self.whole:
                    starts.insert(0, last)
            for start in starts:
                total, terms, right = self._read(models, start)
                if right:
                    break
        self.last = (at, terms)
        return -total if np.isfinite(total) else np.inf

    def checked(self, models: list) -> tuple[float, bool]:
        """:meth:`neg_ll`, and whether every integral in it is what it is
        known to be (:class:`_Spell`): not where a hazard is too steep for
        the most panels an interval is cut into, or too flat for the
        smallest number."""
        with np.errstate(all="ignore"):
            if self.outside(models):
                return np.inf, False
            total, _, right = self._read(models, self.whole)
        return (-total if np.isfinite(total) else np.inf), right

    def _total(
        self, terms: _Terms, models: list, check: bool = True
    ) -> tuple[float, list, bool]:
        """The log-likelihood, and what :meth:`_Terms.log_likelihood` says
        of its integrals."""
        alone, values, wrong, lost = terms.log_likelihood(models, check)
        return alone + float(np.sum(self.n_chains * values)), wrong, lost

    def _read(self, models: list, terms: _Terms) -> tuple[float, _Terms, bool]:
        """The log-likelihood, the panels of ``terms`` cut until the
        integrals are right, the terms with those panels, and whether the
        integrals are right."""
        for time in range(_TIMES + 1):
            total, wrong, lost = self._total(terms, models)
            if lost:
                break
            cuts = [
                [p if w is None else _cut(p, w) for p, w in zip(old, off)]
                for old, off in zip(terms.cuts, wrong)
            ]
            if cuts == terms.cuts:
                return total, terms, not np.isnan(total)
            # (a chain with too many keeps those that it has)
            cuts = [
                old if self._too_many(new) else new
                for old, new in zip(terms.cuts, cuts)
            ]
            points = sum(self._points(c) for c in cuts)
            if cuts == terms.cuts or points > _POINTS or time == _TIMES:
                break
            terms = _Terms(self, cuts)
        return total, terms, False

    @staticmethod
    def _points(cuts: list[_Cuts]) -> int:
        """About how many points a chain is read at."""
        nodes = [1] + [(len(c) - 1) * _WHOLE[0].size for c in cuts]
        return sum(a * b for a, b in zip(nodes[:-1], nodes[1:]))

    @classmethod
    def _too_many(cls, cuts: list[_Cuts]) -> bool:
        return max(map(len, cuts)) > _PANELS + 1 or cls._points(cuts) > (
            _POINTS // 4
        )


def _change(was: npt.NDArray, now: npt.NDArray) -> float:
    """The largest relative change of a parameter (one held is NaN)."""
    same = (was == now) | (np.isnan(was) & np.isnan(now))
    change = np.where(same, 0.0, np.abs(now - was) / np.abs(was))
    return float(np.max(change, initial=0.0))


def _cut(cuts: _Cuts, wrong: npt.NDArray) -> _Cuts:
    """The panels ``cuts`` with each of the ``wrong`` ones cut in
    ``_PARTS``."""
    out = [cuts[0]]
    for a, b, w in zip(cuts[:-1], cuts[1:], wrong):
        parts = _PARTS if w else 1
        out += [a + (b - a) * i / parts for i in range(1, parts)] + [b]
    return tuple(out)


def placed_data(
    data: SpellData, succ: npt.NDArray, spread: bool = False
) -> SpellData:
    """The spells with each interval-censored move put at the middle of
    its interval, or with ``spread`` at a different part of the way
    through each (moves with one middle would otherwise be one time), and
    the spell it began starting there: the data of the starting fits."""
    from dataclasses import replace

    xl = data.x if data.xl is None else data.xl
    part = np.full(data.x.size, 0.5)
    if spread:
        moves = np.flatnonzero(data.interval)
        part[moves] = (np.arange(moves.size) + 0.5) / moves.size
    mid = np.where(xl < data.x, xl + part * (data.x - xl), data.x)
    tl = data.tl.copy()
    for k in np.flatnonzero(succ >= 0):
        tl[succ[k]] = mid[k]
    return replace(data, x=mid, tl=tl, xl=None)
