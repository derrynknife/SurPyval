r"""The likelihood of states seen only at visits (panel data) when the
transition hazards are not constant.

On the forward clock (a non-homogeneous Markov model, each hazard a
function of the time since the start) a unit's likelihood is the product
over the gaps between its visits of elements of the transition
probability matrices :math:`P(t_{j-1}, t_j)`, found by product
integration of the Kolmogorov forward equations (:mod:`._forward`) on a
grid fixed for the search: every visit time is a node, and the nodes in
between are those the adaptive refinement needs at the starting values.
The units are carried through the grid together (a forward algorithm:
the chance of each state at the time, given what was seen so far).

On the reset clock (a semi-Markov model, each hazard a function of the
time since entering the state) the state alone does not carry the
future: the time it was entered does too. The model is then for
progressive models only (no way back to a state once left), so that the
paths between two visits are finite. The unit is carried as a
distribution over its state and its time of entry (on tanh-sinh nodes in
the gap where the entry happened); a move between visits integrates over
its unknown time, and a pass through states not seen nests the
integrals, one per state passed through.
"""

from __future__ import annotations

from collections import deque
from typing import Any

import numpy as np
import numpy.typing as npt

from surpyval.multistate._data import SpellData, check_spells
from surpyval.multistate._hazards import TransitionHazards
from surpyval.multistate._interval import tanh_sinh
from surpyval.multistate.transitions import TransitionMatrix

_PANEL, _EXACT, _ENTRY = 0, 1, 2

#: The most nodes of a fit's grids together, and what each covariate
#: pattern's may have in any case (or twice its visits' times, where they
#: are more). A fit to data that bound its hazards takes some hundreds;
#: where the visits do not tell how fast units go back and forth between
#: two states the rates grow without end, and with them the nodes of the
#: accuracy asked for: an evaluation would take seconds, of a likelihood
#: that has no maximum there.
MOST_NODES = 2**12
_OF_A_PATTERN = 2**10

# The rule for a new state's entry time in a gap, and the coarser one for
# the entry times of states passed through unseen (nested inside it).
_F, _FR, _W = tanh_sinh()
_FI, _FRI, _WI = tanh_sinh(h=1.0 / 4.0, reach=3.0)


# ---------------------------------------------------------------------------
# The structure of the transitions
# ---------------------------------------------------------------------------
def has_cycle(tm: TransitionMatrix) -> bool:
    """Whether a unit can come back to a state it has left."""
    K = tm.n_states
    out: list = [[] for _ in range(K)]
    for a, b in zip(tm.from_index(), tm.to_index()):
        out[a].append(b)
    colour = [0] * K

    def visit(v: int) -> bool:
        colour[v] = 1
        for w in out[v]:
            if colour[w] == 1 or (colour[w] == 0 and visit(w)):
                return True
        colour[v] = 2
        return False

    return any(colour[v] == 0 and visit(v) for v in range(K))


def all_paths(tm: TransitionMatrix) -> dict:
    """``{(a, b): [path, ...]}``: every path of states from ``a`` to
    ``b`` (``a != b``) of a model with no cycles."""
    K = tm.n_states
    out: list = [[] for _ in range(K)]
    for a, b in zip(tm.from_index(), tm.to_index()):
        out[a].append(b)
    paths: dict = {}

    def walk(path: list) -> None:
        for w in out[path[-1]]:
            new = path + [w]
            paths.setdefault((new[0], w), []).append(tuple(new))
            walk(new)

    for a in range(K):
        walk([a])
    return paths


def bounded_paths(tm: TransitionMatrix, max_moves: int) -> dict:
    """``{(a, b): [path, ...]}``: every path of states from ``a`` to
    ``b`` of one to ``max_moves`` moves, ``a == b`` included (a way out
    and back), for a model with cycles."""
    K = tm.n_states
    out: list = [[] for _ in range(K)]
    for a, b in zip(tm.from_index(), tm.to_index()):
        out[a].append(b)
    paths: dict = {}

    def walk(path: list) -> None:
        if len(path) > max_moves:
            return
        for w in out[path[-1]]:
            new = path + [w]
            paths.setdefault((new[0], w), []).append(tuple(new))
            walk(new)

    for a in range(K):
        walk([a])
    return paths


def shortest_path(tm: TransitionMatrix, a: int, b: int) -> list | None:
    out: list = [[] for _ in range(tm.n_states)]
    for f, t in zip(tm.from_index(), tm.to_index()):
        out[f].append(t)
    prev = {a: -1}
    queue = deque([a])
    while queue:
        v = queue.popleft()
        if v == b:
            path = [b]
            while prev[path[-1]] >= 0:
                path.append(prev[path[-1]])
            return path[::-1]
        for w in out[v]:
            if w not in prev:
                prev[w] = v
                queue.append(w)
    return None


# ---------------------------------------------------------------------------
# Spells with each move put in the middle of its gap
# ---------------------------------------------------------------------------
def midpoint_spells(pdata: Any, units: list | None = None) -> SpellData:
    """The visits as spells, each change of state put in the middle of
    its gap (a pass through states not seen spread evenly over it, along
    the shortest path), an exactly timed move at its time: the times the
    predictions start from (the units' states at their first visits) and
    the span of the data. Refuses visits no allowed path can join. A list
    ``units`` is given the unit (its code in ``pdata``) of each spell."""
    tm = pdata.tm
    K = tm.n_states
    absorbing = np.zeros(K, dtype=bool)
    absorbing[[tm.index(s) for s in tm.absorbing]] = True
    rows: list = []  # (unit, state, tl, x, e)
    units = [] if units is None else units
    x, unit, obs, kind = pdata.x, pdata.unit, pdata.obs, pdata.kind
    first = np.r_[True, unit[1:] != unit[:-1]]
    starts = np.flatnonzero(first)
    ends = np.r_[starts[1:], x.size]
    for lo, hi in zip(starts.tolist(), ends.tolist()):
        state = int(np.flatnonzero(obs[lo])[0])
        entered = float(x[lo])
        t_prev = float(x[lo])
        for r in range(lo + 1, hi):
            if absorbing[state]:
                break
            t = float(x[r])
            allowed = np.flatnonzero(obs[r])
            if state in allowed and kind[r] != _ENTRY:
                t_prev = t
                continue
            path = None
            for b in allowed.tolist():
                path = shortest_path(tm, state, b)
                if path is not None:
                    break
            if path is None:
                raise ValueError(
                    f"Unit {pdata.ids[unit[r]]!r} is seen in "
                    f"{tm.states[state]!r} at {t_prev:g} and then in "
                    f"{[tm.states[b] for b in allowed]!r} at {t:g}, but "
                    "no allowed transitions lead there: check "
                    "'transitions' (or the unit's states)."
                )
            moves = len(path) - 1
            if kind[r] == _PANEL:
                times = t_prev + (t - t_prev) * np.arange(1, moves + 1) / (
                    moves + 1
                )
            else:
                times = t_prev + (t - t_prev) * np.arange(1, moves + 1) / moves
            for j in range(moves):
                rows.append(
                    (
                        pdata.ids[unit[r]],
                        path[j],
                        entered,
                        float(times[j]),
                        path[j + 1],
                    )
                )
                entered = float(times[j])
                units.append(int(unit[lo]))
            state = path[-1]
            t_prev = t
        if not absorbing[state] and t_prev > entered:
            rows.append((pdata.ids[unit[lo]], state, entered, t_prev, -1))
            units.append(int(unit[lo]))
    if not rows:
        raise ValueError(
            "No unit is seen at two different times: panel data need at "
            "least two visits of a unit."
        )
    i, g, tl, xs, e = (list(c) for c in zip(*rows))
    return check_spells(
        np.array(xs, dtype=float),
        np.array([None if h < 0 else tm.states[h] for h in e], dtype=object),
        [tm.states[s] for s in g],
        np.array(tl, dtype=float),
        i,
        None,
        tm,
    )


# ---------------------------------------------------------------------------
# The forward clock: product integration on a fixed grid
# ---------------------------------------------------------------------------
#: A cumulative hazard's rise between two nodes by which all have left, and
#: its rises that are looked for in between.
_ALL_LEAVE = 50.0
_RISES = (1e-3, 1.0, _ALL_LEAVE)


def _where_they_leave(
    cumhaz: Any, nodes: npt.NDArray, frm: npt.NDArray
) -> npt.NDArray:
    """``nodes`` with those between them at which the cumulative hazard out of
    a state has risen by each of :data:`_RISES`, where it rises by the most of
    these or more from one to the next. (A step and its two halves can agree
    that all leave, and none of them say when: a hazard that leaps between
    two visits.)"""
    states = np.unique(frm)

    def out_of(t: npt.NDArray) -> npt.NDArray:
        H = np.asarray(cumhaz(t, False), dtype=float)
        return np.stack([H[:, frm == a].sum(axis=1) for a in states], axis=1)

    H = out_of(nodes)
    with np.errstate(invalid="ignore"):
        rise = H[1:] - H[:-1]
        if not np.any(rise > _ALL_LEAVE):
            return nodes
        # (of a constant hazard a step is exact: half of it by the middle)
        half = out_of(0.5 * (nodes[:-1] + nodes[1:])) - H[:-1]
        even = np.abs(half - 0.5 * rise) <= 1e-6 * rise
        gap, state = np.nonzero((rise > _ALL_LEAVE) & ~even)
    if gap.size == 0:
        return nodes
    gap, state = np.repeat(gap, len(_RISES)), np.repeat(state, len(_RISES))
    level = H[gap, state] + np.resize(_RISES, gap.size)
    low, high = nodes[gap], nodes[gap + 1]
    row = np.arange(gap.size)
    for _ in range(60):
        mid = 0.5 * (low + high)
        under = out_of(mid)[row, state] < level
        low, high = np.where(under, mid, low), np.where(under, high, mid)
    # (a law that runs off can rise at 1e-100, which no halving comes to: by
    # its logarithm from there)
    if np.any(low == 0.0):
        early = low == 0.0
        lo, hi = np.full(gap.size, -744.0), np.log(high)
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            under = out_of(np.exp(mid))[row, state] < level
            lo, hi = np.where(under, mid, lo), np.where(under, hi, mid)
        high = np.where(early, np.exp(hi), high)
    return np.unique(np.concatenate([nodes, high]))


class ForwardPanelLikelihood:
    """The negative log-likelihood of panel data on the forward clock,
    as a function of the transitions' models. ``hazards(models, p)``
    gives the ``cumhaz(t, rate)`` function of :mod:`._forward` for the
    covariate pattern ``p``; ``pattern`` (one per row, default all 0)
    is the pattern of the gap that starts at each row (its covariates
    hold until the unit's next visit). Each pattern has its own grid,
    over the gaps that have it."""

    def __init__(
        self,
        pdata: Any,
        hazards: Any,
        breaks: npt.ArrayLike,
        tol: float,
        pattern: npt.NDArray | None = None,
        batched: Any = None,
    ) -> None:
        self.pdata = pdata
        self.hazards = hazards
        #: ``batched(models, t, p, rate)``, every transition's hazards at
        #: the times ``t`` for the patterns ``p`` (one each) in one call:
        #: the likelihood's evaluations of the models, gathered over the
        #: patterns (where given).
        self.batched = batched
        #: ``together(draws, p)``, the hazards of each of many draws' models
        #: for the pattern ``p``, in one call
        #: (:class:`~surpyval.multistate._draws.Together`; where given).
        self.together: Any = None
        self.breaks = np.asarray(breaks, dtype=float).ravel()
        self.tol = tol
        tm = pdata.tm
        self.frm, self.to, self.K = tm.from_index(), tm.to_index(), tm.n_states
        x = pdata.x
        self.scale = float(x.max() - x.min()) or 1.0
        self.first = np.r_[True, pdata.unit[1:] != pdata.unit[:-1]]
        self.pattern = (
            np.zeros(x.size, dtype=np.intp)
            if pattern is None
            else np.asarray(pattern, dtype=np.intp)
        )
        self.n_patterns = int(self.pattern.max(initial=0)) + 1
        self.grids = [np.unique(x)]
        self.nodes = self.grids[0]
        self.left = 0.0

    def plan(self, models: list) -> None:
        """Fix the grids: every visit time (of the gaps with the pattern,
        where there are several), and the nodes the refinement adds
        between them at ``models``, within :data:`MOST_NODES`: ``left``
        is the largest error of a step that this leaves above ``tol``."""
        from surpyval.multistate import _forward

        pdata = self.pdata
        x = pdata.x
        # Each gap between two visits of a unit: its visit (the row ending
        # it), its pattern and its place in the unit's sequence of gaps.
        ends = np.flatnonzero(~self.first)
        self.gap_row = ends
        self.gap_pattern = self.pattern[ends - 1]
        unit = pdata.unit
        starts = np.flatnonzero(self.first)
        self.gap_ordinal = ends - starts[unit[ends]]
        self.gap_unit = unit[ends]
        self.gap_a = np.zeros(ends.size, dtype=np.intp)
        self.gap_b = np.zeros(ends.size, dtype=np.intp)
        self.grids, self.levels = [], []
        self.left = 0.0
        for p in range(self.n_patterns):
            sel = self.gap_pattern == p
            if self.n_patterns == 1:
                times = np.unique(x)
            else:
                times = np.unique(np.r_[x[ends[sel] - 1], x[ends[sel]]])
            if times.size == 0:
                self.grids.append(np.zeros(0))
                self.levels.append(1)
                continue
            breaks = self.breaks[
                (self.breaks > times.min()) & (self.breaks < times.max())
            ]
            start = np.unique(np.concatenate([times, breaks]))
            if start.size > 1:
                start = _where_they_leave(
                    self.hazards(models, p), start, self.frm
                )
                start, left, _ = _forward.refine(
                    self.hazards(models, p),
                    start,
                    self.scale,
                    self.tol,
                    self.frm,
                    self.to,
                    self.K,
                    # (a floor far below tol: next to a hazard infinite at
                    # 0 the intervals stop halving there)
                    floor=self.tol * 1e-4,
                    most=max(
                        MOST_NODES // self.n_patterns,
                        _OF_A_PATTERN,
                        2 * start.size,
                    ),
                )
                self.left = max(self.left, left)
            self.grids.append(start)
            self.gap_a[sel] = np.searchsorted(start, x[ends[sel] - 1])
            self.gap_b[sel] = np.searchsorted(start, x[ends[sel]])
            self.levels.append(
                int(
                    np.max(self.gap_b[sel] - self.gap_a[sel], initial=1)
                ).bit_length()
            )
        self.nodes = (
            self.grids[0]
            if self.n_patterns == 1
            else np.concatenate(self.grids)
        )

    def _gap_products(
        self,
        steps: npt.NDArray,
        gap_a: npt.NDArray,
        gap_b: npt.NDArray,
        levels: int,
    ) -> npt.NDArray:
        """``P(t_{j-1}, t_j)`` of the gaps from node ``gap_a`` to node
        ``gap_b``, the product of their steps, from products over blocks
        of 2^l steps. (Each step can be a stack of matrices.)"""
        K = self.K
        table = [steps]
        for level in range(1, levels):
            half = 1 << (level - 1)
            prev = table[-1]
            if prev.shape[0] <= half:
                break
            table.append(prev[:-half] @ prev[half:])
        P = np.broadcast_to(np.eye(K), (gap_a.size, *steps.shape[1:])).copy()
        pos = gap_a.copy()
        rem = gap_b - gap_a
        for level in range(len(table) - 1, -1, -1):
            sel = np.flatnonzero(rem & (1 << level))
            if sel.size:
                P[sel] = P[sel] @ table[level][pos[sel]]
                pos[sel] += 1 << level
        return P

    def _values(self, models: list) -> list:
        """Every pattern's hazards the likelihood needs, by one call of
        ``batched`` for the cumulative hazards and one for the hazards:
        ``(H at the nodes, the hazards at the Gauss points of each
        interval (two arrays), the hazards at the gaps' last nodes)``."""
        from surpyval.multistate import _forward

        tH, pH, tr, pr, where = [], [], [], [], []
        for p, nodes in enumerate(self.grids):
            g = self.gap_pattern == p
            last = nodes[self.gap_b[g]]
            c1, c2 = _forward.gauss_points(nodes[:-1], nodes[1:])
            tH.append(nodes)
            pH.append(np.full(nodes.size, p))
            tr += [c1, c2, last]
            pr += [np.full(v.size, p) for v in (c1, c2, last)]
            where.append((nodes.size, c1.size, last.size))
        t, pat = np.concatenate(tH), np.concatenate(pH).astype(np.intp)
        H_all = self._checked_batched(models, t, pat, False)
        t, pat = np.concatenate(tr), np.concatenate(pr).astype(np.intp)
        r_all = self._checked_batched(models, t, pat, True)
        out, i, j = [], 0, 0
        for n_nodes, n_c, n_last in where:
            H = H_all[i : i + n_nodes]
            r1 = r_all[j : j + n_c]
            r2 = r_all[j + n_c : j + 2 * n_c]
            rl = r_all[j + 2 * n_c : j + 2 * n_c + n_last]
            out.append((H, r1, r2, rl))
            i += n_nodes
            j += 2 * n_c + n_last
        return out

    def _checked_batched(
        self, models: list, t: npt.NDArray, pat: npt.NDArray, rate: bool
    ) -> npt.NDArray:
        from surpyval.multistate import _forward

        return _forward._checked(
            TransitionHazards(
                lambda tt, rr: self.batched(models, tt, pat, rr),
                models,
                self.pdata.tm.transition_names(),
                fitting=True,
            ),
            t,
            rate,
        )

    def _gap_matrices(
        self, models: list, p: int, g: npt.NDArray, values: Any = None
    ) -> Any:
        """The matrices ``M`` of the gaps ``g`` (all of pattern ``p``),
        carrying the chance of each state at one visit to the
        (unnormalised) chance of each at the next, given what was
        seen; from the pattern's ``values`` (of :meth:`_values`) where
        given."""
        from surpyval.multistate import _forward

        pdata, K = self.pdata, self.K
        cumhaz = self.hazards(models, p)
        nodes = self.grids[p]
        gap_a, gap_b = self.gap_a[g], self.gap_b[g]
        if values is None:
            H = _forward._checked(cumhaz, nodes)
        else:
            H = values[0]
        if nodes.size > 1:
            # (one Magnus step per interval: the grid was refined until
            # one step and two halves agree to the tolerance)
            if values is None:
                steps = _forward._step(
                    cumhaz,
                    nodes[:-1],
                    nodes[1:],
                    H[:-1],
                    H[1:],
                    self.frm,
                    self.to,
                    K,
                )
            else:
                steps = _forward._step_values(
                    np.diff(nodes),
                    values[1],
                    values[2],
                    H[:-1],
                    H[1:],
                    self.frm,
                    self.to,
                    K,
                    fitting=True,
                )
        else:
            steps = np.zeros((0, K, K))
        P = self._gap_products(steps, gap_a, gap_b, self.levels[p])
        rows = self.gap_row[g]
        kind = pdata.kind[rows]
        obs = pdata.obs[rows].astype(float)
        exact = kind != _PANEL
        Q = np.zeros((rows.size, K, K))
        if np.any(exact):
            if values is None:
                rate = _forward._checked(cumhaz, nodes[gap_b[exact]], True)
            else:
                rate = values[3][exact]
            Qe = np.zeros((rate.shape[0], K, K))
            Qe[:, self.frm, self.to] = rate
            Q[exact] = Qe
        M = P * obs[:, None, :]
        en = kind == _ENTRY
        if np.any(en):
            M[en] = (P[en] @ Q[en]) * obs[en][:, None, :]
        ex = kind == _EXACT
        if np.any(ex):
            dH = H[gap_b[ex]] - H[gap_a[ex]]
            out = np.zeros((dH.shape[0], K))
            np.add.at(out.T, self.frm, dH.T)
            R = Q[ex] + np.eye(K)
            M[ex] = np.exp(-out)[:, :, None] * R * obs[ex][:, None, :]
        return M

    def _terms(self, models: list) -> Any:
        """``(units, log factors)`` of the units' first gaps, their
        second, and so on (``None`` for factors that are not all
        positive, where it stops)."""
        pdata, K = self.pdata, self.K
        M = np.zeros((self.gap_row.size, K, K))
        values = None if self.batched is None else self._values(models)
        for p in range(self.n_patterns):
            g = np.flatnonzero(self.gap_pattern == p)
            if g.size:
                M[g] = self._gap_matrices(
                    models, p, g, None if values is None else values[p]
                )
        alpha = pdata.obs[self.first].astype(float)
        for j in range(1, int(self.gap_ordinal.max(initial=0)) + 1):
            g = np.flatnonzero(self.gap_ordinal == j)
            u = self.gap_unit[g]
            new = np.einsum("uk,ukl->ul", alpha[u], M[g])
            sc = new.sum(axis=1)
            if not np.all(sc > 0) or not np.all(np.isfinite(sc)):
                yield u, None
                return
            yield u, np.log(sc)
            alpha[u] = new / sc[:, None]

    def neg_ll(self, models: list) -> float:
        total = 0.0
        for _, terms in self._terms(models):
            if terms is None:
                return np.inf
            total += float(np.sum(terms))
        return -total

    def size(self) -> int:
        """The numbers in the matrices of its steps and gaps."""
        nodes = sum(grid.size for grid in self.grids)
        return int(self.K**2 * (nodes + self.gap_row.size))

    def neg_ll_of(self, many: list) -> npt.NDArray:
        """:meth:`neg_ll` for each draw's models in ``many``, all on the
        grids of this and in one go, to rounding. ``nan`` for one of which a
        hazard is not a number, or a parameter not of an ordinary size
        (``Together.far``): it is to be asked alone, which has what is lost
        of a law that runs off, or refuses it."""
        together = [
            self.together(many, p) if grid.size else None
            for p, grid in enumerate(self.grids)
        ]
        far = np.any([t.far for t in together if t is not None], axis=0)
        if np.any(far):
            out = np.full(len(many), np.nan)
            near = np.flatnonzero(~far)
            if near.size:
                out[near] = self.neg_ll_of([many[d] for d in near])
            return out
        pdata, K, draws = self.pdata, self.K, len(many)
        M = np.zeros((self.gap_row.size, draws, K, K))
        lost = np.zeros(draws, dtype=bool)
        for p, nodes in enumerate(self.grids):
            g = np.flatnonzero(self.gap_pattern == p)
            if g.size:
                M[g] = self._gap_matrices_of(together[p], draws, g, lost)
        alpha = np.repeat(
            pdata.obs[self.first].astype(float)[:, None, :], draws, axis=1
        )
        total = np.zeros(draws)
        for j in range(1, int(self.gap_ordinal.max(initial=0)) + 1):
            g = np.flatnonzero(self.gap_ordinal == j)
            u = self.gap_unit[g]
            new = np.einsum("udk,udkl->udl", alpha[u], M[g])
            sc = new.sum(axis=2)
            # (one with a chance of 0 stays at a likelihood of 0)
            total[~np.all((sc > 0) & np.isfinite(sc), axis=0)] = -np.inf
            total += np.sum(np.log(sc), axis=0)
            alpha[u] = new / sc[:, :, None]
        # (a likelihood of 0 is that, whatever came after it)
        total[np.isnan(total)] = -np.inf
        return np.where(lost, np.nan, -total)

    def _gap_matrices_of(
        self,
        hazards: Any,
        draws: int,
        g: npt.NDArray,
        lost: npt.NDArray,
    ) -> npt.NDArray:
        """:meth:`_gap_matrices` of the gaps ``g`` for each draw, ``(gaps,
        draws, K, K)``; the draws without a hazard are marked in ``lost``."""
        from surpyval.multistate import _forward

        pdata, K, H_ = self.pdata, self.K, self.frm.size
        p = int(self.gap_pattern[g[0]])
        nodes = self.grids[p]
        gap_a, gap_b = self.gap_a[g], self.gap_b[g]
        H = hazards(nodes, False)
        c1, c2 = _forward.gauss_points(nodes[:-1], nodes[1:])
        rate = hazards(np.concatenate([c1, c2, nodes[gap_b]]), True)
        m = c1.size
        lost |= np.isnan(H).any(axis=(1, 2)) | np.isnan(rate).any(axis=(1, 2))
        steps = np.zeros((0, draws, K, K))
        if m:
            steps = np.moveaxis(
                _forward._step_values(
                    np.tile(np.diff(nodes), draws),
                    rate[:, :m].reshape(-1, H_),
                    rate[:, m : 2 * m].reshape(-1, H_),
                    H[:, :-1].reshape(-1, H_),
                    H[:, 1:].reshape(-1, H_),
                    self.frm,
                    self.to,
                    K,
                    fitting=True,
                ).reshape(draws, m, K, K),
                1,
                0,
            )
        P = self._gap_products(steps, gap_a, gap_b, self.levels[p])
        rows = self.gap_row[g]
        kind = pdata.kind[rows]
        obs = pdata.obs[rows].astype(float)[:, None, None, :]
        M = P * obs
        timed = np.flatnonzero(kind != _PANEL)
        if timed.size:
            Q = np.zeros((timed.size, draws, K, K))
            Q[:, :, self.frm, self.to] = np.moveaxis(
                rate[:, 2 * m :][:, timed], 1, 0
            )
            en = kind[timed] == _ENTRY
            M[timed[en]] = (P[timed[en]] @ Q[en]) * obs[timed[en]]
            ex = timed[~en]
            if ex.size:
                dH = np.moveaxis(H[:, gap_b[ex]] - H[:, gap_a[ex]], 1, 0)
                out = np.zeros((ex.size, draws, K))
                for h, a in enumerate(self.frm):
                    out[:, :, a] += dH[:, :, h]
                M[ex] = (
                    np.exp(-out)[..., None] * (Q[~en] + np.eye(K)) * obs[ex]
                )
        return M

    def unit_log_lik(self, models: list) -> npt.NDArray:
        """The log-likelihood of each distinct unit's visits (every unit
        here), whose sum, by :meth:`unit_counts`, is minus
        :meth:`neg_ll`."""
        out = np.zeros(int(self.first.sum()))
        for u, terms in self._terms(models):
            if terms is None:
                return np.full(out.size, -np.inf)
            out[u] += terms
        return out

    def unit_counts(self) -> npt.NDArray:
        return np.ones(int(self.first.sum()))


# ---------------------------------------------------------------------------
# The reset clock: integrals over the unseen entry times
# ---------------------------------------------------------------------------
class _Evaluator:
    """The hazards a likelihood asks for, recorded on a first pass (in
    the order asked, the values not yet known) and then evaluated a
    transition at a time and handed back in the same order: the calls of
    one pass do not depend on the values."""

    def __init__(self, frm: npt.NDArray, n_states: int) -> None:
        self.frm = frm
        self.out_of = [np.flatnonzero(frm == a) for a in range(n_states)]
        self.requests: list = []  # (what, key, pattern, array)
        self.values: list | None = None
        self.counter = 0
        #: The covariate pattern of the hazards asked for now (that of
        #: the gap being worked through).
        self.p = 0

    def _ask(self, what: str, key: int, d: npt.NDArray) -> npt.NDArray:
        if self.values is None:
            self.requests.append((what, key, self.p, d))
            return np.zeros(d.shape)
        v = self.values[self.counter]
        self.counter += 1
        return v

    def Hout(self, a: int, d: npt.NDArray) -> npt.NDArray:
        """The cumulative hazard of leaving ``a`` after ``d`` in it."""
        if self.out_of[a].size == 0:
            return np.zeros(np.shape(d))
        return self._ask("H", a, np.asarray(d, dtype=float))

    def rate(self, h: int, d: npt.NDArray) -> npt.NDArray:
        """The hazard of the transition ``h`` after ``d`` in its state."""
        return self._ask("h", h, np.asarray(d, dtype=float))

    def _layout(self) -> None:
        """Once: every transition's requested times (by pattern) as its
        distinct times and, for each time asked for, which of them it
        is; and where each request's values sit among those asked for.
        The same times in a state recur gap after gap and unit after
        unit (the nodes of visits a fixed time apart), so the distinct
        ones are a small share of those asked for, and a hazard is
        worked out once at each."""
        parts: dict = {}
        where: list = []  # per request: [(kind, h, p, start, stop), ...]
        size: dict = {}
        shapes = []
        for what, key, p, d in self.requests:
            flat = d.ravel()
            hs = self.out_of[key].tolist() if what == "H" else [key]
            spots = []
            for h in hs:
                at = size.get((what, h, p), 0)
                parts.setdefault((what, h, p), []).append(flat)
                size[(what, h, p)] = at + flat.size
                spots.append((what, h, p, at, at + flat.size))
            where.append(spots)
            shapes.append(d.shape)
        # (the times asked for are held as the distinct ones from here)
        self.requests = [(w, k, p, None) for w, k, p, _ in self.requests]
        self._distinct = {}
        self._which = {}
        # The cumulative hazards out of one state are asked for at the
        # same times for each of its transitions: found once for all.
        same: dict = {}
        for k in list(parts):
            v = parts.pop(k)
            # (the very arrays: a state's transitions were each given
            # the same ones above; not their bases, which two different
            # requests could share)
            asked = tuple(id(a) for a in v)
            if asked not in same:
                times, which = np.unique(
                    np.concatenate(v), return_inverse=True
                )
                small = times.size <= np.iinfo(np.int32).max
                which = np.ravel(which).astype(np.int32 if small else np.intp)
                # (v is kept, so that no other array can take its ids)
                same[asked] = (times, which, v)
            self._distinct[k], self._which[k] = same[asked][:2]
        self._where = where
        self._shapes = shapes

    def evaluate(self, models: list, hazard: Any, batched: Any = None) -> None:
        """Every request's value at ``models``; ``hazard(model, t, rate,
        p)``, ``p`` the covariate pattern, or ``batched(model, t, p,
        rate)``, ``p`` an array (one per time): one call per transition
        over every pattern. Each is called at the distinct times only."""
        if not hasattr(self, "_where"):
            self._layout()
        if batched is None:
            got = {
                (what, h, p): np.ravel(hazard(models[h], t, what == "h", p))
                for (what, h, p), t in self._distinct.items()
            }
        else:
            got = {}
            groups: dict = {}
            for key in self._distinct:
                groups.setdefault(key[:2], []).append(key)
            for (what, h), keys in groups.items():
                ts = [self._distinct[k] for k in keys]
                pats = [
                    np.full(t.size, k[2], dtype=np.intp)
                    for k, t in zip(keys, ts)
                ]
                v = np.ravel(
                    batched(
                        models[h],
                        np.concatenate(ts),
                        np.concatenate(pats),
                        what == "h",
                    )
                )
                at = 0
                for k, t in zip(keys, ts):
                    got[k] = v[at : at + t.size]
                    at += t.size
        values = []
        for shape, spots in zip(self._shapes, self._where):
            what, h, p, lo, hi = spots[0]
            v = got[(what, h, p)][self._which[(what, h, p)][lo:hi]]
            for what, h, p, lo, hi in spots[1:]:
                v = v + got[(what, h, p)][self._which[(what, h, p)][lo:hi]]
            values.append(v.reshape(shape))
        self.values = values
        self.counter = 0


class _Direct:
    """The hazards a likelihood asks for, worked out as they are asked
    for: for a likelihood evaluated once (the truncation audit), where
    recording every request to find the distinct times would hold them
    all at once for no saving."""

    def __init__(
        self, frm: npt.NDArray, n_states: int, models: list, hazard: Any
    ) -> None:
        self.out_of = [np.flatnonzero(frm == a) for a in range(n_states)]
        self.models = models
        self.hazard = hazard
        #: (not None: values are known as they are asked for)
        self.values = ()
        self.p = 0

    def Hout(self, a: int, d: npt.NDArray) -> npt.NDArray:
        """The cumulative hazard of leaving ``a`` after ``d`` in it."""
        d = np.asarray(d, dtype=float)
        out = np.zeros(d.shape)
        for h in self.out_of[a]:
            out = out + self.hazard(self.models[h], d, False, self.p)
        return out

    def rate(self, h: int, d: npt.NDArray) -> npt.NDArray:
        """The hazard of the transition ``h`` after ``d`` in its state."""
        d = np.asarray(d, dtype=float)
        return self.hazard(self.models[h], d, True, self.p)


def _merged(parts: list) -> list:
    """The parts of a state with the same entry times (``anchor`` and
    ``off``) as one, their weights added: every route into a state in a
    gap enters it at the same nodes."""
    out: list = []
    for anchor, off, w in parts:
        for k, (an, of, wk) in enumerate(out):
            if (
                an == anchor
                and of.shape == off.shape
                and np.array_equal(of, off)
            ):
                out[k] = (an, of, wk + w)
                break
        else:
            out.append((anchor, off, w))
    return out


class ResetPanelLikelihood:
    """The negative log-likelihood of panel data on the reset clock, each
    unit entering its first state at its first visit. In a model with a
    way back to a state (cycles) the paths between two visits are those
    of at most ``max_moves`` moves; :meth:`omitted` gives what that
    leaves out. ``hazard(model, t, rate, p)`` is a transition's
    cumulative hazard (its hazard with ``rate``) after ``t`` in its state
    for the covariate pattern ``p``; ``pattern`` (one per row, default
    all 0) is the pattern of the gap that starts at each row, which
    holds over that gap."""

    def __init__(
        self,
        pdata: Any,
        hazard: Any,
        pattern: npt.NDArray | None = None,
        batched: Any = None,
        max_moves: int = 3,
    ) -> None:
        tm = pdata.tm
        self.pdata = pdata
        self.hazard = hazard
        #: ``batched(model, t, p, rate)``: a transition's hazards for the
        #: patterns ``p`` (one per time) in one call, where given.
        self.batched = batched
        self.pattern = (
            np.zeros(pdata.x.size, dtype=np.intp)
            if pattern is None
            else np.asarray(pattern, dtype=np.intp)
        )
        self.frm, self.to = tm.from_index(), tm.to_index()
        self.K = tm.n_states
        #: Whether a state can be come back to: the moves between two
        #: visits are then counted only up to ``max_moves``.
        self.cyclic = has_cycle(tm)
        self.max_moves = int(max_moves)
        self.paths = (
            bounded_paths(tm, self.max_moves) if self.cyclic else all_paths(tm)
        )
        self.index = {
            (int(a), int(b)): h
            for h, (a, b) in enumerate(zip(self.frm, self.to))
        }
        absorbing = np.zeros(self.K, dtype=bool)
        absorbing[[tm.index(s) for s in tm.absorbing]] = True
        self.absorbing = absorbing
        unit = pdata.unit
        first = np.r_[True, unit[1:] != unit[:-1]]
        starts = np.flatnonzero(first)
        self.units = list(zip(starts.tolist(), np.r_[starts[1:], unit.size]))
        #: The units with histories of their own, each with the number
        #: of units that share it (the same visits, what was seen at
        #: them and the same covariate patterns): their likelihoods are
        #: equal, so one is worked out for all of them.
        seen: dict = {}
        for lo, hi in self.units:
            key = (
                pdata.x[lo:hi].tobytes(),
                np.ascontiguousarray(pdata.obs[lo:hi]).tobytes(),
                np.ascontiguousarray(pdata.kind[lo:hi]).tobytes(),
                self.pattern[lo:hi].tobytes(),
            )
            seen.setdefault(key, (lo, hi, []))[2].append(lo)
        #: ``(lo, hi, starts)``: the first unit's rows, and the first row
        #: of every unit with its history (itself included).
        self.histories = list(seen.values())

    # Times are carried as distances, so that a node next to an end of
    # its gap keeps its distance from it (a node can be within 1e-18 of
    # the end, closer than a time can be told from it).
    def _path(
        self,
        ev: _Evaluator | _Direct,
        path: tuple,
        dE: npt.NDArray,
        dU: npt.NDArray,
    ) -> npt.NDArray:
        """The density of following ``path`` from its first state, in it
        for ``dE`` at the start ``lo`` of the gap, to entering its last
        state ``dU`` after ``lo`` (the states between entered in that
        time)."""
        a, c = path[0], path[1]
        h = self.index[(a, c)]
        if len(path) == 2:
            stay = ev.Hout(a, dU + dE) - ev.Hout(a, dE)
            return np.exp(-stay) * ev.rate(h, dU + dE)
        dv = dU[..., None] * _FI
        rest_gap = dU[..., None] * _FRI
        wV = dU[..., None] * _WI
        dE_ = dE[..., None]
        stay = ev.Hout(a, dv + dE_) - ev.Hout(a, dE_)
        first = np.exp(-stay) * ev.rate(h, dv + dE_)
        # (the rest of the path starts afresh in its first state, so it
        # does not depend on dE: ``dU`` has one row, broadcast over dE)
        rest = self._path(ev, path[1:], np.zeros(rest_gap.shape), rest_gap)
        return np.sum(wV * first * rest, axis=-1)

    def _first_move(
        self,
        ev: _Evaluator | _Direct,
        parts: list,
        a: int,
        h: int,
        t_prev: float,
        dU: npt.NDArray,
        inner: bool,
    ) -> Any:
        """The density of the gap's first move, by the transition ``h``
        out of ``a``, at the times ``dU`` after the gap's start (or, with
        ``inner``, at the inner nodes of each), summed over every entry
        time into ``a`` the unit is carried on (with its weight): every
        path out of ``a`` through the same first move shares it."""
        at = dU[:, None] * _FI if inner else dU
        out: Any = 0.0
        for anchor, off, w in parts:
            dE = ((t_prev - anchor) + off).reshape((-1,) + (1,) * at.ndim)
            H0 = ev.Hout(a, dE)
            g = np.exp(-(ev.Hout(a, at[None] + dE) - H0))
            g = g * ev.rate(h, at[None] + dE)
            out = out + np.tensordot(w, g, axes=1)
        return out

    def _cyclic_stays(
        self,
        ev: _Evaluator | _Direct,
        dist: dict,
        t_prev: float,
        t: float,
        kind: int,
        allowed: list,
        put: Any,
    ) -> Any:
        """The gap's stays (and its exactly seen moves): each part kept in
        its state with the chance of no move, put by ``put``; returns the
        chance of no move (the absorbing states' weight included)."""
        span = t - t_prev
        kept: Any = 0.0
        for a, parts in dist.items():
            for anchor, off, w in parts:
                if self.absorbing[a]:
                    kept = kept + np.sum(w)
                    if a in allowed and kind != _ENTRY:
                        put(a, (anchor, off, w))
                    continue
                dE = (t_prev - anchor) + off
                stay = np.exp(-(ev.Hout(a, dE + span) - ev.Hout(a, dE)))
                kept = kept + w @ stay
                if a in allowed and kind != _ENTRY:
                    put(a, (anchor, off, w * stay))
                if kind != _EXACT:
                    continue
                for b in allowed:
                    h = self.index.get((a, b))
                    if h is None or b == a:
                        continue
                    dens = stay * ev.rate(h, dE + span)
                    put(b, (t, np.zeros(1), np.array([w @ dens])))
        return kept

    def _cyclic_gap(
        self,
        ev: _Evaluator | _Direct,
        dist: dict,
        t_prev: float,
        t: float,
        kind: int,
        allowed: list,
        audit: bool,
    ) -> tuple:
        """One gap of a model with cycles: ``(new, kept)``, the unit's
        parts after it (as in :meth:`_unit`) and, with ``audit``, the
        chance of at most ``max_moves`` moves in it whatever the state
        at its end."""
        span = t - t_prev
        new: dict = {}

        def put(b: int, part: tuple) -> None:
            new.setdefault(b, []).append(part)

        kept = self._cyclic_stays(ev, dist, t_prev, t, kind, allowed, put)
        rests: dict = {}
        firsts: dict = {}

        def entering(dU: npt.NDArray, a: int, b: int) -> Any:
            """The density of entering ``b`` at ``dU`` from ``a``, by
            every counted path (each first move and each path's rest
            worked out once in the gap)."""
            total: Any = 0.0
            rest_gap = dU[:, None] * _FRI
            wV = dU[:, None] * _WI
            for path in self.paths.get((a, b), []):
                h = self.index[(path[0], path[1])]
                inner = len(path) > 2
                key = (a, h, inner, dU.size)
                if key not in firsts:
                    firsts[key] = self._first_move(
                        ev, dist[a], a, h, t_prev, dU, inner
                    )
                if not inner:
                    total = total + firsts[key]
                    continue
                rkey = (path[1:], dU.size)
                if rkey not in rests:
                    rests[rkey] = self._path(
                        ev, path[1:], np.zeros(rest_gap.shape), rest_gap
                    )
                total = total + np.sum(wV * firsts[key] * rests[rkey], -1)
            return total

        moving = [a for a in dist if not self.absorbing[a]]
        dU = span * _F
        for a in moving:
            for b in range(self.K):
                if (a, b) not in self.paths:
                    continue
                into = b in allowed and kind == _PANEL
                if not (into or audit):
                    continue
                weights = entering(dU, a, b) * (span * _W)
                if self.absorbing[b]:
                    mass = np.array([np.sum(weights)])
                    kept = kept + mass[0]
                    if into:
                        put(b, (t, np.zeros(1), mass))
                else:
                    surv = np.exp(-ev.Hout(b, span * _FR))
                    kept = kept + weights @ surv
                    if into:
                        put(b, (t, span * _FR, weights * surv))
        if kind == _ENTRY:
            at = np.full(1, span)
            for a in moving:
                for b in allowed:
                    if (a, b) in self.paths and b != a:
                        dens = np.ravel(entering(at, a, b))
                        put(b, (t, np.zeros(1), dens))
        new = {b: _merged(ps) for b, ps in new.items()}
        return new, kept

    def _unit(
        self,
        ev: _Evaluator | _Direct,
        lo: int,
        hi: int,
        audit: list | None = None,
    ) -> float:
        """The log-likelihood of one unit's visits. Its state is a dict
        ``{state: [(anchor, off, w), ...]}``: entry times ``anchor -
        off`` with weights ``w``. With ``audit`` (a list), each gap's
        chance of more moves than are counted is appended to it, as
        ``(row, omitted)``."""
        pdata = self.pdata
        x, obs, kind = pdata.x, pdata.obs, pdata.kind
        s0 = int(np.flatnonzero(obs[lo])[0])
        dist: dict = {s0: [(float(x[lo]), np.zeros(1), np.ones(1))]}
        logl = 0.0
        t_prev = float(x[lo])
        for r in range(lo + 1, hi):
            t = float(x[r])
            span = t - t_prev
            allowed = np.flatnonzero(obs[r]).tolist()
            new: dict = {}
            # (the covariates of the row starting the gap hold over it)
            ev.p = int(self.pattern[r - 1])

            def put(b: int, part: tuple) -> None:
                new.setdefault(b, []).append(part)

            if self.cyclic:
                new, kept = self._cyclic_gap(
                    ev, dist, t_prev, t, kind[r], allowed, audit is not None
                )
                if audit is not None and ev.values is not None:
                    audit.append((r, 1.0 - float(kept)))
            for a, parts in dist.items() if not self.cyclic else ():
                for anchor, off, w in parts:
                    if self.absorbing[a]:
                        if a in allowed and kind[r] != _ENTRY:
                            put(a, (anchor, off, w))
                        continue
                    dE = (t_prev - anchor) + off  # in a at t_prev
                    stay = np.exp(-(ev.Hout(a, dE + span) - ev.Hout(a, dE)))
                    if a in allowed and kind[r] != _ENTRY:
                        put(a, (anchor, off, w * stay))
                    for b in allowed:
                        if b == a and (
                            kind[r] == _EXACT or (a, a) not in self.paths
                        ):
                            # (staying is above; with cycles, a way out
                            # and back is a new entry, below)
                            continue
                        if kind[r] == _EXACT:
                            h = self.index.get((a, b))
                            if h is None:
                                continue
                            dens = stay * ev.rate(h, dE + span)
                            put(b, (t, np.zeros(1), np.array([w @ dens])))
                            continue
                        paths = self.paths.get((a, b), [])
                        if not paths:
                            continue
                        if kind[r] == _ENTRY:
                            dU = np.full((1, 1), span)
                            dens = sum(
                                self._path(ev, p, dE[:, None], dU)
                                for p in paths
                            )
                            put(b, (t, np.zeros(1), np.ravel(w @ dens)))
                            continue
                        dU = (span * _F)[None, :]
                        dens = sum(
                            self._path(ev, p, dE[:, None], dU) for p in paths
                        )
                        weights = (w @ dens) * (span * _W)
                        if self.absorbing[b]:
                            put(b, (t, np.zeros(1), np.array([weights.sum()])))
                        else:
                            surv = np.exp(-ev.Hout(b, span * _FR))
                            put(b, (t, span * _FR, weights * surv))
            total = sum(float(np.sum(p[2])) for ps in new.values() for p in ps)
            if ev.values is not None:
                if not (total > 0 and np.isfinite(total)):
                    return -np.inf
                logl += np.log(total)
                new = {
                    b: [(an, of, w / total) for an, of, w in ps]
                    for b, ps in new.items()
                }
            dist = new
            t_prev = t
        return logl

    def omitted(self, models: list) -> list:
        """``[(row, omitted), ...]``: for each gap between two visits (by
        the row ending it), the chance, given what was seen of the unit
        before the gap, that it made more moves in the gap than are
        counted (``max_moves``), at ``models``: what the truncation
        leaves out of the gap's factor at most. Empty for a model
        without cycles, whose paths are all counted."""
        if not self.cyclic:
            return []
        # (evaluated once: each hazard as it is asked for)
        ev = _Direct(self.frm, self.K, models, self.hazard)
        found: dict = {}
        with np.errstate(all="ignore"):
            for lo, hi, starts in self.histories:
                gaps: list = []
                self._unit(ev, lo, hi, gaps)
                # (the same for every unit with this history, row for row)
                for start in starts:
                    for row, left_out in gaps:
                        found[start + row - lo] = left_out
        return sorted(found.items())

    def _terms(self, models: list) -> Any:
        """Each distinct history's log-likelihood."""
        ev = getattr(self, "_ev", None)
        if ev is None:
            # (the hazards asked for do not depend on the parameters:
            # recorded once)
            ev = _Evaluator(self.frm, self.K)
            for lo, hi, _ in self.histories:
                self._unit(ev, lo, hi)
            self._ev = ev
        with np.errstate(all="ignore"):
            ev.evaluate(models, self.hazard, self.batched)
            for lo, hi, _ in self.histories:
                yield self._unit(ev, lo, hi)

    def neg_ll(self, models: list) -> float:
        total = 0.0
        for (_, _, starts), value in zip(self.histories, self._terms(models)):
            if not np.isfinite(value):
                return np.inf
            total += len(starts) * value
        return -total

    def unit_log_lik(self, models: list) -> npt.NDArray:
        """The log-likelihood of each distinct history (the units with the
        same visits share one), whose sum, by :meth:`unit_counts`, is
        minus :meth:`neg_ll`."""
        return np.array([float(v) for v in self._terms(models)])

    def unit_counts(self) -> npt.NDArray:
        """How many units have each distinct history."""
        return np.array([len(starts) for _, _, starts in self.histories])
