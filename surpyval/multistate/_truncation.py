r"""Right truncation in the parametric multi-state models: units seen
only because they reached a state by a cut-off.

A unit is in the data only if it reached the state ``reached`` by its
cut-off :math:`\tau` (a register of deaths, say, or of units that failed
by a date). Its likelihood is then the likelihood of its history given
that it got there in time,

.. math::
    \frac{L(\text{history})}{P(\text{reach } r \text{ by } \tau \mid
    \text{in } g_0 \text{ at } t_0)},

:math:`g_0` and :math:`t_0` the state and time of its first spell (its
entry: ``tl``, or the start of the clock). The denominator is the chance
of entering :math:`r` by :math:`\tau`, the first passage: the occupation
probability of :math:`r` at :math:`\tau` from :math:`g_0` at :math:`t_0`
in the model with every transition out of :math:`r` removed (so a unit
that has reached it stays). On the forward clock it is an element of the
product integral :math:`P(t_0, \tau)` of that model, on a grid planned
at the starting values and again at the estimate (as the panel models
do). With two states (one transition into an absorbing :math:`r`) it is
:math:`1 - S(\tau) / S(t_0)`, the univariate right-truncated (and left
truncated) likelihood's denominator.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

from surpyval.multistate import _forward
from surpyval.multistate._data import SpellData
from surpyval.multistate._hazards import TransitionHazards
from surpyval.multistate._jumps import BEFORE_ZERO, Jumps

#: The accuracy of each row of the first-passage probabilities.
TOL = 1e-10


def check(data: SpellData, Z: npt.NDArray | None, clock: str) -> None:
    """Refuse what the truncation cannot take: the reset clock, and a
    unit whose covariates differ between its rows; and a unit whose
    history did not reach the state by its cut-off."""
    if data.tr is None:
        return
    tm = data.tm
    assert data.reached is not None
    name = tm.states[int(data.reached)]
    if clock == "reset":
        raise ValueError(
            "Right truncation (tr) is taken on the forward clock only: on "
            "the reset clock the chance of reaching "
            f"{name!r} by the cut-off needs the renewal equations solved "
            "within the likelihood, which is not offered. Use "
            "clock='forward', or leave the truncation out (and say that "
            "the fit ignores it)."
        )
    for u in np.unique(data.cluster[np.isfinite(data.tr)]).tolist():
        rows = np.flatnonzero(data.cluster == u)
        tau = data.tr[rows]
        if np.any(tau != tau[0]):
            raise ValueError(
                f"The rows of unit {u} have different cut-offs tr "
                f"({tau.min():g} to {tau.max():g}): a unit is truncated "
                "once, so give its cut-off on each of its rows."
            )
        if Z is not None and Z.shape[1] and np.any(Z[rows] != Z[rows[0]]):
            raise ValueError(
                f"Unit {u} is right truncated and its covariates differ "
                "between its rows: the chance of reaching "
                f"{name!r} by its cut-off is taken with its covariates "
                "fixed. Give the unit one row of covariates."
            )
        got = np.any(
            ((data.h[rows] == data.reached) & (data.x[rows] <= tau[0]))
            | (
                (data.g[rows] == data.reached)
                & (np.where(np.isfinite(data.tl[rows]), data.tl[rows], 0.0)
                   <= tau[0])
            )
        )  # fmt: skip
        if not got:
            raise ValueError(
                f"Unit {u} is right truncated at {tau[0]:g} (seen only "
                f"because it reached {name!r} by then), but its spells do "
                "not reach that state by then: correct its cut-off or "
                "its spells, or the state given in reached. (A unit "
                "still in its state when last seen, at x, is read as a "
                f"move into {name!r} in (x, tr], where that is the only "
                "way there; a unit that may have been in another state on "
                "the way is not taken: give its moves.)"
            )


class FirstPassage:
    """The truncation term of the log-likelihood: the sum over truncated
    units of ``n log P(reach by tau | first spell)``, on the forward
    clock."""

    def __init__(
        self,
        data: SpellData,
        hazard: Any,
        lows: list,
        scale: float,
        Z: npt.NDArray | None = None,
    ) -> None:
        tm = data.tm
        r = int(data.reached)  # type: ignore[arg-type]
        frm, to = tm.from_index(), tm.to_index()
        self.keep = np.flatnonzero(frm != r)
        names = tm.transition_names()
        self.names = [names[h] for h in self.keep]
        self.frm, self.to = frm[self.keep], to[self.keep]
        self.k = tm.n_states
        self.r = r
        self.hazard = hazard
        self.scale = scale
        self.breaks = [float(v) for v in lows if np.isfinite(v)]
        # Each truncated unit: its first spell's state, entry and row, its
        # cut-off and count; grouped by (entry, covariate row).
        groups: dict = {}
        tau = data.tr
        assert tau is not None
        for u in np.unique(data.cluster[np.isfinite(tau)]).tolist():
            rows = np.flatnonzero(data.cluster == u)
            order = np.argsort(data.tl[rows], kind="stable")
            first = int(rows[order[0]])
            g0 = int(data.g[first])
            if g0 == r:
                continue  # already there at entry: the chance is 1
            # (a unit with no entry time was there before any move)
            t0 = float(data.tl[first])
            t0 = t0 if np.isfinite(t0) else BEFORE_ZERO
            z = () if Z is None else tuple(np.ravel(Z[first]).tolist())
            entry = groups.setdefault((t0, z), (first, []))
            entry[1].append((g0, float(tau[first]), float(data.n[first])))
        # (one product integral for the units of one entry time and one
        # row of covariates, at all their cut-offs; ``row`` a row of
        # theirs, whose covariates the hazards take)
        self.groups = [
            (t0, row, np.array([g for g, _, _ in v]),
             np.array([t for _, t, _ in v]), np.array([n for _, _, n in v]))
            for (t0, _), (row, v) in groups.items()
        ]  # fmt: skip
        self.plans: list = []

    def _cumhaz(self, models: list, row: int) -> Any:
        kept = [models[h] for h in self.keep]

        jumps = Jumps.of(kept, self.frm, self.to, self.k)

        def H(t: npt.NDArray, rate: bool) -> npt.NDArray:
            t = np.asarray(t, dtype=float).ravel()
            rows = np.full(t.size, row, dtype=np.intp)
            out = np.empty((t.size, len(kept)))
            with np.errstate(all="ignore"):
                for j, m in enumerate(kept):
                    if jumps is not None and j in jumps.pure:
                        out[:, j] = 0.0
                    else:
                        out[:, j] = np.ravel(self.hazard(m, t, rows, rate))
            return out

        return TransitionHazards(
            H, kept, self.names, fitting=True, jumps=jumps
        )

    def _from(self, t0: float, models: list) -> float:
        """The start of the chance for units entered at ``t0``: 0 for a
        unit without an entry, unless a transition has a mass there."""
        if t0 != BEFORE_ZERO:
            return t0
        kept = [models[h] for h in self.keep]
        jumps = Jumps.of(kept, self.frm, self.to, self.k)
        return t0 if jumps is not None and jumps.at_zero() else 0.0

    def plan(self, models: list) -> list:
        """Plan every group's grid at ``models``; the nodes, to compare
        with the next plan's."""
        self.plans = [
            _forward.plan(
                self._cumhaz(models, row),
                self._from(t0, models),
                np.unique(taus),
                self.scale,
                self.frm,
                self.to,
                self.k,
                tol=TOL,
                breaks=self.breaks,
            )
            for t0, row, _, taus, _ in self.groups
        ]
        return [p.nodes for p in self.plans]

    def log_chances(self, models: list) -> npt.NDArray:
        """``log P(reach by tau)`` of every truncated unit not already
        there at entry, in the order of the groups."""
        out = []
        for (t0, row, g0, taus, _), grid in zip(self.groups, self.plans):
            uniq, inverse = np.unique(taus, return_inverse=True)
            P = _forward.evaluate(
                self._cumhaz(models, row), grid, self.frm, self.to, self.k
            )
            p = P[np.ravel(inverse), g0, self.r]
            with np.errstate(divide="ignore"):
                out.append(np.log(np.where(p > 0, p, 0.0)))
        return np.concatenate(out) if out else np.zeros(0)

    def term_and_gradient(
        self, models: list, moved: list
    ) -> tuple[float, npt.NDArray]:
        """:meth:`term` and its derivative in each of the search values:
        ``moved`` has, for each value, ``(h, up, down, width)``, transition
        ``h``'s model with that value a step up and a step down and the
        width between them. The probabilities' derivative is taken in one
        backward pass over each grid (``_gradient``), the hazards' own by
        differences."""
        from surpyval.multistate._gradient import evaluate_and_back

        total = 0.0
        # every group's points and derivatives, by whether of the hazard
        # or the cumulative hazard: the hazards' own derivatives are then
        # taken in one call each (a model's function costs much the same
        # for one time as for thousands)
        kept: dict = {False: [], True: []}
        column = {int(h): j for j, h in enumerate(self.keep)}
        for (t0, row, g0, taus, n), grid in zip(self.groups, self.plans):
            uniq, inverse = np.unique(taus, return_inverse=True)
            inverse = np.ravel(inverse)
            logp = np.empty(taus.size)

            def seed(P: npt.NDArray) -> npt.NDArray:
                p = P[inverse, g0, self.r]
                with np.errstate(divide="ignore", invalid="ignore"):
                    logp[:] = np.log(np.where(p > 0, p, 0.0))
                    share = np.where(p > 0, n / p, 0.0)
                bar = np.zeros_like(P)
                at = (inverse, g0, np.full(g0.size, self.r))
                np.add.at(bar, at, share)
                return bar

            _, found = evaluate_and_back(
                self._cumhaz(models, row),
                grid,
                self.frm,
                self.to,
                self.k,
                seed,
            )
            total += float(np.sum(n * logp))
            for t, rate, bar in found:
                kept[rate].append((t, np.full(t.size, row, np.intp), bar))
        grad = np.zeros(len(moved))
        for rate, pieces in kept.items():
            if not pieces:
                continue
            t = np.concatenate([p[0] for p in pieces])
            rows = np.concatenate([p[1] for p in pieces])
            bar = np.concatenate([p[2] for p in pieces])
            for i, (h, up, down, width) in enumerate(moved):
                j = column.get(h)
                if j is None:
                    continue
                used = bar[:, j] != 0
                if not used.any():
                    continue
                with np.errstate(all="ignore"):
                    high = self.hazard(up, t[used], rows[used], rate)
                    low = self.hazard(down, t[used], rows[used], rate)
                slope = (np.ravel(high) - np.ravel(low)) / width
                grad[i] += float(bar[used, j] @ slope)
        return total, grad

    def term(self, models: list) -> float:
        """``sum n log P``: added to the negative log-likelihood."""
        if not self.groups:
            return 0.0
        if not self.plans:
            self.plan(models)
        logp = self.log_chances(models)
        if not np.all(np.isfinite(logp)):
            return np.inf
        n = np.concatenate([n for *_, n in self.groups])
        return float(np.sum(n * logp))


class TruncatedLikelihood:
    """The likelihood of right-truncated spells: that of the spells
    (``base``, an ``IntervalLikelihood``, which also takes moves of
    unknown time) divided by each truncated unit's chance of reaching the
    state by its cut-off."""

    def __init__(self, base: Any, passage: FirstPassage) -> None:
        self.base = base
        self.passage = passage

    def plan(self, models: list) -> list:
        return self.passage.plan(models)

    def neg_ll(self, models: list) -> float:
        value = self.base.neg_ll(models)
        if not np.isfinite(value):
            return np.inf
        return float(value + self.passage.term(models))

    def gradient(self, pack: Any, theta: npt.NDArray) -> npt.NDArray:
        """The derivative of :meth:`neg_ll` in the search values ``theta``
        of ``pack`` (a ``_joint.Packer``): the spells' own part by central
        differences (it needs no grid), the truncation's by the adjoint of
        its product integrals."""
        models = pack.rebuild(pack.from_search(theta))
        if not self.passage.plans:
            self.passage.plan(models)
        sizes = np.cumsum([0, *pack.sizes])
        free = np.flatnonzero(pack.free)
        moved, base = [], np.empty(theta.size)
        for i, place in enumerate(free):
            h = int(np.searchsorted(sizes, place, side="right")) - 1
            step = 6e-6 * max(1.0, abs(theta[i]))
            sides = []
            for sign in (1.0, -1.0):
                at = theta.copy()
                at[i] += sign * step
                sides.append(pack.rebuild(pack.from_search(at)))
            up, down = sides
            base[i] = (self.base.neg_ll(up) - self.base.neg_ll(down)) / (
                2.0 * step
            )
            moved.append((h, up[h], down[h], 2.0 * step))
        _, grad = self.passage.term_and_gradient(models, moved)
        return base + grad


#: A transition whose hazard, at the estimate, expects fewer than this
#: share of the moves seen in it has run to its lower boundary (0): the
#: truncated units carry little information on its level.
BOUNDARY_SHARE = 1e-3
#: The moves seen in one group of covariates for it to be asked alone (or,
#: where none were, the units in it)
BOUNDARY_SEEN = 2


def check_events(data: SpellData) -> None:
    """Refuse a transition with no moves in right-truncated data, with
    the reason: where every unit is seen only because it reached the
    state, a move that leads away from it before then cannot be seen at
    all, so its hazard is not in the data; and leaving the transition
    out would set it to 0 in each unit's chance of reaching the state."""
    tm = data.tm
    frm, to = tm.from_index(), tm.to_index()
    name = tm.states[int(data.reached)]  # type: ignore[arg-type]
    none = [
        tm.transitions[h]
        for h in range(tm.n_transitions)
        if not np.any((data.g == frm[h]) & (data.h == to[h]))
    ]
    if none:
        raise ValueError(
            f"The transitions {none!r} have no moves in the data. The units "
            f"are seen only because they reached {name!r} by their "
            "cut-offs, so a move that would have kept a unit from getting "
            "there in time may not show in the data at all, by design; its "
            "hazard still lowers each unit's chance of being seen, so it "
            "cannot be left out (that would take it as 0). Add units that "
            "were not truncated (tr = inf) and were followed in its 'from' "
            "state, which show such moves."
        )


def flag_boundary(
    joint: Any,
    data: SpellData,
    hazard: Any,
    lows: list,
    neg_ll: Any = None,
    Z: Any = None,
) -> Any:
    """The joint fit, with each transition whose hazard has run to 0
    under the truncation flagged: a warning that there is no finite
    maximum, ``maximum = "no finite maximum"`` and ``nan`` for its
    parameters' variances and covariances. Such a hazard expects (at the
    estimate) under ``BOUNDARY_SHARE`` of the moves seen in it, which no
    fit without truncation can do; with truncation the units seen carry
    little information on its level (only through the timing of their
    moves), as dividing by the chance of being seen cancels it. The other
    transitions' covariance is the inverse of the Hessian of the
    negative log-likelihood in their parameters alone, with the flagged
    hazards held at their (boundary) estimates: conditional on them, as
    the full inverse would carry the boundary's meaningless curvature
    into the others' standard errors.

    With covariates ``Z`` the same is asked of the units of each distinct
    row of them as well: the hazard can run to 0 for one group only, its
    coefficients growing to hold the others where they are, while the
    moves expected over all of them stay near those seen. A group is asked
    where ``BOUNDARY_SEEN`` or more of its moves were seen: a single unit
    (a continuous covariate's row) says nothing by expecting few. A group
    of two units or more in which the move was never seen, though it was
    elsewhere, is set against the moves it would have at the average rate:
    one that expects under that share of them has its coefficients running
    off."""
    from dataclasses import replace

    from surpyval.utils.no_maximum import warn_no_maximum

    tm = data.tm
    frm, to = tm.from_index(), tm.to_index()
    flagged = []
    for h, m in enumerate(joint.models):
        rows = np.flatnonzero(data.g == frm[h])
        if not np.any(data.h[rows] == to[h]):
            continue
        low = lows[h]
        a = np.where(np.isfinite(data.tl[rows]), data.tl[rows], 0.0)
        a = np.maximum(a, low) if np.isfinite(low) else a
        with np.errstate(all="ignore"):
            Hb = np.ravel(hazard(m, data.x[rows], rows, False))
            Ha = np.ravel(hazard(m, a, rows, False))
        each = data.n[rows] * (Hb - Ha)
        moved = np.where(data.h[rows] == to[h], data.n[rows], 0)
        # every unit, then those of each row of covariates
        groups = [(None, np.ones(rows.size, dtype=bool))]
        if Z is not None and np.ndim(Z) == 2 and np.shape(Z)[1]:
            here = np.asarray(Z, dtype=float)[rows]
            levels, level = np.unique(here, axis=0, return_inverse=True)
            if levels.shape[0] > 1:
                groups += [
                    (levels[v], np.ravel(level) == v)
                    for v in range(levels.shape[0])
                ]
        for covariates, group in groups:
            seen = float(np.sum(moved[group]))
            expected = float(np.sum(each[group]))
            # the moves the group is measured against
            reference = seen
            if covariates is not None and seen == 0:
                if np.unique(data.cluster[rows[group]]).size < BOUNDARY_SEEN:
                    continue
                size = np.sum(data.n[rows[group]]) / np.sum(data.n[rows])
                reference = float(np.sum(moved) * size)
            elif covariates is not None and seen < BOUNDARY_SEEN:
                continue
            if expected < BOUNDARY_SHARE * reference:
                flagged.append((h, expected, seen, covariates))
                break
    if not flagged:
        return joint
    sizes = [len(m.covariance_names) for m in joint.models]
    edges = np.r_[0, np.cumsum(sizes)]
    boundary = np.zeros(int(edges[-1]), dtype=bool)
    for h, *_ in flagged:
        boundary[edges[h] : edges[h + 1]] = True
    cov = _conditional_cov(joint, boundary, neg_ll)
    names = ", ".join(
        f"{tm.transition_names()[h]} (expects {e:.2g} moves where {s:g} "
        "were seen"
        + (
            ""
            if z is None
            else " among the units with covariates "
            + ", ".join(f"{float(v):g}" for v in z)
        )
        + ")"
        for h, e, s, z in flagged
    )
    held = (
        "; the other transitions' standard errors are conditional on "
        "that hazard held at its estimate"
    )
    warn_no_maximum(
        f"under the right truncation the hazard of {names} runs to 0: "
        "every unit seen there was seen because it reached "
        f"{tm.states[int(data.reached or 0)]!r} in time, and dividing by "
        "that "
        "chance leaves the units little information on the hazard's "
        "level (only the timing of their moves)",
        "That transition's estimates, standard errors (nan) and bounds "
        "mean nothing" + held,
        "add units that were not truncated (tr = inf), which show how "
        "often the move happens, or fix that hazard from other data",
    )
    return replace(joint, cov=cov, maximum="no finite maximum")


def _conditional_cov(joint: Any, boundary: npt.NDArray, neg_ll: Any) -> Any:
    """The covariance of the parameters not in ``boundary``: the inverse
    of the numerical Hessian of ``neg_ll`` in them alone (on the joint
    fit's unconstrained scale, mapped back), the ``boundary`` ones held
    at their estimates; ``nan`` for every entry that involves a boundary
    parameter (all ``nan`` where the Hessian is not positive definite or
    cannot be taken, or without ``neg_ll``)."""
    from surpyval.multistate._joint import Packer
    from surpyval.utils.linalg import numerical_hessian

    n = boundary.size
    cov = np.full((n, n), np.nan)
    if neg_ll is None:
        return cov
    pack = Packer.of(joint.models)
    theta = pack.to_search(pack.est)
    free_idx = np.flatnonzero(pack.free)
    keep = ~boundary[free_idx]
    if not np.any(keep):
        return cov

    def f(sub: npt.NDArray) -> float:
        t = theta.copy()
        t[keep] = sub
        try:
            with np.errstate(all="ignore"):
                value = float(neg_ll(pack.rebuild(pack.from_search(t))))
        except (ValueError, FloatingPointError, ZeroDivisionError):
            # (a parameter that has run off: a step past the largest number)
            return np.nan
        # (nothing is known of the curvature there: a high value would have
        # the parameter known exactly, its standard error next to 0 and the
        # others' too small)
        return value if np.isfinite(value) else np.nan

    sub = theta[keep]
    step = np.finfo(float).eps ** 0.25 * np.maximum(np.abs(sub), 1.0)
    H = numerical_hessian(f, sub, step)
    try:
        if not np.all(np.isfinite(H)):
            return cov
        if np.linalg.eigvalsh(0.5 * (H + H.T)).min() <= 0:
            return cov
        cov_t = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        return cov
    J = pack.jacobian(theta)[keep]
    idx = free_idx[keep]
    cov[np.ix_(idx, idx)] = J[:, None] * cov_t * J[None, :]
    return cov
