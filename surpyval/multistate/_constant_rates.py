r"""Constant intensities seen at visits: which data have no maximum, and
which fits are proven to have reached it.

**Moves only into states that are never left.** Where no state can be both
moved into and left (healthy to dead or withdrawn, say), a unit makes one
move at most, and what a gap between two visits says of it is a row of
:mod:`surpyval.utils.constant_rates_proof`: still there, gone by a known way
in the gap, or gone by it at a known time. Each state's ways out are
competing risks. So the likelihood splits, or is concave in the log
intensities with covariates, and the fit is proven (:func:`gap_of`); and it
is known of all such data whether they have a maximum
(:func:`has_maximum`). Not covered: a visit that saw one of several states;
a move in a gap across a time at which the intensities change (``pci``),
whose chance is a sum of concave-log terms and need not be one itself.

An intensity whose move was never seen is best at 0: no row's likelihood
rises with it, and that of every gap in its state falls. So with the same
intensities for every unit it is 0 at the maximum, which is proven with the
others.

**Visits at equal gaps.** Whatever the intensities, the chance of the states
seen at the ends of the gaps of one length and one row of covariates is that
of a Markov chain. No chain gives them a higher one than that whose moves
have the shares seen, :math:`\sum_{ab} n_{ab} \log(n_{ab} / n_a)` (Gibbs'
inequality). Added over the lengths this bounds the log-likelihood. A model
in which every move is allowed often reaches it with equal gaps
(:func:`observed_shares`), and is then proven at once: no value anywhere is
higher, and the fit is on a peak, as its log-likelihood curves down there.

**Two states, each left for the other, at equal gaps.** The likelihood is
concave in the two chances :math:`(p, q)` of being seen in the other state
at the end of a gap, and constant intensities give exactly the pairs with
:math:`p + q < 1` (:math:`1 - p - q = e^{-(\lambda + \mu) t}`). If units were
seen at the start of a gap in both states, its highest value over all pairs
is at the shares seen, and only there. So there is a maximum exactly where
those have a sum below 1. If not, any maximum inside :math:`p + q < 1`
would be a peak of a concave function elsewhere than its only one: the
likelihood keeps rising as both intensities run to infinity.

**No way back.** Where no state can be come back to, there is a maximum if
every state that is left was seen at some visit that is not a unit's first
(:func:`seen_later`). Let the intensities run off, :math:`\Lambda_r` without
end for a state :math:`r` among them, and let a unit be seen in :math:`r` at
the end of a gap :math:`t`. It entered :math:`r` at some time :math:`U` of the
gap, or was in it all along, and stayed. For every :math:`\epsilon` the chance
is at most :math:`e^{-\Lambda_r \epsilon}` and that of :math:`U` in the last
:math:`\epsilon` of the gap. :math:`U` is a sum of Exponentials, whose law
tends to one with no chance on any single time but 0 and infinity: so the
second is small with :math:`\epsilon`, whatever the intensities. The chance of
what was seen of the unit goes to 0, and nothing makes up for it, as no chance
is above 1. So the search is on a closed and bounded set of intensities. Where
a time is known exactly a density can grow with the intensities, and where
they change with time each period has its own: it is asked then that a unit was
seen in :math:`r` at both ends of a gap (that reaches into the period), whose
chance falls as an exponential of :math:`\Lambda_r`.

**A state seen at no visit but a unit's first, that is only left for states
that are never left, and that a unit must have gone through.** Whoever was in
the state :math:`r` had left it by the next visit. Let
:math:`p` be the last period (all the time there is, without ``pci``) that any
gap reaches at the end of which a unit was seen in, or may have been in, a
state that :math:`r` is left for, having been where :math:`r` can be reached
from. Let the intensities out of :math:`r` in the period :math:`p`, and no
others, grow by one factor :math:`c`.

- A gap that ends otherwise keeps its chance: a unit that was in :math:`r` in
  it would have ended in :math:`r`, or in a state that it is left for.
- One that ends so, before the period :math:`p`, keeps it too.
- One that ends so in :math:`p`: the ways that leave :math:`r` before
  :math:`p` keep their chance. Of the others, given the time at which the unit
  is in :math:`r` and in :math:`p`, the chance to have left it by the end of
  the gap for a state :math:`k` is the share of :math:`k` among the
  intensities out of it, which stays, times one less the exponential of minus
  the time left and those intensities, which rises with :math:`c`.

So no unit's likelihood falls. It rises for a gap that ends in :math:`p`, over
which the unit cannot have gone by any path past :math:`r`: if it has a chance
at all, then so has being in :math:`r` at some time in :math:`p` (who enters it
before can still be there, at finite intensities). So if there is such a gap,
no finite intensities out of :math:`r` are best. If some of them are 0 in
:math:`p` (which only a model without covariates or periods can have), first
give them a small share :math:`\epsilon` of the whole: as :math:`c` grows the
chances go to those shares, which for a small :math:`\epsilon` are above what
they were, as at finite intensities the exponential is above 0.

Where no such gap reaches :math:`p`, nothing is said: sooner is then not by the
same shares. And with another way to go there may be a maximum, with the
intensity into the state at 0: to die from it at once is to die of the state
before. This needs the last move's time to be unknown, as the *density* of the
time does not rise for ever. It holds with covariates, as every transition has
an intensity of its own in each period.
"""

from __future__ import annotations

from fractions import Fraction
from typing import Any

import numpy as np
import numpy.typing as npt

from surpyval.multistate import (
    _truncated_times_proof,
    _two_way_proof,
    _unknown_times_proof,
)
from surpyval.utils import constant_rates_proof as proof
from surpyval.utils.aliases import own_name
from surpyval.utils.constant_rates_proof import LEFT, STAYED, WINDOW, Rows
from surpyval.utils.maximum_proof import PROVEN_WITHIN
from surpyval.utils.no_maximum import NoFiniteMaximumError, combined_gap

#: How a visit was made (``panel._PanelData.kind``).
_PANEL, _EXACT, _ENTRY = 0, 1, 2


def ends_there(tm: Any) -> bool:
    """Whether every move is into a state that is never left."""
    return not np.intersect1d(tm.from_index(), tm.to_index()).size


def _single(data: Any) -> bool:
    """Whether every visit saw one state."""
    return bool(np.all(data.obs.sum(axis=1) == 1))


class GapRows:
    """The gaps between visits as rows of ``constant_rates_proof``, for
    moves that all end in states never left: ``rows``, with the state each
    is in (``state``), the visit it starts at (``visit``, whose covariates
    are the gap's) and its period."""

    def __init__(self, data: Any) -> None:
        from surpyval.multistate.panel import _pieces

        ends = data.intervals()
        state = np.argmax(data.obs, axis=1)
        left = np.isin(np.arange(data.tm.n_states), data.tm.from_index())
        ends = ends[left[state[ends - 1]]]
        a, b, kind = state[ends - 1], state[ends], data.kind[ends]
        owner, _, dt, period = _pieces(
            data.x[ends - 1], data.x[ends], np.asarray(data.cuts, dtype=float)
        )
        last = np.append(owner[1:] != owner[:-1], True)[: owner.size]
        moved = a[owner] != b[owner]
        pieces = np.bincount(owner, minlength=ends.size)
        in_window = moved & (kind[owner] == _PANEL)
        #: Whether every row is one that the proof takes.
        self.covered = not np.any(in_window & (pieces[owner] > 1))
        way = {
            (int(f), int(t)): h
            for h, (f, t) in enumerate(
                zip(data.tm.from_index(), data.tm.to_index())
            )
        }
        ways = np.array([way.get((int(f), int(t)), -1) for f, t in zip(a, b)])
        gone = moved & last
        self.state, self.period = a[owner], period
        self.visit = ends[owner] - 1
        self.rows = Rows(
            kind=np.where(gone, np.where(in_window, WINDOW, LEFT), STAYED),
            way=np.where(gone, ways.astype(int)[owner], -1).astype(int),
            time=np.where(in_window, 0.0, dt),
            width=np.where(in_window, dt, 0.0),
            n=np.ones(owner.size),
        )


def _within(rows: Rows, own: npt.NDArray, here: npt.NDArray) -> Rows:
    """The rows ``here``, their ways out numbered among its ``own``."""
    where = np.full(int(own.max(initial=-1)) + 2, -1)
    where[own] = np.arange(own.size)
    return Rows(
        rows.kind[here],
        where[rows.way[here]],
        rows.time[here],
        rows.width[here],
        rows.n[here],
    )


def _by_state(gaps: GapRows) -> list[tuple[npt.NDArray, Rows]]:
    """Each state's rows, their ways out numbered among those that some unit
    was seen to take, with these ways."""
    out = []
    for state in np.unique(gaps.state):
        here = gaps.state == state
        ways = gaps.rows.way[here]
        own = np.unique(ways[ways >= 0])
        out.append((own, _within(gaps.rows, own, here)))
    return out


def _masked(
    tm: Any, gaps: GapRows, design: npt.NDArray, seen: bool = False
) -> tuple:
    """``design`` (rows, transitions, parameters) with the transitions out
    of other states taken out, and the offset that does so; with ``seen``
    also those that no unit made, whose best intensity is 0."""
    own = tm.from_index()[None, :] == gaps.state[:, None]
    if seen:
        own = own & np.isin(np.arange(own.shape[1]), gaps.rows.way)
    return (
        np.where(own[:, :, None], design, 0.0),
        np.where(own, 0.0, -np.inf),
    )


def has_maximum(data: Any, design: Any = None) -> "tuple[bool | None, str]":
    """Whether visits have a maximum under constant intensities, and why:
    ``True`` (an intensity of 0 counted as one of its values), ``False``, or
    ``None`` where that is not known. ``design(gaps)`` gives the log
    intensities' design of the :class:`GapRows` with covariates or
    periods."""
    enough = "every state that is left was seen at a later visit"
    if not _single(data):
        if design is None and seen_later(data):
            return True, enough
        return None, "a visit saw one of several states"
    why = unseen_state(data)
    if why is not None:
        return (
            False,
            f"no unit was seen in state {why!r} after its first visit",
        )
    if design is None and seen_later(data):
        return True, enough
    if not ends_there(data.tm):
        if design is None:
            sums = _two_way_shares(data)
            if sums is not None:
                return sums < 1, (
                    f"the shares seen to move add to {float(sums):g}"
                )
            two = _two_way_proof.gaps_of(data)
            if two is not None and not len(data.cuts):
                exists = _two_way_proof.has_maximum(two)
                return exists, "as the ceilings on the likelihood show"
        return None, "the unit can go on from a state it has moved into"
    gaps = GapRows(data)
    if design is None:
        for own, rows in _by_state(gaps):
            if own.size:
                exists, why = proof.has_maximum(rows)
                if not exists:
                    return exists, why
        return True, "in every state left, a unit is known to have stayed"
    if not gaps.covered:
        return None, "a move was in a gap across a change of the intensities"
    return proof.has_maximum(
        gaps.rows, _masked(data.tm, gaps, design(gaps), True)[0]
    )


def gap_lengths(data: Any) -> "npt.NDArray | None":
    """A number for the length of each gap between visits, the same for those
    that are equal but for the last places of their times: 0.1 to 0.2 and 0.2
    to 0.3. ``None`` where those places are not tiny beside a gap (more than
    1e-9 of it): what is one length is not known then."""
    ends = data.intervals()
    t0, t1 = data.x[ends - 1], data.x[ends]
    gap = t1 - t0
    off = 2.0 * np.spacing(np.maximum(np.abs(t0), np.abs(t1)))
    if np.any(off > 1e-9 * gap):
        return None
    out, order = np.empty(gap.size, dtype=int), np.argsort(gap)
    number, first, near = -1, -np.inf, 0.0
    for k in order.tolist():
        if not gap[k] - first <= off[k] + near:
            number, first, near = number + 1, gap[k], off[k]
        out[k] = number
    return out


def lengths_of(data: Any) -> "tuple[npt.NDArray, npt.NDArray] | None":
    """The lengths of the gaps between visits, and which each gap is of, by
    :func:`gap_lengths`."""
    number = gap_lengths(data)
    if number is None:
        return None
    ends = data.intervals()
    gap = data.x[ends] - data.x[ends - 1]
    _, first = np.unique(number, return_index=True)
    return gap[first], number


def _two_way_shares(data: Any) -> "Fraction | None":
    """Where there are two states, each left for the other, seen at equal
    gaps: the sum of the shares of the gaps, from each, at the end of which
    the other was seen. ``None`` where that is not so, or no gap starts in
    one of them."""
    tm, ends = data.tm, data.intervals()
    if tm.n_states != 2 or tm.n_transitions != 2 or len(data.cuts):
        return None
    lengths = gap_lengths(data)
    if np.any(data.kind[ends] != _PANEL) or lengths is None or lengths.any():
        return None
    state = np.argmax(data.obs, axis=1)
    a, b = state[ends - 1], state[ends]
    if np.unique(a).size < 2:
        return None
    # (exactly: whether they add to 1 is what is asked)
    return Fraction(int(b[a == 0].sum()), int(np.sum(a == 0))) + Fraction(
        int(np.sum(1 - b[a == 1])), int(np.sum(a == 1))
    )


def _reach(tm: Any, without: int = -1) -> npt.NDArray:
    """Whether each state can be reached from each, itself included, by the
    moves that do not touch the state ``without``."""
    frm, to = tm.from_index(), tm.to_index()
    use = (frm != without) & (to != without)
    out = np.eye(tm.n_states, dtype=bool)
    for _ in range(tm.n_states):
        for f, t in zip(frm[use], to[use]):
            out[:, t] |= out[:, f]
    return out


def every_move_needed(data: Any) -> bool:
    """Whether every move allowed was made for certain: each has a gap between
    visits that no path without it explains. Its best intensity is then not 0,
    which a hazard of an Exponential cannot be."""
    tm, ends = data.tm, data.intervals()
    one = data.obs.sum(axis=1) == 1
    use = ends[one[ends - 1] & one[ends]]
    state = np.argmax(data.obs, axis=1)
    pairs = np.unique(np.column_stack([state[use - 1], state[use]]), axis=0)
    frm, to = tm.from_index(), tm.to_index()
    for h in range(frm.size):
        reach = np.eye(tm.n_states, dtype=bool)
        for _ in range(tm.n_states):
            for k in range(frm.size):
                if k != h:
                    reach[:, to[k]] |= reach[:, frm[k]]
        if np.all(reach[pairs[:, 0], pairs[:, 1]]):
            return False
    return True


def seen_later(data: Any) -> bool:
    """Whether visits of states of which none can be come back to are enough
    for a maximum under intensities that are the same for every unit: every
    state that a unit can be in, and leave, was seen at a visit that is not
    its unit's first (the module docstring)."""
    tm = data.tm
    frm, to = tm.from_index(), tm.to_index()
    reach = _reach(tm)
    if np.any(reach[to, frm]):
        return False
    ends = data.intervals()
    one = data.obs.sum(axis=1) == 1
    cuts = np.asarray(data.cuts, dtype=float)
    exact = np.any(data.kind[ends] != _PANEL)
    begin = data.obs[ends - 1].any(axis=0)
    here = reach[begin].any(axis=0) & np.isin(np.arange(tm.n_states), frm)
    for r in np.flatnonzero(here):
        seen = one[ends] & (data.obs[ends][:, r] > 0)
        if not (exact or cuts.size):
            if not np.any(seen):
                return False
            continue
        seen &= one[ends - 1] & (data.obs[ends - 1][:, r] > 0)
        first = np.searchsorted(cuts, data.x[ends - 1][seen], side="right")
        last = np.searchsorted(cuts, data.x[ends][seen], side="left")
        for period in range(cuts.size + 1):
            if not np.any((first <= period) & (period <= last)):
                return False
    return True


def unseen_state(data: Any) -> Any:
    """The label of a state that no visit but a unit's first can have seen,
    that is only left for states never left, and that a unit must have gone
    through to one of those at a time not known, in the last period in which
    any can have; ``None`` where there is none. The data then have no maximum
    (the module docstring)."""
    tm = data.tm
    frm, to = tm.from_index(), tm.to_index()
    left = np.isin(np.arange(tm.n_states), frm)
    ends = data.intervals()
    panel = data.kind[ends] == _PANEL
    before, after = data.obs[ends - 1], data.obs[ends]
    one = (before.sum(axis=1) == 1) & (after.sum(axis=1) == 1)
    a, b = np.argmax(before, axis=1), np.argmax(after, axis=1)
    # (the period that each gap ends in)
    period = np.searchsorted(
        np.asarray(data.cuts, dtype=float), data.x[ends], side="left"
    )
    timed = np.flatnonzero(data.kind == _ENTRY)
    for r in np.flatnonzero(left & ~data.obs[ends].any(axis=0)):
        out = to[frm == r]
        if np.any(left[out]):
            continue
        # (one that left it at a known time)
        if np.any(before[~panel][:, r]):
            continue
        # (an entry at a known time that may have been by way of the state)
        if np.any(data.obs[timed][:, out]):
            continue
        may = panel & after[:, out].any(axis=1)
        may &= before[:, _reach(tm)[:, r]].any(axis=1)
        must = panel & one & ~_reach(tm, int(r))[a, b]
        if np.any(must) and np.any(must & (period == period[may].max())):
            return tm.states[r]
    return None


_LEFT_BY_NEXT = (
    "No finite maximum: every unit seen in state {state!r} had left it by "
    "its next visit, so the likelihood keeps rising with the intensities of "
    "the moves out of it. Take visits closer together, or the exact times of "
    "the moves (obstype)."
)


def _refuse_two_way(data: Any) -> None:
    """Refuse visits of two states at unequal gaps, each left for the other,
    that are proven to have no maximum (``_two_way_proof``)."""
    gaps = _two_way_proof.gaps_of(data)
    if gaps is None or _two_way_proof.has_maximum(gaps) is not False:
        return
    if gaps.seen[:, [0, 2]].sum() == 0 or gaps.seen[:, [1, 3]].sum() == 0:
        into = data.tm.states[int(gaps.seen[:, [1, 3]].sum() > 0)]
        raise NoFiniteMaximumError(
            f"No finite maximum: every unit was in state {into!r} at every "
            "visit after its first, so the likelihood keeps rising with the "
            "intensity of the move into it. Take visits closer together."
        )
    raise NoFiniteMaximumError(
        "No finite maximum: the likelihood keeps rising with the "
        "intensities, as the state at a visit says nothing of that at "
        "the next: units that had moved are not seen less often after a "
        "shorter time. Take visits closer together."
    )


def refuse(data: Any, design: Any, names: list) -> None:
    """Refuse (``NoFiniteMaximumError``) visits proven to have no maximum
    under constant intensities. ``design`` as for :func:`has_maximum`, of
    the covariates as given, and ``names`` its parameters' names."""
    from surpyval.univariate.regression._no_maximum import refusal_wanted

    if not refusal_wanted() or not _single(data):
        return
    state = unseen_state(data)
    if state is not None:
        if data.obs[:, list(data.tm.states).index(state)].any():
            raise NoFiniteMaximumError(_LEFT_BY_NEXT.format(state=state))
        raise NoFiniteMaximumError(
            f"No finite maximum: no visit saw a unit in state {state!r}, and "
            "units were seen that must have passed through it, so the "
            "likelihood keeps rising with the intensities of the moves out "
            "of it: the data say nothing of the time spent there. Leave "
            f"the state {state!r} out of 'transitions' (allow the moves "
            "past it in its place), or take visits that saw it."
        )
    if not ends_there(data.tm):
        shares = _two_way_shares(data) if design is None else None
        if shares is not None and shares >= 1:
            raise NoFiniteMaximumError(
                "No finite maximum: the shares of the gaps over which each "
                "of the two states was left for the other add to "
                f"{float(shares):.4g}, 1 or more, so the likelihood keeps "
                "rising with the intensities: the state at a visit says "
                "nothing of that at the next. Take visits closer together."
            )
        if design is None and shares is None and not len(data.cuts):
            _refuse_two_way(data)
        return
    gaps = GapRows(data)
    if design is None:
        for own, rows in _by_state(gaps):
            if own.size and proof.has_maximum(rows)[0] is False:
                first = int(data.tm.from_index()[own[0]])
                raise NoFiniteMaximumError(
                    _LEFT_BY_NEXT.format(state=data.tm.states[first])
                )
        return
    if not gaps.covered or not gaps.rows.n.size:
        return
    along = proof.rising_direction(
        gaps.rows, _masked(data.tm, gaps, design(gaps), True)[0]
    )
    if along is None or not along.size:
        return
    listed = ", ".join(repr(n) for n, by in zip(names, along) if by)
    raise NoFiniteMaximumError(
        f"No finite maximum: the likelihood keeps rising as {listed} run "
        "off to 0 or infinity: for some covariate values or periods a move "
        "seen for others never was, or no unit was seen to stay for any "
        "time. Leave the covariate, period or transition out of the model, "
        "or merge the group with another."
    )


def gap_of(data: Any, rates: npt.ArrayLike) -> "float | None":
    """The most that the log-likelihood of the visits can be above its value
    at the intensities ``rates``, one for each transition and the same for
    every unit at every time; ``None`` where that is not proven. An
    intensity may be 0."""
    if not (_single(data) and ends_there(data.tm) and not len(data.cuts)):
        return None
    rates = np.asarray(rates, dtype=float)
    total, taken = 0.0, np.zeros(rates.size, dtype=bool)
    gaps = GapRows(data)
    for own, rows in _by_state(gaps):
        taken[own] = True
        if not own.size:
            continue
        gap = proof.split_shortfall(rows, rates[own])
        if gap is None:
            return None
        total += gap
    # A move never seen, from a state that was: its best intensity is 0
    return None if np.any(rates[~taken] != 0) else total


def regression_gap(
    data: Any, design: Any, theta: npt.NDArray, offset: Any = None
) -> "float | None":
    """:func:`gap_of` where the log intensities of the :class:`GapRows` are
    ``design(gaps) @ theta`` (and ``offset(gaps)``)."""
    if not (_single(data) and ends_there(data.tm)):
        return None
    gaps = GapRows(data)
    if not gaps.covered:
        return None
    of_rows, left_out = _masked(data.tm, gaps, design(gaps))
    if offset is not None:
        left_out = left_out + offset(gaps)
    return proof.concave_shortfall(gaps.rows, of_rows, theta, left_out)


def observed_shares(
    data: Any, groups: npt.NDArray
) -> "tuple[float, float] | None":
    """The most that the log-likelihood of the visits can be under any
    Markov chain that has one matrix of chances for all the gaps of one of
    the ``groups`` (a number for each gap: its length, covariates and
    periods), and the size of the terms it was added up from; ``None``
    where a visit saw one of several states or a time was exact."""
    ends = data.intervals()
    if not _single(data) or np.any(data.kind[ends] != _PANEL):
        return None
    K = data.tm.n_states
    state = np.argmax(data.obs, axis=1)
    key = (groups * K + state[ends - 1]) * K + state[ends]
    cells, n = np.unique(key, return_counts=True)
    _, start = np.unique(cells // K, return_inverse=True)
    of_start = np.bincount(start, n)[start]
    terms = n * np.log(n / of_start)
    return float(terms.sum()), float(np.abs(terms).sum())


def agree(own: float, log_lik: float) -> bool:
    """Whether a proof's ``own`` log-likelihood at a fit is the fit's: what is
    proven of one says nothing of the other where they differ."""
    return abs(own - log_lik) <= 1e-9 * (1.0 + abs(log_lik)) + 1e-7


def shares_gap(
    data: Any, groups: npt.NDArray, log_lik: float
) -> "float | None":
    """How far ``log_lik`` is below the highest that :func:`observed_shares`
    allows, rounding taken against it; ``None`` where that is more than a
    proof may leave, or it is above it: one of the two is wrong then."""
    found = observed_shares(data, groups)
    if found is None:
        return None
    top, size = found
    rounding = 1e3 * np.finfo(float).eps * (1.0 + size)
    if not top - log_lik >= -rounding:
        return None
    gap = max(top - log_lik, 0.0) + rounding
    return gap if gap <= PROVEN_WITHIN else None


# -- the parametric models, a distribution for each transition -------------


def _baseline(model: Any) -> Any:
    """The distribution of a transition's model, or of its baseline."""
    return model.distribution if hasattr(model, "kind") else model.dist


def _constant(models: list) -> bool:
    """Whether every transition's hazard is constant in time."""
    return all(own_name(_baseline(m)) == "Exponential" for m in models)


def constant_fitters(fitters: list) -> bool:
    """Whether a fit with ``fitters`` is of constant intensities, with
    covariates that multiply them where there are any."""
    from surpyval.univariate.regression.kinds import PROPORTIONAL_HAZARD

    kinds = [getattr(f, "_penalised_kind", None) for f in fitters]
    return all(
        kind in (None, PROPORTIONAL_HAZARD)
        and own_name(f if kind is None else f.dist) == "Exponential"
        for f, kind in zip(fitters, kinds)
    )


def starts_for(fitters: list) -> Any:
    """The context in which constant intensities are fitted for the starting
    values of a fit with ``fitters``: data that have no maximum under them
    are refused only where the fit is of the same model."""
    from contextlib import nullcontext

    from surpyval.utils.no_maximum import fit_anyway

    return nullcontext() if constant_fitters(fitters) else fit_anyway()


def log_linear_design(
    models: list, Z: npt.NDArray
) -> "tuple[npt.NDArray, npt.NDArray, npt.NDArray] | None":
    """The log hazards of regressions with a constant baseline at the rows
    ``Z``, as ``design @ theta + offset``: ``(design, theta, offset)``, with
    a constant and a coefficient for each parameter that was free; ``None``
    where they are not linear in the covariates."""
    from surpyval.univariate.regression._fit_skeleton import LogLinearPhi
    from surpyval.univariate.regression.kinds import (
        ACCELERATED_FAILURE_TIME,
        PROPORTIONAL_HAZARD,
    )

    linear = LogLinearPhi.make_param_map
    size, p = Z.shape
    centre = Z.mean(axis=0)
    own = Z - centre
    far = np.abs(own).max(axis=0, initial=0.0)
    far = np.where(far > 0, far, 1.0)
    at = centre + np.vstack([np.zeros(p), np.diag(far)])
    columns, theta = [], []
    offset = np.zeros((size, len(models)))
    for h, m in enumerate(models):
        if m.kind not in (PROPORTIONAL_HAZARD, ACCELERATED_FAILURE_TIME) or (
            getattr(m.model, "phi_param_map", linear) is not linear
        ):
            return None
        names, held = list(m.parameter_names), m._held()
        if len(names) != 1 + p or names[0] in held:
            return None
        with np.errstate(all="ignore"):
            logs = np.log(np.ravel(m.Hf(np.ones(1 + p), at)))
        effects = (logs[1:] - logs[0]) / far
        for j in range(1 + p):
            if names[j] in held:
                offset[:, h] += own[:, j - 1] * effects[j - 1]
                continue
            columns.append(np.zeros((size, len(models))))
            columns[-1][:, h] = 1.0 if j == 0 else own[:, j - 1]
            theta.append(logs[0] if j == 0 else effects[j - 1])
    if not np.all(np.isfinite([*theta, *offset.ravel()])):
        return None
    return np.stack(columns, axis=2), np.array(theta), offset


def panel_gap(
    data: Any, models: list, log_lik: float, alone: "list | None"
) -> "float | None":
    """The most that the log-likelihood of visits can be above ``log_lik``,
    its value for the transitions' ``models`` (``ParametricPanelMultiState``
    or its regression), where every move is into a state never left; ``None``
    where that is not proven.

    Where each state has one way out, ``alone`` are the fits of
    :func:`one_way_fits`. Each has a proof of its own, and what their
    log-likelihood is above this one's is added to it. With constant hazards
    it is :func:`gap_of`, whichever the clock."""
    if alone is not None:
        gap = combined_gap(alone)
        best = -float(sum(m.neg_ll() for m in alone))
        if gap is None or not best - log_lik >= -(gap + 1e-6):
            return None  # (what no value is above cannot be below this one)
        return gap + max(best - log_lik, 0.0)
    if not (_single(data) and ends_there(data.tm) and _constant(models)):
        return None
    if not hasattr(models[0], "kind"):
        return gap_of(data, [float(np.ravel(m.Hf(1.0))[0]) for m in models])
    gaps = GapRows(data)
    found = log_linear_design(models, data.Z[gaps.visit])
    if found is None or not gaps.covered:
        return None
    design, theta, offset = found
    return regression_gap(data, lambda _: design, theta, lambda _: offset)


def one_way_fits(
    data: Any, fitters: list, clock: str, names: "list | None" = None
) -> "list | None":
    """Each transition's own fit to the visits, where every state that is
    left is left by one way, for a state never left: the units in it are
    lives of which the end is known to be between two visits, or not to have
    come by the last, and the likelihood is the product of those of the
    fits. With covariates called ``names``. ``None`` where the visits are
    not of that kind, or there is no such fit; data proven to have no
    maximum are refused."""
    frm = data.tm.from_index()
    if (
        not (_single(data) and ends_there(data.tm))
        or np.unique(frm).size < frm.size
    ):
        return None
    lives = [_lives(data, int(state)) for state in frm]
    if any(found is None for found in lives):
        return None
    from surpyval.univariate.regression._aliasing import collect_aliased
    from surpyval.utils.no_maximum import refused_in
    from surpyval.utils.warnings import ignoring_warnings

    out = []
    for found, fitter, pair in zip(lives, fitters, data.tm.transitions):
        assert found is not None
        x, c, since, at = found
        extra: dict = {}
        if clock == "reset":
            x = x - since[:, None]
        else:
            # (an entry by the start of the support truncates nothing)
            dist = fitter if names is None else getattr(fitter, "dist", None)
            low = np.ravel(getattr(dist, "support", [-np.inf]))[0]
            tl = np.where(since <= low, -np.inf, since)
            if np.any(np.isfinite(tl)):
                extra["tl"] = tl
        try:
            with ignoring_warnings(), refused_in(f"the transition {pair!r}"):
                if names is None:
                    out.append(fitter.fit(x, c=c, **extra))
                else:
                    with collect_aliased():
                        out.append(fitter.fit(x, data.Z[at], c=c, **extra))
        except NoFiniteMaximumError:
            raise
        except (ValueError, TypeError):
            return None  # (what the fit does not take)
    return out


def _lives(data: Any, state: int) -> "tuple | None":
    """The units first seen in ``state``: ``(x, c, entry, row)``, the times
    between which each left it, for good; ``None`` where there are none, or
    the covariates of one change while it is there."""
    seen = np.argmax(data.obs, axis=1)
    first = data.first_rows()
    x, c, entry, at = [], [], [], []
    for a, b in zip(first, np.append(first[1:], data.size)):
        if seen[a] != state or b - a < 2:
            continue
        stays = int(np.sum(seen[a:b] == state))
        moved = a + stays < b
        if np.ptp(data.Z[a : min(a + stays, b - 1)], axis=0).any():
            return None
        low = high = data.x[a + stays - 1]
        if moved:
            high = data.x[a + stays]
            if data.kind[a + stays] != _PANEL:
                low = high
        x.append((low, high))
        c.append((0 if low == high else 2) if moved else 1)
        entry.append(data.x[a])
        at.append(a)
    if not x:
        return None
    return np.array(x, float), np.array(c), np.array(entry, float), at


def spells_gap(
    data: Any, Z: npt.NDArray, models: list, which: npt.NDArray, lik: Any
) -> "float | None":
    """The most that the factor of the likelihood of spells that is of the
    transitions ``which`` (positions, with every way out of the states they
    leave) can be above its value for their ``models``, where some of their
    moves are known only to lie between two times: constant hazards, with
    every such move into a state never left, or without covariates
    (:mod:`._unknown_times_proof`; ``lik`` is the ``IntervalLikelihood``).
    ``None`` where that is not proven."""
    tm = data.tm
    frm = tm.from_index()
    chosen = [models[h] for h in which]
    if not _constant(chosen):
        return None
    here = np.isin(data.g, frm[which])
    interval = data.interval
    if np.any(interval & here & np.isin(data.h, frm)):
        if hasattr(chosen[0], "kind"):
            return None
        rates = np.array([float(np.ravel(m.Hf(1.0))[0]) for m in chosen])
        return _unknown_times_proof.gap_of(data, lik, which, rates)
    way = {
        (int(f), int(t)): k
        for k, (f, t) in enumerate(zip(frm[which], tm.to_index()[which]))
    }
    g, h = data.g[here], data.h[here]
    x = data.x[here]
    since = np.where(np.isfinite(data.tl[here]), data.tl[here], 0.0)
    low = x if data.xl is None else data.xl[here]
    rows = Rows(
        kind=np.where(h < 0, STAYED, np.where(low < x, WINDOW, LEFT)),
        way=np.array(
            [way.get((int(a), int(b)), -1) for a, b in zip(g, h)], dtype=int
        ),
        time=low - np.minimum(np.maximum(since, 0.0), low),
        width=x - low,
        n=np.asarray(data.n[here], dtype=float),
    )
    if hasattr(chosen[0], "kind"):
        found = log_linear_design(chosen, np.asarray(Z, float)[here])
        if found is None:
            return None
        own = frm[which][None, :] == g[:, None]
        design, theta, offset = found
        return proof.concave_shortfall(
            rows,
            np.where(own[:, :, None], design, 0.0),
            theta,
            np.where(own, offset, -np.inf),
        )
    rates = np.array([float(np.ravel(m.Hf(1.0))[0]) for m in chosen])
    total = 0.0
    for state in np.unique(g):
        own = np.flatnonzero(frm[which] == state)
        gap = proof.split_shortfall(_within(rows, own, g == state), rates[own])
        if gap is None:
            return None
        total += gap
    return total


def truncated_gap(data: Any, models: list) -> "float | None":
    """The most that the log-likelihood of right-truncated spells can be
    above its value for the transitions' ``models``, where all have constant
    hazards and no covariates (:mod:`._truncated_times_proof`); ``None`` where
    that is not proven."""
    if hasattr(models[0], "kind") or not _constant(models):
        return None
    rates = np.array([float(np.ravel(m.Hf(1.0))[0]) for m in models])
    return _truncated_times_proof.gap_of(data, rates)


def prove_joint(joint: Any, gap: "float | None") -> Any:
    """The joint fit ``joint`` with the ``gap`` it is proven to be within,
    where that is a proof."""
    from dataclasses import replace

    from surpyval.utils.no_maximum import reached

    found = proof.proven(gap, joint.neg_ll)
    if found is None or joint.maximum != reached(True):
        return joint
    return replace(joint, maximum=reached(True, proven=True), gap=found)


def checked_gap(model: Any) -> "float | None":
    """The ``maximum_gap`` that a fit to visits with constant intensities
    (``PanelMultiState``, or ``ParametricPanelMultiState`` of Exponentials)
    can be shown to have by a proof that is not made at the fit, as it takes
    from 20 ms to some seconds: two states, each left for the other
    (:mod:`._two_way_proof`), or healthy, ill and dead without recovery
    (:mod:`._illness_proof`). ``None`` where it is not proven, or the model is
    another. And ``ParametricMultiState`` and ``ParametricPanelMultiState``
    with a shape for each of two ways out of one state
    (:func:`_shapes_gap`)."""
    from surpyval.multistate import _illness_proof

    if getattr(model, "_hidden", None) is not None:
        return None
    if hasattr(model, "_models") and not _constant(model._models()):
        return _shapes_gap(model)
    panel = getattr(model, "_panel", None)
    if panel is None:
        if not hasattr(model, "_layout") or model._layout.P != model._layout.H:
            return None
        data, rates = model._data, np.ravel(model.params)
    elif not model._regression:
        data = panel
        rates = np.array(
            [float(np.ravel(m.Hf(1.0))[0]) for m in model._models()]
        )
    else:
        return None
    log_lik = -float(model.neg_ll())
    for way in (_two_way_proof, _illness_proof):
        gap = way.gap_of(data, rates, log_lik)
        if gap is not None:
            return proof.proven(gap, float(model.neg_ll()))
    return None


def _shapes_gap(model: Any) -> "float | None":
    """:func:`checked_gap` for one state that is left by two ways, for states
    never left, whose moves are not all at known times: two competing causes
    with a shape each (``competing_risks._shape_ratio_proof``). ``None`` with
    covariates, or where a unit entered late on the forward clock."""
    from surpyval.univariate.competing_risks._shape_ratio_proof import (
        gap_of as shape_ratio_gap,
    )

    found = lives_of(model)
    if found is None or model._joint is None or len(found[0]) != 2:
        return None
    fits = model._models()
    return shape_ratio_gap(
        found[0],
        [m.dist for m in fits],
        [m.params for m in fits],
        found[1],
        float(model.neg_ll()),
    )


def lives_of(model: Any) -> "tuple[list, tuple] | None":
    """The units of a model without covariates whose moves are all out of one
    state, for states never left, as lives that end from one of several
    causes, the states' numbers: ``(causes, (x, c, n, cause, entry))``;
    ``None`` for any other."""
    tm = model.transitions
    frm, to = tm.from_index(), tm.to_index()
    if model._regression or np.unique(frm).size != 1 or not ends_there(tm):
        return None
    panel = getattr(model, "_panel", None)
    if panel is not None:
        if not _single(panel):
            return None
        lives = _lives(panel, int(frm[0]))
        if lives is None:
            return None
        x, c, since, rows = lives
        # (the last visit of each unit, by when it had moved if it did)
        ends = np.append(panel.first_rows()[1:], panel.size) - 1
        first = panel.first_rows()
        last = dict(zip(first.tolist(), ends.tolist()))
        state = np.argmax(panel.obs, axis=1)
        into = np.array([state[last[a]] for a in rows])
        n = np.ones(c.size)
    else:
        data = model._data
        if data.tr is not None or data.carry is not None:
            return None
        low = data.x if data.xl is None else data.xl
        x = np.column_stack([low, data.x])
        c = np.where(data.h < 0, 1, np.where(low < data.x, 2, 0))
        since = np.where(np.isfinite(data.tl), data.tl, 0.0)
        into, n = data.h, data.n
    if model.clock == "reset":
        x, since = x - since[:, None], np.zeros(c.size)
    names = into.astype(object)
    names[c == 1] = None
    return [int(k) for k in to], (x, c, n, names, since)
