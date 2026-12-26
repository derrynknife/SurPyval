"""Whether a single time explains every row of a transition that is fitted
together with others.

A distribution that can gather around one time then explains those rows
ever better as it does, whatever the other transitions' are, and the
likelihood may have no maximum. A transition with a likelihood of its own
(:meth:`~surpyval.multistate._interval.IntervalLikelihood.apart`) is judged
by its own fit. Here each row is read as what it says of the transition's
time: the move made at a known time, or between two, or not by a time.

- With a move at a known time ``c`` that every other row allows, there is
  no maximum. The other rows' factors stay above 0 as the distribution
  gathers at ``c`` (an interval that only ends or starts there keeps its
  share of the units), for any distributions of the other transitions, and
  the density of the move at ``c`` has no upper limit.
- Without one the likelihood is bounded, and what the units did before and
  after the move weighs the times of its interval against each other. A
  spread-out distribution can do better than any single time, so there may
  be a maximum: it is not proven either way.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np

from surpyval.multistate._data import SpellData
from surpyval.utils.aliases import is_own, ours_behind
from surpyval.utils.warnings import caller_stacklevel


def _times(data: SpellData, lik: Any, h: int, just_after: bool) -> Any:
    """The rows of ``data`` as times of the ``h``-th transition
    (``SurpyvalData``), or ``None`` where they say nothing of it. A unit
    that left by another move at an unknown time stayed until then, which
    is later than the start of the interval: with ``just_after`` it is
    censored just after that start, so that a distribution gathered at the
    start itself does not explain it."""
    from surpyval.utils.surpyval_data import SurpyvalData

    here, to = lik.frm[h], lik.to[h]
    forward = lik.clock == "forward"
    rows: list = []
    for k in np.flatnonzero(data.g == here).tolist():
        p = int(lik.prev[k])
        entered = lik.xl[p] if p >= 0 else lik.entry[k]
        entered_by = lik.xr[p] if p >= 0 else lik.entry[k]
        left, right = float(lik.xl[k]), float(lik.xr[k])
        if not forward:
            # (the time in the state, between its least and its greatest)
            left, right = left - entered_by, right - entered
        n, since = data.n[k], -np.inf
        if forward and p < 0 and not lik.start[k] and entered > lik.lows[h]:
            since = entered
        if data.h[k] == to:
            rows.append((left, right, 2 if left < right else 0, n, since))
            continue
        moved_later = lik.xl[k] < lik.xr[k] or (p >= 0 and not forward)
        if just_after and moved_later:
            left = float(np.nextafter(left, np.inf))
        if left > max(lik.lows[h], since):
            rows.append((left, left, 1, n, since))
    if forward:
        # (moved in, at an unknown time, and there until xr)
        for k in np.flatnonzero(lik.tail & (data.h == here)).tolist():
            at = float(lik.xr[k])
            rows.append((at, at, 1, data.n[k], -np.inf))
    if not rows:
        return None
    xl, xr, c, n, tl = (np.array(v) for v in zip(*rows))
    return SurpyvalData(x=np.column_stack([xl, xr]), c=c, n=n, tl=tl)


def _baseline(fitter: Any) -> tuple[Any, bool]:
    """The distribution of a transition's fitter (a regression's
    baseline), and whether the fitter includes it (a regression does with
    every coefficient 0)."""
    from surpyval.univariate.regression._regression_fitter import (
        LogLinearRegressionFitter,
    )

    if hasattr(fitter, "_point_mass_region"):
        return fitter, True
    dist = getattr(fitter, "dist", None)
    if hasattr(dist, "_point_mass_region"):
        return dist, isinstance(fitter, LogLinearRegressionFitter)
    return None, False


def refuse_one_time(
    data: SpellData, lik: Any, fitters: list, together: Any
) -> None:
    """Refuse, before any search, data in which one of the transitions
    ``together`` (positions) has a move at a known time that every row of
    the transition allows: the likelihood has no upper limit."""
    from surpyval.utils.no_maximum import (
        NoFiniteMaximumError,
        maximum_warnings_quiet,
    )

    names = data.tm.transition_names()
    for h in together:
        dist, includes = _baseline(fitters[h])
        if dist is None or not includes:
            continue
        times = _times(data, lik, h, just_after=True)
        if times is None or not np.any(times.c == 0):
            continue
        ours = ours_behind(dist)
        if ours is None:
            continue
        region = ours._point_mass_region(times, False, False)
        if region is None:
            continue
        at = float(times.x[times.c == 0].min())
        reason = (
            f"a single time, {at:g}, at which the move {names[h]!r} was "
            "made, is consistent with every spell in the state it leaves, "
            f"so a {ours.name} distribution ever more concentrated there "
            "explains the data ever better"
        )
        if not is_own(dist):
            # (the proof is about ours)
            if not maximum_warnings_quiet():
                warnings.warn(
                    f"With SurPyval's {ours.name} the likelihood has no "
                    f"maximum on this data: {reason}. Whether {dist.name}, a "
                    "distribution of your own, has one is not known; the "
                    "reported parameters may mean nothing.",
                    UserWarning,
                    stacklevel=caller_stacklevel(),
                )
            continue
        raise NoFiniteMaximumError(
            f"The likelihood has no maximum on this data: {reason}, and the "
            "fit would run off to a "
            "degenerate spike. Provide spells that disagree about when the "
            "move happens, or use a distribution with one parameter "
            "(Exponential) for it."
        )


def one_time(data: SpellData, lik: Any, fitters: list, together: Any) -> list:
    """The transitions ``together`` (positions) that a single time
    explains, or whose intervals only meet at one: those whose
    distributions may gather there."""
    found = []
    for h in together:
        dist, _ = _baseline(fitters[h])
        times = _times(data, lik, h, just_after=False)
        # (a doubt, and no claim: of a user's own law as of ours behind it)
        dist = ours_behind(dist)
        if dist is None or times is None:
            continue
        if (
            dist._point_mass_region(times, False, False) is not None
            or dist._abutting_limit(times, False) is not None
        ):
            found.append(int(h))
    return found
