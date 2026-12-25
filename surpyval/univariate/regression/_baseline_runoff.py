r"""Data on which a model with a free baseline curve has no maximum, because
the covariates and the curve run off together, told before the search and
with a proof.

The Cox partial likelihood has no baseline, and its run-off is a matter of
the coefficients alone (``proportional_hazards.cox_separation``, whose exact
arithmetic is used here). These models fit the coefficients ``beta`` and a
baseline curve ``L(t)``, a step function that does not fall and is otherwise
free: the cumulative hazard of ``IntervalCoxPH`` and of ``CoxPH``'s full
likelihood, the odds of having failed of ``ProportionalOdds``, the mean
count of ``PanelCountRegression``. Each reads a unit's record through
``m(t) = L(t) exp(beta'z)``. Write ``v = d'z`` for a direction ``d`` of the
coefficients.

**One curve, every unit seen from the start** (:func:`curve_rows`). Move the
coefficients to ``beta + s d`` and the curve to ``L(t) exp(s g(t))``, for a
``g`` that does not fall: the curve does not fall either. A unit's ``m(t)``
is multiplied by ``exp(s (g(t) + v))``. So

- a unit still running at ``t`` is not less likely if ``g(t) + v <= 0``;
- one that had failed by ``t`` is not if ``g(t) + v >= 0``; one that failed
  between two ages says both, each at its own age, as its probability is a
  difference that grows as the first ``m`` falls and the second rises;
- one whose ``m(t)`` has to stay where it is (a failure at ``t`` under
  proportional odds, whose density has its highest value at one ``m``; a
  unit with a count above 0 by ``t``) says both at the one ``t``. Its jump
  at ``t`` does not shrink, as ``g`` before ``t`` is no higher than at it;
  nor, of the counts between inspections, does any with an event in it.

Such a ``g`` exists exactly where no unit running at ``t`` has a ``v`` above
that of one that had failed by ``t`` or before: the comparison of a Cox
model, with the units that had failed as deaths and those running as at
risk. Whatever the parameters, moving on from them then never fits worse.

*Whether it fits better* is a further question, since the curve can take up
the move: with a unit of one group known to have failed by 1 and one of
another known to be running at 4, ``g`` may rise in between so that neither
``m`` moves, and the likelihood is level. It rises if some unit is not held
level by any ``g`` allowed: a failure whose ``v`` is above that of *every*
unit it is compared with (take ``g`` the highest there may be), or a running
unit whose ``v`` is below that of every failure it is compared with (the
lowest). For at the ages compared the curve is above 0 (a unit had failed by
then) and finite (one was running), or the likelihood is 0. If there is no
such unit, every ``g`` holds every unit where it is. Under proportional odds
the likelihood rises in any case: each step of the curve is at a failure,
whose jump grows where ``g`` does.

So data that meet the conditions have no maximum, or none that is a single
point: both are refused, each in its own words. An age before the first
failure, or after the last unit running, is compared with nothing: the curve
is best 0 at the first and infinite at the second, whatever the
coefficients.

**Late entry, or several causes** (:func:`atom_rows`). What a unit's record
says is then of the curve's rises, not of its height: move the rise at each
age ``u`` where the curve may rise (an *atom*) by ``exp(s h(u))``, for any
``h``. A unit's hazard at ``u`` is multiplied by ``exp(s (h(u) + v))``. So

- it is not less likely if ``h(u) + v <= 0`` at every ``u`` it was running
  through since it entered;
- and ``h(u) + v >= 0`` at every ``u`` of the interval it failed in. (The
  chance to fail in an interval, or of this cause before any other in it,
  rises with the hazard there: the time of a failure under the higher hazard
  can be drawn to be never later.)
- A failure of another cause asks ``h(u) + v <= 0`` in its interval too, of
  this cause's hazard, which competes with it, up to the last atom at which
  that other cause can strike.

The comparison is made at each atom. Of one cause's curve and coefficients
alone, the other causes held, it proves as much of the model. Again the
likelihood never falls, and is only known to rise where the curve does: some
unit's whole interval has to be of atoms at which a unit cannot be held
level, for the curve rises in it somewhere. From the first atom on that no
unit is known to have run through, the curve is best infinite, and nothing
there proves a rise.

**Late entry under proportional odds** is another matter: a unit's chance
is that of its age given that it had entered, ``(1 + m(tl)) / (1 + m(x))``,
which can fall as ``m(tl)`` does. With ``g`` one number, though, ``m(tl)``
and ``m(x)`` shrink together and the chance rises. So of such data only that
is asked: the failures all level, and no unit above them.

Right-truncated rows are divided by a chance that moves too. Nothing is
proven of them, nor of what only these conditions do not catch: those data
are searched, and the fit warns where a coefficient has run off.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import numpy.typing as npt

#: The most rows the comparison at each atom may need: beyond, the data are
#: left to the search.
_MOST_ROWS = 200_000


Rises = Callable[[npt.NDArray], bool]


def curve_rows(
    failed_by: npt.NDArray, running_at: npt.NDArray, Z: npt.NDArray
) -> tuple[tuple, Rises]:
    """The rows whose Cox comparison (each death with those at risk at it,
    ``tie_method="kp"``: the deaths need not be level) is that of units with
    the covariates ``Z``, the curve's steps numbered from 1: each unit had
    failed by the step ``failed_by`` and was running at ``running_at``, 0
    where that is not known. Equal steps hold the unit where it is. With
    them, the test on the values of ``d'z`` of those rows of whether the
    likelihood rises along ``d``, as set out above.

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval.univariate.regression._baseline_runoff import curve_rows
    >>> rows, rises = curve_rows(
    ...     np.array([1, 0]), np.array([0, 2]), np.array([[0.0], [1.0]])
    ... )
    >>> x, Z, c, n, tl, strata = rows
    >>> x, c, tl, rises(-Z[:, 0])
    (array([1., 2.]), array([0, 1]), array([0.5, 0. ]), True)
    """
    dead = np.flatnonzero(failed_by > 0)
    runs = np.flatnonzero(running_at > 0)
    # (a death enters just before its time: it is at risk at no other)
    x = np.r_[failed_by[dead], running_at[runs]].astype(float)
    rows = (
        x,
        Z[np.r_[dead, runs]],
        np.r_[np.zeros(dead.size, int), np.ones(runs.size, int)],
        np.ones(x.size),
        np.r_[failed_by[dead] - 0.5, np.zeros(runs.size)],
        None,
    )
    at_f, at_r = failed_by[dead], running_at[runs]
    steps = 1 + int(max(at_f.max(initial=0), at_r.max(initial=0)))

    def rises(v: npt.NDArray) -> bool:
        failed, ran = v[: dead.size], v[dead.size :]
        # The least of those that had failed by each step, and the most of
        # those running at it or later
        least, most = np.full(steps, np.inf), np.full(steps, -np.inf)
        np.minimum.at(least, at_f, failed)
        np.maximum.at(most, at_r, ran)
        least = np.minimum.accumulate(least)
        most = np.maximum.accumulate(most[::-1])[::-1]
        above = (most[at_f] > -np.inf) & (failed > most[at_f])
        return bool(
            np.any(above)
            or np.any((least[at_r] < np.inf) & (ran < least[at_r]))
        )

    return rows, rises


Range = tuple[npt.NDArray, npt.NDArray, npt.NDArray]


def atom_rows(
    fails: Range,
    runs: Range,
    Z: npt.NDArray,
    allowed: npt.NDArray,
    sure: npt.NDArray | None = None,
    rivals: Range | None = None,
    reach: npt.NDArray | None = None,
) -> tuple[tuple, Rises] | None:
    """The rows of the comparison at each atom, for units that failed of the
    cause in hand somewhere in the atoms ``first..last`` (``fails``, ``(unit,
    first, last)``), that ran through others (``runs``), or that failed of
    another cause in some (``rivals``), empty where ``last < first``; and the
    test, on the values of ``d'z`` of those rows, of whether the likelihood
    is known to rise. The curve rises only where ``allowed``, and surely
    somewhere in the interval of each failure that is ``sure`` (all of them
    by default: not one whose cause is not known). ``None`` where nothing is
    to be compared, or too much.

    The likelihood rises where, at an atom at which the curve does, a failure
    lies above every unit it is compared with, or a unit that ran through it
    lies below every failure. A rival below them does not tell: its cause may
    have no chance from there on. Nor does anything from the first atom on
    that no unit is known to have run through, where the curve is best
    infinite; nor a failure whose interval holds that atom (``reach`` is the
    last atom of each, its ``last`` by default), whose chance is then that of
    surviving to its start, whatever the hazard before, unless another cause
    strikes in between, which nothing assures."""
    m = allowed.size
    unit, first, last = fails
    sure = np.ones(unit.size, dtype=bool) if sure is None else sure
    length = last - first + 1
    if not length.size or length.sum() > _MOST_ROWS:
        return None
    where = np.repeat(np.arange(unit.size), length)
    atom = np.arange(where.size) - np.repeat(
        np.cumsum(length) - length, length
    )
    atom = atom + first[where]
    held = allowed[atom]
    where, atom = where[held], atom[held]
    empty = np.zeros(0, dtype=int)
    ran = [part[runs[2] >= runs[1]] for part in runs]
    other = (
        [empty, empty, empty]
        if rivals is None
        else [part[rivals[2] >= rivals[1]] for part in rivals]
    )
    k, certain = where.size, ran[0].size
    r_unit, r_first, r_last = (np.r_[a, b] for a, b in zip(ran, other))
    rows = (
        np.r_[atom, r_last].astype(float),
        Z[np.r_[unit[where], r_unit]],
        np.r_[np.zeros(k, int), np.ones(r_unit.size, int)],
        np.ones(k + r_unit.size),
        np.r_[atom, r_first] - 0.5,
        None,
    )

    end = min(1 + int(ran[2].max(initial=-1)), m - 1)
    gains = ((last if reach is None else reach) < end)[where]

    def rises(v: npt.NDArray) -> bool:
        most, least = np.full(m, -np.inf), np.full(m, np.inf)
        np.maximum.at(most, atom[gains], v[:k][gains])
        np.minimum.at(least, atom, v[:k])
        highest, lowest = np.full(m, -np.inf), np.full(m, np.inf)
        for i, (value, a, b) in enumerate(zip(v[k:], r_first, r_last)):
            at = slice(a, b + 1)
            highest[at] = np.maximum(highest[at], value)
            if i < certain:
                lowest[at] = np.minimum(lowest[at], value)
        apart = (highest > -np.inf) & (most > highest) | (lowest < least)
        # (the rise there is infinite, or the causes' shares of it)
        apart[end:] = False
        every = np.ones(unit.size, dtype=bool)
        np.logical_and.at(every, where, apart[atom])
        some = np.bincount(where, minlength=unit.size) > 0
        return bool(np.any(every & some & sure))

    return rows, rises
