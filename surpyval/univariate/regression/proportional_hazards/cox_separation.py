"""Whether a Cox partial likelihood has no finite maximum, and along
which combination of the coefficients (#728).

The partial likelihood is concave, so it has no finite maximum exactly
when it keeps increasing along some direction ``d`` of the coefficients
that is not flat (a flat one is aliased, see ``cox_ph._cox_aliased``).
Along ``beta + s d`` each event time's term tends, as ``s`` grows, to
the slope ``sum_D d'z - d_t max_R d'z`` (Efron or Breslow; ``D`` the
deaths, ``d_t`` their number, ``R`` the risk set), which is 0 when the
deaths all share the largest value of ``d'z`` in their risk set and
negative otherwise. The exact and Kalbfleisch-Prentice likelihoods ask
less: that each death's ``d'z`` be at least every survivor's, not that
the deaths agree. A direction meeting that at every event time, and
strictly somewhere (a survivor at risk below the deaths), is a monotone
likelihood: the complete separation of the events from the survivors
by the combination ``d'Z`` of the covariates.

The test of each coefficient's information alone (``cox_ph.
_diverged_columns``) sees such a run-off only when ``d`` is a single
column. Along a combination the fit went on to report a "verified"
maximum (#728: ``beta = (61.9, -247.6)`` with standard errors 0.6 and
0.5), and the verdict depended on where the search happened to stop,
and so on the order of the rows. :func:`runoff_direction` decides it
from the data alone.

**The proof.** :func:`proven_runoff` is what a fit *refuses* data on
(:func:`refuse_runoff`): a direction ``d`` along which no event time's term
ever falls and one rises for ever, from any coefficients, checked on every
row in exact arithmetic. Write ``v_i = d'z_i``.

- *The rows compared.* An event time ``t`` of a stratum compares its deaths
  with the rows of that stratum at risk at it, those with ``tl < t <= x``.
  A row that entered later, or left before the stratum's first event, is
  compared with nothing, and nothing is asked of its covariates.
- *Breslow's ties, and Efron's.* The term's slope along ``d`` is ``sum_D v -
  sum_k m_k``, one ``m_k`` for each death, a mean of ``v`` over the risk set
  weighted by the hazards (a death's weight reduced, never to 0, by Efron's
  correction). With the deaths level at ``v_D``, and no row at risk above
  them, every ``m_k <= v_D``: the slope is at least 0 whatever the
  coefficients, and above 0 if a row at risk lies below. Were the deaths not
  level, or a row above them, the slope's limit would be below 0: the term
  falls for ever, so nothing less will do.
- *Kalbfleisch and Prentice's ties, and the exact ones.* The first compare
  the deaths with every group of as many rows at risk, whose sum of ``v`` is
  at most the deaths' if each death is at or above each survivor; the deaths
  need not be level. So with the exact ones, the chance that the deaths come
  before the survivors: with the hazards divided by a number between the two
  (which changes no order) it rises as the deaths' grow and the survivors'
  shrink.
- *Counts and weights.* ``n`` units, or a weight ``w``, multiply a row's
  part of a term by a number above 0, which changes neither what is level
  nor what lies below. A row that counts for 0 is left out.
- *Fine and Gray's risk sets* keep the units that failed of another cause,
  with a weight above 0: such a row is at risk to the end (``x`` infinite,
  censored).
- *A frailty or random effect* multiplies a row's hazard by a number above
  0 that ``d`` does not move, so the partial likelihood rises along ``d`` at
  every value of the effects, and so do its penalised form and its mean over
  them.
- *A constant or repeated covariate* gives a direction that moves nothing:
  no row lies below, so it is no run-off (it is aliased, and is not among
  the columns looked at).

Numbers are read as the decimals they were written as, not centred or
scaled. A single column is compared as it stands; a combination, whose
``v`` would be rounded, is worked out again as fractions from the rows that
the linear programme leaves level (:func:`_exact_combination`), and tried on
every row. What the programme finds and the fractions do not confirm is
only a suspicion, on which a fit warns.
"""

from __future__ import annotations

import contextlib
import math
from collections.abc import Callable, Iterator, Sequence
from fractions import Fraction
from typing import Any, NamedTuple, NoReturn

import numpy as np
import numpy.typing as npt
from scipy.optimize import linprog

from surpyval.utils.no_maximum import NoFiniteMaximumError
from surpyval.utils.no_maximum_proof import (
    Model,
    direction_of,
    exactly,
    fractions_of,
    independent_rows,
    rows_of,
    solve_exactly,
)

from .._aliasing import describe_columns, fit_columns

#: The tie methods whose deaths at a time must share the largest ``d'z``
#: (the others ask only that each be at least the survivors').
_TIED_EQUAL = ("efron", "breslow")

#: The most cutting planes added in one round, and the most rounds.
_CUTS_PER_ROUND = 2000
_MAX_ROUNDS = 100


class _RiskSets:
    """The event times of every stratum laid end to end on one axis, and
    where each row sits on it.

    ``lo`` and ``hi`` are, per survivor row ``surv``, the first and last
    positions at which it is at risk as a survivor, and ``dead`` the
    death rows in time order, ``dead_at`` their positions. A row is at
    risk at the event times in ``(tl, x]`` (``cox_at_risk_mask``), and a
    death is a survivor before its own time.
    """

    def __init__(
        self,
        x: npt.NDArray,
        c: npt.NDArray,
        n: npt.NDArray,
        tl: npt.NDArray,
        strata: npt.NDArray | None,
    ) -> None:
        rows = len(x)
        lo = np.zeros(rows, dtype=int)
        hi = np.full(rows, -1, dtype=int)
        own = np.full(rows, -1, dtype=int)
        labels = np.zeros(rows, dtype=int) if strata is None else strata
        offset = 0
        for s in np.unique(labels):
            idx = np.flatnonzero((labels == s) & (n > 0))
            died = c[idx] == 0
            times = np.unique(x[idx][died])
            first = np.searchsorted(times, tl[idx], side="right")
            last = np.searchsorted(times, x[idx], side="right") - 1
            lo[idx] = offset + first
            hi[idx] = offset + last - died
            own[idx[died]] = offset + last[died]
            offset += times.size
        self.T = offset
        self.surv = np.flatnonzero(lo <= hi)
        self.lo, self.hi = lo[self.surv], hi[self.surv]
        dead = np.flatnonzero(own >= 0)
        order = np.argsort(own[dead], kind="stable")
        self.dead = dead[order]
        self.dead_at = own[self.dead]
        # Where each time's run of deaths starts and ends
        self.first = np.searchsorted(self.dead_at, np.arange(self.T))
        self.last = np.r_[self.first[1:], self.dead.size] - 1

    def deaths_range(self, v: npt.NDArray) -> tuple[npt.NDArray, ...]:
        """Per event time, the least and the largest ``v`` of its deaths,
        and the rows that have them."""
        key = self.dead[np.lexsort((v[self.dead], self.dead_at))]
        low, high = key[self.first], key[self.last]
        return v[low], low, v[high], high


def _range_argmin(
    values: npt.NDArray, lo: npt.NDArray, hi: npt.NDArray
) -> npt.NDArray:
    """For each range ``lo..hi`` (inclusive, ``lo <= hi``), the position
    of the least of ``values`` in it, by a sparse table."""
    table = [np.arange(values.size)]
    length = 1
    while 2 * length <= values.size:
        prev = table[-1]
        a, b = prev[:-length], prev[length:]
        table.append(np.where(values[b] < values[a], b, a))
        length *= 2
    k = np.floor(np.log2(hi - lo + 1)).astype(int)
    out = np.empty(lo.size, dtype=int)
    for level in np.unique(k):
        at = k == level
        row = table[level]
        a = row[lo[at]]
        b = row[hi[at] - (1 << int(level)) + 1]
        out[at] = np.where(values[b] < values[a], b, a)
    return out


def runoff_direction(
    x: npt.NDArray,
    Z: npt.NDArray,
    c: npt.NDArray,
    n: npt.NDArray,
    tl: npt.NDArray,
    strata: npt.NDArray | None,
    tie_method: str,
) -> tuple[npt.NDArray, bool] | None:
    """A direction of the coefficients along which the partial likelihood
    of the rows ``x, Z, c, n, tl`` (stratum labels ``strata``, or
    ``None``) keeps increasing without bound, scaled so that its largest
    component is 1 in size, and whether each of its columns runs off
    alone; ``None`` where there is no such direction, so that the maximum
    is finite. ``Z`` should hold only the identified columns (none
    aliased). Columns that run off alone are preferred to a combination:
    the direction is then +-1 at each of them.

    The combination is found by a linear programme in the direction ``d``
    alone (each covariate scaled to unit spread, ``|d_i| <= 1``): every
    survivor at risk at an event time at or below its deaths, the deaths
    level with each other for Efron and Breslow, and the total gap of the
    survivors below the deaths maximised. Those are as many constraints
    as pairs of a unit and an event time it is at risk at, so they are
    added as cutting planes, the ones the last direction broke, each
    round's check costing ``O(n log T)``.
    """
    n = np.asarray(n, dtype=float)
    Z = np.asarray(Z, dtype=float).reshape(len(x), -1)
    rs = _risk_sets(x, c, n, tl, strata)
    if Z.shape[1] == 0 or rs.T == 0 or rs.surv.size == 0:
        return None
    return _programme(rs, Z, n, tie_method in _TIED_EQUAL, True)


def _risk_sets(
    x: npt.ArrayLike,
    c: npt.ArrayLike,
    n: npt.ArrayLike,
    tl: npt.ArrayLike,
    strata: npt.NDArray | None,
) -> _RiskSets:
    return _RiskSets(
        np.asarray(x, dtype=float),
        np.asarray(c),
        np.asarray(n, dtype=float),
        np.asarray(tl, dtype=float),
        strata,
    )


def _spread(Z: npt.NDArray, n: npt.NDArray) -> tuple[npt.NDArray, ...]:
    """``Z`` centred and in units of each column's spread, and that."""
    Zc = Z - (n @ Z) / n.sum()
    scale = np.sqrt((n @ Zc**2) / n.sum())
    scale[~(scale > 0)] = 1.0
    return Zc / scale, scale


def _programme(
    rs: _RiskSets,
    Z: npt.NDArray,
    n: npt.NDArray,
    tied_equal: bool,
    columns_first: bool,
) -> tuple[npt.NDArray, bool] | None:
    """:func:`runoff_direction` on the risk sets ``rs``: the columns that
    run off alone (where ``columns_first``), then the linear programme."""
    p = Z.shape[1]
    Zs, scale = _spread(Z, n)

    def cuts(d: npt.NDArray) -> tuple[list, bool]:
        """The constraints ``d`` breaks, as pairs (row above, row below),
        the worst first, and whether some survivor is clearly below its
        deaths."""
        v = Zs @ d
        tol = 1e-7 * max(1.0, float(np.abs(v).max()))
        v_low, low, v_high, high = rs.deaths_range(v)
        where = _range_argmin(v_low, rs.lo, rs.hi)
        gap = v_low[where] - v[rs.surv]
        broken = np.flatnonzero(gap < -tol)
        pairs = [
            (int(rs.surv[j]), int(low[where[j]]), -gap[j])
            for j in broken.tolist()
        ]
        if tied_equal:
            spread = v_high - v_low
            pairs += [
                (int(high[t]), int(low[t]), spread[t])
                for t in np.flatnonzero(spread > tol).tolist()
            ]
        pairs.sort(key=lambda pair: -pair[2])
        # The widest gap of a survivor below a death, at the time with the
        # highest death of those it is at risk at
        top = v_high[_range_argmin(-v_high, rs.lo, rs.hi)] - v[rs.surv]
        return [pair[:2] for pair in pairs], bool(top.max() > 1e3 * tol)

    # The columns that run off alone, as the test of each coefficient's
    # information reports them, where there are some; together they are
    # a direction too (the directions of increase are a convex cone).
    alone = np.zeros(p)
    for i in range(p) if columns_first else ():
        for sign in (1.0, -1.0):
            d = np.zeros(p)
            d[i] = sign
            broken, strict = cuts(d)
            if strict and not broken:
                alone[i] = sign
                break
    if np.any(alone):
        return alone, True

    # The total gap, the sum over the event times, their survivors j and
    # their deaths k of n_j n_k (d'z_k - d'z_j): 0 at d = 0.
    n_s, n_d = n[rs.surv], n[rs.dead]
    D_t = np.bincount(rs.dead_at, weights=n_d, minlength=rs.T)
    N_t = np.zeros(rs.T + 1)
    np.add.at(N_t, rs.lo, n_s)
    np.add.at(N_t, rs.hi + 1, -n_s)
    N_t = np.cumsum(N_t)[: rs.T]
    # The deaths over each survivor's range of times
    D_cum = np.r_[0.0, np.cumsum(D_t)]
    reach = n_s * (D_cum[rs.hi + 1] - D_cum[rs.lo])
    cost = reach @ Zs[rs.surv] - (N_t[rs.dead_at] * n_d) @ Zs[rs.dead]
    planes = np.zeros((0, p))
    seen: set = set()
    for _ in range(_MAX_ROUNDS):
        res = linprog(
            cost,
            A_ub=planes if planes.size else None,
            b_ub=np.zeros(len(planes)) if planes.size else None,
            bounds=[(-1.0, 1.0)] * p,
            method="highs",
        )
        if res.status != 0:
            return None
        d = np.asarray(res.x, dtype=float)
        d[np.abs(d) < 1e-9] = 0.0
        if not np.any(d):
            return None
        broken, strict = cuts(d)
        if not broken:
            if not strict:
                return None
            direction = d / scale
            return direction / np.abs(direction).max(), False
        new = [pair for pair in broken if pair not in seen]
        if not new:
            # The solver's tolerance keeps breaking the planes it has
            return None
        new = new[:_CUTS_PER_ROUND]
        seen.update(new)
        above, below = np.array(new).T
        planes = np.vstack([planes, Zs[above] - Zs[below]])
    return None


def _holds(
    v: npt.NDArray, rs: _RiskSets, tied_equal: bool
) -> tuple[list[tuple[int, int]], bool]:
    """The pairs of rows ``(above, below)`` that break the conditions of a
    run-off for the values ``v`` of ``d'z``, compared as they are, and
    whether some survivor lies strictly below a death it is at risk with."""
    v_low, low, v_high, high = rs.deaths_range(v)
    where = _range_argmin(v_low, rs.lo, rs.hi)
    own = v[rs.surv]
    above = np.flatnonzero(own > v_low[where])
    broken = list(zip(rs.surv[above].tolist(), low[where[above]].tolist()))
    if tied_equal:
        apart = np.flatnonzero(v_high > v_low)
        broken += list(zip(high[apart].tolist(), low[apart].tolist()))
    top = v_high[_range_argmin(-v_high, rs.lo, rs.hi)]
    return broken, bool(np.any(own < top))


#: How near to level the programme leaves two rows, in the columns' spread,
#: that the exact arithmetic is to make level.
_LEVEL = 1e-6


def _exact_combination(
    rs: _RiskSets,
    Z: npt.NDArray,
    n: npt.NDArray,
    direction: npt.NDArray,
    tied_equal: bool,
    rises: Callable[[npt.NDArray], bool] | None = None,
) -> npt.NDArray | None:
    """The run-off next to ``direction``, worked out and tried on every row
    in exact arithmetic; ``None`` where there is none that can be shown to
    be one.

    The direction the programme ends on is fixed by rows it leaves level
    with each other. Those are made level exactly (in fractions, the
    covariates read as decimals), and the answer is tried: a row that is
    then on the wrong side by less than the programme's tolerance is made
    level too, one further off ends it."""
    use = np.flatnonzero(direction)
    Zs, scale = _spread(Z, n)
    d = (direction * scale)[use]
    d = d / np.max(np.abs(d))
    seems = Zs[:, use] @ d
    level = _LEVEL * max(1.0, float(np.abs(seems).max()))
    # In units near each column's spread, so that no part is lost
    unit = [Fraction(2) ** round(math.log2(s)) for s in scale[use]]
    guess = [
        exactly(v * float(u) / s).limit_denominator(10**9)
        for v, u, s in zip(d, unit, scale[use])
    ]
    known: dict[float, Fraction] = {}

    def number(value: float) -> Fraction:
        if value not in known:
            known[value] = exactly(value)
        return known[value]

    exact = [
        [number(value) / u for value, u in zip(row, unit)]
        for row in Z[:, use].tolist()
    ]

    def apart(pairs: list) -> list[tuple[list[Fraction]]]:
        rows = {
            tuple(a - b for a, b in zip(exact[i], exact[j])) for i, j in pairs
        }
        return [(list(row),) for row in sorted(rows) if any(row)]

    # The pairs the programme leaves level: each survivor with the lowest
    # death it is at risk with, and the deaths at a time with each other
    v_low, low, v_high, _ = rs.deaths_range(seems)
    where = _range_argmin(v_low, rs.lo, rs.hi)
    near = np.abs(v_low[where] - seems[rs.surv]) <= level
    pairs = list(zip(rs.surv[near].tolist(), low[where[near]].tolist()))
    if tied_equal:
        pairs += list(zip(rs.dead.tolist(), low[rs.dead_at].tolist()))
    held = [row for (row, *_) in independent_rows(apart(pairs))]
    for _ in range(_MAX_ROUNDS):
        found = solve_exactly(held, [{} for _ in held], guess)
        if found is None:
            return None
        parts = [value.get(None, Fraction(0)) for value in found]
        if not any(parts):
            return None
        totals = [
            sum((a * b for a, b in zip(row, parts)), Fraction(0))
            for row in exact
        ]
        rank = {t: k for k, t in enumerate(sorted(set(totals)))}
        ranks = np.array([rank[t] for t in totals])
        broken, strict = _holds(ranks, rs, tied_equal)
        if not broken:
            if not strict or not (rises is None or rises(ranks)):
                return None
            out = np.zeros(direction.size)
            out[use] = [float(p / u) for p, u in zip(parts, unit)]
            return out / np.abs(out).max()
        if any(seems[i] - seems[j] > level for i, j in broken):
            return None
        held += [row for (row,) in apart(broken[: use.size])]
    return None


#: The most comparisons that are looked at one by one.
_MOST_PAIRS = 20_000


def _by_every_pair(
    rs: _RiskSets, Z: npt.NDArray, tied_equal: bool
) -> npt.NDArray | None:
    """A run-off found and proven by
    :func:`~surpyval.utils.no_maximum_proof.direction_of` on every pair that
    is compared, for the data that :func:`_exact_combination` gives up on:
    covariates that tell the rows apart by a hair, within which the linear
    programme cannot say which rows are level. ``None`` too for more pairs
    than ``_MOST_PAIRS``."""
    if (rs.last - rs.first + 1).max() * (rs.hi - rs.lo + 1).sum() > (
        _MOST_PAIRS
    ):
        return None
    level = [
        (k, rs.dead[rs.first[t]])
        for k, t in zip(rs.dead.tolist(), rs.dead_at.tolist())
        if tied_equal and k != rs.dead[rs.first[t]]
    ]
    below = [
        (j, k)
        for j, a, b in zip(rs.surv.tolist(), rs.lo, rs.hi)
        for t in range(a, b + 1)
        for k in rs.dead[
            rs.first[t] : (rs.first[t] if tied_equal else rs.last[t]) + 1
        ].tolist()
    ]
    of, to = np.array(level + below).T
    high = np.full(of.size, np.inf)
    high[: len(level)] = 1.0
    apart = Z[of] - Z[to]
    out = np.zeros(Z.shape[1])
    use = np.flatnonzero(np.any(apart != 0, axis=0))
    if not use.size:
        return None
    d = direction_of(
        Model(constant=False),
        rows_of(np.ones(of.size), high, apart[:, use]),
        lambda: np.subtract(
            fractions_of(Z[of][:, use]), fractions_of(Z[to][:, use])
        ),
    )
    if d is None:
        return None
    out[use] = d
    return out / np.abs(out).max()


def proven_runoff(
    x: npt.ArrayLike,
    Z: npt.ArrayLike,
    c: npt.ArrayLike,
    n: npt.ArrayLike,
    tl: npt.ArrayLike,
    strata: npt.NDArray | None = None,
    tie_method: str = "breslow",
    rises: Callable[[npt.NDArray], bool] | None = None,
) -> tuple[npt.NDArray, bool] | None:
    """:func:`runoff_direction` for a fit that *refuses* data on its
    answer: proven in exact arithmetic on the covariates ``Z`` as given
    (the proof is in the module's docstring), because the linear programme
    works to a tolerance of 1e-7 of a covariate's spread, within which a
    covariate can fall just short of separating the events. ``None`` where
    none is proven, which leaves the data to the fit.

    The columns that run off alone are the answer where there are some,
    +-1 at each; else a combination, its largest part 1 in size. ``rises``
    is what else the values of ``d'z`` (in the order of the rows, to be
    compared only) have to meet for the likelihood to rise along ``d``,
    where a survivor below a death is not enough.

    Examples
    --------
    Nothing failed where the covariate is 1, so its coefficient runs off
    to minus infinity:

    >>> import numpy as np
    >>> from surpyval.univariate.regression.proportional_hazards import (
    ...     cox_separation,
    ... )
    >>> x, c = np.array([1.0, 2.0, 3.0, 3.0]), np.array([0, 0, 1, 1])
    >>> Z = np.array([[0.0], [0.0], [1.0], [0.0]])
    >>> cox_separation.proven_runoff(x, Z, c, np.ones(4), np.zeros(4))
    (array([-1.]), True)
    """
    n = np.asarray(n, dtype=float)
    if not n.size:
        return None
    Z = np.asarray(Z, dtype=float).reshape(n.size, -1)
    rs = _risk_sets(x, c, n, tl, strata)
    if Z.shape[1] == 0 or rs.T == 0 or rs.surv.size == 0:
        return None
    tied_equal = tie_method in _TIED_EQUAL
    alone = np.zeros(Z.shape[1])
    for i, column in enumerate(Z.T):
        for sign in (1.0, -1.0):
            v = sign * column
            broken, strict = _holds(v, rs, tied_equal)
            if strict and not broken and (rises is None or rises(v)):
                alone[i] = sign
    if np.any(alone):
        return alone, True
    if Z.shape[1] == 1:
        return None
    found = _programme(rs, Z, n, tied_equal, False)
    proven = None
    if found is not None:
        proven = _exact_combination(rs, Z, n, found[0], tied_equal, rises)
    if proven is None:
        proven = _by_every_pair(rs, Z, tied_equal)
        if proven is not None and rises is not None:
            # (values that the rounding may have parted are level)
            v = Z @ proven
            order = np.argsort(v)
            step = np.diff(v[order]) > 1e-12 * np.max(np.abs(Z) @ abs(proven))
            v[order] = np.cumsum(np.r_[False, step])
            if not rises(v):
                return None
    return None if proven is None else (proven, False)


# -- the refusal --------------------------------------------------------------


#: The ways out for a covariate that marks a group, or any other.
LEAVE_OUT = (
    "If it marks a group in which nothing failed, merge that group with "
    "another, or leave the covariate out"
)


class Runoff(NamedTuple):
    """A proven run-off, as the refusal of the data says it, kept on the
    error (``error.runoff``) for a fit that made this one to say it in its
    own names and with its own ways out (:func:`refused_as`)."""

    #: The direction over the columns of ``Z``, and whether each of its
    #: columns runs off alone (:func:`proven_runoff`).
    direction: npt.NDArray
    alone: bool
    #: What rises, what fails, and the units each failure is compared with.
    what: str = "the partial likelihood"
    event: str = "every failure"
    among: str = "the units at risk"
    #: Whether a coefficient lengthens the lives (that of proportional odds
    #: is on the odds of surviving): it then runs off the other way.
    lengthens: bool = False
    #: Whether the likelihood is only proven never to fall along the
    #: direction, so that no coefficient is the *single* best one.
    level: bool = False


def _named(columns: npt.NDArray, names: Sequence[str] | None) -> list[str]:
    if names is None:
        return [f"column {j} of Z" for j in columns.tolist()]
    return [repr(str(names[j])) for j in columns.tolist()]


def _listed(parts: list[str]) -> str:
    if len(parts) < 2:
        return "".join(parts)
    return ", ".join(parts[:-1]) + " and " + parts[-1]


def runoff_message(
    runoff: Runoff, names: Sequence[str] | None, ways: str
) -> str:
    """The refusal of data with the proven ``runoff``: which coefficients
    run off and which way, what in the data makes them, and the ``ways``
    out. ``names`` are those of every column, ``None`` where the user gave
    none.

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval.univariate.regression.proportional_hazards import (
    ...     cox_separation,
    ... )
    >>> print(cox_separation.runoff_message(
    ...     cox_separation.Runoff(np.array([0.0, -1.0]), True),
    ...     ["age", "drug"],
    ...     "Leave it out.",
    ... ))  # doctest: +NORMALIZE_WHITESPACE
    No finite maximum: the partial likelihood keeps increasing as the
    coefficient of 'drug' runs off to -infinity, so there is no best
    estimate (every failure has the lowest value of 'drug' among the units
    at risk). Leave it out.
    """
    direction = np.asarray(runoff.direction, dtype=float)
    off = np.flatnonzero(direction)
    them = _named(off, names)
    signs = direction[off]
    if runoff.alone:
        ways_off, why = [], []
        for sign, to, which in (
            (1.0, "+infinity", "highest"),
            (-1.0, "-infinity", "lowest"),
        ):
            these = [name for name, s in zip(them, signs) if s == sign]
            if not these:
                continue
            if runoff.lengthens:
                to = "-infinity" if sign > 0 else "+infinity"
            many = len(these) > 1
            off_to = f"run{'s' * (not many)} off to {to}"
            if runoff.level:
                off_to = f"towards {to}"
            ways_off.append(
                f"the coefficient{'s' * many} of {_listed(these)} {off_to}"
            )
            why.append(f"the {which} value of {_listed(these)}")
        runs, has = " and ".join(ways_off), " and ".join(why)
    else:
        runs = (
            f"the coefficients of {_listed(them)} "
            f"{'' if runoff.level else 'run off '}together, in the "
            "proportion "
            + " : ".join(
                f"{float(-s if runoff.lengthens else s):.3g}" for s in signs
            )
            + " (none does alone)"
        )
        has = "the highest value of"
        for k, (s, name) in enumerate(zip(signs.tolist(), them)):
            first = " -" if s < 0 else " "
            has += first if k == 0 else (" - " if s < 0 else " + ")
            has += f"{abs(s):.3g} x {name}"
    if runoff.level:
        ways = ways.replace(
            LEAVE_OUT,
            "Look at units of every group at the same ages, or leave the "
            "covariate out",
        )
        return (
            f"No single best fit: whatever fits best, moving {runs}, never "
            "fits worse, so the data may not tell such values apart "
            f"({runoff.event} has {has} among {runoff.among}). {ways}"
        )
    return (
        f"No finite maximum: {runoff.what} keeps increasing as {runs}, so "
        f"there is no best estimate ({runoff.event} has {has} among "
        f"{runoff.among}). {ways}"
    )


def refuse_runoff(
    runoff: Runoff, ways: str, names: Sequence[str] | None = None
) -> NoReturn:
    """Refuse data with the proven ``runoff``
    (:class:`~surpyval.utils.no_maximum.NoFiniteMaximumError`), in the names
    of the columns of the fit in progress unless ``names`` are given."""
    given = fit_columns() if names is None else names
    if given is not None and len(given) != np.size(runoff.direction):
        given = None
    error = NoFiniteMaximumError(runoff_message(runoff, given, ways))
    error.runoff = runoff
    raise error


def refuse_if_separated(
    rows: tuple,
    ways: str,
    tie_method: str = "breslow",
    kept: npt.NDArray | None = None,
    names: Sequence[str] | None = None,
    rises: Callable[[npt.NDArray], bool] | None = None,
    **said: Any,
) -> None:
    """Refuse (:func:`refuse_runoff`) the ``rows``, ``(x, Z, c, n, tl,
    strata)``, where a run-off is proven (:func:`proven_runoff`), unless the
    caller wants such data fitted all the same (a bootstrap, which counts
    them: :func:`~surpyval.univariate.regression._no_maximum.\
refusal_wanted`). ``kept`` are the columns of ``Z`` that are free to run
    off (all by default: not the aliased ones, nor any that a penalty holds
    back), ``rises`` as for :func:`proven_runoff` (data on which the
    likelihood is only known never to fall are refused as having no *single*
    best fit), and ``said`` what of :class:`Runoff` is said differently."""
    from .._no_maximum import refusal_wanted

    if not refusal_wanted():
        return
    x, Z, c, n, tl, strata = rows
    Z = np.asarray(Z, dtype=float)
    if not len(Z):
        return
    Z = Z.reshape(len(Z), -1)
    free = np.arange(Z.shape[1]) if kept is None else kept
    rows = x, Z[:, free], c, n, tl, strata, tie_method
    found = proven_runoff(*rows)
    if found is not None and rises is not None:
        # The conditions met, the likelihood never falls: whether it rises
        risen = proven_runoff(*rows, rises)
        said = {**said, "level": risen is None}
        found = found if risen is None else risen
    if found is not None:
        direction = np.zeros(Z.shape[1])
        direction[free] = found[0]
        refuse_runoff(Runoff(direction, found[1], **said), ways, names)


#: Those of a penalised fit that leaves such a coefficient unpenalised.
PENALISE_IT = (
    "Give it a penalizer above 0, which keeps the coefficient finite, or "
    "leave the covariate out."
)


def unpenalised(penalizer: Any, p: int) -> npt.NDArray:
    """The columns, of ``p``, that ``penalizer`` leaves unpenalised."""
    try:
        size = np.broadcast_to(np.asarray(penalizer, dtype=float), (p,))
    except (TypeError, ValueError):
        # (refused by the fit, in its words)
        return np.zeros(0, dtype=int)
    return np.flatnonzero(size == 0)


@contextlib.contextmanager
def refused_as(
    ways: str,
    names: Sequence[str] | None = None,
    **said: str,
) -> Iterator[None]:
    """For a model that fits a Cox model inside: where that fit is refused
    for a run-off, the refusal in this model's own terms -- the ``names`` of
    its columns, its ``ways`` out, and what else of :class:`Runoff` it says
    differently. Any other error passes as it is.

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval import CoxPH
    >>> from surpyval.univariate.regression.proportional_hazards import (
    ...     cox_separation,
    ... )
    >>> try:
    ...     with cox_separation.refused_as("Leave it out.", ["group"]):
    ...         CoxPH.fit([1, 2, 3, 3], [0, 0, 1, 0], c=[0, 0, 1, 1])
    ... except ValueError as error:
    ...     print(str(error).split("(")[1])
    every failure has the lowest value of 'group' among the units at risk). \
Leave it out.
    """
    try:
        yield
    except NoFiniteMaximumError as error:
        runoff = getattr(error, "runoff", None)
        if runoff is None:
            raise
        found = runoff._replace(**said)
    else:
        return
    refuse_runoff(found, ways, names)


def describe_runoff(
    direction: npt.NDArray, alone: bool, columns: npt.NDArray, among: str
) -> str:
    """What the data have along a run-off ``(direction, alone)`` of
    :func:`runoff_direction`, for the message of a fit: ``columns`` are
    the columns of ``Z`` the direction is over, and ``among`` the units
    each failure is compared with.

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval.univariate.regression.proportional_hazards import (
    ...     cox_separation,
    ... )
    >>> cox_separation.describe_runoff(
    ...     np.array([-1.0, 0.0]), True, np.array([0, 2]), "all the units"
    ... )
    'every failure has the lowest value of column 0 among all the units'
    >>> cox_separation.describe_runoff(
    ...     np.array([-1.0, 0.5]), False, np.array([0, 2]), "all the units"
    ... )
    'every failure has the highest value of -1 x column 0 + 0.5 x column 2 \
among all the units'
    """
    columns = np.asarray(columns)
    if alone:
        parts = []
        for sign, which in ((1.0, "highest"), (-1.0, "lowest")):
            off = columns[direction == sign]
            if off.size:
                each = "column" if off.size == 1 else "each of columns"
                parts.append(
                    f"{which} value of {each} {describe_columns(off)}"
                )
        what = " and the ".join(parts)
    else:
        what = "highest value of " + " + ".join(
            f"{float(direction[k]):.3g} x column {describe_columns([col])}"
            for k, col in enumerate(columns)
            if direction[k]
        )
    return f"every failure has the {what} among {among}"


#: How far a unit's linear predictor may be from the average unit's
#: before the fit asks the data whether its likelihood runs off (#728)
FAR = 20.0

#: The largest Newton decrement, ``sqrt(score' info^-1 score)``, at an
#: answer of Newton-Raphson's that the fit takes without asking the data
#: whether the likelihood runs off (#746).
#:
#: Why that, with an information not collapsed
#: (:func:`information_collapsed`), rules a run-off out. Along a run-off
#: direction ``d`` every event time's term rises: its deaths have the
#: largest ``d'z`` of its risk set (each death at least the survivors',
#: for the exact and KP methods; risk sets weighted, for Fine-Gray), so
#: its slope is the deaths' ``d'z`` less the risk set's weighted mean, at
#: least 0. Its curvature is the weighted variance of ``d'z`` (of the
#: subsets' sums for KP), and as every value lies within ``G`` below the
#: deaths', the variance is at most ``G`` times the slope (``d G`` for d
#: tied deaths): along ``d`` the information is at most ``G`` times the
#: slope ``f'``. By Cauchy-Schwarz the decrement ``lam`` has ``lam^2 >=
#: f'^2 / (d' info d) >= f' / G``, so the information along ``d`` is at
#: most ``G^2 lam^2``. At the start (every weight alike) the risk set
#: where a survivor lies ``G`` below a death has a variance of at least
#: ``G^2 / (2 N)``, ``N`` the units (counted by ``n``, over the least
#: ``n``). An information not collapsed keeps 1e-4 of that, so ``1e-4 /
#: (2 N) <= lam^2 <= 1e-12``: a run-off can pass only with ``N`` above
#: 5e7 (and a risk set as lopsided as that bound). Every other answer
#: (the root-finder's, BFGS's) is suspect: BFGS stopped where the score
#: was below the verification's tolerance in the units of a covariate
#: spanning 1e-7, with every unit within 2 of the average and the
#: information at 0.29 of the start's, and the fit reported a verified
#: maximum of a likelihood with none. A search far out, where the
#: information underflows, is suspect too.
DECREMENT = 1e-6


def newton_converged(res: Any) -> bool:
    """Whether Newton-Raphson's answer ``res`` has a decrement of at most
    ``DECREMENT``: it converged, to its own tolerance at most that."""
    score, hess = np.atleast_1d(res.jac), np.atleast_2d(res.hess)
    try:
        lam2 = float(score @ np.linalg.solve(hess, score))
    except np.linalg.LinAlgError:
        return False
    return bool(abs(lam2) <= DECREMENT**2)


def information_collapsed(
    info: npt.NDArray, info_at_start: npt.NDArray
) -> bool:
    """Whether the information has fallen, in some direction of the
    coefficients, below 1e-4 of what it was at the start (the least
    eigenvalue of ``info`` relative to ``info_at_start``): the sign of a
    run-off along a combination of them, which a maximum's information,
    however strong the effects, does not show. The data then say whether
    it is one (:func:`runoff_direction`)."""
    try:
        L = np.linalg.cholesky(np.atleast_2d(info_at_start))
        half = np.linalg.solve(L, np.atleast_2d(info))
        relative = np.linalg.solve(L, half.T)
        least = np.linalg.eigvalsh(0.5 * (relative + relative.T))[0]
    except np.linalg.LinAlgError:
        return True
    return not least >= 1e-4
