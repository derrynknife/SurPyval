"""
The expected number of further events of units part-way through their
lives, calculated rather than simulated.

``_repair_counts`` and ``_g1_counts`` give the expected count of a unit from
new. A unit that has a history (:class:`UnitStates`) differs from a new one
only up to its next failure, and in the state that failure leaves it in, so
the same solvers apply, started elsewhere:

- where the next gap depends on the last failure's time alone, the same
  equation on a clock started now, with the unit's own chance of a next
  failure;
- where the virtual age is the state, the count to come is already known at
  every age: it is read at the unit's;
- under ARI with full memory, the share of the intensity removed starts at
  the unit's in place of 0;
- with a memory of several failures, the points start from the unit's own
  last few;
- under G1, a unit's next failure leaves a new process with every gap
  stretched by the same factor, so the count from new is averaged over the
  time of that failure.

Where infinitely many failures can fit in the time ahead (G1 with ``q < 0``,
Kijima II with ``q > 1``, a lifetime whose longest value the repairs let the
age reach) the expected number is infinite, and the chance of each number is
found all the same: they add up to 1 less that of infinitely many.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.special import ndtri
from scipy.stats import poisson

from surpyval.recurrent.renewal import (
    _g1_counts,
    _memory_counts,
    _repair_counts,
)
from surpyval.recurrent.renewal._repair_counts import (
    LastFailureCount,
    NoDirectCount,
    ReductionCount,
    VirtualAgeCount,
)
from surpyval.recurrent.renewal._settling import NotResolved, settle

if TYPE_CHECKING:
    from surpyval.recurrent.renewal.renewal_model import UnitStates

#: The change of the last refinement at which a count has settled.
TOL = 1e-5
#: The same for the chance of each number of failures or fewer. (Averaged
#: over 10,000 simulated futures, a chance is known to within 5e-3.)
CHANCE_TOL = 3e-4
#: The levels of ``_memory_counts`` tried for them.
_CHANCE_LEVELS = (2, 3, 4, 5, 6)
#: The chance of a finite number of failures below which their mean is not
#: given, where the rest have infinitely many: it is what is left between two
#: numbers near 1, each known to about 1e-5.
LEAST_FINITE = 1e-3
#: The level at which the time of a runaway is found.
_ASYMPTOTE_LEVEL = 3


def refusal(model: Any) -> str:
    """Why the model's expected count from a state is not calculated, or an
    empty string if it is."""
    if model._family() == "GeneralizedOneRenewal":
        if getattr(model.model.dist, "discrete", False):
            return "the lifetime is discrete"
        return ""
    return _repair_counts.refusal(model)


def is_infinite(
    model: Any, states: "UnitStates", span: np.ndarray
) -> np.ndarray:
    """``(units, times)``: where the expected number of failures over
    ``(now, now + span]`` is infinite. Raises :class:`NoDirectCount` where
    :func:`refusal` gives a reason: it is not known."""
    ahead = span > 0
    if model._family() == "GeneralizedOneRenewal":
        life = _g1_counts.Lifetime(model.model)
        ratio = 1.0 + float(model.restoration)
        after = life.infinite_after(ratio)  # (of a new unit)
        if np.isinf(after):
            return np.zeros(span.shape, dtype=bool)
        first = np.maximum(states.scale * life.start - states.since_failure, 0)
        rest = states.scale * ratio * after
        return np.asarray(ahead & (span > (first + rest)[:, None]))
    start = _repair_counts.infinite_from(model)
    if np.isinf(start):
        return np.zeros(span.shape, dtype=bool)
    if _repair_counts.certain_from(model) > start:
        # (from when a first failure is possible, at the unit's age)
        return np.asarray(ahead & (states.age[:, None] + span >= start))
    return np.asarray(ahead & (states.now[:, None] + span >= start))


def is_certain(
    model: Any, states: "UnitStates", span: np.ndarray
) -> np.ndarray:
    """``(units, times)``: where infinitely many failures over
    ``(now, now + span]`` are certain, for the models where that is a set
    time (a bounded lifetime that the repairs use up). Raises as
    :func:`is_infinite` does."""
    if model._family() == "GeneralizedOneRenewal":
        return np.zeros(span.shape, dtype=bool)
    sure = _repair_counts.certain_from(model)
    if np.isinf(sure):
        return np.zeros(span.shape, dtype=bool)
    return np.asarray((span > 0) & (states.now[:, None] + span >= sure))


def expected_ahead(
    model: Any, states: "UnitStates", span: np.ndarray, tol: float = TOL
) -> np.ndarray:
    """``(units, times)``: the expected number of failures of each unit of
    ``states`` over ``(now, now + span]``, ``span`` one row a unit; ``inf``
    where it is infinite.

    Raises :class:`NoDirectCount` where :func:`refusal` gives a reason, and
    :class:`NotResolved` where the calculation does not settle."""
    reason = refusal(model)
    if reason:
        raise NoDirectCount(reason)
    span = np.asarray(span, dtype=float)
    endless = is_infinite(model, states, span)
    if endless.any():
        rest = np.where(endless, 0.0, span)
        return np.where(endless, np.inf, expected_ahead(model, states, rest))
    out = np.zeros(span.shape)
    if not np.any(span > 0):
        return out
    if states.intensity_ratio is not None:
        for rows, plain, own in _plain_units(model, states):
            out[rows] = expected_ahead(plain, own, span[rows], tol)
        return out
    if model._family() == "GeneralizedOneRenewal":
        return _stretched(model, states, span, tol)
    if _repair_counts._is_minimal(model):
        return np.vstack(
            [
                model._next_failure_hazard(states.take(np.array([k])), row)[0]
                for k, row in enumerate(span)
            ]
        )
    key = np.c_[states.now, states.since_failure, states.reduction, span]
    if _repair_counts._last_failure_solver(model, 1.0) is not None:
        solve: Callable = _by_last_failure
    elif _repair_counts._by_memory(model):
        solve = _by_last_failures
        key = np.c_[key, _last_failures(states, int(model.m))]
    elif model._family() == "ARI":
        solve = _by_reduction
    else:
        return _by_age(model, states, span, tol)
    # Units in the same state (all those with no failure and one age, say)
    # have the same count.
    _, rows, back = np.unique(
        key, axis=0, return_index=True, return_inverse=True
    )
    found = np.zeros((rows.size, span.shape[1]))
    for j, k in enumerate(rows):
        ahead = span[k] > 0
        if ahead.any():
            at, order = np.unique(span[k][ahead], return_inverse=True)
            value, change = solve(model, states.take(np.array([k])), at, tol)
            _check(change, tol)
            found[j, ahead] = np.maximum.accumulate(np.maximum(value, 0.0))[
                order
            ]
    out[:] = found[np.ravel(back)]
    return out


def _plain_units(
    model: Any, states: "UnitStates"
) -> Iterator[tuple[np.ndarray, Any, "UnitStates"]]:
    """The units of a model with covariates: those of one intensity ratio
    are units of one plain model. Their rows, that model and their states."""
    assert states.intensity_ratio is not None
    for ratio in np.unique(states.intensity_ratio):
        rows = np.flatnonzero(states.intensity_ratio == ratio)
        plain = model._plain_at(float(ratio))
        # (its own states: an ARI reduction is a sum of its intensities)
        own = plain._state_of(
            None, [states.failures[k] for k in rows], states.now[rows]
        )
        yield rows, plain, own


def chances_ahead(
    model: Any, states: "UnitStates", span: np.ndarray, tol: float = CHANCE_TOL
) -> tuple[list[list[np.ndarray]], list[list[np.ndarray]]]:
    """
    The probabilities of 0, 1, 2, ... failures of each unit of ``states``
    over ``(now, now + span]``, and over each period from one ``span`` to the
    next (``span`` one row a unit, not decreasing along it): two lists, one
    entry a unit, of a list with one array for each span. What the chances of
    a span lack of 1 is that of infinitely many: those of a period include
    the chance that they came before it.

    Raises as :func:`expected_ahead` does.
    """
    reason = refusal(model)
    if reason:
        raise NoDirectCount(reason)
    span = np.asarray(span, dtype=float)
    if states.intensity_ratio is not None:
        of_all: list = [None] * len(span)
        for rows, plain, own in _plain_units(model, states):
            for k, *both in zip(
                rows, *chances_ahead(plain, own, span[rows], tol)
            ):
                of_all[k] = both
        return [one[0] for one in of_all], [one[1] for one in of_all]
    key = np.c_[
        states.now,
        states.since_failure,
        states.reduction,
        states.after_repair,
        states.scale,
        span,
    ]
    if _repair_counts._by_memory(model):
        key = np.c_[key, _last_failures(states, int(model.m))]
    _, rows, back = np.unique(
        key, axis=0, return_index=True, return_inverse=True
    )
    new = _new_unit(model)
    found = [
        _unit_chances(model, states.take(np.array([k])), span[k], tol, new)
        for k in rows
    ]
    back = np.ravel(back)
    return [found[j][0] for j in back], [found[j][1] for j in back]


def _unit_chances(
    model: Any,
    state: "UnitStates",
    span: np.ndarray,
    tol: float,
    numbers: "_g1_counts.Numbers | None",
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """:func:`chances_ahead` of one unit, with :func:`_new_unit`'s."""
    none, endless = np.ones(1), np.zeros(1)
    ends = np.unique(span[span > 0])
    if model._family() != "GeneralizedOneRenewal":
        # (from here on infinitely many are certain)
        certain = _repair_counts.certain_from(model) - float(state.now[0])
        beyond = ends[ends >= certain]
        ends = ends[ends < certain]
    else:
        beyond = ends[:0]
    total: list[np.ndarray] = []
    each: list[np.ndarray] = []
    if not ends.size:
        pass
    elif (
        model._family() != "GeneralizedOneRenewal"
        and _repair_counts._is_minimal(model)
    ):
        mean = model._next_failure_hazard(state, ends)[0]
        total = [_poisson(m) for m in mean]
        each = [_poisson(m) for m in np.diff(mean, prepend=0.0)]
    else:
        now = float(state.now[0])
        solver = _points(model, now + float(ends[-1]), numbers)
        last = None
        for level in _CHANCE_LEVELS:
            rows = solver.chances(now + ends, level, now, state.failures[0])
            found = [-np.diff(np.r_[1.0, f]) for part in rows for f in part]
            away = [f[-1] for part in rows for f in part]
            change = np.inf
            if last is not None:
                change = max(_most_apart(a, b) for a, b in zip(found, last))
            last = found
            if change <= tol:
                break
        _check(change, tol)
        # (chances that differ by next to nothing can come out below 0)
        found = [np.maximum(f, 0.0) for f in found]
        # (none of them has any where infinitely many are certain)
        found = [
            f * ((1.0 - a) / f.sum()) if a < 1.0 and f.any() else endless
            for f, a in zip(found, away)
        ]
        total, each = found[: ends.size], found[ends.size :]
    total = total + [endless] * beyond.size
    each = each + [endless] * beyond.size
    # A period that ends where it starts, past the unit's limit, has none.
    place = np.searchsorted(np.r_[ends, beyond], span)
    new = np.diff(span, prepend=0.0) > 0
    return (
        [total[j] if h > 0 else none for j, h in zip(place, span)],
        [each[j] if some else none for j, some in zip(place, new)],
    )


def finite_part(
    model: Any, times: np.ndarray, level: int = 2
) -> tuple[np.ndarray, np.ndarray]:
    """The chance that a new unit has had infinitely many failures by each of
    the increasing ``times``, and the expected number if it has not (``nan``
    where a finite number is less likely than ``LEAST_FINITE``), at one
    ``level`` of ``_memory_counts``."""
    out, endless = np.full(times.shape, np.nan), np.ones(times.shape)
    if model._family() == "GeneralizedOneRenewal":
        life = _g1_counts.Lifetime(model.model)
        if life.discrete:
            ratio = 1.0 + float(model.restoration)
            rows = [_g1_counts.at_least(life, ratio, float(t)) for t in times]
            away = np.array([row[-1] for row in rows])
            some = np.array([(row[1:] - row[-1]).sum() for row in rows])
            finite = 1.0 - away
            return away, np.where(
                finite > LEAST_FINITE,
                some / np.maximum(finite, LEAST_FINITE),
                out,
            )
        at = np.ones(times.shape, dtype=bool)
    else:
        at = times < _repair_counts.certain_from(model)
    if at.any():
        solver = _points(model, float(times[at][-1]), _new_unit(model))
        found = solver.march(times[at], level, by_number=True)
        some = (found - solver.lost[:, None]).sum(axis=1)
        finite = 1.0 - solver.lost
        endless[at] = np.clip(solver.lost, 0.0, 1.0)
        out[at] = np.where(
            finite > LEAST_FINITE,
            some / np.maximum(finite, LEAST_FINITE),
            out[at],
        )
    return endless, out


def asymptote(model: Any, p: np.ndarray) -> np.ndarray:
    """The times by which a new unit has had infinitely many failures with
    each of the probabilities ``p``: ``inf`` where it never has.

    Raises as :func:`expected_ahead` does."""
    if model._family() == "GeneralizedOneRenewal":
        life = _g1_counts.Lifetime(model.model)
        ratio = 1.0 + float(model.restoration)
        if np.isinf(life.infinite_after(ratio)):
            return np.full(p.shape, np.inf)
        pile = _g1_counts.PileUp(life, ratio)
        if pile.available:
            return np.array([pile.qf(float(q)) for q in p])
        # The sum of a thousand or more gaps that matter: normal, but for some
        # thousandths of its spread, which is itself a small part of it.
        mean, var = float(model.model.mean()), float(model.model.var())
        if not np.isfinite(mean + var):
            raise NotResolved
        return np.asarray(
            mean / (1.0 - ratio) + np.sqrt(var / (1.0 - ratio**2)) * ndtri(p)
        )
    reason = _repair_counts.refusal(model)
    if reason:
        raise NoDirectCount(reason)
    start = _repair_counts.infinite_from(model)
    end = _repair_counts.certain_from(model)
    if not end > start:
        return np.full(p.shape, start)  # (every unit at the same time)

    def by(times: np.ndarray, level: int) -> np.ndarray:
        solver = _points(model, float(times[-1]), None)
        solver.march(times, level, by_number=True)
        return np.maximum.accumulate(solver.lost)

    def read(times: np.ndarray, chance: np.ndarray) -> np.ndarray:
        # (the spread of a sum of many gaps: near a straight line so drawn)
        some = (chance > 1e-9) & (chance < 1.0 - 1e-9)
        times, chance = times[some], chance[some]
        rising = np.r_[True, np.diff(chance) > 0][: chance.size]
        if rising.sum() < 2:
            raise NotResolved
        z, x = ndtri(chance[rising]), times[rising]
        at = np.clip(ndtri(p), z[0], z[-1])
        return np.asarray(PchipInterpolator(z, x)(at))

    # Roughly where, then closer at a few times around each.
    sure = end * (1.0 - 1e-9)
    last = min(2.0 * float(model.model.qf(0.5)), sure)
    while last < sure and by(np.array([last]), 0)[0] <= p.max():
        last = min(1.5 * last, sure)
    grid = last * np.linspace(0.0, 1.0, 25)[1:]
    rough = read(grid, by(grid, 0))
    near = rough[:, None] + 0.5 * grid[0] * np.arange(-2, 3)
    times = np.unique(np.clip(near, 1e-3 * grid[0], last))
    return read(times, by(times, _ASYMPTOTE_LEVEL))


def _new_unit(model: Any) -> "_g1_counts.Numbers | None":
    """The chances of each number for a new unit at every time, where they
    are those of a unit that has just failed: G1 with ``q < 0``."""
    if model._family() != "GeneralizedOneRenewal":
        return None
    ratio = 1.0 + float(model.restoration)
    if ratio >= 1.0:
        return None
    return _g1_counts.Numbers(_g1_counts.Lifetime(model.model), ratio)


def _points(
    model: Any, horizon: float, numbers: "_g1_counts.Numbers | None"
) -> _memory_counts.MemoryCount:
    """The solver by weighted points, for every repair that is not minimal."""
    if model._family() == "GeneralizedOneRenewal":
        hazard, rate, ends = _repair_counts._lifetime(model)
        ratio = 1.0 + float(model.restoration)
        return _memory_counts.StretchCount(hazard, rate, ratio, ends, numbers)
    return _repair_counts.memory_solver(model, horizon)


def _poisson(mean: float) -> np.ndarray:
    top = int(mean + 10.0 * np.sqrt(mean)) + 40
    chance: np.ndarray = poisson.pmf(np.arange(top), mean)
    return chance


def _most_apart(a: np.ndarray, b: np.ndarray) -> float:
    """The most the chance of any number of failures or fewer differs."""
    size = max(a.size, b.size)
    a, b = (np.r_[z, np.zeros(size - z.size)] for z in (a, b))
    return float(np.max(np.abs(np.cumsum(a - b))))


def _check(change: float, tol: float) -> None:
    # (a refinement that moved the answer by ten times the tolerance has
    # still settled it far closer than a simulation would)
    if not change <= 10.0 * tol:
        raise NotResolved


def _by_last_failure(
    model: Any, state: "UnitStates", at: np.ndarray, tol: float
) -> tuple[np.ndarray, float]:
    """One unit whose next gap depends on the last failure's time alone."""
    now = float(state.now[0])
    new = _repair_counts._last_failure_solver(model, now + float(at[-1]))
    assert new is not None

    def survive(s: np.ndarray, t: np.ndarray) -> np.ndarray:
        return new.survive(now + s, now + t)

    def first(t: np.ndarray) -> np.ndarray:
        gained = model._next_failure_hazard(state, np.ravel(t))[0]
        return -np.expm1(-gained).reshape(np.shape(t))

    def corners(t: float) -> np.ndarray:
        return np.asarray(new.corners(now + t)) - now  # type: ignore

    if not first(at[-1:])[0] > 0:
        return np.zeros(at.size), 0.0
    solver = LastFailureCount(
        survive,
        first,
        float(at[-1]),
        corners if new.corners is not None else None,
    )
    levels = _repair_counts._PANEL_TOL
    return settle(
        lambda level: solver.solve(levels[level]).count(at), len(levels), tol
    )


def _by_reduction(
    model: Any, state: "UnitStates", at: np.ndarray, tol: float
) -> tuple[np.ndarray, float]:
    """One unit under ARI with full memory."""
    now, taken = float(state.now[0]), float(state.reduction[0])
    cif, rate = _repair_counts._baseline_functions(model)
    share = 0.0
    if taken > 0:
        share = taken / float(rate(np.array([now]))[0])
    if share >= 1.0:
        # its repairs have removed all of its intensity: no more failures
        return np.zeros(at.size), 0.0
    before = cif(np.array([now]))[0]
    solver = ReductionCount(
        lambda t: cif(now + t) - before,
        lambda t: rate(now + t),
        float(at[-1]),
        share,
    )
    return settle(
        lambda level: solver.count(at, float(model.restoration), level),
        5,
        tol,
    )


def _last_failures(states: "UnitStates", m: int) -> np.ndarray:
    """Each unit's last ``m`` failure times, the latest first, and 0 for
    those it has not had."""
    out = np.zeros((len(states.failures), m))
    for row, failures in zip(out, states.failures):
        last = failures[::-1][:m]
        row[: last.size] = last
    return out


def _by_last_failures(
    model: Any, state: "UnitStates", at: np.ndarray, tol: float
) -> tuple[np.ndarray, float]:
    """One unit whose next gap depends on its last ``m`` failure times."""
    now = float(state.now[0])
    solver = _repair_counts.memory_solver(model, now + float(at[-1]))
    return _memory_counts.settled(
        lambda level: solver.march(now + at, level, now, state.failures[0]),
        tol,
    )


def _by_age(
    model: Any, states: "UnitStates", span: np.ndarray, tol: float
) -> np.ndarray:
    """Every unit of a model whose state is its virtual age, from one
    march."""
    keep = float(model.restoration)
    if model._family() == "ARA":
        keep = 1.0 - keep
    hazard, _ = _repair_counts._virtual_age_functions(model)
    aged = _repair_counts._aged_hazard(model)
    ages, back = np.unique(states.age, return_inverse=True)
    at = np.unique(span[span > 0])
    solver = VirtualAgeCount(hazard, keep, float(at[-1]), ages, aged)
    value, change = settle(
        lambda level: solver.march(level).count_from(at).ravel(), 9, tol
    )
    _check(change, tol)
    table = np.maximum.accumulate(
        np.maximum(value.reshape(ages.size, at.size), 0.0), axis=1
    )
    place = np.searchsorted(at, span)
    found = table[np.ravel(back)[:, None], np.minimum(place, at.size - 1)]
    return np.where(span > 0, found, 0.0)


def _stretched(
    model: Any, states: "UnitStates", span: np.ndarray, tol: float
) -> np.ndarray:
    """Every unit of a G1 process: ``F(h) + int M((h - y) / r) dF(y)`` over
    the time ``y`` of its next failure, ``M`` the count from new and ``r``
    the stretch of the gaps after it."""
    life = _g1_counts.Lifetime(model.model)
    ratio = 1.0 + float(model.restoration)
    unit, time = np.nonzero(span > 0)
    ahead = span[unit, time][:, None]
    those = states.take(unit)
    total = model._next_failure_hazard(those, ahead)
    chance = -np.expm1(-total)

    def solve(level: int) -> np.ndarray:
        # Over the chance of the next failure, by the tanh-sinh rule: the
        # integrand is smooth but at the two ends, where the time of the
        # failure and M can both start like a power
        step = 0.25 / 2**level
        u = step * np.arange(-int(3.2 / step), int(3.2 / step) + 1)
        inner = 0.5 * np.pi * np.sinh(u)
        weight = step * 0.25 * np.pi * np.cosh(u) / np.cosh(inner) ** 2
        # the cumulative hazard spent by the failure (below and above the
        # middle in the form that keeps its precision there)
        below = chance / (1.0 + np.exp(-2.0 * inner))
        above = np.exp(-total) + chance / (1.0 + np.exp(2.0 * inner))
        low = np.where(inner < 0, below, 0.0)
        spent = np.where(inner < 0, -np.log1p(-low), -np.log(above))
        lo, hi = np.zeros(spent.shape), np.broadcast_to(ahead, spent.shape)
        for _ in range(60):
            middle = 0.5 * (lo + hi)
            short = model._next_failure_hazard(those, middle) < spent
            lo = np.where(short, middle, lo)
            hi = np.where(short, hi, middle)
        rest = (ahead - hi) / (states.scale[unit][:, None] * ratio)
        more = _g1_counts.expected_count(life, ratio, rest.ravel())
        more = more.reshape(rest.shape)
        return np.ravel(chance) * (1.0 + more @ weight)

    value, change = settle(solve, 4, tol)
    _check(change, tol)
    out = np.zeros(span.shape)
    out[unit, time] = value
    return out
