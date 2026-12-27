"""The likelihood that a regression on truncated data tends to as failures
become rare without limit in some of its rows alone (#2400).

A unit that is in the data only because it failed by some age says nothing of
how rare failures are once they are rare: its chance tends to that of a power
of the age, or of an exponential for a law of any age, cut to its window.
Where the failures at some covariates are all of that kind, the scale there
can run off, and the coefficients with it, while the rows at the others keep
theirs.

``docs/proofs/truncated_regressions.rst`` has every limit there is (Theorem 18
for the law of a Weibull and a Gumbel, Theorem 19 for that of a LogLogistic and
a Logistic) and which of them have to be looked at (Lemma 21): those of the
*corners*. With a predictor ``z = x'k + b y``, ``y`` the log of the age or the
age, a corner is a direction ``kappa`` of ``k`` that is given but for its sign
by the covariates at which it is 0, and along which no row's likelihood falls
to 0. Each limit is a smaller likelihood, which a climb gives a value of. That
is a value that members of the family come as near to as one likes. So a fit
that is no higher is not the maximum, however far the climb came.

Of the families that the page does not cover some tend to such a law in every
row at once (:func:`all_rare`): a Gompertz to an exponential of the age, which
rises or falls, a Gamma to a power of it that rises.
"""

from __future__ import annotations

from itertools import combinations
from math import comb
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt
from scipy.optimize import minimize

from surpyval.univariate.parametric.fitters._truncated_maximum import (
    _FAMILIES,
    _ROUNDING,
    Limit,
    Rows,
    Spans,
    _law_behind,
    _log_length,
    _member_terms,
    _params_at,
    _scaled,
    place_and_spread,
    rows_that_say,
    truncated_rows,
)
from surpyval.utils.aliases import is_own

from .kinds import (
    ACCELERATED_FAILURE_TIME,
    PROPORTIONAL_HAZARD,
    PROPORTIONAL_ODDS,
)

#: The regressions whose covariates move the predictor of the baseline's own
#: law, by the law, each with whether that needs the log of the age.
_MOVES = {
    (PROPORTIONAL_HAZARD, "smallest"): False,
    (PROPORTIONAL_ODDS, "logistic"): False,
    (ACCELERATED_FAILURE_TIME, "smallest"): True,
    (ACCELERATED_FAILURE_TIME, "logistic"): True,
}
#: The most choices of rows that corners are sought among, and the most
#: looks at the likelihoods of the limits. Beyond the first nothing is said;
#: the second is some milliseconds, which keep to a small share of a fit.
_CHOICES = 5_000
_LOOKS = 30
#: What counts as 0 in a predictor whose largest is 1.
_ZERO = 1e-9


#: A predictor at the end of a window beyond which next to none have failed by
#: then (or, at its start, next to all have before), and one at which some do.
_NEARLY = 5.0
_SOME = 1.0


class RareGroups(NamedTuple):
    """The best of these limits that the climbs came to: its likelihood, and
    the numbers of the coefficients and of the baseline's parameters that run
    off on the way to it. ``short_of_it`` are parameters on that way, where the
    first of the units that become rare are not yet."""

    limit: Limit
    coefficients: tuple[int, ...]
    baseline: tuple[int, ...]
    short_of_it: npt.NDArray | None = None


class _Asked(NamedTuple):
    """What the rows at each different row of covariates ask of a direction:
    not to raise the predictor (``low``), and not to lower it (``high``)."""

    at: npt.NDArray
    low: npt.NDArray
    high: npt.NDArray


def _asked(law: str, rows: Rows, Z: npt.NDArray, at: npt.NDArray) -> _Asked:
    """Theorem 18's inequalities (and 19's for the logistic law, whose
    failures before every age in the data are of no account to a unit that
    came late). ``at`` are the rows of covariates ``Z`` in other
    coordinates."""
    alive = rows.start > rows.tl
    if law == "logistic":
        alive = alive & np.isinf(rows.tl)
    failed = (rows.exact | (rows.end < rows.tr)) & np.isinf(rows.tr)
    _, first, which = np.unique(
        Z, axis=0, return_index=True, return_inverse=True
    )
    low, high = (np.zeros(len(first), dtype=bool) for _ in range(2))
    np.logical_or.at(low, which.ravel(), alive)
    np.logical_or.at(high, which.ravel(), failed)
    return _Asked(at[first], low, high)


def _free(vectors: npt.NDArray, size: int) -> npt.NDArray:
    """The directions, as columns, along which none of ``vectors`` moves."""
    if not len(vectors):
        return np.eye(size)
    _, sizes, along = np.linalg.svd(vectors)
    return along[int(np.sum(sizes > _ZERO * sizes[0])) :].T


def _flat(moves: npt.NDArray) -> npt.NDArray:
    """``moves`` along each direction, a row each, with what is only rounding
    made 0."""
    most = np.max(np.abs(moves), axis=-1, keepdims=True)
    return np.where(np.abs(moves) < _ZERO * most, 0.0, moves)


def _corners(asked: _Asked) -> npt.NDArray:
    """The corner directions, a row each, in the coordinates of
    ``asked.at``."""
    at, low, high = asked
    both = low & high
    free = _free(at[both], at.shape[1])
    left = free.shape[1]
    none = np.empty((0, at.shape[1]))
    others = at[~both] @ free
    if left == 0 or comb(len(others), left - 1) > _CHOICES:
        return none
    if left == 1:
        lines = np.ones((1, 1))
    else:
        some = np.array(list(combinations(range(len(others)), left - 1)))
        if not len(some):
            return none
        _, sizes, along = np.linalg.svd(others[some])
        lines = along[sizes[:, -1] > _ZERO * sizes[:, 0], -1]
    lines = np.vstack([lines, -lines]) @ free.T
    moves = _flat(lines @ at.T)
    fits = ~(
        np.any(moves[:, low] > 0, axis=1) | np.any(moves[:, high] < 0, axis=1)
    )
    _, first = np.unique(np.sign(moves[fits]), axis=0, return_index=True)
    return lines[fits][np.sort(first)]


def _cut_to_the_windows(
    h: float | npt.NDArray, rows: Rows, spans: Spans, falls: bool
) -> npt.NDArray:
    """Each row's log-likelihood under a density that rises as ``exp(h y)``,
    or ``falls`` as ``exp(-h y)``, inside its window."""
    away = spans.late if falls else spans.early
    inside = np.where(rows.exact, 0.0, _log_length(h, spans.across))
    return inside - h * away - _log_length(h, spans.window)


#: What a likelihood that is no number, or has a row that cannot be, reads as.
_NONE = 1e10
#: The step of the slopes, in a predictor and in the log of the shape.
_STEP = 1e-5


class _LimitOf:
    """The negative log-likelihood that members tend to along ``corner``, with
    its slope, at the coordinates of the predictor that stay (in the columns
    of ``kept``) and the log of the shape, which is not to move where it is
    ``held``."""

    def __init__(
        self,
        law: str,
        rows: Rows,
        spans: Spans,
        at: npt.NDArray,
        corner: npt.NDArray,
        held: bool,
    ) -> None:
        moves = _flat(at @ corner)
        stay = moves == 0
        self.law, self.held = law, held
        self.kept = _free(corner[None, :], len(corner))
        self.rows, self.spans = rows.where(stay), spans.where(stay)
        self.on = at[stay] @ self.kept
        # The others: rare, or (the logistic law's) all before the data. One
        # whose window does not end there says nothing
        rare = (moves < 0) & np.isfinite(rows.tr)
        early = (moves > 0) & np.isfinite(rows.tl) & (law == "logistic")
        self.cut = [
            (rows.where(which), spans.where(which), falls)
            for which, falls in ((rare, False), (early, True))
            if which.any()
        ]

    def among_the_data(self, b: float) -> npt.NDArray:
        """Coordinates at the shape ``b`` at which, as far as they allow it,
        some have failed by the end of each window that stays, but not all, or
        by the age that is known where that has no end."""
        rows = self.rows
        ends = np.where(np.isfinite(rows.tr), rows.tr, rows.start)
        ends = np.where(np.isfinite(ends), ends, rows.end)
        return np.linalg.lstsq(self.on, _SOME - b * ends, rcond=None)[0]

    def __call__(self, u: npt.NDArray) -> tuple[float, npt.NDArray]:
        slope = np.zeros(len(u))
        total = 0.0
        with np.errstate(all="ignore"):
            # each at the point, and a step to both sides of it
            q = u[-1] + _STEP * np.array([0.0, 0.0, 0.0, 1.0, -1.0])[:, None]
            if len(self.rows.n):
                z = self.on @ u[:-1]
                z = z + _STEP * np.array([0.0, 1.0, -1.0, 0.0, 0.0])[:, None]
                terms = self.rows.n * _member_terms(
                    self.law, self.rows, self.spans, -z / np.exp(q), np.exp(-q)
                )
                total += float(np.sum(terms[0]))
                slope[:-1] = (terms[1] - terms[2]) @ self.on
                slope[-1] += float(np.sum(terms[3] - terms[4]))
            for rows, spans, falls in self.cut:
                h = np.exp(q[[0, 3, 4]])
                terms = rows.n * _cut_to_the_windows(h, rows, spans, falls)
                total += float(np.sum(terms[0]))
                slope[-1] += float(np.sum(terms[1] - terms[2]))
        slope /= 2.0 * _STEP
        if self.held:
            slope[-1] = 0.0
        if not (np.isfinite(total) and np.all(np.isfinite(slope))):
            return _NONE, np.zeros(len(u))
        return -total, -slope


def _model_params(
    kind: str,
    dist: Any,
    place: float,
    spread: float,
    move: npt.NDArray,
) -> npt.NDArray | None:
    """The parameters of the model whose baseline is at ``place`` and
    ``spread`` and whose predictor moves by ``move`` for one unit of each
    covariate; ``None`` where a float has no room for one."""
    with np.errstate(all="ignore"):
        if type(dist).__name__ == "Exponential_":
            own = np.array([np.exp(-place)])
        else:
            own = _params_at(dist, place, spread)
        out = np.append(own, move / _scale_of(kind, spread))
    return out if np.all(np.isfinite(out)) else None


def _scale_of(kind: str, spread: float) -> float:
    """How far one unit of a coefficient moves the predictor. (Proportional
    odds multiply the odds of survival.)"""
    if kind == ACCELERATED_FAILURE_TIME:
        return 1.0 / spread
    return -1.0 if kind == PROPORTIONAL_ODDS else 1.0


def rare_groups(
    kind: str,
    dist: Any,
    data: Any,
    params: npt.ArrayLike,
    thorough: bool = False,
) -> RareGroups | None:
    """The best of the limits of a regression of ``kind`` with the baseline
    ``dist`` on ``data`` as failures become rare without limit (or, for the
    logistic law, all come before the data) at some covariates and not at
    others, as climbs from the fit's own ``params`` give it (and, to be more
    ``thorough``, from among the data). ``None`` where
    there is no such limit, or none that is known here: for another law, or
    covariates that act in another way."""
    if not is_own(dist):
        # (a law of the user's can have any density under any name)
        return None
    # (an Exponential is a Weibull whose shape is held at 1)
    held = type(dist).__name__ == "Exponential_"
    behind = "Weibull_" if held else _law_behind(dist)
    if not behind or getattr(dist, "discrete", False):
        return None
    law, logs = _FAMILIES[behind][:2]
    needs_logs = _MOVES.get((kind, law))
    if needs_logs is None or (needs_logs and not logs):
        return None
    rows = truncated_rows(dist, data)
    if rows is None or not len(rows.n):
        return None
    says = rows_that_say(dist, data)
    Z = np.asarray(data.Z, dtype=float)[says]
    columns = np.column_stack([np.ones(len(Z)), Z])
    if np.linalg.matrix_rank(columns) < columns.shape[1]:
        return None
    # (coordinates that do not depend on the covariates' units or origin)
    at, back = np.linalg.qr(columns)
    at, back = at * np.sqrt(len(Z)), back / np.sqrt(len(Z))
    corners = _corners(_asked(law, rows, Z, at))
    if not len(corners):
        return None
    scaled, spans, middle, wide, density = _scaled(rows, logs)
    if not wide > 0:
        return None
    # The fit, as z = predictor + exp(q) y on the scaled ages
    params = np.asarray(params, dtype=float)
    if held:
        with np.errstate(divide="ignore"):
            place, spread = -float(np.log(params[0])), 1.0
    else:
        place, spread = place_and_spread(dist, params[: dist.k])
    with np.errstate(all="ignore"):
        move = _scale_of(kind, spread) * (Z @ params[dist.k :])
    with np.errstate(all="ignore"):
        predictor = (middle - place) / spread + move
        fitted = np.linalg.lstsq(at, predictor, rcond=None)[0]
        q = float(np.log(wide / spread))
    if not (np.all(np.isfinite(fitted)) and np.isfinite(q)):
        return None

    laws = [
        _LimitOf(law, scaled, spans, at, corner, held) for corner in corners
    ]
    starts = [np.append(one.kept.T @ fitted, q) for one in laws]
    looks = _LOOKS
    if thorough:
        looks *= 2 * len(laws)
        starts = starts + [
            np.append(one.among_the_data(np.exp(q)), q) for one in laws
        ]
        laws, corners = 2 * laws, np.vstack([corners, corners])
    order = np.argsort([one(u)[0] for one, u in zip(laws, starts)])
    reached, best, left = np.inf, None, looks
    for k in order:
        if left <= 0:
            break
        found = minimize(
            laws[k],
            starts[k],
            jac=True,
            method="BFGS",
            options={"maxiter": left},
        )
        left -= int(found.nfev)
        if found.fun < reached:
            reached, best = float(found.fun), corners[k]
            there = laws[k].kept @ found.x[:-1], float(found.x[-1])
    if best is None or reached >= _NONE:
        return None
    # (the direction in the model's own coefficients)
    own = np.linalg.solve(back, best)
    moved = np.abs(own) * np.max(np.abs(columns), axis=0)
    off = moved > 1e-6 * np.max(moved)
    rounding = _ROUNDING * float(np.sum(rows.n))
    # Back along that direction to where the first that go are not yet rare
    # (nor, for the logistic law, all before the data)
    with np.errstate(all="ignore"):
        stays, q = there
        b, moves = np.exp(q), _flat(at @ best)
        z = at @ stays
        back_by = np.concatenate(
            [
                (z + b * scaled.tr - _SOME)[(moves < 0)] / -moves[moves < 0],
                (-z - b * scaled.tl - _SOME)[moves > 0] / moves[moves > 0],
            ]
        )
        back_by = back_by[np.isfinite(back_by)]
        near = stays + (np.max(back_by) if len(back_by) else 0.0) * best
        near = np.linalg.solve(back, near)
        spread = wide / b
        short = _model_params(
            kind, dist, middle - spread * near[0], spread, near[1:]
        )
    return RareGroups(
        Limit(density - reached, "rare", rounding=rounding),
        tuple(int(j) for j in np.flatnonzero(off[1:])),
        (0,) if off[0] else (),
        short,
    )


#: The baselines of no location and scale that tend to a density of one kind
#: as their failures become rare: whether that is a power of the age (or else
#: an exponential of it), whether it can fall with the age, and which of their
#: parameters runs off.
_RARE_LAWS = {
    "Gompertz_": (False, True, 1),
    "Gamma_": (True, False, 1),
    # (always the power 1)
    "Exponential_": (True, False, 0),
    # (these two only where the covariates stretch the age)
    "Gumbel_": (False, False, 0),
    "Logistic_": (False, False, 0),
}


def all_rare(
    kind: str, dist: Any, data: Any, params: npt.ArrayLike
) -> RareGroups | None:
    """The best law that a regression of ``kind`` with the baseline ``dist``
    tends to on ``data`` as failures become rare without limit in every row,
    and which parameter of the baseline runs off on the way: its density rises
    as a power of the age, or rises (or falls) as an exponential of it, and is
    cut to each window. ``None`` where some unit was seen to fail whatever its
    age, which rules that out, and for a baseline whose law this does not
    know.

    A power is the same power with the covariates, so the law is the
    baseline's own. An exponential of the age is steeper by as much as the
    covariates stretch the age: with ``AFT`` each row's rate is its own, and
    the best is climbed to from the fit's ``params``."""
    name = type(dist).__name__
    known = _RARE_LAWS.get(name) if is_own(dist) else None
    stretched = kind == ACCELERATED_FAILURE_TIME
    if known is None or (name in _FAMILIES and not stretched):
        return None
    logs, falls, runs = known
    rows = truncated_rows(dist, data)
    if rows is None:
        return None
    if not logs and float(dist.support[0]) == 0.0:
        # (life starts at 0, not before every age)
        rows = rows._replace(
            start=np.maximum(rows.start, 0.0), tl=np.maximum(rows.tl, 0.0)
        )
    windows = np.isfinite(rows.tr)
    if not windows.any() or np.any(
        ~windows & (rows.exact | np.isfinite(rows.end))
    ):
        return None
    Z = np.asarray(data.Z, dtype=float)[rows_that_say(dist, data)][windows]
    scaled, spans, _, wide, density = _scaled(rows.where(windows), logs)
    if not wide > 0:
        return None
    n, params = scaled.n, np.asarray(params, dtype=float)
    rounding = _ROUNDING * float(np.sum(n))

    moves = Z if stretched and not logs else np.zeros((len(Z), 0))
    spread = np.std(moves, axis=0) if moves.size else np.ones(0)
    spread = np.where(spread > 0, spread, 1.0)
    moves = moves / spread

    def neg_ll(u: npt.NDArray) -> tuple[float, npt.NDArray]:
        with np.errstate(all="ignore"):
            steeper = np.exp(moves @ u[1:])
            h = (u[0] if falls else np.exp(u[0])) * steeper
            step = _STEP * (1.0 + np.abs(h))
            # (at the rates, and a step to both sides of them)
            sides = np.array([0.0, 1.0, -1.0])[:, None]
            terms = n * _cut_to_the_windows(
                h + step * sides, scaled, spans, False
            )
            each = (terms[1] - terms[2]) / (2.0 * step)
            base = float(np.sum(each * (steeper if falls else h)))
            slope = np.append(base, (each * h) @ moves)
            total = float(np.sum(terms[0]))
        if not (np.isfinite(total) and np.all(np.isfinite(slope))):
            return _NONE, np.zeros(len(u))
        return -total, -slope

    if name == "Exponential_":
        first = wide
    elif logs:
        first = float(params[0])
    elif name == "Gompertz_":
        first = float(params[0]) * wide
    else:
        first = wide / float(params[1])
    if not (np.isfinite(first) and (falls or first > 0)):
        return None
    start = np.append(
        first if falls else np.log(first),
        params[dist.k :] * spread if moves.shape[1] else [],
    )
    looks = 0 if name == "Exponential_" else _LOOKS
    found = minimize(
        neg_ll, start, jac=True, method="BFGS", options={"maxiter": looks}
    )
    if not found.fun < _NONE:
        return None
    value = density - float(found.fun)
    return RareGroups(Limit(value, "rare", rounding=rounding), (), (runs,))


def as_failures_become_rare(
    kind: str, dist: Any, data: Any, params: npt.ArrayLike
) -> RareGroups | None:
    """The better of :func:`all_rare` and :func:`rare_groups`: the first where
    they are level, as no coefficient runs off on the way to it."""
    every = all_rare(kind, dist, data, params)
    some = rare_groups(kind, dist, data, params)
    if every is None or some is None:
        return every or some
    better = every.limit.beaten_by(some.limit.log_likelihood)
    return some if better else every


def back_among_the_data(
    kind: str, dist: Any, data: Any, params: npt.ArrayLike
) -> npt.NDArray | None:
    """A start for one more search where one ran off to ``params``: the same
    shape, with the units whose failures it made rare in their windows failing
    there again, and the others left where they are as far as the coefficients
    let them. A search that passes through rare failures finds the likelihood
    all but level there, whichever way it then rises, and stops. ``None``
    where no unit's failures are rare, or for a law not known here."""
    held = type(dist).__name__ == "Exponential_"
    behind = "Weibull_" if held else _law_behind(dist)
    if not (behind and is_own(dist)) or getattr(dist, "discrete", False):
        return None
    law, logs = _FAMILIES[behind][:2]
    needs_logs = _MOVES.get((kind, law))
    if needs_logs is None or (needs_logs and not logs):
        return None
    rows = truncated_rows(dist, data)
    if rows is None:
        return None
    Z = np.asarray(data.Z, dtype=float)[rows_that_say(dist, data)]
    params = np.asarray(params, dtype=float)
    own = params[: dist.k]
    with np.errstate(all="ignore"):
        place, spread = (
            (-float(np.log(own[0])), 1.0)
            if held
            else place_and_spread(dist, own)
        )
        move = _scale_of(kind, spread) * (Z @ params[dist.k :])
        ends = [np.log(v) if logs else v for v in (rows.tl, rows.tr)]
        first, last = ((v - place) / spread + move for v in ends)
    rare = np.isfinite(last) & (last < -_NEARLY)
    early = np.isfinite(first) & (first > _NEARLY) & (law == "logistic")
    if not (rare | early).any() or not np.all(np.isfinite(move)):
        return None
    # (how far each unit's predictor is to go)
    ahead = np.where(rare, _SOME - last, np.where(early, -_SOME - first, 0.0))
    columns = np.column_stack([np.ones(len(Z)), Z])
    step = np.linalg.lstsq(columns, ahead, rcond=None)[0]
    own = params[dist.k :] * _scale_of(kind, spread)
    place = place - spread * float(step[0])
    return _model_params(kind, dist, place, spread, own + step[1:])


def ways_back(
    kind: str,
    dist: Any,
    data: Any,
    params: npt.ArrayLike,
    log_likelihood: float,
) -> list[npt.NDArray]:
    """The starts for a search again where one ran off to ``params``, with
    that ``log_likelihood``: :func:`back_among_the_data`, and, where the best
    limit with only some failures rare is higher (:func:`rare_groups`), a
    point short of it."""
    ways = [back_among_the_data(kind, dist, data, params)]
    some = rare_groups(kind, dist, data, params, thorough=True)
    if some is not None and some.limit.log_likelihood > log_likelihood + 1e-6:
        ways.append(some.short_of_it)
    return [way for way in ways if way is not None]


#: The baselines whose hazard, made any share of what it is, is one of the
#: same family, and which of their parameters goes off to an end as that share
#: goes to 0.
_ANY_SHARE = {"Weibull_": 0, "Exponential_": 0, "Gompertz_": 1, "Gumbel_": 0}


def rarer_hazards(
    fitter: Any, data: Any, params: npt.ArrayLike
) -> RareGroups | None:
    """The law that an additive hazards ``fitter`` tends to on ``data`` as
    every hazard of the fit at ``params`` becomes the same ever smaller share
    of itself: a unit's chance of a range is then the share that the range
    has of the hazard in its window. ``None`` as for :func:`all_rare`. (The
    law is not climbed to its best: the fit that ran off is close to it.)"""
    runs = _ANY_SHARE.get(type(fitter.dist).__name__)
    rows = truncated_rows(fitter.dist, data)
    if runs is None or rows is None or not is_own(fitter.dist):
        return None
    windows = np.isfinite(rows.tr)
    if not windows.any() or np.any(
        ~windows & (rows.exact | np.isfinite(rows.end))
    ):
        return None
    says = rows_that_say(fitter.dist, data)
    Z = np.asarray(data.Z, dtype=float)[says][windows]
    rows = rows.where(windows)
    params = np.asarray(params, dtype=float)

    def passed(ages: npt.NDArray) -> npt.NDArray:
        since = np.isfinite(ages)
        out = np.zeros(len(ages))
        if since.any():
            out[since] = fitter.Hf(ages[since], Z[since], *params)
        return out

    with np.errstate(all="ignore"):
        on = rows.exact
        inside = passed(rows.end) - passed(rows.start)
        if on.any():
            inside[on] = fitter.hf(rows.start[on], Z[on], *params)
        share = inside / (passed(rows.tr) - passed(rows.tl))
        value = float(np.sum(rows.n * np.log(share)))
    if not np.isfinite(value):
        return None
    rounding = 1e2 * _ROUNDING * float(np.sum(rows.n))
    return RareGroups(Limit(value, "rare", rounding=rounding), (), (runs,))
