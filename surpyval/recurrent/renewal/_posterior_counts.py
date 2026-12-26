"""The expected count of a Bayesian repair model: the average, over the
posterior, of the count at each set of parameters.

The count at one set is calculated (``_repair_counts``) in about a tenth of a
second, and a posterior has some hundred thousand points. But it changes
smoothly from one to the next. So it is calculated at a few hundred of them, a
smooth surface is put through the logarithms of those (quintic radial basis
functions with a quadratic), and the surface is averaged over every point.

How far off that is, is measured rather than assumed. More points are drawn at
random, the count is calculated there too, and the surface's misses at them
estimate the error of its average, without bias. They then join the ones the
surface goes through, until that error is small enough.

The surface is only as good as the coordinates it is smooth in. The posterior
of a life's parameters can have a long bent ridge (a Weibull scale running to 0
with its shape), along which its cumulative hazard over the times of interest
hardly moves. So the life's coordinates are the logarithms of that hazard, at
as many times as it has parameters. The repair's is the square root of the
share of its age that a system keeps: the count goes as that share to the power
of the life's shape near 0, which has no slope there for a shape below 1. Under
G1 it is the logarithm of the ratio of each gap to the one before.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from scipy.interpolate import RBFInterpolator

from surpyval.recurrent.renewal import _repair_counts
from surpyval.recurrent.renewal._settling import NotResolved

#: The error (relative, one standard error) at which the average has settled.
TOL = 1e-3
#: The points the surface starts from, those added at a time, and the most.
FIRST, MORE, MOST = 100, 60, 700
#: Points with no more than this weight in all are left out: their counts can
#: be anything, and one of them infinite would be the answer.
LEFT_OUT = 1e-9
#: The weight outside the points that the first ones are spread over.
_TAIL = 1e-4
#: The refinement of ``_memory_counts`` that a count is taken from, where that
#: is the solver: it is within a few parts in 10,000.
_LEVEL = 2
#: The most times at which the error is measured, of all those asked for.
_WATCHED = 8
#: The most of the solves that may fail.
_MOST_FAILED = 0.02


def count_at(model: Any, times: np.ndarray) -> np.ndarray:
    """The expected count of one model at the ``times`` (rising), to a few
    parts in 10,000."""
    if model._is_g1():
        try:
            return np.asarray(model._exact_mcf(times), dtype=float)
        except ValueError:
            raise NotResolved from None
    if _repair_counts.refusal(model):
        raise NotResolved
    one = (
        model.m == 1
        if model._family() != "GeneralizedRenewal"
        else (model.kijima_type == "i")
    )
    if not (one or _repair_counts._is_minimal(model)):
        # (the next gap depends on more than the last failure: the other
        # calculation can take seconds where many gaps are short)
        solver = _repair_counts.memory_solver(model, float(times[-1]))
        try:
            return solver.counts(times, _LEVEL)
        except NotResolved:
            pass
    return _repair_counts.expected_count(model, times, 1e-4)[0]


def _hazards(target: Any, points: np.ndarray, until: float) -> np.ndarray:
    """The logarithms of the life's cumulative hazard (or the baseline's
    intensity) at each of the ``points``, at as many times up to ``until``
    as it has parameters that vary."""
    varying = int(np.count_nonzero(np.ptp(points[:, 1:], axis=0)))
    at = until / 4.0 ** np.arange(varying)[None, :]
    cols = [column[:, None] for column in points[:, 1:].T]
    with np.errstate(all="ignore"):
        if target.family_name == "ARI":
            total = np.asarray(target.life.cif(at, *cols), dtype=float)
        else:
            total = -np.asarray(target.life.log_sf(at, *cols), dtype=float)
        logs: np.ndarray = np.log(total)
    return logs


class Points:
    """The points of a posterior, but for the least likely, in coordinates
    in which it is about round and the count by ``until`` runs smoothly."""

    def __init__(self, target: Any, posterior: Any, until: float) -> None:
        kept = self._heaviest(posterior.weights, LEFT_OUT)
        w = posterior.weights[kept]
        self.points = posterior.points[kept]
        self.weights = w / w.sum()
        self.bulk = self._heaviest(self.weights, _TAIL)
        repair = self.points[:, 0]
        if target.family_name == "GeneralizedRenewal":
            repair = np.sqrt(np.maximum(repair, 0.0))
        elif target.family_name == "ARA":
            repair = np.sqrt(np.maximum(1.0 - repair, 0.0))
        elif target.family_name == "GeneralizedOneRenewal":
            repair = np.log1p(repair)
        by_hazard = _hazards(target, self.points, until)
        life = self.points[:, 1:]
        for coordinates in (by_hazard, np.arcsinh(life)):
            at = self._round(np.column_stack([repair, coordinates]))
            if at is not None:
                self.at = at
                return
        raise NotResolved

    @staticmethod
    def _heaviest(weights: np.ndarray, but: float) -> np.ndarray:
        """The heaviest points, that have all the weight ``but`` a little."""
        order = np.argsort(-weights, kind="stable")
        before = np.cumsum(weights[order]) - weights[order]
        return np.sort(order[before < weights.sum() * (1.0 - but)])

    def _round(self, at: np.ndarray) -> "np.ndarray | None":
        """The coordinates ``at`` centred and scaled to unit variances and
        no correlation; ``None`` where they do not tell the points apart."""
        if not np.all(np.isfinite(at)):
            return None
        at = at[:, np.ptp(at, axis=0) > 0]
        at = at - self.weights @ at
        spread = np.sqrt(self.weights @ at**2)
        at = at / spread
        together = (at * self.weights[:, None]).T @ at
        if not np.linalg.cond(together) < 1e8:
            return None
        root = np.linalg.cholesky(together)
        out: np.ndarray = np.linalg.solve(root, at.T).T
        return out

    def spread_out(self, n: int) -> "list[int]":
        """``n`` points that cover the bulk of the posterior evenly, from
        the middle out: each is the furthest from those before it."""
        at = self.at[self.bulk]
        chosen = [int(np.argmin(np.sum(at**2, axis=1)))]
        away = np.full(len(at), np.inf)
        while len(chosen) < min(n, len(at)):
            step = np.sum((at - at[chosen[-1]]) ** 2, axis=1)
            away = np.minimum(away, step)
            chosen.append(int(np.argmax(away)))
        return [int(j) for j in self.bulk[chosen]]


def _surface(at: np.ndarray, found: np.ndarray) -> Callable:
    """The smooth surface through the counts ``found`` (a column for each
    time) at the coordinates ``at``."""
    logs = np.all(found > 0, axis=0)
    y = np.log(np.where(logs, found, 1.0)) + np.where(logs, 0.0, found)
    through = RBFInterpolator(at, y, kernel="quintic", degree=2)

    def read(where: np.ndarray) -> np.ndarray:
        z = through(where)
        out: np.ndarray = np.where(logs, np.exp(z), np.maximum(z, 0.0))
        return out

    return read


def average(
    points: Points,
    solve: Callable[[np.ndarray], np.ndarray],
    n_times: int,
    random_state: Any = 0,
) -> "tuple[np.ndarray, float]":
    """The average over the ``points`` of ``solve(parameters)``, the counts
    at ``n_times`` times, and its relative standard error: the largest of
    those at a few of the times."""
    rng = np.random.default_rng(random_state)
    w, at = points.weights, points.at
    if at.shape[1] == 0:
        return solve(points.points[0]), 0.0
    watched = np.unique(np.linspace(0, n_times - 1, _WATCHED).astype(int))
    index: "list[int]" = []
    counts: "list[np.ndarray]" = []
    tried = failed = 0

    def drawn(n: int, chance: np.ndarray) -> np.ndarray:
        got = rng.choice(len(w), size=4 * n, p=chance / chance.sum())
        seen = set(index)
        fresh = [int(j) for j in dict.fromkeys(got) if j not in seen]
        return np.array(fresh[:n], dtype=int)

    def solved(new: np.ndarray) -> np.ndarray:
        """Those of the ``new`` points whose count is found: it is kept."""
        nonlocal tried, failed
        good = []
        for j in new:
            tried += 1
            try:
                count = solve(points.points[j])
            except NotResolved:
                count = np.array(np.nan)
            if not np.all(np.isfinite(count)):
                failed += 1
                continue
            counts.append(count)
            index.append(int(j))
            good.append(int(j))
        if failed > max(_MOST_FAILED * tried, 1):
            raise NotResolved
        return np.array(good, dtype=int)

    solved(np.array(points.spread_out(FIRST // 2)))
    solved(drawn(FIRST - len(index), w))
    while True:
        found = np.array(counts)
        whole = _surface(at[index], found[:, watched])(at)
        mean = w @ whole
        scale = np.where(mean > 0, mean, 1.0)
        # Drawn half from the posterior, and half in proportion to what
        # each point adds to the average
        chance = 0.5 * w * (1.0 + np.mean(whole / scale, axis=1))
        chance = chance / chance.sum()
        before = len(counts)
        new = solved(drawn(MORE, chance))
        if not new.size:
            return w @ _surface(at[index], found)(at), 0.0
        miss = np.array(counts[before:])[:, watched] - whole[new]
        miss = miss * (w[new] / chance[new])[:, None] / scale
        error = float(np.sqrt(np.mean(miss**2, axis=0) / new.size).max())
        if error <= TOL or len(index) >= MOST:
            break
    return w @ _surface(at[index], np.array(counts))(at), error


class RescaledFutures:
    """G1 processes, one for each simulated future, each at its own
    parameters (the rows of ``thetas``, ``items`` futures at each), followed
    together: what one model is to
    ``surpyval.forecasting.followed_futures``, and some hundred times faster
    than one after another.

    Under G1 a gap is a new life times a factor, so those of all the futures
    are one call of the life's quantile function. Only the rest of a gap that
    a unit is in now is drawn at one set of parameters at a time."""

    def __init__(self, target: Any, thetas: np.ndarray, items: int) -> None:
        self.target = target
        self.thetas = np.repeat(np.atleast_2d(thetas), items, axis=0)
        self.items = items

    @staticmethod
    def possible(target: Any, thetas: np.ndarray) -> bool:
        """Whether they can be: for a G1 process whose life takes many
        parameters at once, and gives for each what it gives for one."""
        if target.family_name != "GeneralizedOneRenewal":
            return False
        dist = target.life
        some = np.atleast_2d(thetas)[:3]
        p = np.array([0.01, 0.5, 0.99])[: len(some)]
        try:
            together = np.asarray(dist.qf(p, *some[:, 1:].T), dtype=float)
            alone = [float(dist.qf(v, *t)) for v, t in zip(p, some[:, 1:])]
        except Exception:
            return False
        return together.shape == p.shape and np.allclose(
            together, alone, rtol=1e-10, atol=0.0, equal_nan=False
        )

    def _simulate_from_states(self, *args: Any, **kwargs: Any) -> Any:
        from surpyval.recurrent.renewal.renewal_model import RenewalModel

        followed: Any = RenewalModel._simulate_from_states
        return followed(self, *args, **kwargs)

    def _state_sampler(self, n: int, states: Any) -> Callable:
        """The next gap of each of the ``n`` sequences: every future of the
        first unit, then of the next."""
        futures = len(self.thetas)
        q, *life = self.thetas.T
        ratio = np.log1p(q)
        number = np.asarray(states.failure_count, dtype=float)
        since = np.array(states.since_failure, dtype=float)
        dist = self.target.life

        def step(idx: np.ndarray, u: np.ndarray) -> np.ndarray:
            at = idx % futures
            scale = np.exp(number[idx] * ratio[at])
            new = since[idx] == 0
            gap = np.empty(idx.size)
            gap[new] = dist.qf(u[new], *[p[at[new]] for p in life])
            if not new.all():
                gap[~new] = self._rest(
                    at[~new], (since[idx] / scale)[~new], u[~new]
                )
            number[idx] += 1
            since[idx] = 0.0
            return scale * gap

        return step

    def _rest(
        self, at: np.ndarray, age: np.ndarray, u: np.ndarray
    ) -> np.ndarray:
        """The rest of the lives of ages ``age``, of the futures ``at``."""
        from surpyval.recurrent.renewal.renewal_model import conditional_gaps

        out = np.empty(at.size)
        draw = at // self.items
        order = np.argsort(draw, kind="stable")
        ends = np.flatnonzero(np.diff(draw[order])) + 1
        for rows in np.split(order, ends):
            life = self.target.with_params(self.thetas[at[rows[0]]]).model
            out[rows] = conditional_gaps(life, age[rows], u[rows])
        return out

    def runs_away(self, span: np.ndarray) -> "tuple[np.ndarray, np.ndarray]":
        """Where (units by futures by horizons) infinitely many failures
        can come, and where they must. (The ones that must are cut short
        like the others, so there are none to add.)"""
        shape = (span.shape[0], len(self.thetas), span.shape[1])
        can = (self.thetas[:, 0] < 0)[None, :, None] & (span > 0)[:, None, :]
        return np.broadcast_to(can, shape), np.zeros(shape, dtype=bool)


def at_infinite(
    target: Any,
    posterior: Any,
    states: Callable[[Any], Any],
    ends: np.ndarray,
) -> "tuple[np.ndarray, Any]":
    """Where the expected number of failures by each of the ``ends``, from
    each of the units' ``states`` of a model, is infinite at some part of the
    posterior: ``(units, ends)``, and the model at which it is (``None`` if it
    nowhere is). The average is then infinite too, however small the part
    (but for the ``LEFT_OUT``)."""
    from surpyval.recurrent.renewal._ahead_counts import is_infinite

    points = posterior.points[Points._heaviest(posterior.weights, LEFT_OUT)]
    # Looked for at the ends of each parameter's range, and of the range it
    # has where each repair adds to the age.
    parts = [np.arange(len(points))]
    if target.family_name == "GeneralizedRenewal":
        parts.append(np.flatnonzero(points[:, 0] > 1.0))
    look = []
    for part in parts:
        if part.size:
            look.append(part[np.argmin(points[part], axis=0)])
            look.append(part[np.argmax(points[part], axis=0)])
    out, at = None, None
    for j in np.unique(np.concatenate(look)):
        model = target.with_params(points[j])
        its = states(model)
        span = np.broadcast_to(ends, (len(its.now), len(ends)))
        found = is_infinite(model, its, span)
        if found.any():
            at = model
        out = found if out is None else out | found
        if out.all():
            break
    assert out is not None
    return out, at
