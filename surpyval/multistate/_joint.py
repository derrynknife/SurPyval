"""Fitting every transition's parametric model at once.

A parametric multi-state model whose likelihood is a product of one
factor per transition is fitted a transition at a time (each with its own
univariate fitter). Where it is not -- a move known only to lie between
two times, states seen only at visits -- the transitions share factors,
and the models are fitted together here: the parameters of every
transition in one vector, on an unconstrained scale (the log of a
positive parameter, the logit of one between two limits), the negative
log-likelihood minimised by BFGS from the transitions' own fits, and the
covariance from the inverse of its Hessian there.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import numpy.typing as npt

from surpyval.utils.no_maximum import (
    maximum_entry,
    reached,
    restored_gap,
    restored_maximum,
)

# A negative log-likelihood the optimiser is given where the model is not
# defined (a parameter overflowed on its way back from the search scale).
_BAD = 1e300


def _bounds(model: Any) -> list:
    bounds = getattr(model, "parameter_bounds", None)
    if bounds is None or callable(bounds):
        bounds = model._parameter_bounds()
    return [(lo, hi) for lo, hi in bounds]


@dataclass
class Packer:
    """Each transition's parameters (in the order of its
    ``covariance_names``) in one search vector of the free ones, on an
    unconstrained scale."""

    models: list
    sizes: list
    est: npt.NDArray  # every parameter, on its own scale
    free: npt.NDArray  # bool: estimated (finite in the starting fit)
    lower: npt.NDArray
    upper: npt.NDArray

    @classmethod
    def of(cls, models: list) -> Packer:
        est, lower, upper, sizes = [], [], [], []
        for m in models:
            values = np.ravel(np.asarray(m._estimates(), dtype=float))
            bounds = _bounds(m)
            if len(bounds) < values.size:
                bounds = bounds + [(None, None)] * (values.size - len(bounds))
            est.append(values)
            sizes.append(values.size)
            for lo, hi in bounds[: values.size]:
                lower.append(-np.inf if lo is None else float(lo))
                upper.append(np.inf if hi is None else float(hi))
        e = np.concatenate(est)
        lo_arr, hi_arr = np.array(lower), np.array(upper)
        # (a parameter held where the model's fit left it: an aliased
        # coefficient, an accelerated life model's placeholder)
        free = np.isfinite(e) & (e > lo_arr) & (e < hi_arr)
        return cls(list(models), sizes, e, free, lo_arr, hi_arr)

    @property
    def k(self) -> int:
        return int(self.free.sum())

    def to_search(self, values: npt.NDArray) -> npt.NDArray:
        v = values[self.free]
        lo, hi = self.lower[self.free], self.upper[self.free]
        out = v.copy()
        both = np.isfinite(lo) & np.isfinite(hi)
        low = np.isfinite(lo) & ~np.isfinite(hi)
        high = ~np.isfinite(lo) & np.isfinite(hi)
        with np.errstate(all="ignore"):
            out[low] = np.log(v[low] - lo[low])
            out[high] = np.log(hi[high] - v[high])
            f = (v[both] - lo[both]) / (hi[both] - lo[both])
            out[both] = np.log(f) - np.log1p(-f)
        return out

    def from_search(self, theta: npt.NDArray) -> npt.NDArray:
        out = self.est.copy()
        lo, hi = self.lower[self.free], self.upper[self.free]
        v = np.asarray(theta, dtype=float).copy()
        both = np.isfinite(lo) & np.isfinite(hi)
        low = np.isfinite(lo) & ~np.isfinite(hi)
        high = ~np.isfinite(lo) & np.isfinite(hi)
        with np.errstate(all="ignore"):
            v[low] = lo[low] + np.exp(theta[low])
            v[high] = hi[high] - np.exp(theta[high])
            v[both] = lo[both] + (hi[both] - lo[both]) / (
                1.0 + np.exp(-theta[both])
            )
        out[self.free] = v
        return out

    def jacobian(self, theta: npt.NDArray) -> npt.NDArray:
        """d(parameter) / d(search value), for the free parameters."""
        lo, hi = self.lower[self.free], self.upper[self.free]
        d = np.ones(theta.size)
        both = np.isfinite(lo) & np.isfinite(hi)
        low = np.isfinite(lo) & ~np.isfinite(hi)
        high = ~np.isfinite(lo) & np.isfinite(hi)
        d[low] = np.exp(theta[low])
        d[high] = -np.exp(theta[high])
        p = 1.0 / (1.0 + np.exp(-theta[both]))
        d[both] = (hi[both] - lo[both]) * p * (1.0 - p)
        return d

    def rebuild(self, values: npt.NDArray) -> list:
        out = []
        start = 0
        for m, size in zip(self.models, self.sizes):
            out.append(m.with_params(values[start : start + size]))
            start += size
        return out


@dataclass
class JointFit:
    """What a joint fit reached."""

    models: list
    est: npt.NDArray  # every parameter, by the models' covariance_names
    cov: npt.NDArray
    neg_ll: float
    k: int
    maximum: str
    #: The transitions (by position) whose hazard runs to 0: the
    #: likelihood is highest at that limit.
    run_off: tuple = ()
    #: The Newton step left at the answer (:func:`fit`, with ``polish``),
    #: each free parameter's on the unconstrained scale, for
    #: :func:`flag_no_maximum`; not saved.
    step: npt.NDArray | None = None
    #: Whether it is on the edge of what an additive hazard may be
    #: (:class:`Edge`); not saved.
    on_edge: bool = False
    #: The steps the search took; not saved.
    steps: int = 0
    #: The most the log-likelihood can be below its maximum, where that is
    #: proven (``maximum`` ``"verified"``).
    gap: "float | None" = None

    def to_dict(self) -> dict:
        return {
            "est": [float(v) for v in self.est],
            "cov": np.asarray(self.cov, dtype=float).tolist(),
            "neg_ll": float(self.neg_ll),
            "k": int(self.k),
            **maximum_entry(self.maximum, self.gap),
            **({"run_off": list(self.run_off)} if self.run_off else {}),
        }

    @classmethod
    def from_dict(cls, d: dict, models: list) -> JointFit:
        return cls(
            models=models,
            est=np.array(d["est"], dtype=float),
            cov=np.array(d["cov"], dtype=float),
            neg_ll=float(d["neg_ll"]),
            k=int(d["k"]),
            maximum=restored_maximum(d),
            gap=restored_gap(d),
            run_off=tuple(int(h) for h in d.get("run_off", ())),
        )


@dataclass
class Edge:
    """What a joint fit with additive hazards may not go past: ``room``
    gives, for each hazard that may not be below 0 where a unit was seen,
    the share of its baseline's that the covariates leave, and ``free`` the
    negative log-likelihood without that limit, both of the models."""

    room: Callable[[list], npt.NDArray]
    free: Callable[[list], float]


#: The least share that is left of a hazard held on the edge, and the one
#: below which a fit is said to be on it.
_LEFT, _ON_EDGE = 1e-9, 1e-6
#: Twice the rise in log-likelihood that a Newton step may still promise at a
#: verified maximum next to an edge
_SHORT = 1e-4
#: The share below which the edge is looked at, the most hazards held at a
#: time, and how often the search along the edge starts again.
_NEAR_EDGE, _HELD, _AGAIN = 0.05, 100, 3


def _along_the_edge(
    f: Callable[[npt.NDArray], float],
    room: Callable[[npt.NDArray], npt.NDArray],
    theta: npt.NDArray,
    value: float,
) -> tuple[npt.NDArray, float]:
    """The least that sequential quadratic programming finds of ``f`` with
    no ``room`` below 0, from ``theta``, where ``f`` is ``value``, and that:
    a search that meets the edge as a wall stops where it hits it."""
    from scipy.optimize import minimize

    from surpyval.utils.warnings import ignoring_warnings

    # (each parameter in the unit in which ``f`` curves by about 1: with
    # others the steps along the edge stopped 3e-5 short of its top)
    size = 0.1 * np.maximum(np.abs(theta), 1e-2)
    for j in range(theta.size):
        step = np.zeros(theta.size)
        step[j] = 1e-2 * size[j]
        rise = f(theta + step) + f(theta - step) - 2.0 * value
        if 0.0 < rise < 1.0:
            size[j] = step[j] / np.sqrt(rise)
    for _ in range(_AGAIN):
        # (units with the same times and covariates share a limit)
        _, held = np.unique(np.round(room(theta), 12), return_index=True)
        held = held[:_HELD]

        def left(v: npt.NDArray, held: npt.NDArray = held) -> npt.NDArray:
            return room(v * size)[held] - _LEFT

        with np.errstate(all="ignore"), ignoring_warnings():
            end = (
                size
                * minimize(
                    lambda v: f(v * size),
                    theta / size,
                    method="SLSQP",
                    jac="3-point",
                    constraints={"type": "ineq", "fun": left},
                    options={"ftol": 1e-12, "maxiter": 200},
                ).x
            )
        if not np.all(np.isfinite(end)):
            break
        # (as little inwards as it takes: the limits are held to rounding)
        out, inside = 0.0, 1.0
        if np.min(room(end)) >= 0:
            inside = 0.0
        while inside - out > 1e-3 * inside and inside > 1e-14:
            part = (out + inside) / 2.0
            if np.min(room(end + part * (theta - end))) >= 0:
                inside = part
            else:
                out = part
        end = end + inside * (theta - end)
        best = f(end)
        gain = value - best
        if not gain > 0:
            break
        theta, value = end, best
        if gain < 1e-9 * max(1.0, abs(value)):
            break
    return theta, value


def with_apart(
    joint: JointFit | None, models: list, together: npt.NDArray
) -> JointFit:
    """The fit of every transition: ``joint`` that of the transitions
    ``together`` (positions; ``None`` where there are none), and
    ``models`` each transition's, the others' own fits. Their likelihoods
    are factors of the whole, so the covariance between them is 0."""
    from surpyval.univariate.competing_risks._assembly import block_diagonal
    from surpyval.utils.no_maximum import combined_gap, combined_maximum

    models = list(models)
    apart = [m for h, m in enumerate(models) if h not in together]
    states = [getattr(m, "maximum", "unknown") for m in apart]
    neg_ll = float(sum(m.neg_ll() for m in apart))
    if joint is not None:
        for h, m in zip(together, joint.models):
            models[h] = m
        states.append(joint.maximum)
        neg_ll += joint.neg_ll
    pack = Packer.of(models)
    cov = block_diagonal(
        [
            (
                np.zeros((size, size))
                if h in together
                else np.atleast_2d(m.covariance())
            )
            for h, (m, size) in enumerate(zip(models, pack.sizes))
        ]
    )
    if joint is not None:
        ends = np.r_[0, np.cumsum(pack.sizes)]
        at = np.concatenate([np.arange(*ends[h : h + 2]) for h in together])
        cov[np.ix_(at, at)] = joint.cov
    return JointFit(
        models=models,
        est=pack.est,
        cov=cov,
        neg_ll=neg_ll,
        k=pack.k,
        maximum=combined_maximum(states),
        gap=combined_gap(apart) if joint is None else None,
    )


def warn_not_proven(
    what: str, transitions: list, one_time: list, rough: bool
) -> None:
    """The warning of a joint fit (named ``what``) whose likelihood may
    rise without reaching a highest point, though it curves down at the
    answer: a single time explains the ``one_time`` ones of the
    ``transitions``, or (``rough``) the integrals over the unknown times
    of the moves are not right there."""
    from surpyval.utils.no_maximum import warn_unverified

    names = " and ".join(repr(transitions[h]) for h in one_time)
    why = []
    if one_time:
        why.append(
            f"a single time is consistent with everything seen of {names}, "
            "or its intervals only meet at one, so the likelihood may rise "
            "for as long as that distribution gathers around that time. Use "
            "a distribution with one parameter (Exponential) for it, or "
            "provide spells that disagree about when the move happens"
        )
    if rough:
        why.append(
            "a hazard at the answer is too steep, or too flat, for the "
            "integrals over the unknown times of the moves to be right. Use "
            "a simpler distribution (Exponential) for the transition whose "
            "estimates are extreme"
        )
    warn_unverified(what, advice="; and ".join(why))


def warn_not_definite(
    what: str, definite: bool = False, edge: bool = False
) -> None:
    """The warning of a joint fit (named ``what``) whose answer has a
    Hessian that is not positive definite, or (``definite``) one where the
    likelihood still rises, next to an additive hazard's ``edge`` maybe:
    ``maximum`` ``"unverified"``."""
    from surpyval.utils.no_maximum import warn_unverified

    warn_unverified(
        what,
        (
            "the likelihood still rises there"
            + (
                ", next to where an additive hazard would be below 0"
                if edge
                else ", so the search stopped short"
            )
            if definite
            else "the Hessian of the negative log-likelihood is not positive "
            "definite there"
        ),
        "check that every transition has enough moves to estimate its "
        "distribution, or use a simpler distribution (Exponential) for "
        "the rare ones",
    )


def coefficient_units(models: list, Z: Any, times: Any) -> npt.NDArray | None:
    """Each free parameter's unit in the search (see :func:`fit`): a
    regression coefficient's natural unit for its covariate
    (:func:`~surpyval.utils.covariates.coefficient_floor`, ``1 /
    range(Z_j)`` where the range is below 1 or above 100), an additive
    hazard's per typical one of the ``times`` too, as its own fit has it
    (it is a rate); 1 for the others; ``None`` where every unit is 1."""
    from surpyval.multistate._support import is_additive
    from surpyval.utils.covariates import coefficient_floor

    Z = np.asarray(Z, dtype=float)
    if Z.ndim != 2 or Z.shape[1] == 0:
        return None
    pack = Packer.of(models)
    place = np.cumsum(pack.free) - 1
    x = np.asarray(times, dtype=float).ravel()
    x = x[np.isfinite(x) & (x > 0)]
    typical = float(np.median(x)) if x.size else 1.0
    per_time = np.ones(pack.k)
    coefs, start = [], 0
    for m, size in zip(pack.models, pack.sizes):
        k_dist = int(getattr(m, "k_dist", size))
        for col in range(size - k_dist):
            j = start + k_dist + col
            if pack.free[j]:
                coefs.append((int(place[j]), col))
                if is_additive(m):
                    per_time[place[j]] = typical
        start += size
    units = coefficient_floor(pack.k, coefs, Z) / per_time
    return None if np.all(units == 1.0) else units


def _every_covariance(
    pack: Packer,
    theta: npt.NDArray,
    unit: npt.NDArray,
    cov_t: npt.NDArray | None,
) -> npt.NDArray:
    """The covariance of every parameter, a held one's 0, from that of the
    search's values (each in its ``unit``) at ``theta``, the unconstrained
    values; NaN where there is none."""
    size = pack.from_search(theta).size
    if cov_t is None:
        return np.full((size, size), np.nan)
    J = pack.jacobian(theta) * unit
    idx = np.flatnonzero(pack.free)
    cov = np.zeros((size, size))
    # (infinite for a parameter at the end of what a number can hold)
    with np.errstate(over="ignore", invalid="ignore"):
        cov[np.ix_(idx, idx)] = J[:, None] * cov_t * J[None, :]
    return cov


#: The step of the gradient there, at most: this part of the standard error
#: that each parameter has with the others known.
_OF_SD = 1e-3
#: The most Newton steps from the search's end (:func:`fit`). Nearly every
#: fit is done after one.
_NEWTON_STEPS = 10


def _exact_slope(
    gradient: Callable[[Packer, npt.NDArray], npt.NDArray],
    pack: Packer,
    unit: npt.NDArray,
    f: Callable[[npt.NDArray], float],
) -> Callable[[npt.NDArray], npt.NDArray]:
    """``gradient``'s slope of :func:`fit`'s objective ``f``, on the units
    searched; central differences of ``f`` where it has none (a step past
    what the model is defined at)."""
    from surpyval.utils.warnings import ignoring_warnings

    def slope(u: npt.NDArray) -> npt.NDArray:
        try:
            with np.errstate(all="ignore"), ignoring_warnings():
                g = gradient(pack, u * unit) * unit
        except (ValueError, FloatingPointError, ZeroDivisionError):
            g = np.full(u.size, np.nan)
        if not np.all(np.isfinite(g)):
            g = np.empty(u.size)
            for j in range(u.size):
                e = np.zeros(u.size)
                e[j] = 6e-6 * max(1.0, abs(u[j]))
                g[j] = (f(u + e) - f(u - e)) / (2.0 * e[j])
        return g

    return slope


def _until(spent: Callable[[], bool]) -> Callable[[npt.NDArray], None]:
    """A search's callback that ends it once ``spent`` says so."""

    def callback(u: npt.NDArray) -> None:
        if spent():
            raise StopIteration

    return callback


def fit(
    models: list,
    neg_ll: Callable[[list], float],
    what: str,
    n_obs: float = 1.0,
    covariance: bool = True,
    central: bool = False,
    units: npt.NDArray | None = None,
    gtol: float = 1e-5,
    edge: Edge | None = None,
    steps: int | None = None,
    gradient: Callable[[Packer, npt.NDArray], npt.NDArray] | None = None,
    spent: Callable[[], bool] | None = None,
) -> JointFit:
    """Maximise the likelihood over every transition's parameters, from
    ``models`` (the transitions' starting fits); ``neg_ll(models)`` is the
    negative log-likelihood of a list of rebuilt models. ``what`` names
    the fit in the caller's warnings. Without ``covariance`` the search only
    (a covariance of NaN, the maximum unverified). With it, a Newton step
    from the search's end on the Hessian and a central-difference gradient,
    kept where it lowers the negative log-likelihood (BFGS on numerical
    gradients stops short by about the rounding of their forward
    differences), and more of them where that gradient is not yet 0 for
    ``n_obs`` observations. The fit is at a maximum where it gets there and
    the Hessian is positive definite, and ``"unverified"`` otherwise,
    whatever the search said of itself: the caller warns of it
    (:func:`warn_not_definite`), as it may judge the fit first.

    With ``central`` the search takes central-difference gradients (twice
    the evaluations each, but accurate enough to stop on its tolerance
    rather than wander where the forward differences' rounding hides the
    slope) and is run once, to where no slope is above ``gtol``.
    ``units`` (one per free parameter, from :func:`coefficient_units`)
    measures each search value in its own unit: a coefficient of a
    covariate in thousands is searched in steps of its size, so the
    search and its Hessian are as well scaled as with the covariate in
    ones; the default, a unit of 1 for each, is the plain search. With an
    ``edge`` a search that ends near it goes on along it, and the
    covariance of a fit on it is that of the likelihood without the
    limit. ``steps`` is the most of a ``central`` search's, which also ends
    after the step at which ``spent`` first says so."""
    from scipy.optimize import minimize

    from surpyval.univariate.parametric.fitters import OPTIMUM_GTOL
    from surpyval.utils.linalg import numerical_hessian
    from surpyval.utils.warnings import ignoring_warnings

    pack = Packer.of(models)
    unit = np.ones(pack.k) if units is None else np.asarray(units, float)

    # The search is over ``theta / unit`` (``theta`` the packed values on
    # the unconstrained scale); with every unit 1 it is ``theta`` itself.
    def of(u: npt.NDArray, likelihood: Callable[[list], float]) -> float:
        try:
            with np.errstate(all="ignore"), ignoring_warnings():
                models = pack.rebuild(pack.from_search(u * unit))
                value = float(likelihood(models))
        except (ValueError, FloatingPointError, ZeroDivisionError):
            return _BAD
        return value if np.isfinite(value) else _BAD

    def f(u: npt.NDArray) -> float:
        return of(u, neg_ll)

    theta0 = pack.to_search(pack.est) / unit
    most = {} if steps is None else {"maxiter": steps}
    if central:

        # (a step past what the model is defined at has a slope of 1e300)
        with np.errstate(all="ignore"):
            res = minimize(
                f,
                theta0,
                method="BFGS",
                jac=(
                    "3-point"
                    if gradient is None
                    else _exact_slope(gradient, pack, unit, f)
                ),
                options={"gtol": gtol, **most},
                callback=None if spent is None else _until(spent),
            )
        theta = res.x
    else:
        res = minimize(f, theta0, method="BFGS", options={"gtol": 1e-6})
        theta = res.x
    # (BFGS's own stop can come a little early on a flat valley: once more
    # from where it stopped, which is cheap where it was already there)
    if not central:
        res2 = minimize(f, theta, method="BFGS", options={"gtol": 1e-7})
        if res2.fun <= res.fun:
            res, theta = res2, res2.x
    value = float(res.fun)
    taken = int(res.nit)
    on_edge = False
    if edge is not None and value < _BAD:
        free, room = edge.free, edge.room

        def room_at(u: npt.NDArray) -> npt.NDArray:
            with np.errstate(all="ignore"), ignoring_warnings():
                left = room(pack.rebuild(pack.from_search(u * unit)))
            return np.where(np.isfinite(left), left, -1.0)

        def without_limit(u: npt.NDArray) -> float:
            return of(u, free)

        near = np.min(room_at(theta), initial=1.0) < _NEAR_EDGE
        if near or not res.success:
            at, least = _along_the_edge(without_limit, room_at, theta, value)
            further = value - least > 1e-9 * max(1.0, abs(value))
            if further:
                theta, value = at, least
            if further and np.min(room_at(theta)) >= _ON_EDGE:
                # (inside after all: to the top there)
                with np.errstate(all="ignore"), ignoring_warnings():
                    res = minimize(
                        f,
                        theta,
                        method="BFGS",
                        jac="3-point",
                        options={"gtol": gtol},
                    )
                if res.fun < value:
                    theta, value = res.x, float(res.fun)
        on_edge = bool(np.min(room_at(theta), initial=1.0) < _ON_EDGE)
        if on_edge:
            f = without_limit
    if not covariance:
        values = pack.from_search(theta * unit)
        return JointFit(
            models=pack.rebuild(values),
            est=values,
            cov=np.full((values.size, values.size), np.nan),
            neg_ll=value,
            k=pack.k,
            maximum="unverified",
            steps=taken,
        )
    cov_t = newton = None
    level = False
    for _ in range(_NEWTON_STEPS):
        # (a step of the search scale's own size: a log shape near 0, a
        # shape near 1, would otherwise get a step too small for the
        # rounding of the likelihood)
        size = np.maximum(np.abs(theta), 1.0)
        step = np.finfo(float).eps ** 0.25 * size
        H = numerical_hessian(f, theta, step)
        cov_t = _definite_inverse(H)
        if cov_t is None or on_edge:
            break
        # (and one that is short beside its standard error for the slope: a
        # coefficient known to 0.002 had one of 0.6 at its maximum, of the
        # third derivative alone)
        step = np.minimum(step, _OF_SD / np.sqrt(np.diag(H)))
        g = np.empty(theta.size)
        for j in range(theta.size):
            e = np.zeros(theta.size)
            e[j] = step[j]
            g[j] = (f(theta + e) - f(theta - e)) / (2.0 * step[j])
        # The fits' own test of a zero gradient (``is_local_minimum``); and
        # at the wall of an additive hazard's edge, where a search can stop
        # far from the top, that Newton's step promises little
        level = bool(np.max(np.abs(g) * size) < OPTIMUM_GTOL * n_obs)
        if edge is not None:
            level = level and bool(g @ cov_t @ g <= _SHORT)
        if newton is None:
            newton = -(cov_t @ g) * unit
        trial = theta - cov_t @ g
        f_trial = f(trial)
        lower = f_trial < value
        if lower:
            theta, value = trial, f_trial
        if level or not lower:
            break
    at_peak = cov_t is not None and level and value < _BAD and not on_edge
    theta = theta * unit
    values = pack.from_search(theta)
    return JointFit(
        models=pack.rebuild(values),
        est=values,
        cov=_every_covariance(pack, theta, unit, cov_t),
        neg_ll=value,
        k=pack.k,
        maximum=reached(at_peak),
        step=newton,
        on_edge=on_edge,
        steps=taken,
    )


def _definite_inverse(H: npt.NDArray) -> npt.NDArray | None:
    """The inverse of ``H``, or ``None`` where it is not positive definite."""
    try:
        eig = np.linalg.eigvalsh(0.5 * (H + H.T))
        if np.all(np.isfinite(H)) and eig.min() > 0:
            return np.linalg.inv(H)
    except np.linalg.LinAlgError:
        pass
    return None


#: How far a parameter is followed (:func:`_runs_off`): so many of its last
#: Newton steps, and at least this part of its standard error, over which a
#: likelihood with a maximum falls by 5e-7, more than ``_CHANGE``. No
#: further: the integrals lose digits as a hazard steepens.
_STEPS, _OF_SE = 8.0, 0.001
#: What counts as a change of the negative log-likelihood there, relative to
#: its size (at least 1): past the error of the likelihoods' integrals, about
#: 1e-8 at a rate of 64 over an interval of 1.
_CHANGE = 1e-7


def flag_no_maximum(
    joint: JointFit,
    neg_ll: Callable[[list], float],
    transitions: list,
    what: str,
    units: npt.NDArray | None = None,
) -> JointFit:
    """The joint fit, its ``maximum`` ``"no finite maximum"`` with a
    warning that names the parameters, where the likelihood keeps rising
    as some of them run off. ``neg_ll(models)`` is the likelihood it
    maximised, ``transitions`` the transitions' names, and ``what`` and
    ``units`` the fit's (:func:`fit`). The
    estimates and covariance stay as they are, those of where the search
    stopped, as a transition's own regression reports them.

    The transitions' own fits, from which the search starts, judge
    themselves, but on other data: a move known to lie between two times
    is put half way between them. This judges the likelihood fitted.

    On the way to a limit the Newton step does not shrink: along
    ``C - A e^{-s t}`` it is ``1 / s`` wherever the search stopped, and
    ``s t`` is a linear predictor that the exponential keeps below
    ``LOG_MAX`` (``univariate.parametric.fitters.runaway``). So a
    parameter whose step is a smaller part of its size has converged, and
    costs nothing more. The others are followed (:func:`_runs_off`)."""
    from surpyval.univariate.parametric.fitters.runaway import LOG_MAX
    from surpyval.utils.no_maximum import warn_no_maximum
    from surpyval.utils.warnings import ignoring_warnings

    if not np.isfinite(joint.neg_ll) or joint.neg_ll >= _BAD:
        return joint
    pack = Packer.of(joint.models)
    theta = pack.to_search(pack.est)
    size = np.maximum(np.abs(theta), 1.0 if units is None else units)
    if joint.step is None:
        # (no covariance: every parameter is asked about, further out)
        step = np.copysign(size / 10.0, theta)
        far = 2.0 * size
    else:
        step = joint.step
        se = np.sqrt(np.diag(joint.cov))[pack.free] / np.abs(
            pack.jacobian(theta)
        )
        far = np.maximum(_STEPS * np.abs(step), _OF_SE * se)
    suspects = np.flatnonzero(np.abs(step) > size / LOG_MAX)

    def f(t: npt.NDArray) -> float:
        try:
            with np.errstate(all="ignore"), ignoring_warnings():
                value = float(neg_ll(pack.rebuild(pack.from_search(t))))
        except (ValueError, FloatingPointError, ZeroDivisionError):
            return _BAD
        return value if np.isfinite(value) else _BAD

    off = [
        int(j)
        for j in suspects
        if _runs_off(f, theta, int(j), step[j], far[j], size[j])
    ]
    if not off:
        return joint
    names, is_coefficient = [], []
    for m, size_m, transition in zip(pack.models, pack.sizes, transitions):
        k_dist = int(getattr(m, "k_dist", size_m))
        for i, name in enumerate(list(m.covariance_names)[:size_m]):
            names.append(f"{transition}: {name}")
            is_coefficient.append(i >= k_dist)
    place = np.flatnonzero(pack.free)[off]
    listed = ", ".join(f"{names[i]} ({pack.est[i]:.4g})" for i in place)
    one = len(off) == 1
    separated = any(is_coefficient[i] for i in place)
    warn_no_maximum(
        f"{what[0].lower()}{what[1:]} found a likelihood that keeps "
        f"increasing as {listed} run{'s' if one else ''} off without bound"
        + (
            " (a covariate separates the units that made the move from "
            "those that did not, as one level with no moves does)"
            if separated
            else ", towards a limit of the family that none of its members "
            "reaches"
        ),
        "The search stopped where the increase became too small to follow, "
        f"and the value{'' if one else 's'} reported for "
        f"{'it' if one else 'them'}, with the standard "
        f"error{'' if one else 's'} and bounds, "
        f"mean{'s' if one else ''} nothing",
        (
            "remove or coarsen the covariate"
            if separated
            else "use a simpler distribution for that transition (Exponential)"
        ),
    )
    return replace(joint, maximum="no finite maximum")


def _runs_off(
    f: Callable[[npt.NDArray], float],
    theta: npt.NDArray,
    j: int,
    step: float,
    far: float,
    size: float,
) -> bool:
    """Whether ``f`` has no minimum in component ``j``: followed from
    ``theta`` the way ``step`` points, a step and then twice as far each
    time to a distance ``far``, the others at their best values for it,
    ``f`` never rises above where it was. At a minimum it rises, however
    near the minimum the search stopped. A component that ``f`` does not
    depend on back the other way either, as far as its ``size``, is not
    determined rather than infinite, and does not count."""
    from scipy.optimize import minimize

    others = np.arange(theta.size) != j
    at_fit = f(theta)
    change = _CHANGE * max(abs(at_fit), 1.0)

    def best(value: float, start: npt.NDArray) -> tuple[float, npt.NDArray]:
        point = start.copy()
        point[j] = value
        if not np.any(others):
            return f(point), point

        def g(rest: npt.NDArray) -> float:
            point[others] = rest
            return f(point)

        res = minimize(
            g,
            start[others],
            method="BFGS",
            jac="3-point",
            options={"gtol": 1e-6},
        )
        point[others] = res.x
        return float(res.fun), point

    way = float(np.sign(step))
    ahead = [abs(step) * 2.0**k for k in range(40)]
    point = theta
    for distance in [d for d in ahead if d < far] + [far]:
        value, point = best(theta[j] + way * distance, point)
        if value > at_fit + change:
            return False
    for distance in (4.0 * abs(step), 16.0 * abs(step), size):
        if best(theta[j] - way * distance, theta)[0] > at_fit + change:
            return True
    return False
