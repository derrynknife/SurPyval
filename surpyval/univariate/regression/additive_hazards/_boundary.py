"""The last steps of an additive hazards fit that ends on the boundary of
its support.

The cumulative hazard and the hazard cannot be negative at an observation
(``AdditiveHazardsFitter._outside_support``). Where the likelihood would go
on rising past that limit its maximum is on it, and a search that only
meets the limit as a wall stops wherever it hits: on one set of 30 units it
was 0.6 short in the log-likelihood in one unit of time and not in another
(#2043, #2190). Along the limit the likelihood has an ordinary maximum,
which sequential quadratic programming finds: ``H`` and ``h`` at the
observations are the constraints, with their derivatives (Nocedal & Wright
2006, ch. 18). Its answer is taken for a maximum only where it is one, by
the first and second order conditions of a constrained maximum (ch. 12):
on a likelihood with no highest point the steps can run off instead.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Iterable
from typing import Any

import numpy as onp
import numpy.typing as npt
from autograd import grad, hessian, jacobian, value_and_grad
from scipy.optimize import OptimizeResult, minimize, nnls

import surpyval.utils.boxed_numpy as np
from surpyval.univariate.parametric.fitters import OPTIMUM_GTOL
from surpyval.univariate.parametric.fitters.runaway import search_derivatives
from surpyval.utils.linalg import finite_svd
from surpyval.utils.warnings import caller_stacklevel

#: The share of the baseline's cumulative hazard (or hazard) that is left at
#: the observations held on the limit: inside it by less than the search's
#: own checks can see, and by more than rounding.
_LEFT = 1e-9
#: How often the search starts again from its own answer, and the most steps
#: each takes. The 203 maxima found on 370 random fits took at most 22; one
#: that takes them all is following a likelihood with no highest point.
_TIMES = 3
_STEPS = 100
#: An observation is on the limit where the least step to it, in the
#: likelihood's own units (one standard error of one observation), is
#: shorter than this.
_ON = 1e-6
#: The standard error of one observation, as a multiple of the parameter's
#: size, past which the likelihood is flat along the limit: the parameter is
#: running off. Along a run-off the slope and the curvature, for a change of
#: the parameter by its own size, fall together, so where the slope passes
#: for 0 the curvature is below the same tolerance. On 88 random fits held
#: on the limit it was 0.4 to 5, and 58 on one.
_FLAT = OPTIMUM_GTOL**-0.5
#: The failures a baseline estimated at 0 still expects, for each unit (of 100
#: at least): a fit stops there once its slope passes for 0. With 10 to
#: 20,000 units, on four baselines, it was at most 2e-6, and the least of a
#: baseline above 0 was 1e-4 (0.19 failures).
_NO_FAILURES = 1e-5
#: Shares of a hazard that differ by less are the same, to rounding.
_ROUNDING = 1e-12


def least_share(fitter: Any, data: Any, params: Any) -> tuple[float, float]:
    """The least share of the baseline's ``H`` (or ``h``, at an observed
    time) that the covariates leave at an observed point of ``data``, and
    the time of that point; ``(inf, nan)`` with none. Of points that are left
    the same share, as all of a group's are under a constant hazard, it is
    the earliest, and not the one that rounding picks."""
    k = fitter.k_dist
    shares, times = [onp.empty(0)], [onp.empty(0)]
    with onp.errstate(all="ignore"):
        for x, Z, observed in fitter._observed_points(data):
            pairs = [(fitter.Hf, fitter.Hf_dist)]
            if observed:
                pairs.append((fitter.hf, fitter.hf_dist))
            for f, f0 in pairs:
                v = onp.asarray(f(x, Z, *params), dtype=float).ravel()
                v0 = onp.broadcast_to(
                    onp.asarray(f0(x, *params[:k]), dtype=float).ravel(),
                    v.shape,
                )
                shares.append(onp.where(v0 > 0, v / v0, onp.inf))
                times.append(onp.ravel(x))
    share, at = onp.concatenate(shares), onp.concatenate(times)
    known = onp.isfinite(share)
    if not known.any():
        return onp.inf, onp.nan
    least = float(share[known].min())
    same = known & (share <= least + _ROUNDING)
    return least, float(at[same].min())


def _no_baseline(model: Any) -> bool:
    """Whether the baseline of the additive hazards fit ``model`` is
    estimated at 0, the covariates giving all of the hazard: in all it
    expects fewer than ``_NO_FAILURES`` failures for each unit. (At a maximum
    with a baseline it expects as many as its share of the failures seen.)"""
    data, k = model.data, model.model.k_dist
    base = model._eval_params()[:k]
    count = failures = 0.0
    with onp.errstate(all="ignore"):
        for part, times in (("o", "o"), ("r", "r"), ("l", "l"), ("i", "ir")):
            n = onp.asarray(getattr(data, f"n_{part}"), dtype=float)
            x = onp.asarray(getattr(data, f"x_{times}"), dtype=float)
            if n.size:
                H = onp.asarray(model.model.Hf_dist(x, *base), dtype=float)
                failures += float(onp.sum((n * H)[onp.isfinite(x)]))
                count += float(onp.sum(n))
    return failures < _NO_FAILURES * max(count, 100.0)


def on_the_boundary(models: Iterable[tuple[str, Any]]) -> str:
    """What puts one of the fitted regressions ``models``, each with its name
    (``""`` or ``"of cause 2"``), on the boundary of its support, in words:
    an observation that holds it, or a baseline estimated at 0. ``""`` where
    none is on it, and for a restored one, which has no likelihood to search.
    """
    why = []
    for name, model in models:
        of = name + " " if name else ""
        additive = getattr(model, "_is_additive", None)
        if getattr(model, "data", None) is None or not callable(additive):
            continue
        at = getattr(model, "held_at", None)
        if at is not None:
            why.append(f"held by the observation {of}at x = {at:.4g}")
        elif additive() and _no_baseline(model):
            why.append(f"the baseline hazard {of}is estimated at 0")
    return " and ".join(why)


def _has_wald(model: Any) -> bool:
    """Whether ``model`` has a standard error for each parameter it
    estimated. An additive hazards fit has none where nothing curves the
    likelihood along a limit that holds it, as in a group with no failures;
    a model that is no regression is not looked at."""
    errors = getattr(model, "_summary_se", None)
    if errors is None:
        return True
    held = model._held()
    return all(
        name in held or onp.isfinite(se)
        for name, se in zip(model.parameter_names, errors())
    )


def warn_ratio_on_the_boundary(
    models: Iterable[tuple[str, Any]], test: bool = False
) -> None:
    """Warn, once, that an answer read from the likelihood ratio (a bound, or
    with ``test`` the p-value of ``likelihood_ratio_test``) rests on a law
    that does not hold on the boundary of the support, where one of
    ``models``, each with its name in the model asked (``""`` for the model
    itself), is an additive hazards fit there.

    The law asks for an estimate inside the support. In simulations of two
    groups of 20 with no difference between them the 95% interval for the
    coefficient held 0 in 90% of samples on a Weibull baseline of shape 2,
    and in 88% on one of shape 3. The bootstrap was no better (the
    percentile interval 89% and 77%, BCa 89% and 83%). The Wald interval was
    wide (98% and 100%)."""
    models = list(models)
    why = on_the_boundary(models)
    if not why:
        return
    answer = "This p-value" if test else "These likelihood-ratio bounds"
    wrong = "too small" if test else "too narrow"
    if not all(_has_wald(model) for _, model in models):
        instead = (
            f"There is no Wald {'test' if test else 'bound'} to use in its "
            "place, as the fit has no covariance (where a group has no "
            f"failures, say): take {'it' if test else 'these'} as rough."
        )
    elif test:
        instead = (
            "p_values has the Wald test of each coefficient, which did not "
            "reject too often in simulations of two groups with no "
            "difference between them (it has little power there)."
        )
    else:
        instead = (
            "method='wald' gives wider bounds, which were not too narrow in "
            "simulations of two groups with no difference between them; "
            "'bootstrap' and 'bca' were no better than these."
        )
    warnings.warn(
        f"{answer} can be {wrong}. The additive hazards fit is on the "
        f"boundary of its support ({why}), where the likelihood ratio does "
        "not follow the chi-squared distribution it is read against. "
        f"{instead}",
        RuntimeWarning,
        stacklevel=caller_stacklevel(),
    )


def warn_no_search_from_the_boundary(
    models: Iterable[tuple[str, Any]], what: str, instead: str = ""
) -> bool:
    """Whether one of ``models``, each with its name, is an additive hazards
    fit on the boundary of its support, with a warning that the
    likelihood-ratio bounds over the parameters of all of them (of every
    ``what``) are ``nan``. The search for them starts at the estimate and
    cannot leave that limit: the upper bound on an incidence of 0.18 was the
    estimate, for 0.31, and with a baseline at 0 it stopped in an error.
    ``instead`` is what to do first."""
    models = list(models)
    why = on_the_boundary(models)
    if not why:
        return False
    wald = all(_has_wald(model) for _, model in models)
    use = "method='bootstrap'" + " or method='wald'" * wald
    warnings.warn(
        "The likelihood-ratio bounds are nan: an additive hazards fit is on "
        f"the boundary of its support ({why}), and the search over the "
        f"parameters of every {what} cannot leave it. The bounds it would "
        "stop at can be far too narrow. "
        f"{instead + ', or use' if instead else 'Use'} {use}.",
        RuntimeWarning,
        stacklevel=caller_stacklevel(),
    )
    return True


class _Limits:
    """``H`` and ``h`` at the observed points, less the share ``left`` of
    the baseline's, as the constraints of the search, and their derivatives
    in the parameters. A baseline hazard that is infinite (a Weibull's at 0
    with a shape below 1) leaves no limit there: its constraint is 1, met
    whatever the coefficients."""

    def __init__(self, fitter: Any, data: Any, left: float = 0.0) -> None:
        self.k = int(fitter.k_dist)
        self.keep = 1.0 - left
        self.start = float(fitter.dist.support[0])
        self.parts = []
        for x, Z, observed in fitter._observed_points(data):
            x = onp.asarray(x, dtype=float).ravel()
            Z = onp.asarray(Z, dtype=float)
            self.parts.append((fitter.Hf_dist, x, x[:, None] * Z))
            if observed:
                self.parts.append((fitter.hf_dist, x, Z))
        #: The time of each constraint's observation
        self.times = onp.concatenate([x for _, x, _ in self.parts])

    def value(self, params: npt.NDArray) -> npt.NDArray:
        base, beta = params[: self.k], params[self.k :]
        out = [
            self.keep * onp.asarray(f(x, *base), dtype=float) + A @ beta
            for f, x, A in self.parts
        ]
        found = onp.concatenate(out)
        return onp.where(onp.isposinf(found), 1.0, found)

    def slope(self, params: npt.NDArray) -> npt.NDArray:
        base = params[: self.k]
        rows = []
        for f, x, A in self.parts:
            # (at the start of the support by itself: a formula's derivative
            # there can be 0 log 0, which is 0, and would be every row's)
            first = x == self.start
            of_base = onp.zeros((x.size, self.k))
            for rows_of in (first, ~first):
                if rows_of.any():
                    of_base[rows_of] = self.keep * _in_the_parameters(
                        f, x[rows_of], base
                    )
            of_base[first] = onp.nan_to_num(of_base[first], nan=0.0)
            row = onp.hstack([of_base, A])
            row[onp.isposinf(onp.asarray(f(x, *base), dtype=float))] = 0.0
            rows.append(row)
        return onp.vstack(rows)

    def bend(self, params: npt.NDArray, by: npt.NDArray) -> npt.NDArray:
        """The second derivatives of the constraints in the parameters,
        added up with the weights ``by`` (0 in the coefficients, in which
        each is linear); ``nan`` where they cannot be had."""
        out = onp.zeros((len(params), len(params)))
        at = 0
        for f, x, _ in self.parts:
            w = by[at : at + x.size]
            at += x.size
            first = x == self.start
            for on in ((w > 0) & ~first, (w > 0) & first):
                if not on.any():
                    continue

                def total(
                    b: Any, f: Any = f, x: Any = x[on], w: Any = w[on]
                ) -> Any:
                    return self.keep * np.sum(w * f(x, *b))

                found = search_derivatives(total, params[: self.k])
                bent = onp.nan if found is None else found[0]
                if first[on].all():
                    bent = onp.nan_to_num(bent, nan=0.0)
                out[: self.k, : self.k] += bent
        return out


def _in_the_parameters(f: Any, x: npt.NDArray, base: Any) -> npt.NDArray:
    """The derivative of ``f(x, *base)`` in each of ``base``, ``(n, k)``:
    in one pass over parameters given for each ``x`` where the function
    takes them so."""
    n, k = x.size, len(base)
    each = onp.broadcast_to(onp.asarray(base, dtype=float), (n, k))
    try:
        out = onp.asarray(
            grad(lambda b: np.sum(f(x, *[b[:, j] for j in range(k)])))(
                onp.array(each)
            )
        )
        if out.shape == (n, k) and onp.all(onp.isfinite(out)):
            return out
    except (TypeError, ValueError, IndexError):
        pass
    whole = jacobian(lambda b: f(x, *b))(onp.asarray(base, dtype=float))
    return onp.asarray(whole, dtype=float).reshape(n, k)


def along_the_limit(
    fitter: Any,
    data: Any,
    neg_ll: Callable,
    free_ll: Callable,
    params_of: Callable,
    free: list[int],
    start: npt.NDArray,
    n_obs: float,
) -> Any:
    """The maximum of the likelihood with every observation inside the
    support, from ``start``, as an optimiser's result, or ``None`` where
    none higher is found. ``neg_ll(u)`` is the fit's likelihood in the
    coordinates it searches, ``params_of(u)`` its parameters (``free`` those
    that move, in the order of ``u``) and ``free_ll(params)`` the likelihood
    without the limit. The unit of each coordinate is the likelihood's own,
    so the answer does not depend on the unit of time. Whether the answer is
    a maximum is for :func:`held_at` to say."""
    limits = _Limits(fitter, data, _LEFT)
    of_u = value_and_grad(lambda u: free_ll(params_of(u)) / n_obs)
    each = grad(lambda u: np.sum(np.array(params_of(u))[np.array(free)]))
    u0 = onp.asarray(start, dtype=float)
    best = float(neg_ll(u0))
    found = None
    with onp.errstate(all="ignore"):
        try:
            curve = hessian(lambda u: free_ll(params_of(u)) / n_obs)(u0)
        except (TypeError, ValueError):
            return None
        curve = onp.abs(onp.diag(onp.asarray(curve, dtype=float)))
        usable = onp.isfinite(curve) & (curve > 0)
        unit = onp.where(usable, 1 / onp.sqrt(onp.where(usable, curve, 1)), 1)

        def slope(u: npt.NDArray) -> npt.NDArray:
            params = onp.asarray(params_of(u), dtype=float)
            return limits.slope(params)[:, free] * onp.asarray(each(u)) * unit

        size = onp.linalg.norm(slope(u0), axis=1)
        size = onp.where(onp.isfinite(size) & (size > 0), size, 1.0)
        for _ in range(_TIMES):
            at = u0

            def value(y: npt.NDArray, at: Any = at) -> tuple:
                v, g = of_u(at + unit * y)
                g = onp.asarray(g, dtype=float) * unit
                if onp.isfinite(v) and onp.all(onp.isfinite(g)):
                    return float(v), g
                return 1e10, onp.zeros(y.size)

            def left(y: npt.NDArray, at: Any = at) -> npt.NDArray:
                params = onp.asarray(params_of(at + unit * y), dtype=float)
                return onp.nan_to_num(limits.value(params) / size, nan=-1.0)

            def left_slope(y: npt.NDArray, at: Any = at) -> npt.NDArray:
                return onp.nan_to_num(slope(at + unit * y) / size[:, None])

            res = minimize(
                value,
                onp.zeros(u0.size),
                jac=True,
                method="SLSQP",
                constraints={"type": "ineq", "fun": left, "jac": left_slope},
                options={"ftol": 1e-12, "maxiter": _STEPS},
            )
            u = at + unit * onp.asarray(res.x, dtype=float)
            v = float(neg_ll(u))
            if not (onp.isfinite(v) and v < best):
                break
            gained = best - v
            best, u0 = v, u
            found = OptimizeResult(x=u, fun=v, success=True)
            if gained < 1e-9 * n_obs or res.nit >= _STEPS:
                break
    return found


def held_at(
    fitter: Any,
    data: Any,
    free_ll: Callable,
    params: npt.NDArray,
    free: list[int],
    bounds: Any,
    floor: npt.ArrayLike,
    n_obs: float,
) -> float | None:
    """The time of the observation that holds the likelihood at ``params``,
    where that is a maximum along the boundary of the support; ``None``
    where it is not one, or no observation holds it.

    It is one where the likelihood rises only by leaving the support or the
    parameters' own ``bounds`` (its slope is a sum of the limits' slopes,
    each pushing outwards: the Karush-Kuhn-Tucker conditions) and curves
    down in every direction along the limits that hold it. Both are read in
    the parameters themselves, not in the logs a fit searches in: a rate
    held at 0 is an ordinary limit there, and an infinite log. ``free`` are
    the parameters that move, and ``floor`` the least size of each."""
    params = onp.asarray(params, dtype=float)
    low = onp.array([_or(b[0], -onp.inf) for b in bounds])[free]
    upp = onp.array([_or(b[1], onp.inf) for b in bounds])[free]
    v0 = params[free]

    def of_free(v: Any) -> Any:
        full = list(params)
        for i, j in enumerate(free):
            full[j] = v[i]
        return free_ll(np.array(full)) / n_obs

    found = search_derivatives(of_free, v0)
    if found is None or not all(onp.all(onp.isfinite(d)) for d in found):
        return None
    H, g = found
    bounded = onp.isfinite(low) | onp.isfinite(upp)
    size = onp.where(
        bounded,
        onp.minimum(v0 - low, upp - v0),
        onp.maximum(onp.abs(v0), onp.asarray(floor, dtype=float)),
    )
    limits = _Limits(fitter, data)
    curve = onp.diag(H)
    with onp.errstate(all="ignore"):
        unit = onp.where(curve > 0, 1 / onp.sqrt(onp.abs(curve)), size)
        eye = onp.eye(v0.size)
        value = onp.concatenate([limits.value(params), v0 - low, upp - v0])
        slope = onp.vstack([limits.slope(params)[:, free], eye, -eye]) * unit
        length = onp.linalg.norm(slope, axis=1)
        on = onp.flatnonzero(value / length < _ON)
    walls = slope[on] / length[on, None]
    if not (on.size and onp.all(onp.isfinite(walls))):
        return None
    try:
        push, _ = nnls(walls.T, g * unit)
    except RuntimeError:
        return None
    if onp.max(onp.abs(walls.T @ push - g * unit)) > OPTIMUM_GTOL:
        return None
    holds = push > OPTIMUM_GTOL
    of_data = on < limits.times.size
    if not onp.any(holds & of_data):
        return None
    # The curvature along the limits that hold it: the likelihood's, less
    # that of the limits themselves
    by = onp.zeros(limits.times.size)
    by[on[of_data]] = (push / length[on])[of_data]
    bent = (H - limits.bend(params, by)[onp.ix_(free, free)]) * onp.outer(
        unit, unit
    )
    _, sizes, across = finite_svd(walls[holds])
    along = across[int(onp.sum(sizes > 1e-8)) :].T
    if along.shape[1]:
        try:
            root = onp.linalg.cholesky(along.T @ bent @ along)
        except onp.linalg.LinAlgError:
            return None
        error = onp.linalg.norm(onp.linalg.solve(root, along.T), axis=0) * unit
        moves = onp.linalg.norm(along, axis=1) > 1e-8
        if not onp.all(error[moves] < _FLAT * size[moves]):
            return None
    # (its hazard is 0 by its covariates, where one of them is: the baseline
    # alone is 0 at no other observation than those with none)
    coefs = onp.asarray(free) >= limits.k
    by_them = of_data & onp.any(walls[:, coefs] != 0, axis=1)
    may = by_them if onp.any(holds & by_them) else of_data
    top = int(onp.argmax(onp.where(may, push, 0)))
    # (the earliest of those that are one and the same limit, as all of a
    # group's are under a constant hazard, where rounding shares out the push)
    same = may & (onp.max(onp.abs(walls - walls[top]), axis=1) <= _ROUNDING)
    return float(onp.min(limits.times[on[same]]))


def _or(value: float | None, other: float) -> float:
    return other if value is None else float(value)
