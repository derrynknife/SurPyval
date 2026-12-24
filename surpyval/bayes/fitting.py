"""``fit_bayes``: prior times likelihood, by the engine that fits.

The thin ``Weibull.fit_bayes`` / ``fit_bayes_from_df`` methods on every
distribution delegate here. Nothing here changes how ``fit`` works: the
maximum-likelihood fit is called only as a user would call it, for a
starting point and for the comparison in the summary.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import numpy.typing as npt

from surpyval.bayes.engines import conjugate
from surpyval.bayes.engines.grid import START_POINTS as _GRID_DIMS
from surpyval.bayes.engines.grid import (
    GridError,
    find_mode,
    lattice_quantile,
    run_grid,
    start_scales,
)
from surpyval.bayes.engines.laplace import run_laplace
from surpyval.bayes.likelihood import LogLikelihood, model_parameter_names
from surpyval.bayes.prior import BoundPriors, PriorSpec, quantity_at
from surpyval.utils.no_maximum import AT_A_MAXIMUM
from surpyval.utils.surpyval_data import SurpyvalData, notation_as_data
from surpyval.utils.warnings import ignoring_warnings

METHODS = ("auto", "grid", "conjugate", "laplace")
#: Families whose support moves with their parameters, which the grid
#: does not take in this version.
_MOVING_SUPPORT = ("Uniform", "Beta4")


def _parameter_bounds(
    dist: Any, data: SurpyvalData, offset: bool, lfp: bool, zi: bool
) -> list[tuple]:
    bounds = list(dist.bounds)
    if offset:
        upper = _offset_upper(data, zi)
        bounds = [(None, upper)] + bounds
    if lfp:
        bounds.append((0, 1))
    if zi:
        bounds.append((0, 1))
    return bounds


def _offset_upper(data: SurpyvalData, zi: bool) -> float:
    """The largest offset the data allow: the smallest value that locates
    a failure (an exact failure, a left-censoring time or an interval's
    upper end), as for ``fit(..., offset=True)``; with zero inflation,
    exact zeros and left-censoring times belong to the mass at 0."""
    x = np.asarray(data.x, dtype=float)
    c = np.asarray(data.c)
    upper = x[:, -1] if x.ndim == 2 else x
    constrains = c != 1
    if zi:
        constrains &= ~((c == 0) & (upper == 0)) & (c != -1)
    if np.any(constrains):
        return float(np.min(upper[constrains]))
    everything = x[x != 0] if zi else x
    return float(np.min(everything))


def _check_dist(dist: Any, method: str) -> None:
    if getattr(dist, "discrete", False) and dist.name != "Bernoulli":
        raise ValueError(
            f"fit_bayes covers the continuous distributions (and the "
            f"Bernoulli with a Beta prior) in this version; {dist.name} is "
            "discrete. log_likelihood_fn and posterior draws from another "
            "sampler are the way to a Bayesian fit of it for now."
        )
    if dist.name == "ExactEventTime":
        raise ValueError(
            "fit_bayes does not take ExactEventTime: it is given its "
            "parameters (a point mass), not fitted."
        )
    if dist.name == "Hypoexponential":
        raise ValueError(
            "fit_bayes does not take Hypoexponential: its parameters are "
            "one rate per stage, and fit_bayes has no argument for the "
            "number of stages. Fit it by maximum likelihood, "
            "Hypoexponential.fit(x, stages=m)."
        )
    if dist.name in _MOVING_SUPPORT:
        raise ValueError(
            f"fit_bayes does not take {dist.name} in this version: its "
            "support moves with its parameters, which the grid does not "
            "hold. Use a distribution with a fixed support."
        )
    if method not in METHODS:
        raise ValueError(
            f"method must be one of {', '.join(METHODS)}; got {method!r}. "
            "('laplace' takes any number of free parameters; for an exact "
            "posterior of more than three, use PyMC through surpyval.pymc.)"
        )


def _validate_data(
    dist: Any, data: SurpyvalData, offset: bool, zi: bool
) -> None:
    """The data checks ``fit`` makes that are about the data, not about
    whether maximum likelihood has an answer (a prior can supply what
    the data lack, so those are left to the posterior's own checks)."""
    dist._check_offset_and_grid(data, offset)
    if zi and dist.support[0] != 0:
        raise ValueError(
            "zero-inflated models can only work with models starting at 0"
        )
    if offset:
        dist._check_inside_support(data, offset=True)
    else:
        dist._check_inside_support(data, every_row=True, zero_inflated=zi)


def bayes_data(what: str, x: Any = None, **arrays: Any) -> SurpyvalData:
    """The data of a Bayesian fit (``fit_bayes``, ``update``,
    ``prior.from_data``) as a ``SurpyvalData``: built from the arrays, or
    ``x`` itself where it is one. What the Bayesian fit has no place for
    (weights, covariates, event types, time-varying covariates, marker
    readings) is refused, not dropped, as ``Weibull.fit(data)`` refuses
    it."""
    from surpyval.utils.surpyval_data import lost_message
    from surpyval.utils.weights import (
        BAYES_INSTEAD,
        BAYES_WHY,
        refuse_weighted_data,
    )

    x = notation_as_data(x)
    if isinstance(x, SurpyvalData):
        given = [k for k, v in arrays.items() if v is not None]
        if given:
            raise ValueError(
                f"With a SurpyvalData as the data, leave out "
                f"{', '.join(given)}: the data object holds them."
            )
        data = x
    else:
        data = SurpyvalData(x=x, **arrays)
    refuse_weighted_data(data, what, BAYES_WHY, BAYES_INSTEAD)
    lost = []
    if getattr(data, "Z", None) is not None:
        lost.append("covariates")
    if getattr(data, "e", None) is not None:
        lost.append("event types")
    if getattr(data, "time_varying_covariates", None) is not None:
        lost.append("time-varying covariates")
    states = getattr(data, "s", None)
    if states is not None and len(set(states.tolist())) > 1:
        lost.append("states")
    if lost:
        raise ValueError(f"{what}: {lost_message(lost, False)}")
    if getattr(data, "m", None) is not None:
        raise ValueError(
            f"{what}: this fit takes no markers, which the SurpyvalData "
            'holds; use data.without("markers") (the joint models, such as '
            "WeibullJointPH, fit them)."
        )
    return data


def _validate_outcomes(
    dist: Any, data: SurpyvalData, offset: bool, lfp: bool, zi: bool
) -> None:
    """The checks ``Bernoulli.fit`` makes: every outcome a 0 or a 1, seen
    as it was (no censoring, no truncation), and none of the offset,
    limited-failure or zero-inflated forms."""
    forms = [k for k, v in (("offset", offset), ("lfp", lfp), ("zi", zi)) if v]
    if forms:
        raise ValueError(
            f"A {dist.name} has no {', '.join(forms)} form: leave out "
            f"{', '.join(f'{k}=True' for k in forms)}."
        )
    x = np.asarray(data.x, dtype=float)
    c = np.asarray(data.c)
    if x.ndim == 2 or np.any(c != 0):
        k = int(np.sum(c != 0))
        raise ValueError(
            f"A {dist.name} fit takes outcomes that were seen (0 or 1); "
            f"{k} row{'s' if k != 1 else ''} of the data "
            f"{'are' if k != 1 else 'is'} censored (c other than 0). Give "
            "each outcome as seen, with c left out."
        )
    t = np.asarray(data.t, dtype=float)
    if np.any(np.isfinite(t)):
        raise ValueError(
            f"A {dist.name} fit takes no truncation (t, tl or tr): an "
            "outcome is a 0 or a 1, with no range of times to truncate. "
            "Leave t, tl and tr out."
        )
    if not np.isin(x, (0, 1)).all():
        bad = np.unique(x[~np.isin(x, (0, 1))])
        shown = ", ".join(f"{v:g}" for v in bad[:5])
        raise ValueError(
            f"'x' must be either 0 or 1 for a {dist.name}; the data hold "
            f"{shown}{', ...' if bad.size > 5 else ''}. Code each outcome "
            "as 1 (the event) or 0."
        )


def _fallback_start(
    dist: Any, data: SurpyvalData, bound: BoundPriors
) -> npt.NDArray | None:
    """A start where the maximum-likelihood fit fails: the plain fit (or
    the distribution's own initial guess) for its parameters, middling
    values for the extras, and each prior's centre where it has one."""
    plain = _mle_start(
        dist,
        data,
        False,
        False,
        False,
        {k: v for k, v in bound.fixed.items() if k in dist.parameter_names},
    )
    if plain is not None:
        dp = list(np.atleast_1d(plain.params))
    else:
        try:
            with ignoring_warnings(), np.errstate(all="ignore"):
                dp = list(np.atleast_1d(dist._parameter_initialiser(data)))
        except (ValueError, TypeError, RuntimeError, IndexError):
            return None
    vals = dict(zip(dist.parameter_names, dp))
    t_up = bound.transforms[0].upper if bound.offset else 0.0
    vals["gamma"] = t_up - max(abs(t_up), 1.0) * 0.5
    vals["lfp_p"] = 0.9
    vals["f0"] = 0.05
    vals.update(bound.fixed)
    theta = np.array([[float(vals[n]) for n in bound.names]])
    with np.errstate(all="ignore"):
        phi = bound.to_phi(theta)[0]
    for k, p in bound.spec.single.items():
        if k in bound.free_names and not p.is_fixed:
            t = bound.transforms[bound.names.index(k)]
            c = p.centre_phi(t)
            if c is not None:
                phi[bound.free_names.index(k)] = c
    return phi if np.all(np.isfinite(phi)) else None


def _has_failure_information(data: SurpyvalData) -> bool:
    return bool(np.any(np.asarray(data.c) != 1))


def _mle_start(
    dist: Any,
    data: SurpyvalData,
    offset: bool,
    lfp: bool,
    zi: bool,
    fixed: dict[str, float],
) -> Any:
    """The maximum-likelihood fit, or None where it fails (quietly: it is
    only a starting point and a comparison)."""
    from surpyval.utils.no_maximum import quiet_maximum_warnings

    if not _has_failure_information(data) or dist.discrete:
        return None
    try:
        with ignoring_warnings(), quiet_maximum_warnings():
            with np.errstate(all="ignore"):
                return dist._fit_from_surpyval_data(
                    data,
                    offset=offset,
                    lfp=lfp,
                    zi=zi,
                    fixed=fixed or None,
                )
    except (ValueError, RuntimeError, np.linalg.LinAlgError):
        return None


def _theta_of(model: Any, names: list[str]) -> npt.NDArray:
    vals = dict(zip(model.dist.parameter_names, np.atleast_1d(model.params)))
    vals["gamma"] = getattr(model, "gamma", 0.0)
    vals["lfp_p"] = getattr(model, "lfp_p", 1.0)
    vals["f0"] = getattr(model, "f0", 0.0)
    return np.array([float(vals[n]) for n in names])


def search_scales(
    mle: Any, bound: BoundPriors, log_post: Any, start: npt.NDArray
) -> npt.NDArray:
    """The peak search's scale for each free coordinate, as a target's
    (:meth:`surpyval.bayes.target.Target.coordinate_scales`): the
    maximum-likelihood fit's standard errors on the unconstrained
    scale, and where it has none (no fit, or a parameter its
    covariance does not cover, such as an offset), the posterior's
    curvature at the first start. So the search is the same whatever
    the unit of time: a Normal's ``mu`` in a unit of millionths is
    searched as one of order 1."""
    from surpyval.bayes.target import axis_scales

    out = np.full(bound.d, np.nan)
    if mle is not None:
        try:
            with ignoring_warnings(), np.errstate(all="ignore"):
                names = list(mle.covariance_names)
                part = np.asarray(mle.covariance(), dtype=float)
            k = len(bound.names)
            cov = np.full((k, k), np.nan)
            at = [bound.names.index(n) for n in names]
            cov[np.ix_(at, at)] = part
            se = axis_scales(_theta_of(mle, bound.names), cov, bound)
            if se is not None:
                out = se
        except Exception:  # a fit that cannot give its covariance
            pass
    if np.isnan(out).any():
        out = np.where(np.isnan(out), start_scales(log_post, start), out)
    return out


def check_summary(dist: Any, bound: BoundPriors) -> Any:
    """The numbers the grid's self-check compares: the 2.5%, 50% and
    97.5% points of each free parameter and of the 10% quantile."""

    def summary(phi: npt.NDArray, w: npt.NDArray, shape: tuple) -> npt.NDArray:
        theta = bound.full_theta(phi)
        cols = [theta[:, i] for i in bound.free_idx]
        with np.errstate(all="ignore"):
            q10 = np.asarray(
                quantity_at(dist, ("q", 0.1), bound.theta_dict(phi)),
                dtype=float,
            )
        if np.all(np.isfinite(q10)):
            cols.append(q10)
        return lattice_quantile(
            np.stack(cols, axis=1), w, [0.025, 0.5, 0.975], shape
        ).T

    return summary


def build_bound(
    dist: Any,
    data: SurpyvalData,
    priors: Any,
    offset: bool,
    lfp: bool,
    zi: bool,
    fixed: dict[str, float] | None,
) -> BoundPriors:
    spec = PriorSpec.parse(priors)
    names = model_parameter_names(dist, offset, lfp, zi)
    bounds = _parameter_bounds(dist, data, offset, lfp, zi)
    fixed = dict(fixed or {})
    for k in fixed:
        if k not in names:
            raise ValueError(
                f"fixed names {k!r}, which is not a parameter of this fit "
                f"({', '.join(names)})."
            )
    return BoundPriors(spec, dist, names, bounds, offset, lfp, zi, fixed)


def fit(
    dist: Any,
    x: Any = None,
    c: Any = None,
    n: Any = None,
    t: Any = None,
    *,
    priors: Any = None,
    offset: bool = False,
    zi: bool = False,
    lfp: bool = False,
    tl: Any = None,
    tr: Any = None,
    xl: Any = None,
    xr: Any = None,
    fixed: dict[str, float] | None = None,
    method: str = "auto",
    points: int | None = None,
    unit: Any = None,
    importance: bool = False,
) -> Any:
    """The Bayesian fit; see ``ParametricFitter.fit_bayes``."""
    from surpyval.utils.units import normalise_unit, same_unit

    _check_dist(dist, method)
    data = bayes_data(
        "fit_bayes", x, c=c, n=n, t=t, tl=tl, tr=tr, xl=xl, xr=xr
    )
    canonical = normalise_unit(unit)
    held = getattr(data, "unit", None)
    if (
        canonical is not None
        and held is not None
        and not same_unit(held, canonical)
    ):
        raise ValueError(
            f"The data's ages are in {held!r}, but unit={unit!r} was given "
            "to the fit: leave unit= out, or convert the data."
        )
    spec = PriorSpec.parse(priors)
    started = time.perf_counter()
    if dist.discrete:
        _validate_outcomes(dist, data, offset, lfp, zi)
    else:
        _validate_data(dist, data, offset, zi)
    bound = build_bound(dist, data, spec, offset, lfp, zi, fixed)
    if bound.d == 0:
        raise ValueError(
            "Every parameter is fixed, so there is nothing to fit: use "
            f"{dist.name}.from_params(...)."
        )
    model = _posterior(dist, data, bound, method, points, importance)
    model.unit = canonical if canonical is not None else held
    model.diagnostics["seconds"] = time.perf_counter() - started
    model._warn_conflicts()
    return model


def check_grid_points(points: Any) -> int | None:
    """``points`` as a whole number of at least 2 (a grid needs two points
    a parameter to have a cell), or ``None``; refuses anything else,
    naming it."""
    if points is None:
        return None
    ok = not isinstance(points, (bool, np.bool_)) and isinstance(
        points, (int, float, np.integer, np.floating)
    )
    if ok:
        ok = bool(np.isfinite(points)) and float(points) == int(points)
    if not ok or int(points) < 2:
        raise ValueError(
            f"points must be a whole number of at least 2 (the grid's "
            f"starting points per parameter); got {points!r}. Leave it out "
            "for the default."
        )
    return int(points)


def _posterior(
    dist: Any,
    data: SurpyvalData | None,
    bound: BoundPriors,
    method: str,
    points: int | None,
    importance: bool = False,
) -> Any:
    from surpyval.bayes.model import BayesianParametric

    points = check_grid_points(points)
    if importance and method not in ("auto", "laplace"):
        raise ValueError(
            f"importance=True reweights the Laplace approximation's draws; "
            f"method={method!r} computes the posterior without one. Leave "
            "importance out, or use method='laplace'."
        )
    offset, lfp, zi = bound.offset, bound.lfp, bound.zi
    case = None
    if data is not None and method in ("auto", "conjugate"):
        case = conjugate.applies(dist, bound, data, offset, lfp, zi)
    if method == "conjugate" and case is None:
        raise ValueError(
            "No closed form applies: the conjugate cases are an Exponential "
            "with a Gamma prior on failure_rate (exact and right-censored "
            "data, left truncation allowed), a Normal with sigma fixed and "
            "a Normal prior on mu (exact data), and a Bernoulli with a Beta "
            "prior on p. Use method='auto' for the grid."
        )
    if dist.discrete and case is None:
        raise ValueError(
            "A Bernoulli is fitted with a Beta prior on p (the conjugate "
            "case): give priors={'p': surpyval.Beta.from_params([a, b])}. A "
            "Beta built with a hazard ratio is a Beta only where its alpha "
            "is 1: pass the equivalent distribution without hr=."
        )
    if case is not None:
        assert data is not None
        res = conjugate.solve(case, dist, bound, data)
        return BayesianParametric._from_conjugate(dist, data, bound, res)

    if method == "grid" and bound.d not in _GRID_DIMS:
        raise ValueError(
            f"This fit has {bound.d} free parameters "
            f"({', '.join(bound.free_names)}); the grid takes 1 to 3. Use "
            "method='laplace' (a normal approximation, any number), fix "
            "some with fixed= or prior.fixed(), or sample the exact "
            "posterior with PyMC through surpyval.pymc."
        )
    if method == "auto" and bound.d not in _GRID_DIMS:
        method = "laplace"

    pooled = None if data is None else _pooled(data, bound)
    if pooled is not None and bound.has_flat:
        _check_flat(dist, pooled, bound)
    ll = None if data is None else LogLikelihood(dist, data, offset, lfp, zi)

    def log_post(phi: npt.NDArray) -> npt.NDArray:
        phi = np.atleast_2d(phi)
        out = bound.log_prior(phi)
        if ll is not None:
            with np.errstate(all="ignore"):
                out = out + ll(bound.full_theta(phi))
        return np.where(np.isnan(out), -np.inf, out)

    starts = []
    mle = None
    if data is not None:
        mle = _mle_start(dist, data, offset, lfp, zi, bound.fixed)
        if mle is not None:
            theta = _theta_of(mle, bound.names)
            theta = np.atleast_2d(theta)
            phi0 = bound.to_phi(theta)[0]
            if np.all(np.isfinite(phi0)):
                starts.append(phi0)
    if mle is None and pooled is not None and pooled is not data:
        # A power prior's old data locate the parameters where the new
        # data alone do not (no failures, or too few for a maximum).
        pooled_mle = _mle_start(dist, pooled, offset, lfp, zi, bound.fixed)
        if pooled_mle is not None:
            phi0 = bound.to_phi(
                np.atleast_2d(_theta_of(pooled_mle, bound.names))
            )[0]
            if np.all(np.isfinite(phi0)):
                starts.append(phi0)
    centre = bound.centre()
    if centre is not None:
        starts.append(centre)
    if data is not None and (mle is None or not starts):
        fallback = _fallback_start(dist, data, bound)
        if fallback is not None:
            starts.append(fallback)
    if not starts:
        raise ValueError(
            "No starting point: the maximum-likelihood fit failed and the "
            "priors do not say where the parameters are. Give priors for "
            f"{', '.join(bound.free_names)}."
        )
    try:
        scales = search_scales(mle, bound, log_post, starts[0])
        mode, cov, _ = find_mode(log_post, starts, scales)
        if method == "laplace":
            approx = run_laplace(log_post, mode, cov, importance=importance)
        else:
            result = run_grid(
                log_post,
                mode,
                cov,
                check_summary(dist, bound),
                points=points,
                flat_names=bound.improper_names,
                cuts=bound.cuts(),
            )
    except GridError as e:
        raise ValueError(str(e)) from None
    if method == "laplace":
        return BayesianParametric._from_laplace(
            dist, data, bound, approx, log_post, mle, importance
        )
    return BayesianParametric._from_grid(
        dist, data, bound, result, "grid", log_post, mle
    )


def _pooled(data: SurpyvalData, bound: BoundPriors) -> SurpyvalData:
    """The data with the old data of every power prior (``prior.from_data``,
    an exact ``as_prior()``): what the likelihood and the priors know
    together, for the checks on flat priors and for a starting point.
    (``data`` itself where there is no power prior.)"""
    from surpyval.bayes.model import _combine
    from surpyval.bayes.prior import PowerPrior

    out = data
    for j in bound.spec.joint:
        if isinstance(j, PowerPrior):
            out = _combine(out, j.data)
    return out


def _check_flat(dist: Any, data: SurpyvalData, bound: BoundPriors) -> None:
    """A flat prior is allowed only where the data determine the
    parameter (principle 12): refuse where there is no failure
    information at all, and, where every parameter is flat (left out or
    ``prior.flat()``), where the maximum-likelihood fit is not a verified
    maximum. ``data`` includes a power prior's old data, which inform the
    parameters as the new data do."""
    improper = bound.improper_names
    flat = ", ".join(improper) or "the parameters with flat priors"
    if not _has_failure_information(data):
        raise ValueError(
            f"With no failures, the data do not determine {flat}; give it "
            "a prior (for example prior.around(value, between=(low, "
            "high)))."
        )
    if improper and set(improper) == set(bound.free_names):
        mle = _mle_start(
            dist, data, bound.offset, bound.lfp, bound.zi, bound.fixed
        )
        if mle is None or getattr(mle, "maximum", None) not in AT_A_MAXIMUM:
            state = "failed" if mle is None else repr(mle.maximum)
            raise ValueError(
                f"Every parameter has no prior (flat), and the data alone "
                f"do not determine them: the maximum-likelihood fit's "
                f"maximum is {state}. Give a prior for {flat}."
            )


def prior_model(
    dist: Any,
    priors: Any = None,
    *,
    _bounds_data: SurpyvalData | None = None,
    **options: Any,
) -> Any:
    """The prior alone as a Bayesian model (no data), for
    ``prior.check``. ``_bounds_data`` is a fitted model's data, which set
    the offset's range (``model.prior_check()``)."""
    offset = options.pop("offset", False)
    lfp = options.pop("lfp", False)
    zi = options.pop("zi", False)
    fixed = options.pop("fixed", None)
    points = options.pop("points", None)
    if options:
        raise ValueError(
            f"Unknown options {sorted(options)}; prior.check takes offset, "
            "lfp, zi, fixed and points."
        )
    _check_dist(dist, "grid")
    if offset and _bounds_data is None:
        raise ValueError(
            "An offset's range depends on the data, so its prior is checked "
            "with the data: fit, then call model.prior_check()."
        )
    empty = (
        SurpyvalData(x=[1.0], c=[1]) if _bounds_data is None else _bounds_data
    )
    bound = build_bound(dist, empty, priors, offset, lfp, zi, fixed)
    if not bound.proper:
        flat = ", ".join(bound.flat_names) or "a parameter"
        raise ValueError(
            f"A prior check needs a proper prior on every free parameter; "
            f"{flat} has none (flat), which says nothing that can be "
            "checked. Give it a prior."
        )
    return _posterior(dist, None, bound, "grid", points)


def fit_from_df(
    dist: Any,
    df: Any,
    x_col: str | None = None,
    c_col: str | None = None,
    n_col: str | None = None,
    xl_col: str | None = None,
    xr_col: str | None = None,
    tl_col: Any = None,
    tr_col: Any = None,
    **options: Any,
) -> Any:
    """``fit_bayes`` on the columns of a DataFrame, named as
    ``fit_from_df`` names them."""
    arrays = columns_from_df(
        df, options, x_col, c_col, n_col, xl_col, xr_col, tl_col, tr_col
    )
    return fit(dist, **arrays, **options)


def columns_from_df(
    df: Any,
    options: dict,
    x_col: str | None = None,
    c_col: str | None = None,
    n_col: str | None = None,
    xl_col: str | None = None,
    xr_col: str | None = None,
    tl_col: Any = None,
    tr_col: Any = None,
) -> dict[str, Any]:
    """The arrays ``x``, ``c``, ``n`` and ``t`` a univariate
    ``fit_bayes`` takes, read from the named columns of a DataFrame as
    ``fit_from_df`` reads them; an array given among ``options`` under
    a column's name is refused."""
    from surpyval.utils.dataframe import (
        exact_or_range_frame,
        frame_column,
        refuse_column_names,
        require_frame,
    )

    def _truncation(df: Any, value: Any, arg: str) -> npt.NDArray:
        if isinstance(value, str):
            return np.asarray(
                frame_column(df, value, arg, time=True), dtype=float
            )
        if np.isscalar(value):
            return np.full(len(df), value, dtype=float)
        raise ValueError(f"`{arg}` must be a scalar or a column label string")

    df = require_frame(df)
    refuse_column_names(options, "x", "c", "n", "xl", "xr", "tl", "tr")
    df, x_col, xl_col, xr_col = exact_or_range_frame(
        df, x_col, xl_col, xr_col, c_col
    )
    arrays: dict[str, Any] = {}
    if x_col is not None:
        arrays["x"] = frame_column(df, x_col, "x_col", time=True)
    elif xl_col is not None and xr_col is not None:
        arrays["x"] = np.column_stack(
            [
                frame_column(df, xl_col, "xl_col", time=True),
                frame_column(df, xr_col, "xr_col", time=True),
            ]
        )
    else:
        raise ValueError(
            "Name the column of times with `x_col`, or the interval ends "
            "with both `xl_col` and `xr_col`"
        )
    arrays["x"] = np.asarray(arrays["x"]).astype(float)
    if c_col is not None:
        arrays["c"] = frame_column(df, c_col, "c_col")
    if n_col is not None:
        arrays["n"] = frame_column(df, n_col, "n_col")
    if tl_col is not None or tr_col is not None:
        rows = len(df)
        arrays["t"] = np.column_stack(
            [
                (
                    np.full(rows, -np.inf)
                    if tl_col is None
                    else _truncation(df, tl_col, "tl_col")
                ),
                (
                    np.full(rows, np.inf)
                    if tr_col is None
                    else _truncation(df, tr_col, "tr_col")
                ),
            ]
        )
    return arrays


# Temporary aliases for the names these helpers had before they became
# public. Remove them once the open branches that import the old names have
# landed.
_check_points = check_grid_points
