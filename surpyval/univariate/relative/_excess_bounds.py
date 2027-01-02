"""The likelihood-ratio and bootstrap bounds of an
:class:`~surpyval.ExcessHazard` fit (``method="lr"``, ``"bootstrap"`` and
``"bca"`` on ``param_cb`` and ``cb``).

**Likelihood ratio.** The profile-likelihood bound at level ``alpha_ci``
on a quantity ``psi`` of the parameters is
``{psi : 2[l(theta_hat) - sup{l(theta) : psi(theta) = psi}] <= c}``,
``c`` the chi-squared critical value with one degree of freedom (Cox &
Hinkley 1974, section 9.3; Meeker & Escobar 1998, section 8.3 and
Appendix B; Pawitan 2001, section 3.4), found by the one front door,
:func:`surpyval._likelihood_ratio.profile.profile_bounds`, over the
model's likelihood (Esteve et al. 1990: the observed hazard the
population's plus the excess) in the baseline rates and the
coefficients of the columns kept. A parameter is its profile walked out
from the estimate to its first crossing of ``c``; ``sf``, ``ff`` and
``Hf`` at ``(x, Z)`` are one bound on ``log Hf``, the extreme of the
function over the region ``{deviance <= c}`` (Meeker & Escobar 1998,
section 8.3.2).

**Bootstrap.** The case bootstrap (Efron 1981; Efron & Tibshirani 1993,
ch. 13; Davison & Hinkley 1997, section 3.5) through
``surpyval._bootstrap``: the units drawn with replacement, each with its
time, censoring, covariates and its population's rates (age, year and
stratum), and the model refitted to each resample on the fit's
intervals (the parameters are each interval's rate, so the intervals
are the fit's). An interval with no events in a resample has an excess
hazard of 0 there. A resample with an interval that no unit was watched in,
or with no excess hazard at all (its coefficients then have no estimate), or
in which a covariate the fit estimates is constant (its coefficient has no
estimate there) cannot be fitted, and is left out and counted. Where
the constant column is all 0 (no unit at the level a dummy marks), that
coefficient is absent from the resample's likelihood and the other
parameters' maximum is the refit without it: the refit is kept for
them, that coefficient missing in it (counted, in one warning), and a
curve at that level undefined by it (parent, 11 Dec 2026).
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from surpyval._bootstrap import Resample, Resampling
from surpyval._likelihood_ratio.profile import profile_bounds
from surpyval.univariate._refit_bounds import RefitBounds, warn_absent

if TYPE_CHECKING:
    from .excess_hazard import ExcessHazard


def _data(model: ExcessHazard, kind: str) -> Any:
    """The fit's data, or a refusal saying what to do."""
    data = model.__dict__.get("_data")
    if data is None or model.rate_table is None:
        raise ValueError(
            f"{kind} bounds need the data the model was fitted to, which a "
            "model restored from a dict does not keep: refit it, or use "
            "the Wald bound (method='wald')."
        )
    if model.maximum == "no finite maximum":
        raise ValueError(
            f"{kind} bounds need a finite maximum of the likelihood, and "
            "this fit has none (as it warned: a rate runs to 0 or a "
            "coefficient to infinity): merge the interval or regroup the "
            "covariate, as the fit's warning says, and refit."
        )
    return data


def _kept(model: ExcessHazard) -> npt.NDArray:
    return np.flatnonzero(np.isfinite(model.coef))


def region(model: ExcessHazard) -> Any:
    """The likelihood-ratio searches over the rates and the kept
    coefficients (``LikelihoodRegion``), kept while the parameters are as
    they are."""
    from surpyval.univariate.regression._likelihood_ratio import (
        LikelihoodRegion,
    )

    from .excess_hazard import _Problem

    data = _data(model, "Likelihood-ratio")
    K = model.n_intervals
    kept = _kept(model)
    point_v = np.concatenate((model.rates, model.coef[kept]))
    point = point_v.tobytes()
    held = model.__dict__.get("_lr_search")
    if held is not None and held.point == point:
        return held
    assert model.rate_table is not None
    problem = _Problem(model.rate_table, data, model.breaks, kept)
    # A rate estimated at 0 is searched as it is, from there, and the others
    # on the log scale
    at_0 = model.rates == 0

    def neg_ll(u: npt.NDArray) -> float:
        if np.any(u[:K] < 0) or np.any(u[:K][~at_0] == 0):
            return np.inf
        with np.errstate(all="ignore"):
            return problem.nll_at(u[:K], u[K:])

    cov = model._cov_log
    if cov is not None:
        scale = np.concatenate((model.rates, np.ones(kept.size)))
        cov = scale[:, None] * cov[: scale.size, : scale.size] * scale
        for k in np.flatnonzero(at_0):
            cov[k] = cov[:, k] = 0.0
            cov[k, k] = _room(problem, int(k), model) ** 2
    names = [model._names[j] for j in range(K)] + [
        model._names[K + j] for j in kept
    ]
    search = LikelihoodRegion(
        neg_ll,
        point_v,
        names,
        [(None, None) if at else (0, None) for at in at_0]
        + [(None, None)] * kept.size,
        set(),
        cov,
        point,
    )
    model.__dict__["_lr_search"] = search
    return search


def _room(problem: Any, k: int, model: ExcessHazard) -> float:
    """About how far the excess hazard of the interval ``k``, estimated at 0,
    can rise before the log-likelihood has fallen by a half: a scale to search
    on."""
    rates, beta = model.rates.copy(), model.coef[np.isfinite(model.coef)]
    start = problem.nll_at(rates, beta)
    step = 1.0 / float(problem.at_risk[k])
    for _ in range(200):
        rates[k] = step
        if problem.nll_at(rates, beta) > start + 0.5:
            break
        step *= 1.5
    return step


def lr_param_cb(
    model: ExcessHazard, name: str, alpha_ci: float, bound: str
) -> npt.NDArray:
    """``param_cb(method="lr")``: the parameter's profile (``nan`` for an
    aliased coefficient, as its Wald bound)."""
    search = region(model)
    if name not in search.names:
        return np.full(2 if bound == "two-sided" else 1, np.nan)
    if name not in (model._at_edge or {}):
        return profile_bounds(search, name, alpha_ci, bound)
    # (a rate estimated at 0 has nothing below it)
    if bound == "lower":
        return np.zeros(1)
    alpha = alpha_ci / 2 if bound == "two-sided" else alpha_ci
    high = np.maximum(profile_bounds(search, name, alpha, "upper"), 0.0)
    return np.append(0.0, high) if bound == "two-sided" else high


def lr_log_H(
    model: ExcessHazard,
    t: npt.NDArray,
    rows: npt.NDArray,
    alpha_ci: float,
    bound: str,
) -> npt.NDArray:
    """The likelihood-ratio bound on ``log Hf(t, Z)`` at each paired
    ``(t, row)``: ``[[lower, upper], ...]`` (one column for one side);
    the estimate where ``Hf`` is 0, and ``nan`` at a missing time."""
    from .excess_hazard import _exposure

    search = region(model)
    K = model.n_intervals
    kept = _kept(model)
    width = 2 if bound == "two-sided" else 1
    out = np.empty((t.size, width))
    for i, (x, row) in enumerate(zip(t, rows)):
        if np.isnan(x):
            out[i] = np.nan
            continue
        exposure = _exposure(np.array([max(x, 0.0)]), model.breaks)[0]
        z = row[kept]

        def psi(u: npt.NDArray, d: Any = exposure, z: Any = z) -> float:
            with np.errstate(divide="ignore"):
                return float(np.log(d @ u[:K]) + z @ u[K:])

        at = psi(search.params)
        if not np.isfinite(at) and x > 0 and np.any(model.rates == 0):
            # (from a cumulative excess hazard of 0, as it is)
            def Hf(u: npt.NDArray, d: Any = exposure, z: Any = z) -> float:
                return float((d @ u[:K]) * np.exp(z @ u[K:]))

            with np.errstate(divide="ignore"):
                out[i] = np.log(
                    np.maximum(profile_bounds(search, Hf, alpha_ci, bound), 0)
                )
            continue
        if not np.isfinite(at):
            out[i] = at
            continue
        out[i] = profile_bounds(search, psi, alpha_ci, bound)
    return out


# -- bootstrap ------------------------------------------------------------


def _resampling(model: ExcessHazard) -> Resampling:
    data = _data(model, "Bootstrap")
    table = model.rate_table
    assert table is not None
    cls = type(model)
    # (a start needs rates above 0)
    at_0 = np.any(model.rates == 0)
    init = None if at_0 else np.nan_to_num(model.params, nan=0.0)

    def refit(resample: Resample) -> ExcessHazard:
        keep = resample.counts > 0
        rows = {
            f.name: getattr(data, f.name)[keep]
            for f in dataclasses.fields(data)
            if getattr(data, f.name) is not None
        }
        rows["n"] = resample.counts[keep].astype(float)
        sample = dataclasses.replace(data, **rows)
        refit = cls._fit_checked(
            sample, model.breaks, table, init, model.feature_names
        )
        lost = np.isnan(refit.coef) & ~np.isnan(model.coef)
        assert sample.Z is not None
        if np.any(np.isnan(model.coef) & ~np.isnan(refit.coef)) or np.any(
            sample.Z[:, lost] != 0
        ):
            # A column the fit estimates is constant but not 0 in this
            # resample (taken by the baseline), or the reverse: the
            # resample cannot be fitted, and is left out and counted.
            raise ValueError(
                "the resample cannot estimate the fit's coefficients"
            )
        # A column that is all 0 (no unit at its level) leaves its
        # coefficient out of this resample's likelihood: the refit is the
        # others' maximum, kept, and that coefficient is missing (nan).
        return refit

    return Resampling(data.n, refit)


def refit_bounds(model: ExcessHazard) -> RefitBounds:
    """The case bootstrap of ``model``, kept while its parameters are as
    they are."""
    _data(model, "Bootstrap")
    point = np.nan_to_num(model.params, nan=0.0)
    held = model.__dict__.get("_refit_bounds")
    if held is not None and held.point == point.tobytes():
        return held
    out = RefitBounds(
        lambda: _resampling(model), point, alternative="method='lr'"
    )
    model.__dict__["_refit_bounds"] = out
    return out


def boot(
    model: ExcessHazard,
    kind: str,
    value: Any,
    alpha_ci: float,
    bound: str,
    n_boot: Any,
    random_state: Any,
) -> npt.NDArray:
    """The ``kind`` interval of ``value(fit)`` over the refits, about its
    value at the model, with the one warning about the refits."""
    rb = refit_bounds(model)
    fits = rb.refits(n_boot, random_state)
    fits.warn(
        advice="treat the bounds as rough, and compare them with "
        "method='lr', which needs no refits"
    )
    names = model.parameter_names[model.n_intervals :]
    absent = np.sum([np.isnan(f.coef) for f in fits.fits], axis=0)
    absent = absent - np.isnan(model.coef) * len(fits.fits)
    warn_absent(
        dict(zip(names, absent.tolist())), len(fits.fits), rb.alternative
    )
    return rb.interval(
        kind, value, value(model), alpha_ci, bound, n_boot, random_state, fits
    )
