"""The likelihood-ratio and bootstrap bounds of the Markov panel models
(:class:`~surpyval.multistate.PanelMultiState` and its regression), on
the engines every model shares.

**Likelihood ratio.** The bound on a function of the parameters (an
intensity, a coefficient, a misclassification probability, a state
occupation probability or a mean stay) is the set of its values whose
profile deviance over every parameter is within the chi-squared critical
value with one degree of freedom (Cox & Hinkley 1974 §9.3; Meeker &
Escobar 1998 §8.3), through ``profile_bounds``. The likelihood is the
one the model was fitted by: that of the states seen at visits, each
gap's factor a transition probability of the Markov model (Kalbfleisch &
Lawless 1985; Jackson 2011 §2.3), over the model's search vector, with
its exact gradient. Each function is searched on the scale that keeps it
in range (the log of an intensity or of a mean stay, the logit of a
probability, a coefficient on its own); the interval itself does not
depend on the scale.

**Bootstrap.** The percentile interval (Efron & Tibshirani 1993 ch. 13;
Davison & Hinkley 1997 §5.2) over case-bootstrap refits, the unit being
the subject: each drawn subject comes with every visit it has (Davison &
Hinkley 1997 §3.8), through ``surpyval._bootstrap``. Each resample is
refitted as the model was (the same transitions, covariates, shared
effects, periods and misclassification), and the fit decides: a refit
short of a verified maximum is kept and counted. A state no drawn unit
can have started in has its estimated initial probability at its limit,
0 (the fit leaves it out of its parameters), and the refit is read so.
A covariate column that is all 0 over the resample's gaps (no unit at
the level a dummy marks) is absent from that refit's likelihood: the
refit is kept for every other parameter, that coefficient and any
prediction at a covariate row away from 0 in it are undefined by it,
each interval is from the refits that define it, and one warning gives
the count per covariate, naming method='lr'. A column constant but not
0 is aliased with the baseline intensities, so the refit is not the
model's: it is left out and counted as having no estimate. Every refit
is read
from the model's start and, without misclassification, from its shares
of the first states seen, which the bounds take as known, as the Wald
and likelihood-ratio bounds do.

**BCa.** ``method="bca"`` is Efron's bias-corrected and accelerated
interval of the same refits (Efron 1987; Davison & Hinkley 1997 §5.3),
its acceleration from the jackknife over the same units, each subject
left out once (``surpyval._bootstrap.jackknife_fits``).
"""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
import numpy.typing as npt

from surpyval.multistate._bounds import (
    logit_bounds,
    no_refits_alternative,
    refit_advice,
)
from surpyval.univariate.competing_risks.parametric._bounds import profile


def at_theta(model: Any, theta: npt.NDArray) -> Any:
    """``model`` with its search vector at ``theta``."""
    out = copy.copy(model)
    out._theta = np.asarray(theta, dtype=float)
    return out


def region(model: Any) -> Any:
    """The model's likelihood over its search vector, with its exact
    gradient, as a ``LikelihoodRegion``."""
    from surpyval.univariate.regression._likelihood_ratio import (
        LikelihoodRegion,
    )

    lik = model._likelihood()
    n = model._theta.size
    return LikelihoodRegion(
        lik.fun,
        model._theta,
        list(model.covariance_names),
        [(None, None)] * n,
        set(),
        model._cov_theta,
        neg_ll_grad=lik.jac,
    )


def _scale(model: Any, k: int) -> tuple:
    """The search scale of parameter ``k`` and its inverse: the log of an
    intensity, the logit of a probability, a coefficient on its own."""
    from scipy.special import expit, logit

    if k < model._layout.H:
        return np.log, np.exp
    if k >= model._layout.P:
        return logit, expit
    return (lambda v: v), (lambda v: v)


def _side(values: npt.NDArray, bound: str) -> Any:
    values = np.asarray(values, dtype=float)
    return values if bound == "two-sided" else float(values[0])


def param_lr(model: Any, k: int, alpha_ci: float, bound: str) -> Any:
    """The likelihood-ratio bound on parameter ``k`` (``params[k]``)."""
    to, back = _scale(model, k)

    def psi(m: Any) -> float:
        return float(to(m.params[k]))

    found = profile(
        lambda theta: at_theta(model, theta),
        region(model),
        psi,
        alpha_ci,
        bound,
    )
    return _side(back(found), bound)


def sojourn_lr(
    model: Any, state: Any, rows: npt.NDArray, alpha_ci: float, bound: str
) -> Any:
    """The likelihood-ratio bound on the mean stay in ``state``, searched
    on its log."""
    log_m, _ = model._sojourn(state, rows)  # (its refusals first)
    if not np.all(np.isfinite(rows)):
        return _side(np.full(2 if bound == "two-sided" else 1, np.nan), bound)

    def psi(m: Any) -> float:
        return float(m._sojourn(state, rows)[0])

    found = profile(
        lambda theta: at_theta(model, theta),
        region(model),
        psi,
        alpha_ci,
        bound,
    )
    return _side(np.exp(found), bound)


def occupancy_lr(
    model: Any,
    flat: npt.NDArray,
    rows: npt.NDArray,
    state: Any,
    s: float,
    from_state: Any,
    alpha_ci: float,
    bound: str,
) -> npt.NDArray:
    """The likelihood-ratio bound on the occupation probability at each
    time ``flat[j]`` (covariate row ``rows[j]``), searched on its logit;
    where it is not strictly inside (0, 1) both bounds are it."""
    est = model._occ(flat, rows, state, s, from_state, se=False)

    def value_at(m: Any, j: int) -> float:
        return float(
            m._occ(
                flat[j : j + 1], rows[j : j + 1], state, s, from_state, False
            )[0]
        )

    reg = region(model) if np.any((est > 0) & (est < 1)) else None
    return logit_bounds(
        lambda theta: at_theta(model, theta),
        reg,
        est,
        np.ones(flat.size),
        value_at,
        alpha_ci,
        bound,
    )


# -- the bootstrap ----------------------------------------------------------
def refit(model: Any, drawn: npt.NDArray) -> Any:
    """``model`` fitted again, as it was, to the visits of the subjects
    ``drawn``; each refit is read from the model's shares of the first
    states seen."""
    from surpyval.multistate._bounds import panel_resample

    shared = [j for j, b in enumerate(model.shared) if b]
    out = type(model)._fit(
        panel_resample(model._data, drawn),
        list(model.covariate_names),
        shared,
        model._hidden,
    )
    from surpyval.utils.no_maximum import NoFiniteMaximumError

    # (the covariates the model estimates and the refit does not: absent
    # where the column is all 0 over the resample's gaps)
    absent = np.setdiff1d(model._kept, out._kept)
    if absent.size:
        d = out._data
        if np.any(d.Z[d.intervals() - 1][:, absent] != 0):
            raise NoFiniteMaximumError(
                "a covariate is constant but not 0 over the resample's "
                "gaps, aliased with the baseline intensities"
            )
    out._absent = absent
    out._p0 = model._p0
    return out


def _absent_names(model: Any, refit: Any) -> list:
    return [model.covariate_names[j] for j in getattr(refit, "_absent", [])]


def param_of(model: Any, refit: Any, name: str) -> float:
    """The refit's parameter ``name``: an initial probability it left out
    (no drawn unit can have started in that state) is at its limit, 0; a
    coefficient of a covariate absent from its resample is undefined."""
    names = refit.parameter_names
    if name in names:
        return float(refit.params[names.index(name)])
    if name.endswith(": initial probability"):
        return 0.0
    for c in _absent_names(model, refit):
        if name == c or name.endswith(f": {c}"):
            return np.nan
    raise ValueError(f"the refit has no parameter {name!r}")


def at_rows(refit: Any, values: npt.NDArray, rows: npt.NDArray) -> Any:
    """``values`` of a refit at the covariate ``rows`` (one each), with
    those away from 0 in a covariate absent from its resample undefined."""
    absent = getattr(refit, "_absent", np.zeros(0, dtype=int))
    if absent.size:
        away = np.any(np.atleast_2d(rows)[:, absent] != 0, axis=1)
        values = np.where(away, np.nan, values)
    return values


def refits(model: Any, n_boot: Any, random_state: Any) -> Any:
    """The case-bootstrap refits of ``model``, the subjects drawn with
    replacement (``surpyval._bootstrap``). Kept on the model for an
    integer seed."""
    from surpyval._bootstrap import bootstrap_draws, check_n_boot

    n_boot = check_n_boot(n_boot)
    key = (
        (n_boot, int(random_state))
        if isinstance(random_state, (int, np.integer))
        and not isinstance(random_state, bool)
        else None
    )
    kept = model.__dict__.setdefault("_boot_refits", {})
    if key is not None and key in kept:
        return kept[key]
    found = bootstrap_draws(resampling(model), None, n_boot, random_state)
    if key is not None:
        kept[key] = found
    return found


def resampling(model: Any) -> Any:
    """What the case bootstrap of ``model`` draws (the subjects, each with
    every visit it has) and how it refits (:func:`refit`)."""
    from surpyval._bootstrap import Resampling

    data = model._data
    return Resampling(
        np.ones(data.size), lambda r: refit(model, r.drawn), units=data.unit
    )


def bootstrap(
    model: Any,
    est: npt.ArrayLike,
    value_of: Any,
    alpha_ci: float,
    bound: str,
    n_boot: Any,
    random_state: Any,
    method: str = "bootstrap",
) -> npt.NDArray:
    """The percentile bound over the refits of ``value_of(refit)``; with
    ``method="bca"``, Efron's BCa interval of the same refits, its
    acceleration from the jackknife over the subjects (each left out
    once, its refits kept on the model with the bootstrap's)."""
    from surpyval._bootstrap import percentile_interval

    found = refits(model, n_boot, random_state)
    found.warn(advice=refit_advice(model))
    from surpyval.univariate._refit_bounds import warn_absent

    est = np.atleast_1d(np.asarray(est, dtype=float))
    draws = np.empty((len(found.fits), est.size))
    counts = dict.fromkeys(model.covariate_names, 0)
    with np.errstate(all="ignore"):
        for b, fit in enumerate(found.fits):
            draws[b] = np.ravel(value_of(fit))
            for c in _absent_names(model, fit):
                counts[c] += 1
    absent = any(counts.values())
    if absent:
        warn_absent(counts, len(found.fits))
    alternative = no_refits_alternative(model)
    if method == "bootstrap":
        return np.asarray(
            percentile_interval(
                draws,
                alpha_ci,
                bound,
                est,
                nan_skip=absent,
                alternative=alternative,
            )
        )
    from surpyval._bootstrap import jackknife_draws, jackknife_fits
    from surpyval.univariate._refit_bounds import bca_bounds

    rs = resampling(model)
    kept = model.__dict__.setdefault("_boot_refits", {})
    if "jackknife" not in kept:
        kept["jackknife"] = jackknife_fits(rs)
    jack, weights = jackknife_draws(
        rs, lambda fit: np.ravel(value_of(fit)), kept["jackknife"]
    )
    return bca_bounds(
        draws, est, jack, weights, alpha_ci, bound, alternative=alternative
    )
