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
A covariate constant over the resample's gaps is aliased and has no
coefficient: that refit does not estimate it, and is left out and
counted, as the engine leaves out a resample with no estimate. Every
refit is read
from the model's start and, without misclassification, from its shares
of the first states seen, which the bounds take as known, as the Wald
and likelihood-ratio bounds do.
"""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
import numpy.typing as npt

from surpyval.multistate._bounds import logit_bounds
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
    missing = [
        n
        for n in model.parameter_names
        if n not in out.parameter_names
        and not n.endswith(": initial probability")
    ]
    if missing:
        # (a covariate aliased in the resample: no estimate of it)
        from surpyval.utils.no_maximum import NoFiniteMaximumError

        raise NoFiniteMaximumError(
            f"the resample's refit has no estimate of {missing!r}"
        )
    out._p0 = model._p0
    return out


def param_of(refit: Any, name: str) -> float:
    """The refit's parameter ``name``: an initial probability it left out
    (no drawn unit can have started in that state) is at its limit, 0."""
    names = refit.parameter_names
    return float(refit.params[names.index(name)]) if name in names else 0.0


def refits(model: Any, n_boot: Any, random_state: Any) -> Any:
    """The case-bootstrap refits of ``model``, the subjects drawn with
    replacement (``surpyval._bootstrap``). Kept on the model for an
    integer seed."""
    from surpyval._bootstrap import Resampling, bootstrap_draws, check_n_boot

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
    data = model._data
    rs = Resampling(
        np.ones(data.size), lambda r: refit(model, r.drawn), units=data.unit
    )
    found = bootstrap_draws(rs, None, n_boot, random_state)
    if key is not None:
        kept[key] = found
    return found


def bootstrap(
    model: Any,
    est: npt.ArrayLike,
    value_of: Any,
    alpha_ci: float,
    bound: str,
    n_boot: Any,
    random_state: Any,
) -> npt.NDArray:
    """The percentile bound over the refits of ``value_of(refit)``."""
    from surpyval._bootstrap import percentile_interval

    found = refits(model, n_boot, random_state)
    found.warn(
        advice="treat the bounds as rough, or use method='lr' or "
        "method='wald'"
    )
    est = np.atleast_1d(np.asarray(est, dtype=float))
    draws = np.empty((len(found.fits), est.size))
    with np.errstate(all="ignore"):
        for b, fit in enumerate(found.fits):
            draws[b] = np.ravel(value_of(fit))
    return np.asarray(percentile_interval(draws, alpha_ci, bound, est))
