"""The profile-likelihood bounds on a coefficient of the Cox frailty and
mixed-effects models (``param_cb(name, method="lr")``, #1726).

The profile likelihood of a coefficient ``beta_j`` holds it at a value
and maximises the model's own likelihood over everything else: the other
coefficients, the frailty variance ``theta`` (or the variance components)
and the frailties or random effects (the integrated likelihood:
Therneau & Grambsch 2000, section 9.6; Ripatti & Palmgren 2000). That is
the model's fit with ``x_j beta_j`` as an offset, run here by the fit's
own engine and its own search over the variances. The interval is
``{b : 2[l_hat - l_profile(b)] <= c}``, ``c`` the chi-squared critical
value with one degree of freedom (Cox & Hinkley 1974, section 9.3),
found by the one front door, ``profile_bounds``, over the one-parameter
region of that profile. ``l_hat`` is the profile's maximum, the
likelihood's: for the EM families that is at the estimate; for the
log-normal frailty and the mixed-effects model, whose integrated
likelihood is coxme's Laplace approximation (its determinant taken at
the penalised partial likelihood's maximum, not at the integrated one's),
it can be a little away from it. A ``theta`` (or variance) given at fit
time is held at it, as the fit held it.
"""

from __future__ import annotations

import warnings
from collections import Counter
from collections.abc import Callable
from typing import Any

import numpy as np
from scipy.optimize import minimize_scalar

from surpyval.utils.warnings import caller_stacklevel

from .._fit_skeleton import covariate_center
from .._likelihood_ratio import LikelihoodRegion, profile_bounds


def _held_columns(
    Z: np.ndarray, w: np.ndarray, kept: np.ndarray, j: int
) -> tuple[np.ndarray, np.ndarray]:
    """The other kept columns, centred, and column ``j``, centred: the
    centring moves every row's linear predictor by one constant, which
    no partial or integrated likelihood here depends on."""
    others = kept[kept != j]
    Zo = Z[:, others]
    Zo = Zo - covariate_center(Zo, w) if others.size else Zo
    zj = Z[:, j] - covariate_center(Z[:, [j]], w)[0]
    return Zo, zj


def _em_search(
    em: Any,
    theta: Any,
    bounds: tuple,
    no_frailty: float,
    troubles: Counter,
    fitted: float,
    furthest: float,
) -> float:
    """The negative of the gamma or Laplace EM fit's likelihood
    maximised over ``theta`` as the fit searches it (or at the ``theta``
    given): its bounded search of the profile in ``log theta``, and the
    model without frailty at ``theta = 0``. As the fit does, it goes on to
    ``furthest`` where the first search ends at its edge, and it looks for a
    second peak: around the variance ``fitted`` with the coefficient free.
    What the fit would warn of is counted in ``troubles``."""
    if theta is not None:
        value = float(em.profile(np.log(theta))) if theta > 0 else -no_frailty
    else:

        def between(low: float, high: float) -> Any:
            return minimize_scalar(
                em.profile,
                bounds=(low, high),
                method="bounded",
                options={"xatol": 1e-7},
            )

        end = bounds[1]
        res = between(*bounds)
        if end - res.x < 1e-3 and furthest > end:
            end = furthest
            res = between(res.x - 1.0, end)
        value = min(float(res.fun), -no_frailty)
        if fitted > 0 and abs(res.x - np.log(fitted)) > 1.5:
            near = float(np.log(fitted))
            other = between(near - 1.5, min(near + 1.5, end))
            if other.fun < value:
                res, value = other, float(other.fun)
        troubles["at the edge of theta's search"] += bool(end - res.x < 1e-3)
    troubles["EM did not converge"] += bool(em.not_converged)
    return value


def _one_variance(
    engine: Any, psi: np.ndarray, value: float, fitted: np.ndarray
) -> tuple[np.ndarray, float]:
    """The standard deviation of one random effect that a search found,
    ``psi``, or a better one, looked for as the fit looks
    (``best_single``) where the search ended at its edge or is no better
    than the ``fitted`` one."""
    from ._mixed_cox import SD_MAX

    at_the_end = psi[0] >= SD_MAX * (1 - 1e-9)
    if at_the_end or engine.ilik(fitted) > value + 1e-9:
        psi = engine.best_single(psi)
        value = engine.ilik(psi)
    return psi, value


def cox_frailty_profile(
    model: Any, j: int, troubles: Counter
) -> Callable[[float], float]:
    """The negative log-likelihood (integrated, or marginal for a Laplace
    family) of a ``CoxFrailtyModel``'s data maximised with coefficient
    ``j`` held at each value."""
    from .families import LAPLACE_FAMILIES

    data = model._fit_rows()
    x, c, w, Z, inv = data["x"], data["c"], data["n"], data["Z"], data["inv"]
    theta = data.get("theta")
    kept = np.flatnonzero(np.isfinite(model.beta))
    Zo, zj = _held_columns(Z, w, kept, j)
    G = int(inv.max()) + 1
    beta0 = np.asarray(model.beta, dtype=float)[kept[kept != j]]
    family = model.family

    if family == "lognormal":
        from ._mixed_cox import SD_FURTHEST, MixedCoxEngine, TermDesign

        sd = np.array([np.sqrt(model.theta)])
        term = TermDesign(
            "group",
            np.arange(G),
            inv,
            np.ones((x.size, 1)),
            ["(Intercept)"],
            True,
            [],
            True,
        )
        tl = np.full(x.size, -np.inf)

        def lognormal(b: float) -> float:
            engine = MixedCoxEngine(
                x, Zo, c, w, tl, None, [term], model.tie_method, zj * b
            )
            if theta is not None:
                value = engine.solve(np.array([np.sqrt(theta)]), beta0).ilik
            else:
                engine.solve(np.zeros(1), beta0)
                psi, value, _ = engine.maximise(engine.start())
                other, alt, _ = engine.maximise(np.array([0.05]))
                if alt > value:
                    psi, value = other, alt
                psi, value = _one_variance(engine, psi, value, sd)
                troubles["at the edge of the variance's search"] += bool(
                    psi[0] >= SD_FURTHEST * (1 - 1e-6)
                )
            troubles["Newton did not converge"] += bool(engine.not_converged)
            return -value

        return lognormal

    if family in LAPLACE_FAMILIES:
        from ._cox_laplace import _LOG_THETA_BOUNDS as LAPLACE_BOUNDS
        from ._cox_laplace import _LOG_VARIANCE_FURTHEST, _em_class

        # (the positive stable's theta has an end)
        ends = LAPLACE_BOUNDS[family]
        furthest = (
            _LOG_VARIANCE_FURTHEST if family == "inverse_gaussian" else ends[1]
        )

        def laplace(b: float) -> float:
            em = _em_class()(x, Zo, c, w, inv, G, "breslow", family=family)
            em.fixed = zj * b
            start, _ = em.m_step(beta0, np.zeros(x.size))
            em.cox_beta = start
            no_frailty = em.marginal(0.0, start, np.zeros(G))
            return _em_search(
                em, theta, ends, no_frailty, troubles, model.theta, furthest
            )

        return laplace

    from .cox_frailty import (
        _LOG_THETA_BOUNDS,
        _LOG_THETA_FURTHEST,
        _CoxFrailtyEM,
    )

    def gamma(b: float) -> float:
        em = _CoxFrailtyEM(x, Zo, c, w, inv, G, model.tie_method)
        em.fixed = zj * b
        em.cox_beta = beta0
        no_frailty = -em.m_step(beta0, np.zeros(x.size))[1]
        return _em_search(
            em,
            theta,
            _LOG_THETA_BOUNDS,
            no_frailty,
            troubles,
            model.theta,
            _LOG_THETA_FURTHEST,
        )

    return gamma


def cox_me_profile(
    model: Any, j: int, troubles: Counter
) -> Callable[[float], float]:
    """The negative integrated log-likelihood of a
    ``CoxMixedEffectsModel``'s data maximised with coefficient ``j`` held
    at each value: the fit's engine and its search over the variance
    components (from its start and from the boundary)."""
    from ._mixed_cox import SD_FURTHEST, SD_MAX, MixedCoxEngine
    from .cox_mixed_effects import _psi_of_variance

    data = model._prep
    tie_method, variance, _ = model._options
    kept = np.flatnonzero(np.isfinite(model.beta))
    Zo, zj = _held_columns(data.Z, data.w, kept, j)
    beta0 = np.asarray(model.beta, dtype=float)[kept[kept != j]]
    fitted = np.asarray(model._psi, dtype=float)

    def profile(b: float) -> float:
        engine = MixedCoxEngine(
            data.x,
            Zo,
            data.c,
            data.w,
            data.tl,
            data.strata,
            data.terms,
            tie_method,
            zj * b,
        )
        if variance is not None:
            psi = _psi_of_variance(data.terms, variance)
            value = engine.solve(psi, beta0).ilik
        else:
            engine.solve(np.zeros(engine.n_psi), beta0)
            psi, value, _ = engine.maximise(engine.start())
            if engine.n_psi:
                other, alt, _ = engine.maximise(
                    np.where(engine.start() > 0, 0.05, 0)
                )
                if alt > value:
                    psi, value = other, alt
            upper, end = np.array([b[1] for b in engine.bounds()]), SD_MAX
            if engine.n_psi == 1:
                psi, value = _one_variance(engine, psi, value, fitted)
                upper, end = np.array([SD_FURTHEST]), SD_FURTHEST
            troubles["at the edge of a variance's search"] += bool(
                np.any(np.isclose(psi, upper) & (upper == end))
            )
        troubles["Newton did not converge"] += bool(engine.not_converged)
        return -value

    return profile


def coefficient_lr(
    model: Any,
    name: str,
    profile_of: Callable[[Any, int, Counter], Callable[[float], float]],
    alpha_ci: float,
    bound: str,
) -> np.ndarray:
    """``param_cb(name, method="lr")`` on a coefficient: its profile
    likelihood (``profile_of(model, j, troubles)``) through
    ``profile_bounds``, about the profile's maximum; an aliased
    coefficient (``nan``) has the ``nan`` bound its Wald bound has. A
    held fit that did not settle (what the fit itself would warn of) is
    said once, with the count."""
    j = list(model.parameter_names).index(name)
    width = 2 if bound == "two-sided" else 1
    est = float(model.beta[j])
    if not np.isfinite(est):
        return np.full(width, np.nan)
    kept = model.__dict__.setdefault("_lr_coefficients", {})
    key = np.array([est]).tobytes()
    held_search = kept.get(name)
    if held_search is None or held_search[0] != key:
        troubles: Counter = Counter()
        fit_at = profile_of(model, j, troubles)

        def held(b: float) -> float:
            troubles["fits"] += 1
            return fit_at(b)

        var = float(model._covariance[j, j])
        se = np.sqrt(var) if np.isfinite(var) and var > 0 else np.nan
        # l_hat, the profile's maximum: by the fit's estimate (where the
        # EM families' is), within a few standard errors of it
        reach = 3 * se if np.isfinite(se) else max(1.0, abs(est))
        res = minimize_scalar(
            held,
            bounds=(est - reach, est + reach),
            method="bounded",
            options={"xatol": 1e-10 * max(1.0, abs(est))},
        )
        top = float(res.x) if float(res.fun) < held(est) else est
        point = np.array([top])
        search = LikelihoodRegion(
            lambda v: float(held(float(v[0]))),
            point,
            [name],
            [(None, None)],
            set(),
            np.array([[se**2]]) if np.isfinite(se) else None,
            point.tobytes(),
        )
        held_search = (key, search, troubles)
        kept[name] = held_search
    _, search, troubles = held_search
    out = profile_bounds(search, name, alpha_ci, bound)
    said = {k: v for k, v in troubles.items() if v and k != "fits"}
    if said:
        which = "; ".join(f"{v} {k}" for k, v in said.items())
        warnings.warn(
            f"The profile likelihood of {name!r} refits the model with it "
            f"held at each value, and of the {troubles['fits']} fits, some "
            f"did not settle ({which}): the bound is from them as they "
            "are. Treat it as rough, or use method='bootstrap' (or "
            "'bca').",
            UserWarning,
            stacklevel=caller_stacklevel(),
        )
    return out
