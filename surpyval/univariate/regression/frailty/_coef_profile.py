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
region of that profile. A ``theta`` (or variance) given at fit time is
held at it, as the fit held it.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from scipy.optimize import minimize_scalar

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


def _em_search(em: Any, theta: Any, bounds: tuple, no_frailty: float) -> float:
    """The negative of the gamma or Laplace EM fit's likelihood
    maximised over ``theta`` as the fit searches it (or at the ``theta``
    given): its bounded search of the profile in ``log theta``, and the
    model without frailty at ``theta = 0``."""
    if theta is not None:
        return float(em.profile(np.log(theta))) if theta > 0 else -no_frailty
    res = minimize_scalar(
        em.profile, bounds=bounds, method="bounded", options={"xatol": 1e-7}
    )
    return min(float(res.fun), -no_frailty)


def cox_frailty_profile(model: Any, j: int) -> Callable[[float], float]:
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
        from ._mixed_cox import MixedCoxEngine, TermDesign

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
                return -engine.solve(np.array([np.sqrt(theta)]), beta0).ilik
            engine.solve(np.zeros(1), beta0)
            psi, value, _ = engine.maximise(engine.start())
            _, alt, _ = engine.maximise(np.array([0.05]))
            return -max(value, alt)

        return lognormal

    if family in LAPLACE_FAMILIES:
        from ._cox_laplace import _LOG_THETA_BOUNDS as LAPLACE_BOUNDS
        from ._cox_laplace import _em_class

        def laplace(b: float) -> float:
            em = _em_class()(x, Zo, c, w, inv, G, "breslow", family=family)
            em.fixed = zj * b
            start, _ = em.m_step(beta0, np.zeros(x.size))
            em.cox_beta = start
            no_frailty = em.marginal(0.0, start, np.zeros(G))
            return _em_search(em, theta, LAPLACE_BOUNDS[family], no_frailty)

        return laplace

    from .cox_frailty import _LOG_THETA_BOUNDS, _CoxFrailtyEM

    def gamma(b: float) -> float:
        em = _CoxFrailtyEM(x, Zo, c, w, inv, G, model.tie_method)
        em.fixed = zj * b
        em.cox_beta = beta0
        no_frailty = -em.m_step(beta0, np.zeros(x.size))[1]
        return _em_search(em, theta, _LOG_THETA_BOUNDS, no_frailty)

    return gamma


def cox_me_profile(model: Any, j: int) -> Callable[[float], float]:
    """The negative integrated log-likelihood of a
    ``CoxMixedEffectsModel``'s data maximised with coefficient ``j`` held
    at each value: the fit's engine and its search over the variance
    components (from its start and from the boundary)."""
    from ._mixed_cox import MixedCoxEngine
    from .cox_mixed_effects import _psi_of_variance

    data = model._prep
    tie_method, variance, _ = model._options
    kept = np.flatnonzero(np.isfinite(model.beta))
    Zo, zj = _held_columns(data.Z, data.w, kept, j)
    beta0 = np.asarray(model.beta, dtype=float)[kept[kept != j]]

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
            return -engine.solve(psi, beta0).ilik
        engine.solve(np.zeros(engine.n_psi), beta0)
        _, value, _ = engine.maximise(engine.start())
        if engine.n_psi:
            _, alt, _ = engine.maximise(np.where(engine.start() > 0, 0.05, 0))
            value = max(value, alt)
        return -value

    return profile


def coefficient_lr(
    model: Any,
    name: str,
    profile_of: Callable[[Any, int], Callable[[float], float]],
    alpha_ci: float,
    bound: str,
) -> np.ndarray:
    """``param_cb(name, method="lr")`` on a coefficient: its profile
    likelihood (``profile_of(model, j)``) through ``profile_bounds``; an
    aliased coefficient (``nan``) has the ``nan`` bound its Wald bound
    has."""
    j = list(model.parameter_names).index(name)
    width = 2 if bound == "two-sided" else 1
    est = float(model.beta[j])
    if not np.isfinite(est):
        return np.full(width, np.nan)
    kept = model.__dict__.setdefault("_lr_coefficients", {})
    point = np.array([est])
    search = kept.get(name)
    if search is None or search.point != point.tobytes():
        held = profile_of(model, j)
        var = float(model._covariance[j, j])
        search = LikelihoodRegion(
            lambda v: float(held(float(v[0]))),
            point,
            [name],
            [(None, None)],
            set(),
            np.array([[var]]) if np.isfinite(var) and var > 0 else None,
            point.tobytes(),
        )
        kept[name] = search
    return profile_bounds(search, name, alpha_ci, bound)
