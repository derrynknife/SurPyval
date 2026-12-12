"""
The failure probability induced by a degradation path model, and its
likelihood-ratio bound (#1729).

For a path linear in its parameters, ``D(t) = x(t)' theta``, with the
parameters normal over the units, ``theta ~ N(mu, Sigma)``, the degradation
at ``t`` is normal, and the probability that it is past the threshold
``D_f`` is (Meeker & Escobar 1998, section 13.5.1, eq. 13.6; Lu & Meeker
1993)

    F(t) = Pr(D(t) beyond D_f)
         = Phi(s (x(t)' mu - D_f) / sqrt(x(t)' Sigma x(t))),

``s`` being +1 where failure is degradation at or above the threshold and
-1 where it is at or below. For paths that are monotone in ``t`` it is the
probability that the path has crossed by ``t``, the textbook's assumption.

The parameters ``(mu, Sigma, sigma^2)`` are the maximum-likelihood fit of
the linear mixed model ``y_i ~ N(X_i mu, X_i Sigma X_i' + sigma^2 I)`` (not
the REML fit: REML likelihoods are not comparable across the fixed effects,
on which ``F`` depends; Verbeke & Molenberghs 2000, section 6.2; Pinheiro &
Bates 2000, section 2.4.2). The likelihood-ratio bound on ``F(t)`` is the
extreme of ``F(t)`` over the region where the deviance is at most the
chi-squared critical value (Meeker & Escobar 1998, section 8.3.2), searched
through ``profile_bounds`` over ``(mu, L, sigma)`` with ``Sigma = L L'``
for a lower-triangular ``L`` whose diagonal is free in sign, so a singular
``Sigma`` (a between-unit variance of 0) is in the region.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.optimize import minimize
from scipy.special import ndtr

from surpyval._likelihood_ratio.profile import profile_bounds
from surpyval.univariate.regression._likelihood_ratio import LikelihoodRegion
from surpyval.utils.linalg import psd_floor

from .population import _column_scale, reml_estimate_woodbury

_LOG_2PI = float(np.log(2.0 * np.pi))


def check_induced(model: Any) -> None:
    """Refuse a model whose induced failure probability this module does
    not give, naming why and what to use instead."""
    if model.is_accelerated or model.links is not None:
        raise ValueError(
            "induced_ff and induced_cb take a model fitted without stress: "
            "with stress the path parameters' population depends on it "
            "(through the links or the clock), which this closed form does "
            "not carry. Use induced_life(Z=...) for the induced life at a "
            "stress, or cb(Z=...) for the bound on the life model."
        )
    if not model.path_model.linear_in_parameters:
        raise ValueError(
            f"induced_ff and induced_cb need a path linear in its "
            f"parameters (Linear, Logarithmic, LloydLipow, Quadratic, "
            f"Spline); the {model.path_model.name} path is not, so the "
            f"degradation at a time is not normal and its probability past "
            f"the threshold has no closed form (Meeker & Escobar 1998, "
            f"section 13.5.3, compute it by simulation). Use induced_life() "
            f"for that simulation, or cb(method='bootstrap') for a bound on "
            f"the life model."
        )


class InducedFit:
    """The maximum-likelihood fit of the linear mixed model of a
    degradation model's readings, on centred and scaled data: the design
    columns divided by ``scale``, the readings less an ordinary least
    squares fit ``beta0`` and divided by ``sd``. ``theta`` is ``(m, vech(
    L), log_sigma)`` on that scale, ``mu = (beta0 + sd * m) / scale`` and
    ``Sigma = sd^2 (L L') / outer(scale, scale)``."""

    def __init__(self, model: Any) -> None:
        check_induced(model)
        path = model.path_model
        mean = np.asarray(model.path_param_mean, dtype=float)
        y_list, x_list = [], []
        for unit in model.units:
            mask = model.i == unit
            x_list.append(np.asarray(path.jacobian(model.x[mask], *mean)))
            y_list.append(np.asarray(model.y[mask], dtype=float))
        p = x_list[0].shape[1]
        self.path = path
        self.mean = mean
        self.p = p
        self.side = float(model._failure_side)
        self.threshold = float(model.threshold)
        self.scale = _column_scale(x_list)
        x_list = [x / self.scale for x in x_list]
        self.beta0 = np.linalg.lstsq(
            np.vstack(x_list), np.concatenate(y_list), rcond=None
        )[0]
        resid = [y - x @ self.beta0 for x, y in zip(x_list, y_list)]
        self.sd = float(np.sqrt(np.mean(np.concatenate(resid) ** 2)))
        if not self.sd > 0:
            raise ValueError(
                "induced_ff and induced_cb need readings that the path "
                "does not fit exactly: every reading lies on the "
                "population's least-squares path"
            )
        resid = [r / self.sd for r in resid]
        self.n = sum(len(r) for r in resid)
        self.xtx = np.stack([x.T @ x for x in x_list])
        self.xtr = np.stack([x.T @ r for x, r in zip(x_list, resid)])
        self.rtr = np.array([r @ r for r in resid])
        self.n_i = np.array([len(r) for r in resid], dtype=float)
        self.tril = np.tril_indices(p)
        noise_floor = np.finfo(float).eps
        if not float(model.measurement_var) > noise_floor * float(
            np.mean(np.asarray(model.y, dtype=float) ** 2)
        ):
            raise ValueError(
                "induced_ff and induced_cb need measurement noise, but the "
                "fitted model's measurement_var is 0 (every unit's path "
                "fitted its readings exactly, or no unit has more readings "
                "than path parameters): the marginal likelihood has no "
                "maximum"
            )
        self.theta = self._fit(model)
        self.neg_ll_hat = self.neg_ll(self.theta)

    # -- the likelihood ---------------------------------------------------

    def unpack(self, theta: npt.NDArray) -> tuple:
        """``(m, L, sigma2)`` on the working scale."""
        p = self.p
        m = theta[:p]
        L = np.zeros((p, p))
        L[self.tril] = theta[p:-1]
        return m, L, float(np.exp(2.0 * theta[-1]))

    def neg_ll(self, theta: npt.NDArray) -> float:
        """The negative marginal log-likelihood of the scaled readings,
        exactly, through the Woodbury identity: with ``M_i = I + L' X_i'
        X_i L / sigma^2``, ``logdet V_i = n_i log sigma^2 + logdet M_i``
        and ``r' V_i^-1 r = (r'r - (L'X_i'r)' M_i^-1 (L'X_i'r) / sigma^2)
        / sigma^2``."""
        m, L, sigma2 = self.unpack(theta)
        with np.errstate(all="ignore"):
            # residuals' cross-products at m: r = y - X m
            xtr = self.xtr - self.xtx @ m
            rtr = (
                self.rtr
                - 2.0 * (self.xtr @ m)
                + np.einsum("j,ujk,k->u", m, self.xtx, m)
            )
            M = np.eye(self.p) + L.T @ self.xtx @ L / sigma2
            try:
                chol = np.linalg.cholesky(M)
            except np.linalg.LinAlgError:
                return np.inf
            lxr = xtr @ L
            sol = np.linalg.solve(M, lxr[..., None])[..., 0]
            quad = (rtr - np.sum(lxr * sol, axis=1) / sigma2) / sigma2
            logdet = self.n_i * np.log(sigma2) + 2.0 * np.log(
                np.diagonal(chol, axis1=1, axis2=2)
            ).sum(axis=1)
            value = 0.5 * float(np.sum(logdet + quad) + self.n * _LOG_2PI)
        return value if np.isfinite(value) else np.inf

    def _fit(self, model: Any) -> npt.NDArray:
        """The maximum: from the profile (GLS) ML fit of the population
        (``reml_estimate_woodbury`` with ``reml=False``), refined over all
        the parameters."""
        x_list = [
            np.asarray(self.path.jacobian(model.x[model.i == u], *self.mean))
            / self.scale
            for u in model.units
        ]
        y_list = [
            (np.asarray(model.y[model.i == u], dtype=float) - x @ self.beta0)
            / self.sd
            for u, x in zip(model.units, x_list)
        ]
        cov0 = (
            np.asarray(model.path_param_cov, dtype=float)
            * np.outer(self.scale, self.scale)
            / self.sd**2
        )
        sigma2_0 = float(model.measurement_var) / self.sd**2
        gamma, cov, sigma2, _, _ = reml_estimate_woodbury(
            y_list, x_list, cov0, sigma2_0, x_list, reml=False
        )
        cov = psd_floor(cov, 1e-12, 1e-300)
        theta0 = np.concatenate(
            [
                gamma,
                np.linalg.cholesky(cov)[self.tril],
                [0.5 * np.log(sigma2)],
            ]
        )
        best = minimize(
            self.neg_ll,
            theta0,
            method="BFGS",
            options={"gtol": 1e-10 * self.n, "maxiter": 10_000},
        )
        # BFGS stops where its differenced gradient is at its noise floor;
        # the simplex takes the last 1e-7 of log-likelihood it leaves
        polish = minimize(
            self.neg_ll,
            best.x,
            method="Nelder-Mead",
            options={
                "xatol": 1e-12,
                "fatol": 1e-14,
                "maxiter": 40_000,
                "maxfev": 40_000,
            },
        )
        return min((theta0, best.x, polish.x), key=self.neg_ll)

    # -- the induced failure probability ----------------------------------

    def design_at(self, t: npt.NDArray) -> npt.NDArray:
        """``x(t)``, one row a time, on the working scale."""
        return np.atleast_2d(self.path.jacobian(t, *self.mean)) / self.scale

    def z(self, theta: npt.NDArray, xt: npt.NDArray) -> npt.NDArray:
        """``s (x(t)' mu - D_f) / sqrt(x(t)' Sigma x(t))`` at each row of
        ``xt``: ``F(t) = Phi(z)``."""
        m, L, _ = self.unpack(theta)
        mean = xt @ m + (xt @ self.beta0 - self.threshold) / self.sd
        spread = np.sqrt(np.sum((xt @ L) ** 2, axis=1))
        with np.errstate(divide="ignore", invalid="ignore"):
            return self.side * mean / spread

    def region(self) -> LikelihoodRegion:
        p = self.p
        names = (
            [f"m{j}" for j in range(p)]
            + [f"L{a}{b}" for a, b in zip(*self.tril)]
            + ["log_sigma"]
        )
        return LikelihoodRegion(
            self.neg_ll,
            self.theta,
            names,
            [(None, None)] * len(names),
            set(),
            None,
        )


def induced_ff(model: Any, x: npt.ArrayLike) -> npt.NDArray:
    """``F(t)`` at the maximum-likelihood fit (see the module)."""
    fit = InducedFit(model)
    t = np.atleast_1d(np.asarray(x, dtype=float))
    return ndtr(fit.z(fit.theta, fit.design_at(t)))


def induced_cb(
    model: Any, x: npt.ArrayLike, on: str, alpha_ci: float, bound: str
) -> npt.NDArray:
    """The likelihood-ratio bound on ``F(t)`` (``on="ff"``) or ``1 -
    F(t)`` (``on="sf"``) at each ``x``: the extremes of ``z`` over the
    region, mapped by ``Phi``."""
    fit = InducedFit(model)
    region = fit.region()
    t = np.atleast_1d(np.asarray(x, dtype=float))
    xt = fit.design_at(t)
    rows = []
    # z rises with F and falls with the survival
    side = bound
    if on in ("sf", "R") and bound != "two-sided":
        side = {"lower": "upper", "upper": "lower"}[bound]
    for row in xt:
        if not np.all(np.isfinite(row)):
            rows.append(np.full(2 if side == "two-sided" else 1, np.nan))
            continue

        def psi(theta: npt.NDArray, row: npt.NDArray = row) -> float:
            return float(fit.z(theta, row[None, :])[0])

        rows.append(profile_bounds(region, psi, alpha_ci, side))
    z = np.array(rows)
    if on in ("sf", "R"):
        S = ndtr(-z)
        return S[:, ::-1] if bound == "two-sided" else S[:, 0]
    F = ndtr(z)
    return F if bound == "two-sided" else F[:, 0]
