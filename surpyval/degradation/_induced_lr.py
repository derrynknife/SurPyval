"""
The failure probability induced by a degradation path model, and its
bounds (#1729).

For a path linear in its parameters, ``D(t) = x(t)' theta``, with the
parameters normal over the units, ``theta ~ N(mu, Sigma)``, the degradation
at ``t`` is normal, and the probability that it is past the threshold
``D_f`` is (Meeker & Escobar 1998, section 13.5.1, eq. 13.6; Lu & Meeker
1993)

    F(t) = Pr(D(t) beyond D_f) = Phi(z),
    z = s (x(t)' mu - D_f) / sqrt(x(t)' Sigma x(t)),

``s`` being +1 where failure is degradation at or above the threshold and
-1 where it is at or below. For paths that are monotone in ``t`` it is the
probability that the path has crossed by ``t``, the textbook's assumption.

The parameters ``(mu, Sigma, sigma^2)`` are the maximum-likelihood fit of
the linear mixed model ``y_i ~ N(X_i mu, X_i Sigma X_i' + sigma^2 I)`` (not
the REML fit: REML likelihoods are not comparable across the fixed effects,
on which ``F`` depends; Verbeke & Molenberghs 2000, section 6.2; Pinheiro &
Bates 2000, section 2.4.2). The bounds on ``F(t)``:

* ``lr``: the extremes of ``z`` over the region where the deviance is at
  most the chi-squared critical value (Meeker & Escobar 1998, section
  8.3.2), searched through ``profile_bounds`` over ``(mu, L, sigma)`` with
  ``Sigma = L L'`` for a lower-triangular ``L`` whose diagonal is free in
  sign, so a singular ``Sigma`` (a between-unit variance of 0) is in the
  region;
* ``wald``: ``z`` plus or minus the normal quantile times its delta-method
  standard error, from the inverse observed information of the
  log-Cholesky parameters, mapped by ``Phi`` (the bound on a probability
  through its standardised value); refused where the fit's ``Sigma`` is
  singular, on the edge of its range, where the information's normal
  limit does not hold (Self & Liang 1987);
* ``bootstrap``: the percentile interval of ``F(t)`` over the units
  resampled with replacement, each resample refitted (Davison & Hinkley
  1997, sections 3.8 and 5.2.2); refused where the fit's ``Sigma`` is
  singular, where the percentile bootstrap is not consistent (Andrews
  2000).
"""

from __future__ import annotations

import warnings
from types import SimpleNamespace
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.optimize import minimize
from scipy.special import ndtr, ndtri

from surpyval._bootstrap import (
    Resample,
    Resampling,
    bootstrap_draws,
    percentile_interval,
)
from surpyval._likelihood_ratio.profile import profile_bounds
from surpyval.univariate.regression._likelihood_ratio import LikelihoodRegion
from surpyval.utils.linalg import psd_floor, scale_free_hessian
from surpyval.utils.warnings import caller_stacklevel

from .population import _column_scale, reml_estimate_woodbury

_LOG_2PI = float(np.log(2.0 * np.pi))


def check_induced(model: Any) -> None:
    """Refuse a model whose induced failure probability this module does
    not give, naming why and what to use instead."""
    if model.links is not None or getattr(model, "_is_clock", False):
        raise ValueError(
            "induced_ff and induced_cb take a model fitted without stress: "
            "this model's path parameters depend on the stress (through "
            "its links or its clock), which this closed form does not "
            "carry. Use induced_life(Z=...) for the induced life at a "
            "stress, or cb(Z=..., method='bootstrap') for a bound on the "
            "life model."
        )
    if model.is_accelerated:
        raise ValueError(
            "induced_ff and induced_cb take a model fitted without stress: "
            "this model's population of path parameters pools every "
            "stress level, so it describes no one stress. Use cb(Z=...) "
            "for the bound on the life model at a stress, or refit with "
            "links (e.g. links={'b': 'log'}) and use induced_life(Z=...)."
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
    # The marginal likelihood grows without bound as the noise variance
    # goes to 0 exactly where every unit with more readings than path
    # parameters lies on a path of the model (its readings' density then
    # concentrates; one off its path would be penalised by r'r / sigma^2),
    # and at least one unit has more: "on a path" to rounding, the
    # package's rule for no measurement noise (eps times the readings'
    # squares).
    mean = np.asarray(model.path_param_mean, dtype=float)
    rss, more = 0.0, False
    for unit in model.units:
        mask = model.i == unit
        X = np.asarray(model.path_model.jacobian(model.x[mask], *mean))
        y = np.asarray(model.y[mask], dtype=float)
        if len(y) > X.shape[1]:
            more = True
            fitted = X @ np.linalg.lstsq(X, y, rcond=None)[0]
            rss += float(np.sum((y - fitted) ** 2))
    floor = np.finfo(float).eps * float(
        np.sum(np.asarray(model.y, dtype=float) ** 2)
    )
    if more and not rss > floor:
        raise ValueError(
            "induced_ff and induced_cb need measurement noise, but every "
            "unit with more readings than path parameters lies exactly on "
            "a path of the model, so the marginal likelihood grows without "
            "bound as the noise variance goes to 0 and has no maximum. Use "
            "induced_life() for the induced life by simulation from the "
            "fitted population."
        )


class InducedFit:
    """The maximum-likelihood fit of the linear mixed model of the readings
    ``ys`` at the times ``xs`` (one array a unit), on centred and scaled
    data: the design columns divided by ``scale``, the readings less an
    ordinary least squares fit ``beta0`` and divided by ``sd``. ``theta``
    is ``(m, vech(L), log_sigma)`` on that scale: ``mu = (beta0 + sd * m)
    / scale``, ``Sigma = sd^2 (L L') / outer(scale, scale)``. The search
    starts from ``start``, ``(Sigma, sigma^2)`` in the readings' units."""

    def __init__(
        self,
        path: Any,
        mean: npt.NDArray,
        side: float,
        threshold: float,
        xs: list,
        ys: list,
        start: tuple,
    ) -> None:
        self.path, self.mean = path, mean
        self.side, self.threshold = side, threshold
        x_list = [np.asarray(path.jacobian(x, *mean)) for x in xs]
        y_list = [np.asarray(y, dtype=float) for y in ys]
        self.p = p = x_list[0].shape[1]
        self.tril = np.tril_indices(p)
        self.scale = _column_scale(x_list)
        x_list = [x / self.scale for x in x_list]
        self.beta0 = np.linalg.lstsq(
            np.vstack(x_list), np.concatenate(y_list), rcond=None
        )[0]
        resid = [y - x @ self.beta0 for x, y in zip(x_list, y_list)]
        self.sd = float(np.sqrt(np.mean(np.concatenate(resid) ** 2)))
        if not self.sd > 0:
            raise ValueError(
                "induced_ff and induced_cb need readings off one path: "
                "every reading lies on one path of the model, so the "
                "units' spread has no maximum-likelihood estimate. Use "
                "induced_life() for the induced life by simulation."
            )
        resid = [r / self.sd for r in resid]
        self.n = sum(len(r) for r in resid)
        self.xtx = np.stack([x.T @ x for x in x_list])
        self.xtr = np.stack([x.T @ r for x, r in zip(x_list, resid)])
        self.rtr = np.array([r @ r for r in resid])
        self.n_i = np.array([len(r) for r in resid], dtype=float)
        cov0 = np.asarray(start[0], dtype=float) * np.outer(
            self.scale, self.scale
        )
        # (a start with no noise, the moments' where no unit has more
        # readings than path parameters, starts from the residuals' own)
        sigma2_0 = float(start[1]) / self.sd**2
        self.theta = self._fit(
            x_list, resid, cov0 / self.sd**2, sigma2_0 if sigma2_0 > 0 else 1.0
        )
        self.neg_ll_hat = self.neg_ll(self.theta)
        if not np.isfinite(self.neg_ll_hat):
            raise ValueError(
                "induced_ff and induced_cb found no maximum of the "
                "readings' marginal likelihood. Use induced_life() for the "
                "induced life by simulation from the fitted population."
            )

    @classmethod
    def of(
        cls, model: Any, units: Any = None, start: Any = None
    ) -> InducedFit:
        """The fit of ``model``'s readings (of the units at the positions
        ``units``, repeats included, else all of them), from ``start``
        (else the model's own population estimates)."""
        rows = range(len(model.units)) if units is None else units
        masks = [model.i == model.units[k] for k in rows]
        if start is None:
            start = (model.path_param_cov, model.measurement_var)
        return cls(
            model.path_model,
            np.asarray(model.path_param_mean, dtype=float),
            float(model._failure_side),
            float(model.threshold),
            [model.x[m] for m in masks],
            [model.y[m] for m in masks],
            start,
        )

    # -- the likelihood ---------------------------------------------------

    def unpack(self, theta: npt.NDArray) -> tuple:
        """``(m, L, sigma2)`` on the working scale."""
        m = theta[: self.p]
        L = np.zeros((self.p, self.p))
        L[self.tril] = theta[self.p : -1]
        return m, L, float(np.exp(2.0 * theta[-1]))

    def estimates(self) -> tuple:
        """``(mu, Sigma, sigma^2)`` in the readings' units."""
        m, L, sigma2 = self.unpack(self.theta)
        outer = np.outer(self.scale, self.scale)
        return (
            (self.beta0 + self.sd * m) / self.scale,
            self.sd**2 * (L @ L.T) / outer,
            self.sd**2 * sigma2,
        )

    def neg_ll(self, theta: npt.NDArray) -> float:
        m, L, sigma2 = self.unpack(theta)
        return self.neg_ll_at(m, L, sigma2)

    def neg_ll_at(self, m: npt.NDArray, root: npt.NDArray, s2: float) -> float:
        """The negative marginal log-likelihood of the scaled readings at
        ``Sigma = root root'`` (any ``p x r`` root), exactly, through the
        Woodbury identity: with ``M_i = I + root' X_i' X_i root / s2``,
        ``logdet V_i = n_i log s2 + logdet M_i`` and ``r' V_i^-1 r = (r'r
        - (root'X_i'r)' M_i^-1 (root'X_i'r) / s2) / s2``."""
        with np.errstate(all="ignore"):
            xtr = self.xtr - self.xtx @ m  # X'r at r = y - X m
            rtr = (
                self.rtr
                - 2.0 * (self.xtr @ m)
                + np.einsum("j,ujk,k->u", m, self.xtx, m)
            )
            M = np.eye(root.shape[1]) + root.T @ self.xtx @ root / s2
            lxr = xtr @ root
            try:
                chol = np.linalg.cholesky(M)
                sol = np.linalg.solve(M, lxr[..., None])[..., 0]
            except np.linalg.LinAlgError:
                return np.inf
            quad = (rtr - np.sum(lxr * sol, axis=1) / s2) / s2
            logdet = self.n_i * np.log(s2) + 2.0 * np.log(
                np.diagonal(chol, axis1=1, axis2=2)
            ).sum(axis=1)
            value = 0.5 * float(np.sum(logdet + quad) + self.n * _LOG_2PI)
        return value if np.isfinite(value) else np.inf

    def neg_ll_grad(self, theta: npt.NDArray) -> npt.NDArray:
        """The gradient of :meth:`neg_ll` in ``theta``. With ``W = L M^-1
        L'`` (``M = I + L'X'XL / s2``), ``V^-1 = (I - X W X' / s2) /
        s2``, and the log-likelihood's derivatives are the sums over the
        units of ``X'V^-1 r`` in ``m``, ``G L`` in ``L`` with ``G = (X'V^-1
        r)(X'V^-1 r)' - X'V^-1 X``, and ``s2 (r'V^-2 r - tr V^-1)`` in
        ``log sigma``."""
        m, L, s2 = self.unpack(theta)
        xtx = self.xtx
        xtr = self.xtr - xtx @ m
        rtr = (
            self.rtr
            - 2.0 * (self.xtr @ m)
            + np.einsum("j,ujk,k->u", m, xtx, m)
        )
        M = np.eye(self.p) + L.T @ xtx @ L / s2
        try:
            W = L @ np.linalg.solve(M, np.broadcast_to(L.T, M.shape))
        except np.linalg.LinAlgError:
            return np.full(theta.shape, np.nan)
        Wxtr = np.einsum("ujk,uk->uj", W, xtr)
        vr = (xtr - np.einsum("ujk,uk->uj", xtx, Wxtr) / s2) / s2
        vx = (xtx - xtx @ W @ xtx / s2) / s2
        G = np.einsum("uj,uk->jk", vr, vr) - vx.sum(axis=0)
        trace = (self.n_i - np.einsum("ujk,ukj->u", W, xtx) / s2) / s2
        xWx = np.einsum("uj,ujk,uk->u", Wxtr, xtx, Wxtr)
        r_v2_r = rtr - 2.0 * np.sum(xtr * Wxtr, axis=1) / s2 + xWx / s2**2
        r_v2_r = r_v2_r / s2**2
        grad = np.concatenate(
            [
                vr.sum(axis=0),
                (G @ L)[self.tril],
                [s2 * float(np.sum(r_v2_r - trace))],
            ]
        )
        return -grad

    def _fit(
        self, x_list: list, resid: list, cov0: npt.NDArray, sigma2_0: float
    ) -> npt.NDArray:
        """The maximum: from the profile (GLS) ML fit of the population
        (``reml_estimate_woodbury`` with ``reml=False``), refined over all
        the parameters."""
        gamma, cov, sigma2, _, _ = reml_estimate_woodbury(
            resid, x_list, cov0, sigma2_0, x_list, reml=False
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
            jac=self.neg_ll_grad,
            method="BFGS",
            options={"gtol": 1e-9, "maxiter": 10_000},
        )
        theta = min((theta0, best.x), key=self.neg_ll)
        # Newton's steps on the exact gradient, its Jacobian by central
        # differences, where BFGS stops short on a badly scaled problem:
        # at an interior maximum only (on the edge of Sigma's range the
        # Hessian is singular and Newton's method does not apply)
        for _ in range(0 if self.on_boundary(theta) else 10):
            grad = self.neg_ll_grad(theta)
            if not np.all(np.isfinite(grad)) or np.max(np.abs(grad)) < 1e-10:
                break
            h = 1e-6 * np.maximum(1.0, np.abs(theta))
            H = np.column_stack(
                [
                    (
                        self.neg_ll_grad(theta + h[j] * e)
                        - self.neg_ll_grad(theta - h[j] * e)
                    )
                    / (2.0 * h[j])
                    for j, e in enumerate(np.eye(theta.size))
                ]
            )
            try:
                step = np.linalg.solve(0.5 * (H + H.T), grad)
            except np.linalg.LinAlgError:
                break
            if not (
                np.all(np.isfinite(step))
                and self.neg_ll(theta - step) <= self.neg_ll(theta)
            ):
                break
            theta = theta - step
        # stationary to scipy's default gradient tolerance (1e-5), on the
        # working scale
        self.gradient = float(np.max(np.abs(self.neg_ll_grad(theta))))
        return theta

    def warn_unconverged(self) -> None:
        """Say so where the maximum was not reached (principle 13)."""
        if not self.gradient < 1e-5:
            warnings.warn(
                f"The maximum-likelihood fit of the readings stopped short "
                f"of a maximum (the largest component of its gradient is "
                f"{self.gradient:.3g}, on the standardised scale), so F(t) "
                f"and its bounds are not exact. More units, or readings "
                f"spread over a wider span of time, would settle it.",
                RuntimeWarning,
                stacklevel=caller_stacklevel(),
            )

    def on_boundary(self, theta: npt.NDArray | None = None) -> bool:
        """Whether, at ``theta`` (the fit's by default), ``Sigma`` with its
        smallest eigenvalue set to 0 fits at least as well, to
        ``sqrt(eps)`` relative: the fit is on the edge of the positive
        semi-definite cone (the rule of ``population._on_boundary``)."""
        theta = self.theta if theta is None else theta
        m, L, sigma2 = self.unpack(theta)
        here = self.neg_ll(theta)
        values, vectors = np.linalg.eigh(L @ L.T)
        root = vectors[:, 1:] * np.sqrt(np.clip(values[1:], 0.0, None))
        edge = self.neg_ll_at(m, root, sigma2)
        roundoff = np.sqrt(np.finfo(float).eps) * max(abs(here), 1)
        return bool(edge <= here + roundoff)

    # -- the induced failure probability ----------------------------------

    def design_at(self, t: npt.NDArray) -> npt.NDArray:
        """``x(t)``, one row a time, on the working scale."""
        with np.errstate(all="ignore"):
            return (
                np.atleast_2d(self.path.jacobian(t, *self.mean)) / self.scale
            )

    def z(self, theta: npt.NDArray, xt: npt.NDArray) -> npt.NDArray:
        """``s (x(t)' mu - D_f) / sqrt(x(t)' Sigma x(t))`` at each row of
        ``xt``: ``F(t) = Phi(z)``."""
        m, L, _ = self.unpack(theta)
        with np.errstate(all="ignore"):
            mean = xt @ m + (xt @ self.beta0 - self.threshold) / self.sd
            spread = np.sqrt(np.sum((xt @ L) ** 2, axis=1))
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

    def z_se(self, xt: npt.NDArray) -> npt.NDArray:
        """The delta-method standard error of ``z`` at each row of ``xt``,
        from the inverse observed information of ``phi = (m, the
        log-Cholesky entries of L L', log sigma)``: the gradient of ``z``
        in ``phi`` is ``s x / sqrt(q)`` in ``m`` and ``-z / (2 q)`` times
        ``dq/dL_ij = 2 x_i (L'x)_j`` in ``L`` (times ``L_jj`` on its log
        diagonal), with ``q = x' L L' x``."""
        p, (rows, cols) = self.p, self.tril
        m, L, _ = self.unpack(self.theta)
        # the same Sigma with a positive diagonal
        L = L * np.where(np.diag(L) < 0, -1.0, 1.0)
        diag = rows == cols

        def to_theta(phi: npt.NDArray) -> npt.NDArray:
            vech = np.where(diag, np.exp(phi[p:-1]), phi[p:-1])
            return np.concatenate([phi[:p], vech, phi[-1:]])

        vech = L[self.tril].copy()
        vech[diag] = np.log(vech[diag])
        phi = np.concatenate([m, vech, self.theta[-1:]])
        H = scale_free_hessian(lambda f: self.neg_ll(to_theta(f)), phi)
        cov = np.linalg.inv(H)
        if not (np.all(np.isfinite(cov)) and np.linalg.eigvalsh(cov)[0] > 0):
            raise ValueError(
                "induced_cb(method='wald') needs the observed information "
                "of the maximum-likelihood fit to be positive definite, and "
                "it is not (the data barely determine a parameter). Use "
                "method='lr'."
            )
        theta = to_theta(phi)
        z = self.z(theta, xt)
        v = xt @ L
        q = np.sum(v**2, axis=1)
        grad = np.zeros((len(xt), phi.size))
        grad[:, :p] = self.side * xt / np.sqrt(q)[:, None]
        dq = 2.0 * xt[:, rows] * v[:, cols]
        dq = np.where(diag, dq * L[rows, cols], dq)
        grad[:, p:-1] = (-z / (2.0 * q))[:, None] * dq
        return np.sqrt(np.einsum("ij,jk,ik->i", grad, cov, grad))


def _ff_of(on: str, z: npt.NDArray) -> npt.NDArray:
    """``F = Phi(z)``, or the survival ``Phi(-z)``."""
    return ndtr(-z) if on in ("sf", "R") else ndtr(z)


def induced_ff(model: Any, x: npt.ArrayLike) -> npt.NDArray:
    """``F(t)`` at the maximum-likelihood fit (see the module)."""
    check_induced(model)
    fit = InducedFit.of(model)
    fit.warn_unconverged()
    t = np.atleast_1d(np.asarray(x, dtype=float))
    return ndtr(fit.z(fit.theta, fit.design_at(t)))


def induced_cb(
    model: Any,
    x: npt.ArrayLike,
    on: str,
    alpha_ci: float,
    bound: str,
    method: str,
    n_boot: int,
    random_state: Any,
    given: Any = None,
) -> npt.NDArray:
    """The ``method`` bound (``given``, as the caller spelled it) on
    ``F(t)`` (``on="ff"``) or ``1 - F(t)`` (``on="sf"``) at each ``x``."""
    fit = InducedFit.of(model)
    fit.warn_unconverged()
    if method == "bootstrap" and fit.on_boundary():
        raise ValueError(
            f"induced_cb(method={(given or method)!r}) needs a between-unit "
            f"covariance inside its range, but the maximum-likelihood Sigma "
            f"is singular (a variance of 0 or a correlation of +-1), on its "
            f"edge, where the percentile bootstrap is not consistent "
            f"(Andrews 2000). Use method='lr', whose region takes in the "
            f"edge."
        )
    t = np.atleast_1d(np.asarray(x, dtype=float))
    xt = fit.design_at(t)
    finite = np.all(np.isfinite(xt), axis=1)
    width = 2 if bound == "two-sided" else 1
    out = np.full((len(t), width), np.nan)
    if method == "bootstrap":
        out[finite] = _bootstrap(
            model, fit, t[finite], on, alpha_ci, bound, n_boot, random_state
        ).reshape(-1, width)
    else:
        # z rises with F and falls with the survival
        side = bound
        if on in ("sf", "R") and bound != "two-sided":
            side = {"lower": "upper", "upper": "lower"}[bound]
        if finite.any():
            if method == "wald":
                z = _wald(fit, xt[finite], alpha_ci, side, given or method)
            else:
                z = _lr(fit, xt[finite], alpha_ci, side)
            out[finite] = _ff_of(on, z)
        if on in ("sf", "R") and bound == "two-sided":
            out = out[:, ::-1]
    return out if bound == "two-sided" else out[:, 0]


def _lr(
    fit: InducedFit, xt: npt.NDArray, alpha_ci: float, side: str
) -> npt.NDArray:
    """The likelihood-ratio ends of ``z`` at each row of ``xt``, searched
    on ``arctan(z)``, whose range ``(-pi/2, pi/2)`` the search can reach:
    ``z`` runs to infinity (``F`` to 0 or 1) where the region takes in a
    ``Sigma`` with no spread at ``t``, and on ``z`` itself the search
    would walk without end."""
    region = fit.region()
    rows = []
    for row in xt:

        def psi(theta: npt.NDArray, row: npt.NDArray = row) -> float:
            return float(np.arctan(fit.z(theta, row[None, :])[0]))

        rows.append(
            profile_bounds(
                region, psi, alpha_ci, side, ends=(-np.pi / 2, np.pi / 2)
            )
        )
    return np.tan(np.array(rows))


def _wald(
    fit: InducedFit,
    xt: npt.NDArray,
    alpha_ci: float,
    side: str,
    given: Any = "wald",
) -> npt.NDArray:
    """The Wald ends of ``z`` at each row of ``xt``: ``z`` plus or minus
    the normal quantile times its delta-method standard error."""
    if fit.on_boundary():
        raise ValueError(
            f"induced_cb(method={given!r}) needs a between-unit covariance "
            "inside its range, but the maximum-likelihood Sigma is singular "
            "(a variance of 0 or a correlation of +-1), on its edge, where "
            "the estimate is not asymptotically normal (Self & Liang "
            "1987). Use method='lr', whose region takes in the edge."
        )
    z = fit.z(fit.theta, xt)
    se = fit.z_se(xt)
    if side == "two-sided":
        k = float(ndtri(1.0 - alpha_ci / 2.0))
        return np.column_stack([z - k * se, z + k * se])
    k = float(ndtri(1.0 - alpha_ci))
    return (z - k * se if side == "lower" else z + k * se)[:, None]


def _bootstrap(
    model: Any,
    fit: InducedFit,
    t: npt.NDArray,
    on: str,
    alpha_ci: float,
    bound: str,
    n_boot: int,
    random_state: Any,
) -> npt.NDArray:
    """The percentile interval of ``on`` at ``t`` over ``n_boot``
    resamples of the units, each refitted by maximum likelihood from the
    fit's own estimates."""
    mu, Sigma, sigma2 = fit.estimates()
    start = (Sigma, sigma2)

    def refit(resample: Resample) -> SimpleNamespace:
        again = InducedFit.of(model, resample.drawn, start)
        z = again.z(again.theta, again.design_at(t))
        if np.any(np.isnan(z)):
            raise ValueError("the refit's F(t) is not defined")
        return SimpleNamespace(curve=_ff_of(on, z))

    K = len(model.units)
    rs = Resampling(
        np.ones(K),
        refit,
        units=np.arange(K),
        errors=(ValueError, ArithmeticError, np.linalg.LinAlgError),
    )
    fits = bootstrap_draws(rs, lambda f: f.curve, n_boot, random_state)
    fits.warn(advice="treat the bounds as rough, or use method='lr'")
    estimate = _ff_of(on, fit.z(fit.theta, fit.design_at(t)))
    return percentile_interval(fits.values, alpha_ci, bound, estimate)
