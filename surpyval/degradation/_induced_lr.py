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
  8.3.2), searched through ``profile_bounds`` over ``(mu, L, s)`` with
  ``Sigma = L L'`` for a lower-triangular ``L`` whose diagonal is free in
  sign and ``sigma^2 = s^2``, so a singular ``Sigma`` (a between-unit
  variance of 0) and a noise variance of 0 are in the region;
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
  2000);
* ``bca``: Efron's BCa interval of the same refits (Efron 1987; Davison &
  Hinkley 1997, section 5.3), its acceleration from the jackknife over
  the units; refused where ``bootstrap`` is.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.optimize import minimize, minimize_scalar
from scipy.special import ndtr, ndtri

from surpyval._bootstrap import (
    Resample,
    Resampling,
    bootstrap_draws,
    jackknife_draws,
    percentile_interval,
)
from surpyval._likelihood_ratio.check import bound_as_asked, warn_unsettled
from surpyval._likelihood_ratio.profile import profile_bounds
from surpyval._likelihood_ratio.search import critical_value
from surpyval.univariate.regression._likelihood_ratio import LikelihoodRegion
from surpyval.utils.linalg import (
    finite_lstsq,
    finite_pinv,
    finite_svd,
    psd_floor,
    scale_free_hessian,
)
from surpyval.utils.warnings import caller_stacklevel

from .population import reml_estimate_woodbury

_LOG_2PI = float(np.log(2.0 * np.pi))


#: The condition of a unit's matrix past which the finer likelihood is taken
#: (``InducedFit.quiet``): some 1e-8 of the likelihood is lost there
_QUIET = 1e8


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
    reason = no_maximum(
        model.path_model,
        np.asarray(model.path_param_mean, dtype=float),
        [model.x[model.i == u] for u in model.units],
        [model.y[model.i == u] for u in model.units],
    )
    if reason is not None:
        raise ValueError(
            "induced_ff and induced_cb need readings whose marginal "
            f"likelihood has a maximum, and these have none: {reason}."
        )


def no_maximum(path: Any, mean: npt.NDArray, xs: list, ys: list) -> Any:
    """Why the readings ``ys`` at the times ``xs`` (one array a unit) have
    a marginal likelihood with no maximum, or ``None``. It has none where
    it grows without bound as the noise variance goes to 0, a ``V_i = X_i
    Sigma X_i'`` singular with every unit's residual in its range: every
    unit with more readings than path parameters lies on a path of the
    model (else its ``r'r / sigma^2`` outweighs), and either one such unit
    exists or the units' own path coefficients lie in a proper affine
    subspace (a singular ``Sigma`` through them; always so with ``p``
    units or fewer). "On a path" is below the package's floor for
    measurement noise (``eps`` times the readings' squares, as the REML
    fit's), and the subspace by numpy's rank."""
    rss, more, coefficients = 0.0, False, []
    total, dof, n = 0.0, 0, 0
    for x, y in zip(xs, ys):
        X = np.asarray(path.jacobian(x, *mean))
        y = np.asarray(y, dtype=float)
        beta = finite_lstsq(X, y, rcond=None)[0]
        coefficients.append(beta)
        total += float(y @ y)
        n += len(y)
        if len(y) > X.shape[1]:
            more = True
            dof += len(y) - X.shape[1]
            rss += float(np.sum((y - X @ beta) ** 2))
    spread = np.asarray(coefficients) - np.mean(coefficients, axis=0)
    flat = np.linalg.matrix_rank(spread) < mean.size
    if rss > np.finfo(float).eps * total or not (more or flat):
        return None
    if more:
        noise = np.sqrt(rss / dof) / np.sqrt(total / n)
        return (
            f"the units' readings lie on their paths to {noise:.2g} of the "
            f"readings' size (the noise's root mean square against theirs), "
            f"below the package's floor for measurement noise (about "
            f"sqrt(eps) "
            f"of it, as the REML fit's); at that level the fit cannot tell "
            f"the noise variance from 0, where the likelihood grows without "
            f"bound. With no measurement noise the population is the units' "
            f"own path coefficients: their mean and covariance, the model's "
            f"path_param_mean and path_param_cov, give F(t) = Phi(s (x(t)' "
            f"mu - D_f) / sqrt(x(t)' Sigma x(t))) directly, and "
            f"induced_life() simulates from them"
        )
    return (
        "the units' own path coefficients lie in a proper subspace (with "
        "no more readings than path parameters, and as many units as path "
        "parameters or fewer, they always do), so a singular Sigma through "
        "them takes the likelihood without bound as the noise variance "
        "goes to 0. Read more units, or use induced_life() for the induced "
        "life by simulation from the fitted population"
    )


class InducedFit:
    """The maximum-likelihood fit of the linear mixed model of the readings
    ``ys`` at the times ``xs`` (one array a unit), on centred and scaled
    data: the readings less an
    ordinary least squares fit ``beta0`` and divided by ``sd``, the design
    whitened, ``X_i T`` with ``T`` the inverse of the pooled design's QR
    factor (orthonormal columns pooled: the working problem is the same
    whatever the origin and units of time, for a polynomial path).
    ``theta`` is ``(m, vech(L), s)`` on that scale: ``mu = T (beta0 + sd
    * m)``, ``Sigma = sd^2 T L L' T'``, ``sigma^2 = sd^2 s^2``. ``L``'s
    diagonal and ``s`` are free in sign, so a singular
    ``Sigma`` and a noise variance of 0 are points of the search (where
    they are the maximum, a stationary one). The search starts from
    ``start``, ``(Sigma, sigma^2)`` in the readings' units."""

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
        self.T = np.linalg.inv(np.linalg.qr(np.vstack(x_list))[1])
        x_list = [x @ self.T for x in x_list]
        self.beta0 = finite_lstsq(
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
        # each unit's readings split by its design, X_i = Q_i R_i (Q_i's
        # columns span X_i's): q_i = Q_i' y_i, and rss_i, the readings'
        # squares off that span, the unit's own least-squares residual
        Rs, qs, rss, self.dof = [], [], [], 0
        for x, r in zip(x_list, resid):
            Q, R = np.linalg.qr(x)
            Rs.append(R)
            qs.append(Q.T @ r)
            # the residual itself, not r'r - q'q (which cancels): exactly 0
            # where the unit has as many readings as path parameters
            e = r - Q @ (Q.T @ r)
            rss.append(0.0 if len(r) == p else float(e @ e))
            self.dof += len(r) - p
        self.R, self.q = np.stack(Rs), np.stack(qs)
        self.rss = max(float(np.sum(rss)), 0.0)
        R_pool = np.linalg.inv(self.T)
        cov0 = R_pool @ np.asarray(start[0], dtype=float) @ R_pool.T
        # (a start with no noise, the moments' where no unit has more
        # readings than path parameters, starts from the residuals' own)
        sigma2_0 = float(start[1]) / self.sd**2
        first = self._start(
            x_list, resid, cov0 / self.sd**2, sigma2_0 if sigma2_0 > 0 else 1.0
        )
        # and from the units' own least-squares coefficients (their mean
        # and covariance, the noise their residuals give): the likelihood
        # can have more than one maximum, and the two starts find the
        # better (a quadratic path's five units read three times each
        # stopped 17 in log-likelihood short from the first alone)
        betas = np.array(
            [finite_lstsq(x, r, rcond=None)[0] for x, r in zip(x_list, resid)]
        )
        own = np.concatenate(
            [
                betas.mean(axis=0),
                np.linalg.cholesky(
                    psd_floor(np.cov(betas.T, bias=True), 1e-12, 1e-300)
                )[self.tril],
                [np.sqrt(self.rss / self.dof) if self.dof else 1e-2],
            ]
        )
        # two more: Sigma of rank 1 along the coefficients' leading
        # direction, and the identity (a spline path's five units read four
        # times had a better maximum, 0.26 in log-likelihood, that only
        # these reached)
        values, vectors = np.linalg.eigh(np.cov(betas.T, bias=True))
        rank1 = np.zeros((p, p))
        rank1[:, 0] = vectors[:, -1] * np.sqrt(max(values[-1], 0.0))
        lead = np.concatenate(
            [betas.mean(axis=0), np.linalg.qr(rank1.T)[1].T[self.tril], [1.0]]
        )
        plain = np.concatenate([np.zeros(p), np.eye(p)[self.tril], [1.0]])
        self.theta = min(
            (self._polish(t) for t in (first, own, lead, plain)),
            key=self.neg_ll,
        )
        self._assess(self.theta)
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
        return m, L, float(theta[-1] ** 2)

    def estimates(self) -> tuple:
        """``(mu, Sigma, sigma^2)`` in the readings' units."""
        m, L, sigma2 = self.unpack(self.theta)
        return (
            self.T @ (self.beta0 + self.sd * m),
            self.sd**2 * self.T @ (L @ L.T) @ self.T.T,
            self.sd**2 * sigma2,
        )

    def neg_ll(self, theta: npt.NDArray) -> float:
        m, L, sigma2 = self.unpack(theta)
        return self.neg_ll_at(m, L, sigma2)

    def _parts(
        self, m: npt.NDArray, root: npt.NDArray, s2: float
    ) -> tuple[npt.NDArray, npt.NDArray]:
        """``(A, d)``: each unit's ``A_i = R_i Sigma R_i' + s2 I`` and ``d_i
        = q_i - R_i m``, at ``Sigma = root root'``."""
        A = self.R @ (root @ root.T) @ np.swapaxes(self.R, 1, 2)
        return A + s2 * np.eye(self.p), self.q - self.R @ m

    def _off_span(self, s2: float) -> float:
        """The readings' part off each unit's span, ``(sum (n_i - p)) log
        s2 + sum rss_i / s2`` (0 where both sums are, as with readings no
        more than the path parameters)."""
        if s2 == 0.0:
            # rss_i / s2 outgrows (n_i - p) log s2 (the readings exactly on
            # their spans, rss = 0 with n_i > p, are refused before a fit)
            return np.inf if (self.rss or self.dof) else 0.0
        value = 0.0
        if self.dof:
            value += self.dof * np.log(s2)
        if self.rss:
            value += self.rss / s2
        return value

    def neg_ll_at(self, m: npt.NDArray, root: npt.NDArray, s2: float) -> float:
        """The negative marginal log-likelihood of the scaled readings at
        ``Sigma = root root'`` (any ``p x r`` root). With ``X_i = Q_i R_i``
        and ``Q_i`` completed to an orthonormal basis, ``y_i``'s part off
        ``X_i``'s span is ``N(0, s2 I)`` (its squares ``rss_i``) and its
        part on it ``N(R_i m, A_i)``, ``A_i = R_i Sigma R_i' + s2 I``: so
        ``(sum (n_i - p) log s2 + rss_i / s2 + log det A_i + d_i' A_i^-1
        d_i + n_i log 2 pi) / 2`` with ``d_i = q_i - R_i m``, every matrix
        ``p x p``, exact and stable at any noise variance."""
        with np.errstate(all="ignore"):
            A, d = self._parts(m, root, s2)
            try:
                chol = np.linalg.cholesky(A)
                sol = np.linalg.solve(A, d[..., None])[..., 0]
            except np.linalg.LinAlgError:
                return np.inf
            value = 0.5 * (
                self._off_span(s2)
                + 2.0
                * float(np.log(np.diagonal(chol, axis1=1, axis2=2)).sum())
                + float(np.sum(d * sol))
                + self.n * _LOG_2PI
            )
        return value if np.isfinite(value) else np.inf

    def neg_ll_grad(self, theta: npt.NDArray) -> npt.NDArray:
        """The gradient of :meth:`neg_ll` in ``theta``: of the
        log-likelihood, with ``b_i = A_i^-1 d_i``, the sums over the units
        of ``R_i'b_i`` in ``m``, ``G L`` in ``L`` with ``G = sum (R_i'b_i)
        (R_i'b_i)' - R_i'A_i^-1 R_i``, and ``2 s`` times ``(sum b_i'b_i -
        tr A_i^-1 + rss_i / s2^2 - (n_i - p) / s2) / 2`` in ``s``
        (``sigma^2 = s^2``)."""
        m, L, s2 = self.unpack(theta)
        with np.errstate(all="ignore"):
            A, d = self._parts(m, L, s2)
            try:
                Ainv = np.linalg.inv(A)
            except np.linalg.LinAlgError:
                return np.full(theta.shape, np.nan)
            b = np.einsum("ujk,uk->uj", Ainv, d)
            rb = np.einsum("ukj,uk->uj", self.R, b)
            rar = np.swapaxes(self.R, 1, 2) @ Ainv @ self.R
            G = np.einsum("uj,uk->jk", rb, rb) - rar.sum(axis=0)
            d_s2 = float(
                np.sum(b * b) - np.trace(Ainv, axis1=1, axis2=2).sum()
            )
            if self.rss:
                d_s2 += self.rss / s2**2
            if self.dof:
                d_s2 -= self.dof / s2
            grad = np.concatenate(
                [rb.sum(axis=0), (G @ L)[self.tril], [theta[-1] * d_s2]]
            )
        return -grad

    def fine(self, theta: npt.NDArray) -> tuple[float, npt.NDArray]:
        """:meth:`neg_ll` and :meth:`neg_ll_grad` at ``theta`` from a factor
        ``T'T`` of each ``A_i`` that is made without ``A_i``: the triangular
        part of ``(R_i L, s I)'``. With quiet readings ``A_i`` has a condition
        of 1e10 and more, and those of its entries lose the likelihood to 1e-6
        or 1e-4, in which a climb to an end is lost; the factor's condition is
        the root of that."""
        m, L, s2 = self.unpack(theta)
        noise = np.broadcast_to(
            theta[-1] * np.eye(self.p), (len(self.R), self.p, self.p)
        )
        none = np.inf, np.full(theta.shape, np.nan)
        if not np.isfinite(self._off_span(s2)):
            return none
        with np.errstate(all="ignore"):
            RL = self.R @ L
            stacked = np.concatenate([np.swapaxes(RL, 1, 2), noise], axis=1)
            if not np.all(np.isfinite(stacked)):
                return none
            T = np.linalg.qr(stacked, mode="r")
            lower = np.swapaxes(T, 1, 2)
            d = (self.q - self.R @ m)[..., None]
            try:
                half = np.linalg.solve(
                    lower, np.concatenate([d, self.R, RL], 2)
                )
                b = np.linalg.solve(T, half[..., :1])[..., 0]
                inverse = np.linalg.inv(T)
            except np.linalg.LinAlgError:
                return none
            e, P, PL = (
                half[..., 0],
                half[..., 1 : self.p + 1],
                half[..., self.p + 1 :],
            )
            sizes = np.abs(np.diagonal(T, axis1=1, axis2=2))
            value = 0.5 * (
                self._off_span(s2)
                + 2.0 * float(np.log(sizes).sum())
                + float(np.sum(e * e))
                + self.n * _LOG_2PI
            )
            rb = np.einsum("ukj,uk->uj", P, e)
            # (G L from L's own rows in the factor: G is 1e10 times L)
            GL = np.einsum("ui,uk,ukj->ij", rb, e, PL)
            GL = GL - np.einsum("uki,ukj->ij", P, PL)
            d_s2 = float(np.sum(b * b) - np.sum(inverse * inverse))
            if self.rss:
                d_s2 += self.rss / s2**2
            if self.dof:
                d_s2 -= self.dof / s2
            grad = np.concatenate(
                [rb.sum(axis=0), GL[self.tril], [theta[-1] * d_s2]]
            )
        return (value if np.isfinite(value) else np.inf), -grad

    def _fine_look(self, theta: npt.NDArray) -> tuple[float, npt.NDArray]:
        """:meth:`fine`, the last looks kept: the searches ask for the value
        and the slope at one place."""
        looks = self.__dict__.setdefault("_lr_looks", {})
        key = np.asarray(theta, dtype=float).tobytes()
        if key not in looks:
            if len(looks) >= 64:
                looks.clear()
            looks[key] = self.fine(np.asarray(theta, dtype=float))
        return looks[key]

    def quiet(self) -> bool:
        """Whether the readings are so quiet that :meth:`neg_ll` loses its
        digits: by the largest condition of an ``A_i`` at the fit, 1e-16 of
        which is lost."""
        kept = self.__dict__.get("_lr_quiet")
        if kept is None:
            m, L, s2 = self.unpack(self.theta)
            sizes = np.linalg.eigvalsh(self._parts(m, L, s2)[0])
            with np.errstate(all="ignore"):
                worst = float(np.max(sizes[:, -1] / sizes[:, 0]))
            kept = not 0.0 < worst < _QUIET
            self.__dict__["_lr_quiet"] = kept
        return kept

    def to_climb(self) -> tuple[Callable, Callable, npt.NDArray]:
        """What the searches for a bound take: the negative log-likelihood, its
        slope, and the place of its top. With quiet readings :meth:`fine`'s;
        with others the fit's own, twice as quick and as good."""
        if self.quiet():
            return self.fine_value, self.fine_slope, self.finest()
        return self.neg_ll, self.neg_ll_grad, self.theta

    def fine_value(self, theta: npt.NDArray) -> float:
        return self._fine_look(theta)[0]

    def fine_slope(self, theta: npt.NDArray) -> npt.NDArray:
        return self._fine_look(theta)[1]

    def finest(self) -> npt.NDArray:
        """The fit, taken by Newton's steps to the top of :meth:`fine`, about
        which the region of a bound is. With quiet readings the fit is at the
        top only to the digits of :meth:`neg_ll`, and there are places higher
        beside it, which a search takes for a fault. (The estimate that is
        reported stays the fit's: it is as near as its digits.)"""
        kept = self.__dict__.get("_lr_finest")
        if kept is None:
            kept = self.theta
            for _ in range(10):
                here, slope = self._fine_look(kept)
                H = _slopes_of(self.fine_slope, kept)
                try:
                    new = kept - np.linalg.solve(H, slope)
                except np.linalg.LinAlgError:
                    break
                if not self.fine_value(new) < here:
                    break
                kept = new
            self.__dict__["_lr_finest"] = kept
        return kept

    def _start(
        self, x_list: list, resid: list, cov0: npt.NDArray, sigma2_0: float
    ) -> npt.NDArray:
        """A start: the profile (GLS) ML fit of the population
        (``reml_estimate_woodbury`` with ``reml=False``)."""
        gamma, cov, sigma2, _, _ = reml_estimate_woodbury(
            resid, x_list, cov0, sigma2_0, x_list, reml=False
        )
        cov = psd_floor(cov, 1e-12, 1e-300)
        return np.concatenate(
            [gamma, np.linalg.cholesky(cov)[self.tril], [np.sqrt(sigma2)]]
        )

    def _polish(self, theta0: npt.NDArray) -> npt.NDArray:
        """The maximum from ``theta0``: BFGS on the exact gradient, then
        Newton's steps, its Jacobian by central differences, where BFGS
        stops short on a badly scaled problem. A step is taken where it
        shrinks the gradient and does not lower the log-likelihood beyond
        its rounding (``sqrt(eps)`` relative); at an interior maximum
        only: on the edge of the parameters' range the Hessian is
        singular and Newton's method does not apply."""
        best = minimize(
            self.neg_ll,
            theta0,
            jac=self.neg_ll_grad,
            method="BFGS",
            options={"gtol": 1e-9, "maxiter": 10_000},
        )
        theta = min((theta0, best.x), key=self.neg_ll)
        if not np.isfinite(self.neg_ll(theta)) or self.on_boundary(theta):
            return theta
        for _ in range(10):
            grad = self.neg_ll_grad(theta)
            try:
                step = np.linalg.solve(self._hessian(theta), grad)
            except np.linalg.LinAlgError:
                break
            new = theta - step
            after = self.neg_ll_grad(new)
            here = self.neg_ll(theta)
            if not (
                np.all(np.isfinite(after))
                and self.neg_ll(new) <= here + self._rounding(here)
                and np.max(np.abs(after)) < np.max(np.abs(grad))
            ):
                break
            theta = new
        return theta

    @staticmethod
    def _rounding(value: float) -> float:
        """The package's tolerance for two log-likelihoods being the same,
        ``sqrt(eps)`` relative."""
        return float(np.sqrt(np.finfo(float).eps) * max(abs(value), 1.0))

    def _assess(self, theta: npt.NDArray) -> None:
        """Whether ``theta`` is a maximum to the log-likelihood's rounding:
        the Hessian positive semi-definite (to ``sqrt(eps)`` of its
        largest eigenvalue) and half the Newton decrement, ``g' H^+ g /
        2``, what a further step would gain (Boyd & Vandenberghe 2004,
        section 9.5.1), from 0 to the rounding. ``gain`` is ``inf`` where
        the Hessian is not semi-definite (not a maximum)."""
        grad = self.neg_ll_grad(theta)
        H = self._hessian(theta)
        self.gain_tol = self._rounding(self.neg_ll(theta))
        if not (np.all(np.isfinite(H)) and np.all(np.isfinite(grad))):
            self.gain = np.inf
            return
        values = np.linalg.eigvalsh(H)
        if values[0] < -np.sqrt(np.finfo(float).eps) * max(
            abs(values[-1]), 1.0
        ):
            self.gain = np.inf
            return
        self.gain = 0.5 * float(grad @ finite_pinv(H, hermitian=True) @ grad)

    @property
    def converged(self) -> bool:
        # (the decrement can come out below 0 by rounding, the Hessian
        # semi-definite only to its tolerance)
        return bool(-self.gain_tol <= self.gain <= self.gain_tol)

    def _hessian(self, theta: npt.NDArray) -> npt.NDArray:
        """The Hessian of :meth:`neg_ll`, the exact gradient differenced."""
        return _slopes_of(self.neg_ll_grad, theta)

    def warn_unconverged(self) -> None:
        """Say so where the maximum was not reached (principle 13): where
        a further Newton step would still gain more than the
        log-likelihood's rounding (``sqrt(eps)`` relative, the package's
        rule for two values being the same)."""
        if not self.converged:
            warnings.warn(
                "The maximum-likelihood fit of the readings stopped short "
                "of a maximum: "
                + (
                    "the log-likelihood is not concave there"
                    if not np.isfinite(self.gain)
                    else f"a further step would still gain {self.gain:.3g} "
                    f"in log-likelihood (above its rounding, "
                    f"{self.gain_tol:.3g})"
                )
                + ", so F(t) and its bounds are not exact. Badly scaled "
                "data cause this: measurement noise tiny beside the spread "
                "between the units (where the fit is limited by rounding), "
                "or few units for the path parameters.",
                RuntimeWarning,
                stacklevel=caller_stacklevel(),
            )

    def on_boundary(self, theta: npt.NDArray | None = None) -> bool:
        """Whether, at ``theta`` (the fit's by default), ``Sigma`` with its
        smallest eigenvalue set to 0, or the noise variance at 0, fits at
        least as well, to ``sqrt(eps)`` relative: the fit is on the edge of
        the parameters' range (the rule of ``population._on_boundary``)."""
        theta = self.theta if theta is None else theta
        here = self.neg_ll(theta)
        roundoff = np.sqrt(np.finfo(float).eps) * max(abs(here), 1)
        return bool(self._least_on_edge(theta) <= here + roundoff)

    def _least_on_edge(self, theta: npt.NDArray) -> float:
        """The lower negative log-likelihood of two beside ``theta`` on the
        edge of the range: ``Sigma`` with its smallest eigenvalue set to 0,
        and the noise variance 0."""
        m, L, sigma2 = self.unpack(theta)
        values, vectors = np.linalg.eigh(L @ L.T)
        root = vectors[:, 1:] * np.sqrt(np.clip(values[1:], 0.0, None))
        return min(self.neg_ll_at(m, root, sigma2), self.neg_ll_at(m, L, 0.0))

    # -- the induced failure probability ----------------------------------

    def design_at(self, t: npt.NDArray) -> npt.NDArray:
        """``x(t)``, one row a time, on the working scale."""
        with np.errstate(all="ignore"):
            return np.atleast_2d(self.path.jacobian(t, *self.mean)) @ self.T

    def z(self, theta: npt.NDArray, xt: npt.NDArray) -> npt.NDArray:
        """``s (x(t)' mu - D_f) / sqrt(x(t)' Sigma x(t))`` at each row of
        ``xt``: ``F(t) = Phi(z)``."""
        m, L, _ = self.unpack(theta)
        with np.errstate(all="ignore"):
            mean = xt @ m + (xt @ self.beta0 - self.threshold) / self.sd
            spread = np.sqrt(np.sum((xt @ L) ** 2, axis=1))
            return self.side * mean / spread

    def arctan_z_grad(
        self, theta: npt.NDArray, row: npt.NDArray
    ) -> npt.NDArray:
        """The slope of ``arctan(z)`` at one ``row`` of ``x(t)``."""
        m, L, _ = self.unpack(theta)
        v = row @ L
        spread = np.sqrt(v @ v)
        z = self.z(theta, row[None, :])[0]
        by_L = (-z / spread**2 * np.outer(row, v))[self.tril]
        by_z = np.concatenate([self.side * row / spread, by_L, [0.0]])
        return by_z / (1.0 + z * z)

    def region(self) -> LikelihoodRegion:
        p = self.p
        names = (
            [f"m{j}" for j in range(p)]
            + [f"L{a}{b}" for a, b in zip(*self.tril)]
            + ["s"]
        )
        # The scale and the slopes for the search, which it finds by itself
        # without them, at 5 to 45 times the likelihoods, and up to 2e-6
        # short of an end where the readings' noise is small.
        neg_ll, slope, top = self.to_climb()
        H, cov = _slopes_of(slope, top), None
        try:
            np.linalg.cholesky(H)
            cov = np.linalg.inv(H)
        except np.linalg.LinAlgError:
            # (on the edge of the range, where Sigma is singular)
            pass
        return LikelihoodRegion(
            neg_ll,
            top,
            names,
            [(None, None)] * len(names),
            set(),
            cov,
            neg_ll_grad=slope,
        )

    def z_se(self, xt: npt.NDArray) -> npt.NDArray:
        """The delta-method standard error of ``z`` at each row of ``xt``,
        from the inverse observed information of ``phi = (m, the
        log-Cholesky entries of L L', s)``: the gradient of ``z``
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
    if method in ("bootstrap", "bca") and fit.on_boundary():
        raise ValueError(
            f"induced_cb(method={(given or method)!r}) needs a between-unit "
            f"covariance and noise variance inside their range, but at the "
            f"maximum-likelihood fit Sigma is singular (a variance of 0 or a "
            f"correlation of +-1) or the noise variance is 0, on the edge, "
            f"where the percentile bootstrap is not consistent for a "
            f"parameter there (Andrews 2000), and the estimate gives no "
            f"sign that it is not. Use method='lr', whose region takes in "
            f"the edge."
        )
    t = np.atleast_1d(np.asarray(x, dtype=float))
    xt = fit.design_at(t)
    finite = np.all(np.isfinite(xt), axis=1)
    width = 2 if bound == "two-sided" else 1
    out = np.full((len(t), width), np.nan)
    if method in ("bootstrap", "bca"):
        out[finite] = _bootstrap(
            model,
            fit,
            t[finite],
            on,
            alpha_ci,
            bound,
            n_boot,
            random_state,
            method,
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
                with bound_as_asked(bound):
                    z = _lr(fit, xt[finite], alpha_ci, side)
            out[finite] = _ff_of(on, z)
        if on in ("sf", "R") and bound == "two-sided":
            out = out[:, ::-1]
    return out if bound == "two-sided" else out[:, 0]


#: The most steps along the region's edge, and the most rounds of climbs and
#: steps, each from the noise's best value
_STEPS = 200
_ROUNDS = 12
#: The most looks at the likelihood for one end, some 5 s of them (the most
#: seen was 46,000): where they are used up the best end so far is given, with
#: a warning
_LOOKS = 100_000
#: The climbs that come to the best end before no more are made, and how near
#: in ``arctan(z)`` two are the same. (Of 60 places tried for each of 186 ends
#: any one led elsewhere for 2 at most.)
_AGREE = 3
_SAME = 1e-10


def _lr(
    fit: InducedFit, xt: npt.NDArray, alpha_ci: float, side: str
) -> npt.NDArray:
    """The likelihood-ratio ends of ``z`` at each row of ``xt``, searched
    on ``arctan(z)``, whose range ``(-pi/2, pi/2)`` the search can reach:
    ``z`` runs to infinity (``F`` to 0 or 1) where the region takes in a
    ``Sigma`` with no spread at ``t``, and on ``z`` itself the search
    would walk without end."""
    region = fit.region()
    half = critical_value(alpha_ci, side) / 2.0
    ways = {"lower": [-1.0], "upper": [1.0]}.get(side, [-1.0, 1.0])
    rows: list[list[float]] = []
    unsettled: list[float] = []
    for row in xt:

        def psi(theta: npt.NDArray, row: npt.NDArray = row) -> float:
            return float(np.arctan(fit.z(theta, row[None, :])[0]))

        found = profile_bounds(
            region, psi, alpha_ci, side, ends=(-np.pi / 2, np.pi / 2)
        )
        rows.append(
            [
                _finished(fit, row, float(end), way, half, unsettled=unsettled)
                for end, way in zip(np.ravel(found), ways)
            ]
        )
    if unsettled:
        warn_unsettled("on the function", alpha_ci, side)
    return np.tan(np.array(rows))


def _finished(
    fit: InducedFit,
    row: npt.NDArray,
    end: float,
    way: float,
    half: float,
    start: npt.NDArray | None = None,
    unsettled: list[float] | None = None,
) -> float:
    """The ``end`` of ``arctan(z)`` that the search came to, carried on to
    where it can be raised (``way`` 1) or lowered (-1) no further within the
    region, ``half`` below the likelihood's top. ``unsettled`` is told of an
    end whose climbs were stopped for their looks.

    The search stops where a step gains little for its size, up to 4e-5 of
    ``z`` short of the end where the readings are few or their noise is small.
    From places about the fit (or from ``start``, for a test) this climbs with
    the exact slopes of both: from nothing that the search looked at, so that
    one question has one answer however the search came to its end. A point is
    taken only where its own likelihood is in the region, so that the end is
    never carried past the true one."""
    if not abs(end) < np.pi / 2:
        # (not found, or open: there is nothing to climb to)
        return end
    climbs = _Climbs(fit, row, way, half)
    best, agreed = -np.inf, 0
    with np.errstate(all="ignore"):
        for theta in climbs.places() if start is None else [start]:
            found = climbs.value(climbs.furthest(theta))
            if found > best + _SAME:
                agreed = 0
            agreed += found > best - _SAME
            best = float(np.fmax(best, found))
            if agreed == _AGREE or climbs.looks > _LOOKS:
                break
    if unsettled is not None and climbs.looks > _LOOKS:
        unsettled.append(way)
    return way * float(np.fmax(way * end, best))


class _Climbs:
    """Climbs to an end of ``arctan(z)`` at one ``row`` of ``x(t)`` within the
    region ``half`` below the likelihood's top (``_finished``)."""

    def __init__(
        self, fit: InducedFit, row: npt.NDArray, way: float, half: float
    ) -> None:
        self.fit, self.row, self.way, self.half = fit, row, way, half
        self.looks = 0
        self._value, self._slope, self.centre = fit.to_climb()
        self.top = self.neg_ll(self.centre) + half
        self.scale = _steps_of(_slopes_of(self.neg_ll_grad, self.centre))

    def _count(self) -> None:
        self.looks += 1
        if self.looks > _LOOKS:
            raise ValueError("the looks for one end are used up")

    def neg_ll(self, theta: npt.NDArray) -> float:
        self._count()
        return self._value(theta)

    def neg_ll_grad(self, theta: npt.NDArray) -> npt.NDArray:
        self._count()
        return self._slope(theta)

    def value(self, theta: npt.NDArray) -> float:
        z = self.fit.z(theta, self.row[None, :])[0]
        return self.way * float(np.arctan(z))

    def slope(self, theta: npt.NDArray) -> npt.NDArray:
        return self.way * self.fit.arctan_z_grad(theta, self.row)

    def room(self, theta: npt.NDArray) -> float:
        return min(self.top - self.neg_ll(theta), 1e300)

    def places(self) -> list[npt.NDArray]:
        """Where the climbs start, in this order: a step from the fit the way
        that the function rises, the fit, and a step to either side of the
        first along each direction."""
        fit = self.centre
        out = self.scale.T @ self.slope(fit)
        size = float(np.linalg.norm(out))
        first = fit + self.scale @ (out / size) if size > 0.0 else fit
        aside = [by * step for by in (1.0, -1.0) for step in self.scale.T]
        return [first, fit, *(first + step for step in aside)]

    def furthest(self, theta: npt.NDArray) -> npt.NDArray:
        """The end that ``theta`` leads to: climbs and steps along the edge, in
        turn with the noise's best value, on which the bounded function does
        not depend (the valley to a noise variance of 0, where the end can be,
        is too narrow for either)."""
        try:
            theta = self._inside(theta)
        except ValueError:
            return self.centre
        for _ in range(_ROUNDS):
            before = self.value(theta)
            try:
                theta = self._along_the_edge(self._climb(theta))
                quieter = _with_best_noise(
                    self.neg_ll, self.fit.fine_value, theta
                )
            except (ValueError, np.linalg.LinAlgError):
                # (a matrix of numbers past a double's range, or no looks left)
                break
            gained = self.value(theta) - before
            if quieter is None:
                break
            theta = quieter
            if not gained > 1e-13:
                break
        return theta

    def _inside(self, theta: npt.NDArray) -> npt.NDArray:
        """The furthest point of the region on the way there from the fit."""
        if self.room(theta) >= 0.0:
            return theta
        step, near, far = theta - self.centre, 0.0, 1.0
        for _ in range(60):
            mid = 0.5 * (near + far)
            if self.room(self.centre + mid * step) >= 0.0:
                near = mid
            else:
                far = mid
        return self.centre + near * step

    def _climb(self, theta: npt.NDArray) -> npt.NDArray:
        scale = self.scale
        found = minimize(
            lambda v: -self.value(theta + scale @ v),
            np.zeros(theta.size),
            jac=lambda v: -(scale.T @ self.slope(theta + scale @ v)),
            method="SLSQP",
            constraints=[
                {
                    "type": "ineq",
                    "fun": lambda v: self.room(theta + scale @ v),
                    "jac": lambda v: -(
                        scale.T @ self.neg_ll_grad(theta + scale @ v)
                    ),
                }
            ],
            options={"maxiter": 200, "ftol": 1e-15},
        ).x
        new = self._inside(theta + scale @ found)
        return new if self.value(new) > self.value(theta) else theta

    def _along_the_edge(self, theta: npt.NDArray) -> npt.NDArray:
        """Newton's steps along the edge of the region, each within the
        distance the last one showed the curvatures to hold for, and taken
        only where it gains."""
        scale, reach = self.scale, 1.0
        for _ in range(_STEPS):
            out = scale.T @ self.slope(theta)
            back = scale.T @ self.neg_ll_grad(theta)
            share = float(out @ back) / float(back @ back)
            if not np.isfinite(share):
                break

            def both(at: npt.NDArray, share: float = share) -> npt.NDArray:
                return share * self.neg_ll_grad(at) - self.slope(at)

            # (the directions along the edge, and the curvatures in them)
            along = finite_svd(back[None, :])[2][1:].T
            bend = scale.T @ _slopes_of(both, theta) @ scale
            if not np.all(np.isfinite(bend)):
                break
            values, vectors = np.linalg.eigh(along.T @ bend @ along)
            rise = vectors.T @ (along.T @ out)
            here = self.value(theta)
            while reach > 1e-9:
                step = _within(values, rise, reach)
                gain = rise @ step - 0.5 * step @ (values * step)
                if not gain > 1e-14:
                    return theta
                new = self._on_the_edge(
                    theta + scale @ (along @ (vectors @ step)),
                    -(scale @ back) / np.linalg.norm(back),
                )
                if new is not None and self.value(new) - here > 0.1 * gain:
                    theta = new
                    if self.value(new) - here > 0.7 * gain:
                        reach *= 3.0
                    break
                reach = 0.3 * min(reach, float(np.linalg.norm(step)))
            else:
                break
        return theta

    def _on_the_edge(
        self, theta: npt.NDArray, inward: npt.NDArray
    ) -> npt.NDArray | None:
        """The point of the region's edge that is ``inward`` from ``theta``
        (or outward, where it is in the region), ``None`` where none is
        near."""
        by, size = 0.0, max(1.0, abs(self.top))
        for _ in range(30):
            at = theta + by * inward
            left = self.room(at)
            fall = -float(self.neg_ll_grad(at) @ inward)
            if 0.0 <= left <= 1e-12 * size:
                return at
            move = (1e-13 * size - left) / fall
            if not (fall > 0.0 and abs(move) < 2.0):
                return None
            by += move
        return at if left >= 0.0 else None


def _within(
    values: npt.NDArray, rise: npt.NDArray, reach: float
) -> npt.NDArray:
    """The step, no longer than ``reach``, that gains most by ``rise @ step
    - step @ (values * step) / 2``: the trust-region step (Nocedal & Wright
    2006, section 4.3). Where the gain grows with the distance both ways along
    a direction that has no slope, its hard case, the step goes out along it:
    so it leaves a singular ``Sigma``, where a column of ``L`` is 0 and every
    slope along it is 0 too, if a member with that column does better."""
    size = max(float(np.abs(values).max()), 1e-300)
    lowest = int(np.argmin(values))
    least = max(-float(values[lowest]), 0.0)
    low = least + 1e-12 * size
    step = rise / (values + low)
    if np.linalg.norm(step) <= reach:
        if values[lowest] < -1e-6 * size:
            step[lowest] = 0.0
            out = np.sqrt(reach**2 - step @ step)
            step[lowest] = np.copysign(out, rise[lowest])
        return step
    high = least + float(np.linalg.norm(rise)) / reach
    for _ in range(100):
        mid = 0.5 * (low + high)
        if np.linalg.norm(rise / (values + mid)) > reach:
            low = mid
        else:
            high = mid
    return rise / (values + high)


def _with_best_noise(
    neg_ll: Callable[[npt.NDArray], float],
    fine: Callable[[npt.NDArray], float],
    theta: npt.NDArray,
) -> npt.NDArray | None:
    """``theta`` with the noise that is likeliest beside its other
    parameters, 0 among them; ``None`` where that is no likelier than its own
    by more than rounding. Only a place where ``neg_ll`` is right, beside
    ``fine``, is taken: at a noise of 0 with a ``Sigma`` that is all but
    singular it can be any number, 1e17 likelier than the fit."""

    def at(noise: float) -> npt.NDArray:
        return np.append(theta[:-1], noise)

    here = neg_ll(theta)
    reach = 3.0 * abs(theta[-1]) + 1e-12
    found = minimize_scalar(
        lambda noise: min(neg_ll(at(noise)), 1e300),
        bounds=(0.0, reach),
        method="bounded",
        options={"xatol": 1e-10 * reach},
    ).x
    places = [
        place
        for place in (at(0.0), at(float(found)))
        if abs(neg_ll(place) - fine(place)) <= 1e-6 * max(1.0, abs(here))
    ]
    if not places:
        return None
    best = min(places, key=neg_ll)
    gain = here - neg_ll(best)
    return best if gain > 1e-12 * max(1.0, abs(here)) else None


def _slopes_of(gradient: Any, theta: npt.NDArray) -> npt.NDArray:
    """The slopes of ``gradient`` at ``theta`` by central differences, made
    symmetric."""
    h = 1e-6 * np.maximum(1.0, np.abs(theta))
    H = np.column_stack(
        [
            (gradient(theta + step) - gradient(theta - step)) / (2.0 * size)
            for step, size in zip(np.diag(h), h)
        ]
    )
    return 0.5 * (H + H.T)


def _steps_of(H: npt.NDArray) -> npt.NDArray:
    """The steps, one a column, along which a function with the second
    derivatives ``H`` bends alike; one in which it is level or nearly so
    (``Sigma`` singular) is held to 30 times the shortest."""
    d = np.abs(np.diag(H))
    d = np.sqrt(np.maximum(d, 1e-12 * d.max()))
    values, vectors = np.linalg.eigh(H / np.outer(d, d))
    values = np.maximum(np.abs(values), 1e-3 * np.abs(values).max())
    return vectors / np.sqrt(values) / d[:, None]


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
            "and noise variance inside their range, but at the "
            "maximum-likelihood fit Sigma is singular (a variance of 0 or a "
            "correlation of +-1) or the noise variance is 0, on the edge, "
            "where the estimate is not asymptotically normal (Self & Liang "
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
    kind: str = "bootstrap",
) -> npt.NDArray:
    """The percentile interval of ``on`` at ``t`` over ``n_boot``
    resamples of the units, each refitted by maximum likelihood from the
    fit's own estimates; or (``kind="bca"``) Efron's BCa interval of the
    same refits, its acceleration from the jackknife over the units."""
    mu, Sigma, sigma2 = fit.estimates()
    start = (Sigma, sigma2)

    def refit(resample: Resample) -> SimpleNamespace:
        rows = [model.i == model.units[k] for k in resample.drawn]
        reason = no_maximum(
            model.path_model,
            np.asarray(model.path_param_mean, dtype=float),
            [model.x[r] for r in rows],
            [model.y[r] for r in rows],
        )
        if reason is not None:
            raise ValueError(
                f"the resample's likelihood has no maximum: {reason}"
            )
        again = InducedFit.of(model, resample.drawn, start)
        z = again.z(again.theta, again.design_at(t))
        if np.any(np.isnan(z)):
            raise ValueError("the refit's F(t) is not defined")
        # a refit short of its maximum is kept and counted (the engine's
        # "unverified")
        return SimpleNamespace(
            curve=_ff_of(on, z),
            maximum=None if again.converged else "unverified",
        )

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
    lr = "method='lr'"
    if kind == "bootstrap":
        return percentile_interval(
            fits.values, alpha_ci, bound, estimate, alternative=lr
        )
    from surpyval.univariate._refit_bounds import bca_bounds

    jack, weights = jackknife_draws(rs, lambda f: f.curve)
    return bca_bounds(
        fits.values, estimate, jack, weights, alpha_ci, bound, alternative=lr
    )
