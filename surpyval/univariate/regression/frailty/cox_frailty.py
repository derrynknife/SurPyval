"""
The shared gamma frailty model with an unspecified (Cox) baseline (#342).

The hazard of observation ``j`` in group ``g`` is

.. math::
    h(t \\mid Z_j, u_g) = u_g \\, h_0(t) \\, e^{\\beta' Z_j},

with ``h_0`` left to the data, as in a Cox model, and the frailties ``u_g``
gamma of mean 1 and variance ``theta``. For a given ``theta`` the
coefficients, the baseline and the frailties are found by EM over the
frailties (Klein 1992; Nielsen, Gill, Andersen and Sorensen 1992):

* E-step: each group's posterior mean frailty, in closed form,
  ``u_g = (D_g + 1/theta) / (A_g + 1/theta)``, with ``D_g`` its events and
  ``A_g`` the sum over its rows of ``exp(beta'Z) H_0(x)``;
* M-step: a Cox fit with offsets ``log u_g`` (``CoxPH``'s partial
  likelihood and Newton-Raphson), then the Breslow baseline with the
  frailties as weights.

Its fixed point is the maximiser of the penalised partial likelihood that
R's ``coxph(... + frailty(id, dist = "gamma"))`` maximises (Therneau,
Grambsch and Pankratz 2003), with Breslow's or Efron's ties: with Efron's,
``A_g`` is the score of the Efron partial likelihood in the group's offset,
so the fixed point is R's Efron fit too. ``theta`` maximises the profile of
R's integrated ("I-") likelihood,

.. math::
    \\ell(\\theta) = PL(\\hat\\beta, \\hat\\omega)
    + \\sum_g \\Big[\\log\\Gamma(D_g + \\nu) - \\log\\Gamma(\\nu)
    + \\nu \\log \\nu - (D_g + \\nu) \\log(D_g + \\nu)
    + \\nu \\hat\\omega_g + D_g\\Big],

``nu = 1 / theta`` and ``omega_g = log u_g``. With Breslow's ties this is
the marginal likelihood of the model with the frailties integrated out and
the baseline at its nonparametric maximum, up to a constant; at
``theta = 0`` it is the Cox partial likelihood.
"""

import functools
import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy.optimize import minimize, minimize_scalar

from surpyval._bootstrap import NO_REFITS
from surpyval.serialisation import (
    label_to_native,
    require_model_tag,
    stamp_schema,
    to_native,
)
from surpyval.univariate.regression._aliasing import dataframe_covariates
from surpyval.utils.covariates import (
    coefficient_names,
    loaded_coefficient_names,
)
from surpyval.utils.data_summary import data_summary
from surpyval.utils.dataframe import fit_from_columns
from surpyval.utils.fitter_repr import FitterRepr
from surpyval.utils.no_bayes import NO_FINITE_BASELINE, refuses_fit_bayes
from surpyval.utils.no_maximum import (
    PASSED_CHECKS,
    combined_maximum,
    estimates_only_active,
    maximum_entry,
    reached,
    restored_gap,
    restored_maximum,
    warn_no_maximum,
    warn_unverified,
)
from surpyval.utils.shapes import numeric_array
from surpyval.utils.surpyval_data import accepts_surpyval_data
from surpyval.utils.units import takes_unit
from surpyval.utils.validation import check_option
from surpyval.utils.warnings import caller_stacklevel, collecting_warnings
from surpyval.utils.ways_out import names_its_missing_bounds

from .._aliasing import expand, fit_columns
from .._fit_skeleton import covariate_center
from .._prediction import step_quantiles, unique_rows
from ..proportional_hazards.cox_likelihood import (
    BaselineTimes,
    CoxInformation,
    _CoxRiskSets,
    baseline_at_origin,
    log_baseline_sums,
    newton_raphson,
    sums_directly,
)
from ..proportional_hazards.cox_ph import CoxPH
from ..proportional_hazards.cox_separation import LEAVE_OUT, refused_as
from ..regression_data import (
    restore_covariate_meta,
    serialise_covariate_meta,
)
from ..semi_parametric_regression_model import (
    SemiParametricRegressionModel,
    hazard_steps,
)
from ._cox_curve_bounds import CoxFrailtyCurvesMixin
from ._variance_proof import Ceiling
from .families import LAPLACE_FAMILIES, check_family
from .frailty_fitter import (
    FLAT,
    _log_rising_ratio,
    grouped_data,
    warn_large_variance,
)
from .frailty_model import _SharedFrailty

_TIE_METHODS = ("efron", "breslow")
# The end of the refusal of a baseline at Z = 0 that cannot be
# represented, as CoxPH's.
_ORIGIN_HINT = (
    "Fit with center=True to keep the baseline at the covariate means, or, "
    "where a coefficient runs off, remove or coarsen the covariate that "
    "separates the events."
)
# The ways out of data on which a covariate separates the events, which no
# frailty changes.
COX_FRAILTY_WAYS = (
    f"{LEAVE_OUT}; or keep it with CoxPH.fit(..., firth=True) or "
    "CoxPH.fit(..., penalizer=0.1), which have no frailty, or with "
    "WeibullFrailty.fit(..., penalizer=0.1), which has one."
)
AT_ANY_FRAILTY = "the partial likelihood, whatever the frailties,"
# The search for theta, on its log: between 1e-6 (no detectable frailty;
# the profile is then flat to rounding) and 100.
_LOG_THETA_BOUNDS = (np.log(1e-6), np.log(100.0))
# Where the profile still rises at the end of that, how much further it is
# searched: the gamma frailty's best variance is always finite.
_LOG_THETA_FURTHEST = np.log(1e8)
# The variances at which a proof that no frailty is best may solve the model
# in a fit: one or two do on most data.
_SOLVES_IN_A_FIT = 40
_SOLVES_IN_A_LONG_FIT = 8
_EM_TOL = 1e-12
_EM_MAX_ITER = 10000
# Newton on the penalised partial likelihood, EM's fixed point: its steps,
# and the step-halvings of each.
_NEWTON_MAX_ITER = 50
_NEWTON_MAX_HALVINGS = 30
# Newton stops at a step of this size (rounding), or once it has taken a
# full step of _NEWTON_LAST_STEP: the error left is then about its square.
_NEWTON_STEP_TOL = 1e-14
_NEWTON_LAST_STEP = 1e-8
# The coefficient of the offset, the last column of the covariates
_ONE = np.ones(1)
# The step, in log theta, of the profile's second difference that gives
# theta's standard error.
_CURVATURE_STEP = 0.02


def _conjugate_gradients(
    apply: Callable,
    b: npt.NDArray,
    diag: npt.NDArray,
    rtol: float = 1e-13,
    max_iter: int = 5000,
) -> "npt.NDArray | None":
    """The solution ``x`` of ``A x = b`` for a symmetric positive definite
    ``A`` given by its product ``apply(y)`` with a matrix of columns
    ``y``, one column of ``b`` at a time (all together), by conjugate
    gradients preconditioned by ``diag``. ``None`` unless every column's
    residual (recomputed from ``x`` at the end) is within ``100 rtol`` of
    its ``b``."""
    diag = diag[:, None]
    # (ufuncs and not ``np.sum`` and ``np.linalg.norm``, which are the same
    # sums: on a few groups their own work was most of the time)
    total = np.add.reduce

    def norm(v: npt.NDArray) -> npt.NDArray:
        return np.sqrt(total(v * v))

    x = b / diag
    r = b - apply(x)
    z = r / diag
    p = z.copy()
    rz = total(r * z)
    size = norm(b)
    for _ in range(max_iter):
        active = norm(r) > rtol * size
        on = np.count_nonzero(active)
        if not on:
            break
        Ap = apply(p)
        pAp = total(p * Ap)
        if on == active.size:
            alpha = rz / pAp
        else:
            alpha = np.where(active, rz / np.where(active, pAp, 1.0), 0.0)
        x = x + alpha * p
        r = r - alpha * Ap
        z = r / diag
        rz_new = total(r * z)
        if on == active.size:
            step = rz_new / rz
        else:
            step = np.where(active, rz_new / np.where(active, rz, 1.0), 0.0)
        p = z + step * p
        rz = rz_new
    residual = norm(b - apply(x))
    if not np.all(residual <= 100 * rtol * size):
        return None
    return x


def _group_sums(
    group: npt.NDArray, values: npt.NDArray, n_groups: int
) -> npt.NDArray:
    """The sums of the rows of ``values`` (``n x k``) by ``group``, a
    ``n_groups x k`` array: one ``bincount`` over every (group, column)
    pair, which adds each sum's terms in the rows' order, as a
    ``bincount`` per column does."""
    k = values.shape[1]
    index = (group[:, None] * k + np.arange(k)).ravel()
    return np.bincount(
        index, weights=values.ravel(), minlength=n_groups * k
    ).reshape(n_groups, k)


class _CoxFrailtyEM:
    """The EM fit of the gamma-frailty Cox model to one data set.

    ``Z`` are the covariates centred on their means, ``w`` the counts and
    ``inv`` each row's group. Solved states (``beta``, ``log u``) are kept
    by ``theta`` to warm-start the next one.
    """

    def __init__(
        self,
        x: npt.NDArray,
        Z: npt.NDArray,
        c: npt.NDArray,
        w: npt.NDArray,
        inv: npt.NDArray,
        n_groups: int,
        tie_method: str,
    ) -> None:
        self.x, self.Z, self.c, self.w, self.inv = x, Z, c, w, inv
        self.G = n_groups
        self.p = Z.shape[1]
        self.tie_method = tie_method
        self.tl = np.full(x.shape[0], -np.inf)
        self.D = np.bincount(inv, weights=w * (c == 0), minlength=n_groups)
        self.generator = CoxPH._resolve_func_generator(tie_method)
        self.solved: dict[float, tuple[npt.NDArray, npt.NDArray]] = {}
        # The coefficients of the Cox fit without frailty, set by the
        # fitter: where EM starts.
        self.cox_beta = np.zeros(self.p)
        self.not_converged = 0
        self.max_iter = _EM_MAX_ITER
        # Whether EM is started from Newton's solution (see ``newton``);
        # off where the partial likelihood has no finite maximum.
        self.use_newton = True
        # A fixed offset in every row's linear predictor: a coefficient
        # held at a value, for its profile likelihood (#1726)
        self.fixed = np.zeros(x.shape[0])
        self._last: tuple | None = None

    # What the partial likelihood and the baseline work out of the rows'
    # times, once: every solve asks for them hundreds of times with other
    # covariates (the offsets).

    @functools.cached_property
    def sets(self) -> _CoxRiskSets:
        """The rows' risk sets, whatever the covariates."""
        return _CoxRiskSets(self.x, self.Z[:, :0], self.c, self.w, self.tl)

    @functools.cached_property
    def times(self) -> BaselineTimes:
        """The rows' places on the baseline's times."""
        return BaselineTimes(self.x, self.c, self.w, self.tl)

    def let_go(self) -> None:
        """Forget what is worked out again when asked for: a model keeps
        its fit's engine, for the profile likelihood of ``theta``."""
        self._last = None
        for name in ("sets", "times"):
            self.__dict__.pop(name, None)

    def _lin(self, beta: npt.NDArray) -> npt.NDArray:
        """Each row's linear predictor ``beta'Z`` and the fixed offset."""
        return self.Z @ beta + self.fixed

    # -- the M-step: CoxPH with offsets -----------------------------------

    def partial_likelihood(
        self, offset: npt.NDArray
    ) -> tuple[Callable, Callable]:
        """CoxPH's partial likelihood in ``beta`` with the offset as a
        last covariate whose coefficient is held at 1: its negative, and
        its score and information in ``beta``. The last one is kept to
        the end of a solve, which asks again at the same offset."""
        offset = offset + self.fixed
        last = self._last
        if last is None or not np.array_equal(last[0], offset):
            last = self._last = (offset, self._partial_likelihood(offset))
        return last[1]

    def _partial_likelihood(
        self, offset: npt.NDArray
    ) -> tuple[Callable, Callable]:
        neg_ll, jac_hess = self.generator(
            self.x,
            np.column_stack([self.Z, offset]),
            self.c,
            self.w,
            self.tl,
            self.sets,
        )
        p = self.p

        def f(beta: npt.NDArray) -> float:
            return float(neg_ll(np.concatenate((beta, _ONE))))

        def jac(beta: npt.NDArray) -> tuple:
            score, info = jac_hess(np.concatenate((beta, _ONE)))
            return np.atleast_1d(score)[:p], np.atleast_2d(info)[:p, :p]

        return f, jac

    def m_step(
        self, beta: npt.NDArray, offset: npt.NDArray
    ) -> tuple[npt.NDArray, float]:
        """The coefficients maximising the partial likelihood with the
        offset, from ``beta``, and the negative partial log-likelihood."""
        f, jac = self.partial_likelihood(offset)
        if self.p == 0:
            return beta, f(beta)
        with np.errstate(all="ignore"):
            score, info = jac(beta)
            res = newton_raphson(f, jac, beta, 1e-12, score, info)
            if res is None:
                # As CoxPH falls back where Newton-Raphson gives up (a
                # likelihood with no finite maximum, #392).
                res = minimize(f, beta, method="BFGS")
        return np.asarray(res.x, dtype=float), float(res.fun)

    # -- the E-step ---------------------------------------------------------

    def baseline(
        self, beta: npt.NDArray, offset: npt.NDArray
    ) -> tuple[npt.NDArray, npt.NDArray, npt.NDArray, npt.NDArray]:
        """CoxPH's baseline (Breslow, or Efron's increments) with the
        frailties as weights: ``(times, risk sums, deaths, increments)``
        at ``Z = center`` and ``u = 1``."""
        return CoxPH.baseline(
            np.concatenate((beta, _ONE)),
            self.x,
            self.c,
            self.w,
            np.column_stack([self.Z, offset + self.fixed]),
            self.tl,
            self.tie_method,
            self.times,
        )

    def group_hazard(
        self, beta: npt.NDArray, offset: npt.NDArray
    ) -> npt.NDArray:
        """Each group's ``A_g``: the sum over its rows of ``w exp(beta'Z)``
        times the row's cumulative baseline hazard, in the form whose
        frailty-weighted total is the partial likelihood's expected count
        (its score in the group's offset is ``D_g - u_g A_g``). For
        Breslow's ties that is the Breslow cumulative hazard at the row's
        time. With Efron's, a row that dies at a tied time ``t`` (``m``
        deaths, risk sum ``r``, deaths' sum ``r_D``) is at risk for the
        fractions ``1 - l/m`` of the ``m`` steps, ``sum_l (1 - l/m) / (r -
        (l/m) r_D)``, where every other row at risk gets the full increment
        ``sum_l 1 / (r - (l/m) r_D)``.

        Where ``beta'Z`` or ``beta'Z + offset`` is beyond the baseline's
        direct range (a coefficient running off), the sums are taken in
        logs (:meth:`_log_group_hazard`); elsewhere they are formed
        directly, as here."""
        with np.errstate(over="ignore", invalid="ignore"):
            lin = self._lin(beta)
        if not (sums_directly(lin) and sums_directly(lin + offset)):
            return self._log_group_hazard(lin, offset)
        _, r, _, h0 = self.baseline(beta, offset)
        times = self.times
        k = times.exit
        H = np.cumsum(h0)[k]
        if self.tie_method == "efron" and times.tied:
            risk_w = self.w * np.exp(lin + offset)
            r_D = times.sum(times.died, risk_w[times.event])
            own = h0.copy()
            for at, sums in times.efron(r, r_D, own=True):
                own[at] = sums
            H = np.where(times.event, H - h0[k] + own[k], H)
        weight = self.w * np.exp(lin) * H
        return np.bincount(self.inv, weights=weight, minlength=self.G)

    def _log_group_hazard(
        self, lin: npt.NDArray, offset: npt.NDArray
    ) -> npt.NDArray:
        # :meth:`group_hazard` in logs: ``w exp(beta'Z)`` overflowed at a
        # run-off beta, and the increments ``d / r`` underflowed to 0, so
        # a row's term was nan (#777). Each row's term is exp(log w +
        # beta'Z + log H), with the risk sums from log_baseline_sums and
        # the cumulative hazard summed in logs. The term is the row's
        # expected count over its frailty, at most the deaths over u_g, so
        # it is representable wherever A_g is.
        times = self.times
        k, event, d = times.exit, times.event, times.d
        log_r, log_rD = log_baseline_sums(
            self.x, self.c, self.w, lin + offset, self.tl, times.x
        )
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            log_h0 = np.where(d > 0, np.log(d) - log_r, -np.inf)
            log_own = log_h0.copy()
            if self.tie_method == "efron":
                share, ones = np.exp(log_rD - log_r), np.ones(d.size)
                for at, sums in times.efron(ones, share):
                    log_h0[at] = np.log(sums) - log_r[at]
                for at, sums in times.efron(ones, share, own=True):
                    log_own[at] = np.log(sums) - log_r[at]
            log_H = np.logaddexp.accumulate(log_h0)
            log_H_row = log_H[k]
            if self.tie_method == "efron":
                # (an event row is at risk for its own Efron fractions)
                before = np.r_[-np.inf, log_H[:-1]][k]
                log_H_row = np.where(
                    event, np.logaddexp(before, log_own[k]), log_H_row
                )
            weight = np.exp(np.log(self.w) + lin + log_H_row)
        return np.bincount(self.inv, weights=weight, minlength=self.G)

    # -- EM at a given theta ----------------------------------------------

    def start(self, theta: float) -> tuple[npt.NDArray, npt.NDArray]:
        """The solved state nearest ``theta`` (in its log), or no frailty
        and the coefficients of the Cox fit."""
        if not self.solved:
            return self.cox_beta, np.zeros(self.G)
        nearest = min(self.solved, key=lambda t: abs(np.log(t / theta)))
        return self.solved[nearest]

    def update(
        self, theta: float, log_u: npt.NDArray, beta: npt.NDArray
    ) -> tuple[npt.NDArray, npt.NDArray]:
        """One EM step from the log-frailties ``log_u``: the M-step (from
        ``beta``), then the E-step, ``log((D + nu) / (A + nu))``, written
        to stay accurate as ``theta -> 0``, where both sides tend to
        ``nu``. Returns the new log-frailties and the coefficients."""
        beta, _ = self.m_step(beta, log_u[self.inv])
        A = self.group_hazard(beta, log_u[self.inv])
        return np.log1p(self.D * theta) - np.log1p(A * theta), beta

    # -- Newton on the penalised partial likelihood ------------------------

    def penalised(
        self, theta: float, beta: npt.NDArray, log_u: npt.NDArray
    ) -> float:
        """The penalised partial log-likelihood, ``PL(beta, omega) +
        sum_g nu (omega_g - exp(omega_g))`` with ``omega = log u``: EM's
        fixed point is its maximum."""
        f, _ = self.partial_likelihood(log_u[self.inv])
        nu = 1.0 / theta
        return -f(beta) + nu * float(np.sum(log_u - np.exp(log_u)))

    def newton(
        self, theta: float, beta: npt.NDArray, log_u: npt.NDArray
    ) -> "tuple[npt.NDArray, npt.NDArray] | None":
        """The maximum of the penalised partial likelihood in the
        coefficients and the log-frailties, by Newton's method from
        ``(beta, log_u)``, or ``None`` where it does not get there.

        The penalised partial likelihood is concave (the partial
        likelihood is, in its linear predictor, and so is the gamma
        penalty), and its maximum is EM's fixed point: its gradient in
        ``omega_g`` is ``D_g - u_g A_g + nu (1 - u_g)``, zero where the
        E-step leaves ``u_g`` unchanged, and its gradient in ``beta`` is
        zero where the M-step does. Its information is that of
        :meth:`beta_covariance`: the coefficient block ``A`` (CoxPH's),
        the cross block ``B'`` and the frailty block ``C`` (from
        :class:`CoxInformation`, with ``exp(omega_g) / theta`` on its
        diagonal). Each step solves ``C^{-1} [B', g_omega]`` by conjugate
        gradients and the coefficients by the Schur complement, as the
        covariance does, then halves until the penalised likelihood rises.

        Where EM needs hundreds of steps (each a Cox fit, its baseline and
        the groups' hazards), Newton needs a handful."""
        nu = 1.0 / theta
        p, G = self.p, self.G
        # (the rows kept in the operator's time order)
        inv_t = self.inv[self.sets.order]
        beta = np.asarray(beta, dtype=float)
        log_u = np.asarray(log_u, dtype=float)
        with np.errstate(all="ignore"):
            value = self.penalised(theta, beta, log_u)
            if not np.isfinite(value):
                return None
            for _ in range(_NEWTON_MAX_ITER):
                offset = log_u[self.inv]
                u = np.exp(log_u)
                A_g = self.group_hazard(beta, offset)
                g_omega = self.D - u * A_g + nu * (1.0 - u)
                info = CoxInformation(
                    self.x,
                    self.c,
                    self.w,
                    self._lin(beta) + offset,
                    self.tie_method,
                    sets=self.sets,
                )
                penalty = u * nu
                diag = (
                    np.bincount(self.inv, weights=info.q, minlength=G)
                    + penalty
                )

                def C(y: npt.NDArray) -> npt.NDArray:
                    My = info.apply_sorted(y[inv_t])
                    out = _group_sums(inv_t, My, G)
                    return out + penalty[:, None] * y

                if p:
                    _, jac = self.partial_likelihood(offset)
                    score, A = jac(beta)
                    g_beta = -np.atleast_1d(score)
                    A = np.atleast_2d(A)
                    MZ = info.apply_sorted(self.Z[info.order])
                    Bt = _group_sums(inv_t, MZ, G)
                    X = _conjugate_gradients(
                        C, np.column_stack([Bt, g_omega]), diag
                    )
                    if X is None:
                        return None
                    schur = A - Bt.T @ X[:, :p]
                    try:
                        d_beta = np.linalg.solve(
                            (schur + schur.T) / 2, g_beta - Bt.T @ X[:, p]
                        )
                    except np.linalg.LinAlgError:
                        return None
                    d_omega = X[:, p] - X[:, :p] @ d_beta
                else:
                    X = _conjugate_gradients(C, g_omega[:, None], diag)
                    if X is None:
                        return None
                    d_beta = np.zeros(0)
                    d_omega = X[:, 0]
                if not (
                    np.all(np.isfinite(d_beta))
                    and np.all(np.isfinite(d_omega))
                ):
                    return None
                size = max(
                    float(np.max(np.abs(d_beta), initial=0.0)),
                    float(np.max(np.abs(d_omega), initial=0.0)),
                )
                if size <= _NEWTON_STEP_TOL:
                    return beta, log_u
                t = 1.0
                for _ in range(_NEWTON_MAX_HALVINGS):
                    new_beta = beta + t * d_beta
                    new_log_u = log_u + t * d_omega
                    new = self.penalised(theta, new_beta, new_log_u)
                    if np.isfinite(new) and new >= value - 1e-15 * abs(value):
                        break
                    t /= 2
                else:
                    return None
                beta, log_u, value = new_beta, new_log_u, new
                if t == 1.0 and size <= _NEWTON_LAST_STEP:
                    # Newton converges quadratically: after a full step
                    # this small, the next would be at rounding.
                    return beta, log_u
        return None

    def em(
        self, theta: float, tol: float = _EM_TOL
    ) -> tuple[npt.NDArray, npt.NDArray, float]:
        """``(beta, log u, negative partial log-likelihood)`` at the EM
        fixed point for ``theta``: where one EM step changes no
        log-frailty by more than ``tol``.

        EM converges linearly, slowly where the frailties carry much of the
        information (a large ``theta``, few events per group), so its steps
        are extrapolated by SQUAREM (Varadhan and Roland 2008, scheme S3):
        from two steps ``r = F(v) - v`` and ``s = F(F(v)) - 2 F(v) + v``,
        the point ``v - 2 a r + a^2 s`` with ``a = -max(1, |r| / |s|)``,
        then one more EM step. An extrapolation that is not finite, or
        whose step is longer than ``r``, is replaced by the two plain
        steps. The fixed point is EM's.

        EM starts from Newton's solution (:meth:`newton`) where there is
        one, and its stopping rule is then usually met at the first step:
        the answer is EM's, with its own test of convergence."""
        beta, log_u = self.start(theta)
        if self.use_newton:
            solved = self.newton(theta, beta, log_u)
            if solved is not None:
                beta, log_u = solved
        converged = False
        for _ in range(self.max_iter):
            u1, beta = self.update(theta, log_u, beta)
            r = u1 - log_u
            if float(np.max(np.abs(r))) < tol:
                log_u = u1
                converged = True
                break
            u2, beta2 = self.update(theta, u1, beta)
            s = (u2 - u1) - r
            size_r = float(np.linalg.norm(r))
            size_s = float(np.linalg.norm(s))
            jump = None
            if size_s > 0:
                a = -max(1.0, size_r / size_s)
                jump = log_u - 2.0 * a * r + a**2 * s
            log_u, beta = u2, beta2
            if jump is not None and np.all(np.isfinite(jump)):
                u3, beta3 = self.update(theta, jump, beta2)
                if np.all(np.isfinite(u3)) and (
                    np.linalg.norm(u3 - jump) <= size_r
                ):
                    log_u, beta = u3, beta3
        if not converged:
            self.not_converged += 1
        beta, neg_pl = self.m_step(beta, log_u[self.inv])
        self._last = None
        self.solved[float(theta)] = (beta, log_u)
        return beta, log_u, neg_pl

    def i_loglik(
        self, theta: float, log_u: npt.NDArray, neg_pl: float
    ) -> float:
        """R's integrated log-likelihood at ``theta`` and the frailties
        ``log u`` of its EM fixed point (see the module docstring), each
        group's term written to stay accurate as ``theta -> 0``:
        ``log_rising(D, theta) - (D + nu) log1p(D theta) + nu log u + D``,
        whose sum over the groups then tends to 0."""
        D = self.D
        nu = 1.0 / theta
        term = (
            _log_rising_ratio(D, theta)
            - D * np.log1p(D * theta)
            - nu * (np.log1p(D * theta) - log_u)
            + D
        )
        return -neg_pl + float(np.sum(term))

    def profile(self, log_theta: float) -> float:
        """The negative integrated log-likelihood at ``exp(log_theta)``."""
        theta = float(np.exp(log_theta))
        _, log_u, neg_pl = self.em(theta)
        return -self.i_loglik(theta, log_u, neg_pl)

    # -- inference ----------------------------------------------------------

    def beta_covariance(
        self, theta: float, beta: npt.NDArray, log_u: npt.NDArray
    ) -> "npt.NDArray | None":
        """The coefficients' covariance at fixed ``theta``: the inverse of
        the penalised partial likelihood's information in the coefficients
        and the log-frailties, its coefficient block (R's ``se(coef)`` with
        ``sparse = FALSE``). The partial likelihood's information is
        CoxPH's, with one indicator column per group; the gamma penalty
        adds ``exp(omega_g) / theta`` to the frailties' diagonal."""
        if self.p == 0:
            return np.zeros((0, 0))
        with np.errstate(all="ignore"):
            cov = self._schur_covariance(theta, beta, log_u)
        if cov is None:
            return self._dense_beta_covariance(theta, beta, log_u)
        return cov if np.all(np.isfinite(cov)) else None

    def _schur_covariance(
        self, theta: float, beta: npt.NDArray, log_u: npt.NDArray
    ) -> "npt.NDArray | None":
        """:meth:`beta_covariance` from the blocks of the information
        (#551). With ``A``, ``B`` and ``C`` its coefficient, cross and
        (penalised) frailty blocks, the coefficients' block of the inverse
        is the inverse of the Schur complement ``A - B C^{-1} B'``. ``A``
        is the partial likelihood's information in ``beta`` with the
        log-frailties as offsets; ``B`` and products with ``C`` come from
        :class:`CoxInformation`, whose operator gives the information of
        the group indicators without forming them; and ``C^{-1} B'`` is
        solved by conjugate gradients (``C`` is positive definite), with
        the diagonal of ``C``'s first term as preconditioner. That is
        ``O(n p)`` work per iteration where forming and inverting the full
        information was ``O(n G^2 + G^3)``. ``None`` if the iteration does
        not reach a residual of ``1e-13`` of ``B'`` (the caller then forms
        the full information)."""
        offset = log_u[self.inv]
        info = CoxInformation(
            self.x,
            self.c,
            self.w,
            self._lin(beta) + offset,
            self.tie_method,
            sets=self.sets,
        )
        _, jac = self.partial_likelihood(offset)
        A = np.atleast_2d(jac(beta)[1])
        MZ = info.apply(self.Z)
        # B' = E' M Z, with E the group indicators: a sum by group
        Bt = _group_sums(self.inv, MZ, self.G)
        penalty = np.exp(log_u) / theta
        diag = np.bincount(self.inv, weights=info.q, minlength=self.G)
        diag = diag + penalty

        def C(y: npt.NDArray) -> npt.NDArray:
            # (E' M E + diag(penalty)) y, column by column
            My = info.apply(y[self.inv])
            out = _group_sums(self.inv, My, self.G)
            return out + penalty[:, None] * y

        X = _conjugate_gradients(C, Bt, diag)
        if X is None:
            return None
        schur = A - Bt.T @ X
        schur = (schur + schur.T) / 2
        try:
            return np.linalg.inv(schur)
        except np.linalg.LinAlgError:
            return None

    def _dense_beta_covariance(
        self, theta: float, beta: npt.NDArray, log_u: npt.NDArray
    ) -> "npt.NDArray | None":
        # The full information, with one indicator column per group, and
        # its inverse: O(n G^2 + G^3), kept for where conjugate gradients
        # do not converge.
        indicators = np.zeros((self.x.shape[0], self.G))
        indicators[np.arange(self.x.shape[0]), self.inv] = 1.0
        _, jac_hess = self.generator(
            self.x,
            np.column_stack([self.Z, indicators, self.fixed]),
            self.c,
            self.w,
            self.tl,
        )
        with np.errstate(all="ignore"):
            info = np.array(jac_hess(np.r_[beta, log_u, 1.0])[1], dtype=float)[
                : self.p + self.G, : self.p + self.G
            ]
        idx = np.arange(self.p, self.p + self.G)
        info[idx, idx] += np.exp(log_u) / theta
        try:
            cov = np.linalg.inv(info)[: self.p, : self.p]
        except np.linalg.LinAlgError:
            return None
        return cov if np.all(np.isfinite(cov)) else None

    def theta_variance(self, theta: float) -> float:
        """The variance of ``theta`` from the curvature of the profile
        integrated log-likelihood in ``log theta`` (a second difference),
        by the delta method: ``theta^2 / -d2l/d(log theta)^2``."""
        h = _CURVATURE_STEP
        mid = self.profile(np.log(theta))
        up = self.profile(np.log(theta) + h)
        down = self.profile(np.log(theta) - h)
        curvature = (up - 2.0 * mid + down) / h**2
        if not curvature > 0:
            return float("nan")
        return float(theta**2 / curvature)


def _best_variance(
    em: _CoxFrailtyEM, no_frailty: float, search: bool
) -> "tuple[float, Ceiling, bool]":
    """The variance with the highest integrated likelihood, what is proven
    of it, and whether it is the end of the search. ``no_frailty`` is the
    log-likelihood at 0.

    The profile can have two peaks, one of them at 0 (no frailty). So what
    the search along ``log theta`` finds is compared with 0, and 0 with
    every variance (``_cox_variance_proof``, which takes one solve or two on
    most data): the higher is the answer. ``search`` is off where the
    coefficients run off, and nothing is asked but where the search
    stopped."""

    def between(low: float, high: float) -> Any:
        return minimize_scalar(
            em.profile,
            bounds=(low, high),
            method="bounded",
            options={"xatol": 1e-7},
        )

    low, high = _LOG_THETA_BOUNDS
    res = between(low, high)
    if search and high - res.x < 1e-3:
        # A best variance there is, always, and it is further out
        high = _LOG_THETA_FURTHEST
        res = between(res.x - 1.0, high)
    theta = float(np.exp(res.x))
    proof = Ceiling(None)
    if not search:
        none = res.x - low < 1e-3 and -res.fun <= no_frailty + 1e-9
        return (0.0 if none else theta), proof, high - res.x < 1e-3
    if -res.fun > no_frailty + 1e-9:
        return theta, proof, high - res.x < 1e-3
    # No detectable frailty: the profile is highest at its boundary, theta =
    # 0, where the model is the Cox model (R reports a theta of 5e-9 there).
    if not estimates_only_active():
        # (which imports this module)
        from ._cox_variance_proof import cox_ceiling

        most = _SOLVES_IN_A_FIT if len(em.x) <= 500 else _SOLVES_IN_A_LONG_FIT
        with np.errstate(all="ignore"):
            proof = cox_ceiling(em, 0.0, no_frailty, most)
    if proof.better is not None:
        # Not so: there is a higher peak near a variance met on the way
        near = float(np.log(proof.better[0]))
        res = between(near - 2.0, near + 2.0)
        if -res.fun > no_frailty:
            return float(np.exp(res.x)), Ceiling(None), False
    return 0.0, proof, False


@refuses_fit_bayes(
    "CoxFrailty",
    NO_FINITE_BASELINE,
    "Use WeibullFrailty.fit_bayes (or Frailty(dist, "
    "family=...).fit_bayes), the same shared frailty on a "
    "parametric baseline.",
)
class CoxFrailtyFitter(FitterRepr):
    """
    The shared gamma frailty model with a Cox (unspecified) baseline: the
    semi-parametric counterpart of :func:`~surpyval.Frailty`, as ``CoxPH``
    is of ``WeibullPH``.

    .. math::
        h(t \\mid Z, u) = u \\, h_0(t) \\, e^{\\beta' Z},

    with the frailty ``u`` shared by every observation of a group, gamma of
    mean 1 and variance ``theta``, and ``h_0`` left to the data. Fitted by
    EM over the frailties with ``theta`` maximising the profile likelihood,
    which gives R's ``coxph(Surv(time, status) ~ ... + frailty(id, dist =
    "gamma"))`` (see :meth:`fit`). ``CoxFrailty`` is an instance.
    """

    #: The ``repr`` (#614)
    fitter_kind = "semi-parametric shared frailty fitter"

    def _repr_name(self) -> str:
        return "CoxFrailty"

    @dataframe_covariates
    @takes_unit
    @accepts_surpyval_data
    def fit(
        self,
        x: Any,
        Z: Any = None,
        c: Any = None,
        n: Any = None,
        groups: Any = None,
        tie_method: str = "efron",
        theta: "float | None" = None,
        center: bool = False,
        family: str = "gamma",
    ) -> "CoxFrailtyModel":
        """
        Fit the shared frailty Cox model (gamma, or log-normal with
        ``family="lognormal"``).

        For a given frailty variance ``theta`` the coefficients, the
        baseline and each group's frailty come from EM: the E-step is each
        group's posterior mean frailty (closed form for the gamma), the
        M-step a ``CoxPH`` fit with the log-frailties as offsets and the
        frailty-weighted Breslow baseline (Klein 1992; Nielsen et al.
        1992). ``theta`` maximises the profile of the integrated
        likelihood (R's "I-likelihood"). The fit is that of R's
        ``coxph(Surv(time, status) ~ Z + frailty(groups, dist = "gamma"),
        ties = tie_method)``, whose penalised partial likelihood at a given
        ``theta`` has the EM fit as its maximum (Therneau, Grambsch and
        Pankratz 2003).

        Parameters
        ----------
        x : array_like
            The observed times.
        Z : array_like, optional
            Covariates, one row per observation. Omit for frailty alone.
            Rows with a missing or infinite covariate are dropped, with a
            warning; a column the partial likelihood cannot determine (a
            constant, or a combination of the others) is aliased as in
            ``CoxPH``: its coefficient is ``nan``, with a warning.
        c : array_like, optional
            Censoring flags: ``0`` event, ``1`` right-censored (the only
            two supported). Defaults to all events.
        n : array_like, optional
            Counts of each row. Defaults to 1.
        groups : array_like
            The group (cluster) of each row; at least two. Rows with a
            missing label are dropped, with a warning.
        tie_method : str, optional
            ``"efron"`` (the default, as for every Cox fit) or
            ``"breslow"``: the partial likelihood of the M-step and the
            baseline's increments, as in ``CoxPH``.
        theta : float, optional
            A fixed frailty variance (R's ``frailty(..., theta = )``), in
            place of its maximum likelihood estimate; it then has no
            standard error. ``0`` is the Cox model.
        center : bool, optional
            ``False`` (the default) reports the baseline at ``Z = 0``, as
            ``CoxPH`` does. ``True`` keeps it at the (count-weighted)
            covariate means, stored as ``model.center``, and predicts with
            ``exp(beta'(Z - center))`` (as R's ``coxph``): the same model,
            and the way to fit one whose ``beta'Z`` at ``Z = 0`` is beyond
            what ``exp`` can represent (a coefficient running off on
            covariates far from 0), which is refused at ``Z = 0`` (#794).
            The coefficients, ``theta`` and the frailties are the same
            either way.
        family : str, optional
            ``"gamma"`` (the default; the fit described above) or
            ``"lognormal"``: ``u = exp(w)`` with ``w ~ N(0, theta)``, a
            random intercept on the log-hazard, fitted as R's ``coxme(...
            + (1 | groups))`` (maximum likelihood: the coefficients and
            each group's ``w`` maximise the penalised partial likelihood,
            and ``theta`` its Laplace approximation to the integrated
            partial likelihood; see :class:`CoxMixedEffectsFitter`, which
            fits several terms and random slopes). ``frailties`` are then
            ``exp`` of each group's predicted ``w`` (its posterior mode),
            and ``log_likelihood`` the Laplace-approximated integrated
            partial likelihood. ``"inverse_gaussian"`` (mean 1, variance
            ``theta``) or ``"positive_stable"`` (index ``1 - theta``;
            ``theta`` is Kendall's tau, and the frailty has no mean):
            EM on the full likelihood with the baseline's jumps as
            parameters (Breslow's ties: ``tie_method="efron"`` is refused
            where event times are tied), ``theta`` maximising its profile;
            ``log_likelihood`` is that marginal likelihood, and the
            standard errors are from its observed information with the
            jumps profiled out. See the frailty families section of the
            shared frailty documentation.

        Returns
        -------
        CoxFrailtyModel
            The coefficients ``beta``, the frailty variance ``theta``, each
            group's posterior frailty and the baseline at ``Z = 0`` (or at
            ``center``).

        Examples
        --------
        The kidney catheter data: two infection times for each of 38
        patients, with the patient's age and sex.

        >>> import numpy as np
        >>> from surpyval import CoxFrailty
        >>> from surpyval.datasets import load_kidney
        >>> df = load_kidney()
        >>> Z = np.column_stack([df["age"], df["sex"] == 2])
        >>> model = CoxFrailty.fit(
        ...     df["time"], Z=Z, c=1 - df["status"], groups=df["id"]
        ... )
        >>> model.beta.round(4), round(model.theta, 4)
        (array([ 0.0052, -1.5832]), 0.4078)

        The log-normal frailty (R's ``coxme(Surv(time, status) ~ age +
        sex + (1 | id))``):

        >>> lognormal = CoxFrailty.fit(
        ...     df["time"], Z=Z, c=1 - df["status"], groups=df["id"],
        ...     family="lognormal",
        ... )
        >>> lognormal.beta.round(4), round(lognormal.theta, 4)
        (array([ 0.0043, -1.3556]), 0.4574)
        """
        check_option(
            "tie_method",
            tie_method,
            _TIE_METHODS,
            "The frailty fit has no exact or Kalbfleisch-Prentice "
            "likelihood.",
        )
        family = check_family(family)
        if theta is not None and not (np.isfinite(theta) and theta >= 0):
            raise ValueError(
                "theta must be a finite, non-negative frailty variance; "
                "got {!r}.".format(theta)
            )
        x, Zm, c, w, labels, inv = grouped_data(
            x, Z, c, n, groups, one_group=True
        )
        if family == "lognormal" and labels.size < 2:
            raise ValueError(FLAT)
        n_obs = x.shape[0]
        n_groups = labels.shape[0]
        Zfull = np.zeros((n_obs, 0)) if Zm is None else Zm
        p_all = Zfull.shape[1]

        # The Cox fit without frailty: the start of EM, the profile at
        # theta = 0, and the aliasing of columns the partial likelihood
        # cannot determine (CoxPH's, with its warning). Its warnings are
        # this fit's: a monotone partial likelihood (#392) has no maximum
        # with a frailty either, and is said once, here.
        cox = None
        # What the fit reached (``maximum``): the Cox fit's, unless the
        # search for theta or EM says otherwise below. (A proof of the Cox
        # fit's maximum is none of this model's.)
        maximum = reached(True)
        if p_all:
            with (
                collecting_warnings() as caught,
                refused_as(COX_FRAILTY_WAYS, what=AT_ANY_FRAILTY),
            ):
                # (its baseline kept at the covariate means: only its
                # coefficients are used, the same either way, and the
                # baseline at Z = 0 is this fit's to refuse, below)
                cox = CoxPH.fit(
                    x, Zfull, c, w, tie_method=tie_method, center=True
                )
            maximum = combined_maximum([cox.maximum, maximum])
            for caught_warning in caught:
                message = str(caught_warning.message)
                warnings.warn(
                    message,
                    caught_warning.category,
                    stacklevel=caller_stacklevel(),
                )
        kept = np.arange(p_all)
        if cox is not None and cox.aliased.size:
            kept = np.setdiff1d(kept, cox.aliased)
        Zk = Zfull[:, kept]
        means = covariate_center(Zk, w) if kept.size else np.zeros(0)
        if family == "lognormal":
            from .cox_mixed_effects import lognormal_cox_frailty

            return lognormal_cox_frailty(
                x,
                Zfull,
                Zk,
                means,
                c,
                w,
                labels,
                inv,
                kept,
                cox,
                maximum,
                tie_method,
                theta,
                center,
            )
        if family in LAPLACE_FAMILIES:
            from ._cox_laplace import laplace_cox_frailty

            return laplace_cox_frailty(
                x,
                Zfull,
                Zk,
                means,
                c,
                w,
                labels,
                inv,
                kept,
                cox,
                maximum,
                tie_method,
                theta,
                center,
                family,
            )
        em = _CoxFrailtyEM(x, Zk - means, c, w, inv, n_groups, tie_method)
        monotone = maximum == "no finite maximum"
        if monotone:
            # The coefficients run off to infinity whatever theta is: the
            # estimates mean nothing (said above), and EM would chase them
            # to its iteration limit at every theta (Newton too).
            em.max_iter = 20
            em.use_newton = False
        em.cox_beta = (
            np.asarray(cox.beta, dtype=float)[kept]
            if cox is not None
            else np.zeros(0)
        )
        no_frailty = -em.m_step(em.cox_beta, np.zeros(n_obs))[1]

        theta_var = float("nan")
        proof = Ceiling(None)
        if theta is None:
            theta_hat, proof, at_the_end = _best_variance(
                em, no_frailty, search=not monotone
            )
            if at_the_end:
                maximum = "no finite maximum"
                warn_no_maximum(
                    "the frailty variance theta runs to the edge of its "
                    "search, 1e8, with the integrated likelihood still "
                    "increasing (groups that differ more than any finite "
                    "variance explains)",
                    "The reported theta, its standard error and its "
                    "bounds are meaningless",
                    "check for groups whose events all come first, or fix "
                    "theta with theta=",
                )
        else:
            theta_hat = float(theta)

        if theta_hat > 0:
            beta, log_u, neg_pl = em.em(theta_hat, tol=_EM_TOL / 100)
            loglik = em.i_loglik(theta_hat, log_u, neg_pl)
            cov_beta = em.beta_covariance(theta_hat, beta, log_u)
            if theta is None:
                theta_var = em.theta_variance(theta_hat)
        else:
            beta = em.cox_beta
            log_u = np.zeros(n_groups)
            loglik = no_frailty
            cov_beta = em.beta_covariance(1e-12, beta, log_u)
            if theta is None and maximum in PASSED_CHECKS:
                from ._cox_laplace import warn_cox_boundary

                warn_cox_boundary("gamma", n_groups)
        if em.not_converged and maximum in PASSED_CHECKS:
            maximum = "unverified"
            warn_unverified(
                "The Cox frailty fit",
                "the EM iteration over the frailties did not converge "
                "within {} iterations at {} value(s) of theta".format(
                    _EM_MAX_ITER, em.not_converged
                ),
            )

        # The baseline at Z = 0 and u = 1, as CoxPH reports it (or, with
        # center=True, at the covariate means, where EM ran).
        times, r, d, h0 = em.baseline(beta, log_u[inv])
        if kept.size and not center:
            r, h0 = baseline_at_origin(
                beta, means, Zk, r, h0, hint=_ORIGIN_HINT
            )

        model = CoxFrailtyModel()
        model.tie_method = tie_method
        model.beta = expand(beta, kept, p_all) if p_all else np.zeros(0)
        # Every column's mean (an aliased column's coefficient is predicted
        # with as 0, so its entry does not count)
        model.center = (
            covariate_center(Zfull, w) if center and p_all else np.zeros(p_all)
        )
        model.theta = theta_hat
        model.x = times
        model.h0 = h0
        model.H0 = np.cumsum(h0)
        model.group_labels = list(labels)
        model.frailties = {
            str(lab): float(u) for lab, u in zip(labels, np.exp(log_u))
        }
        # Each coefficient named by its column, or coef_j (#614)
        names = coefficient_names(p_all, fit_columns(), ["theta"])
        names += ["theta"]
        covariance = np.full((p_all + 1, p_all + 1), np.nan)
        if cov_beta is not None and kept.size:
            covariance[np.ix_(kept, kept)] = cov_beta
            covariance[np.ix_(kept, [p_all])] = 0.0
            covariance[np.ix_([p_all], kept)] = 0.0
        covariance[p_all, p_all] = theta_var
        if monotone and cox is not None:
            # As CoxPH's: a coefficient running off to infinity has no
            # standard error (#648, #728). Its variance here was the
            # inverse of an information that is rounding, and could be
            # negative (#777).
            off = np.flatnonzero(np.isnan(cox.standard_errors()))
            covariance[off, :] = np.nan
            covariance[:, off] = np.nan
        model._covariance = covariance
        model.parameter_names = names
        model.log_likelihood = float(loglik)
        model.log_likelihood_no_frailty = float(no_frailty)
        # The estimated parameters, the k of the information criteria: the
        # coefficients not aliased and theta, unless it was given.
        model.k = int(kept.size) + (1 if theta is None else 0)
        model.n_obs = n_obs
        model.n_events = int((c == 0).sum())
        model.n_events_weighted = float(w[c == 0].sum())
        model.n_obs_weighted = float(w.sum())
        model.n_groups = n_groups
        model._data_summary = data_summary(c, w, x=x)
        model._fit_data = {
            "x": x,
            "c": c,
            "n": w,
            "Z": Zfull,
            # the groups and the fit's options, for the cluster bootstrap
            "inv": inv,
            "theta": theta,
            "center": center,
        }
        # The negative integrated log-likelihood at a theta, beta and the
        # frailties profiled out (EM), for the likelihood-ratio bound on theta
        # (not saved, nor pickled)
        em.let_go()
        model._theta_profile = lambda t: (
            em.profile(np.log(t)) if t > 0 else -no_frailty
        )
        model.maximum = maximum
        if proof.gap is not None and maximum in PASSED_CHECKS:
            model.maximum = reached(True, proven=True)
            model.maximum_gap = proof.gap
        if theta is None:
            warn_large_variance(float(model.theta), model.maximum)
        return model

    @takes_unit
    def fit_from_df(
        self,
        df: pd.DataFrame,
        x_col: str,
        group_col: str,
        Z_cols: "str | list[str] | None" = None,
        c_col: "str | None" = None,
        n_col: "str | None" = None,
        formula: "str | None" = None,
        tie_method: str = "efron",
        theta: "float | None" = None,
        center: bool = False,
        family: str = "gamma",
    ) -> "CoxFrailtyModel":
        """Fit from a :class:`pandas.DataFrame` naming the columns.

        Either ``Z_cols`` or ``formula`` describes the covariates (or
        neither, for frailty alone); ``group_col`` names the group column.
        The fitted model predicts from DataFrames of the raw covariates.

        Parameters
        ----------
        df : DataFrame
            The data.
        x_col : str
            The column of times.
        group_col : str
            The column of group labels; rows with a missing label are
            dropped, with a warning.
        Z_cols : str or list of str, optional
            The covariate columns.
        c_col, n_col : str, optional
            The censoring-flag and count columns.
        formula : str, optional
            A formula (formulaic syntax) for the covariates, instead of
            ``Z_cols``.
        tie_method, theta, center, family : optional
            As for :meth:`fit`.

        Returns
        -------
        CoxFrailtyModel
            The fitted model.

        Examples
        --------
        >>> from surpyval import CoxFrailty
        >>> from surpyval.datasets import load_kidney
        >>> df = load_kidney()
        >>> df["censored"] = 1 - df["status"]
        >>> model = CoxFrailty.fit_from_df(
        ...     df, x_col="time", c_col="censored", group_col="id",
        ...     formula="age + C(sex)",
        ... )
        >>> model.feature_names
        ['age', 'C(sex)[T.2]']
        """
        return fit_from_columns(
            self,
            locals(),
            to={"group_col": "groups"},
            design=True,
            optional=True,
        )


@names_its_missing_bounds
class CoxFrailtyModel(CoxFrailtyCurvesMixin, _SharedFrailty):
    """
    A fitted shared gamma frailty model with a Cox baseline, returned by
    :meth:`CoxFrailtyFitter.fit`.

    ``beta`` are the coefficients (hazard ratios ``exp(beta)`` within a
    group, given the frailty), ``theta`` the frailty variance, and
    ``frailties`` each group's posterior mean frailty, keyed by its label
    as a string. ``x``, ``h0`` and ``H0`` are the baseline's times, its
    increments and its cumulative hazard, of a unit at ``Z = 0`` with
    frailty 1 (Breslow's estimator with the frailties as weights, with
    Efron's increments after an Efron fit), as ``CoxPH`` reports them.

    The prediction methods give the *marginal* (population) curve by
    default, ``S(t | Z) = (1 + theta e^{beta'Z} H_0(t))^{-1/theta}``;
    ``group=`` conditions on an observed group's posterior frailty, and
    ``frailty=`` on a given one, ``S = exp(-u e^{beta'Z} H_0(t))``. As
    for ``CoxPH`` the baseline is a step function: ``hf`` and ``df`` are
    the jumps at the latest baseline time at or before ``x``, the survival
    is 1 before the first time and holds its last value after the last.

    ``params`` is ``beta`` then ``theta``, in the order of
    ``parameter_names`` and of ``covariance()``. The coefficients' standard
    errors are R's (the inverse of the penalised partial likelihood's
    information at the estimated ``theta``, with every frailty in it --
    ``coxph``'s ``sparse = FALSE``); ``theta``'s is from the curvature of
    its profile likelihood, and its interval (:meth:`param_cb`) is formed
    on the log scale. ``log_likelihood`` is the integrated log-likelihood
    (R's "I-likelihood") and ``log_likelihood_no_frailty`` the Cox
    partial likelihood, its value at ``theta = 0``: twice their difference
    is the likelihood-ratio statistic for a frailty, whose null
    distribution is the 50:50 mixture of 0 and a chi-square on one degree
    of freedom (``theta`` is on its boundary under the null). (Before
    v0.23 they were ``loglik`` and ``loglik_no_frailty``.)

    ``neg_ll()`` is the negative integrated log-likelihood, and
    :meth:`aic`, :meth:`aic_c` and :meth:`bic` penalise it by the
    estimated parameters ``k``: the coefficients and ``theta`` (unless it
    was fixed), BIC's sample size being the events (#604). R's
    ``AIC(coxph(... + frailty(id)))`` differs: it penalises the partial
    likelihood at the penalised fit by the frailty term's effective
    degrees of freedom. These compare Cox frailty models (with each other,
    and with ``CoxPH``'s partial likelihood, the value at ``theta = 0``),
    not with a parametric model.

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval import CoxFrailty
    >>> from surpyval.datasets import load_kidney
    >>> df = load_kidney()
    >>> Z = np.column_stack([df["age"], df["sex"] == 2])
    >>> model = CoxFrailty.fit(
    ...     df["time"], Z=Z, c=1 - df["status"], groups=df["id"]
    ... )
    >>> round(model.log_likelihood, 4)
    -181.6386
    >>> round(model.log_likelihood_no_frailty, 4)
    -184.3446

    The marginal survival of a 45-year-old woman, and that of a new
    infection of patient 21, the most robust in the data:

    >>> model.sf([30, 100], [45, 1]).round(3)
    array([0.752, 0.577])
    >>> model.sf([30, 100], [45, 1], group=21).round(3)
    array([0.968, 0.936])
    """

    #: The name a refusal of a bound gives this model: the fitter that
    #: returns it (#1693), as ``KaplanMeier`` for a ``NonParametric``.
    _bound_label = "CoxFrailty"

    def __init__(self) -> None:
        super().__init__()
        self.kind = "CoxFrailty"
        self.tie_method = "efron"
        self.x: np.ndarray = np.array([])
        self.h0: np.ndarray = np.array([])
        self.H0: np.ndarray = np.array([])
        #: The covariates the baseline is kept at: the means with
        #: ``center=True`` (#794), else zeros.
        self.center: np.ndarray = np.array([])
        self.log_likelihood = float("nan")
        self.log_likelihood_no_frailty: float = float("nan")
        self._data_summary: "str | None" = None
        # The most that the log-likelihood can be above the fit's anywhere,
        # where that is proven
        self.maximum_gap: float | None = None
        self._fit_data: "dict | None" = None
        # The integrated likelihood's profile in theta (``fit``), for the
        # likelihood-ratio bound; not saved, nor pickled.
        self._theta_profile: Any = None

    # -- the bounds ---------------------------------------------------------

    def _check_lr_coefficient(self) -> None:
        """Refuse the likelihood-ratio bound of a coefficient where the
        fit cannot give one, saying what to do."""
        data = self.__dict__.get("_fit_data")
        if data is None or "inv" not in data:
            raise ValueError(
                "Likelihood-ratio bounds need the data the model was "
                "fitted to, which a model restored from a dict does not "
                "keep: refit it, or use method='wald'."
            )
        if self.maximum == "no finite maximum":
            raise ValueError(
                "Likelihood-ratio bounds need a finite maximum of the "
                "likelihood, and this fit has none (as it warned): act "
                "on the fit's warning and refit."
            )

    def _lr_param_cb(self, name: str, alpha_ci: float, bound: str) -> Any:
        """``param_cb(method="lr")``. On a coefficient, its profile: the
        likelihood maximised with the coefficient held at each value (the
        fit with ``x_j beta_j`` as an offset: ``theta``, the other
        coefficients and the frailties refitted, ``_coef_profile``). On
        ``theta``, the profile of the
        integrated likelihood in ``theta``, the coefficients and the
        frailties maximised at each value (Therneau & Grambsch 2000,
        section 9.6), through ``profile_bounds``; ``theta >= 0`` (below 1
        for the positive stable frailty). The interval inverts the
        likelihood-ratio test: a value inside the space against
        ``chi2_1``, ``theta = 0`` against the even mixture of a point mass
        at 0 and ``chi2_1`` (Self & Liang 1987); the deviance being
        continuous at 0, the lower end is 0 where the deviance at 0 is at
        most ``chi2_1(1 - alpha)``, and 0 itself is in the set where it is
        at most ``chi2_1(1 - 2 alpha)``. A ``theta`` given at fit time is
        known: its likelihood-ratio and bootstrap intervals are its value
        (its Wald bound is ``nan``: it has no standard error)."""
        from .._likelihood_ratio import LikelihoodRegion, profile_bounds

        if name != "theta":
            # a coefficient: the fit with it held as an offset (#1726)
            from . import _coef_profile

            self._check_lr_coefficient()
            return _coef_profile.coefficient_lr(
                self,
                name,
                _coef_profile.cox_frailty_profile,
                alpha_ci,
                bound,
            )
        profile = self.__dict__.get("_theta_profile")
        if profile is None:
            raise ValueError(
                "Likelihood-ratio bounds need the data the model was fitted "
                "to, which a model restored from a dict or unpickled does "
                "not keep: refit it, or use method='wald'."
            )
        data = self.__dict__.get("_fit_data") or {}
        if data.get("theta") is not None:
            return np.full(2 if bound == "two-sided" else 1, self.theta)
        if self.maximum == "no finite maximum":
            raise ValueError(
                "Likelihood-ratio bounds need a finite maximum of the "
                "likelihood, and this fit has none (as it warned): act on "
                "the fit's warning and refit."
            )
        theta = np.array([float(self.theta)])
        point = theta.tobytes()
        search = self.__dict__.get("_lr_search")
        if search is None or search.point != point:
            cov = self._covariance
            var = np.nan if cov is None else float(cov[-1, -1])
            search = LikelihoodRegion(
                lambda v: float(profile(float(v[0]))),
                theta,
                ["theta"],
                [(0, 1 if self.family == "positive_stable" else None)],
                set(),
                np.array([[var]]) if np.isfinite(var) and var > 0 else None,
                point,
            )
            self.__dict__["_lr_search"] = search
        return profile_bounds(search, "theta", alpha_ci, bound)

    def _refits_alternative(self, name: str) -> str | None:
        # theta's profile is not kept by a pickle, and its likelihood-ratio
        # bound refuses without it (a coefficient's is refitted from the
        # data)
        if name == "theta" and self.__dict__.get("_theta_profile") is None:
            return NO_REFITS
        return None

    def _refit(self, rows: np.ndarray, labels: np.ndarray) -> Any:
        data = self._fit_rows()
        # The Laplace families' likelihood is Breslow's (a fit with Efron's
        # ties is one with none, where the two are the same); a resample
        # drawing a cluster twice has ties.
        ties = (
            "breslow" if self.family in LAPLACE_FAMILIES else self.tie_method
        )
        return CoxFrailty.fit(
            data["x"][rows],
            Z=data["Z"][rows] if data["Z"].shape[1] else None,
            c=data["c"][rows],
            n=data["n"][rows],
            groups=labels,
            tie_method=ties,
            theta=data.get("theta"),
            center=bool(data.get("center", False)),
            family=self.family,
        )

    # -- the step baseline --------------------------------------------------

    def _H0(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        return SemiParametricRegressionModel._baseline_step(
            self.x, self.H0, x
        ).reshape(x.shape)

    def _h0(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        # The increments hf reads: 0 strictly after the last time (#1623).
        return SemiParametricRegressionModel._baseline_step(
            *hazard_steps(self.x, self.h0), x
        ).reshape(x.shape)

    def _baseline_names(self) -> "list[str]":
        return []

    def _quantiles(
        self, cumulative: Any, u: np.ndarray, rows: np.ndarray
    ) -> np.ndarray:
        # The step baseline: the first baseline time at which the failure
        # probability reaches each p, as CoxPH.qf (#662).
        times = np.asarray(self.x, dtype=float)
        uniq, which = unique_rows(rows)
        m, size = uniq.shape[0], times.size
        H = cumulative(np.tile(times, m), np.repeat(uniq, size, axis=0))
        F = -np.expm1(-np.asarray(H, dtype=float).reshape(m, size))
        return step_quantiles(F[which], times, u)

    def hf(
        self, x: Any, Z: Any = None, group: Any = None, frailty: Any = None
    ) -> np.ndarray:
        """The hazard's jump at the latest baseline time at or before
        ``x``: the increase of :meth:`Hf` there (marginal by default, or
        given ``group=`` or ``frailty=``). With a step baseline there is
        no hazard rate; as ``CoxPH``'s ``hf``, this is a step size, and 0
        strictly after the last baseline time, where ``Hf`` is flat."""
        x = numeric_array(x, "x")
        eta = self._eta(Z)
        self._paired(x, eta)
        u = self._resolve_frailty(group, frailty)
        H0 = self._H0(x)
        before = H0 - self._h0(x)
        return self._cumulative(eta * H0, u) - self._cumulative(
            eta * before, u
        )

    def _concordance_data(self) -> "tuple | None":
        data = self._fit_data
        if data is None:
            return None
        return data["x"], data["c"], data["n"], data["Z"]

    # -- printout and serialisation ----------------------------------------

    def __repr__(self) -> str:
        from .._summary import coefficient_repr, format_table

        out = (
            "Shared-Frailty Cox Regression SurPyval Model"
            "\n============================================"
            "\nBaseline            : unspecified (Cox); {} ties".format(
                self.tie_method
            )
            + f"\nFrailty             : {self._family_line()}"
            + f"\nGroups              : {self.n_groups}"
            + f"  (observations {self.n_obs}, events {self.n_events})"
        )
        if self._data_summary:
            out += "\nData                : " + self._data_summary
        if not self.parameter_names:
            return out
        table = self.summary()
        if self.beta.size:
            out += (
                "\nCoefficients        : exp(coef) is the hazard ratio "
                "given the frailty; Wald 95% intervals\n"
            ) + coefficient_repr(table.loc["coefficients"])
        estimates = {
            "coef": "estimate",
            "se(coef)": "se",
            "coef lower 95%": "lower 95%",
            "coef upper 95%": "upper 95%",
        }
        rows = table.loc["frailty"].rename(columns=estimates)
        rows.index.name = None
        if self.family in LAPLACE_FAMILIES:
            out += (
                (
                    "\nFrailty theta (tau) : "
                    if self.family == "positive_stable"
                    else "\nFrailty variance    : "
                )
                + "observed-information standard error; Wald 95% "
                "interval\n"
            ) + format_table(rows, list(estimates.values()))
            out += (
                "\nLog-likelihood      : {:.4f} (marginal, Breslow "
                "baseline; {:.4f} without frailty)".format(
                    self.log_likelihood, self.log_likelihood_no_frailty
                )
            )
            return out + self._edge_printout()
        out += (
            "\nFrailty variance    : profile-likelihood standard error; "
            "Wald 95% interval\n"
        ) + format_table(rows, list(estimates.values()))
        out += (
            "\nI-likelihood        : {:.4f} (Cox partial likelihood "
            "{:.4f})".format(
                self.log_likelihood, self.log_likelihood_no_frailty
            )
        )
        return out + self._edge_printout()

    def to_dict(self) -> dict:
        """Serialise to a plain, JSON-serialisable ``dict``: the
        coefficients, ``theta``, the frailties and the baseline arrays."""
        out: dict[str, Any] = {
            "model": "CoxFrailtyModel",
            "kind": self.kind,
            "family": self.family,
            "tie_method": self.tie_method,
            "beta": np.asarray(self.beta, float).tolist(),
            "theta": float(self.theta),
            "center": np.asarray(self.center, float).tolist(),
            "x": np.asarray(self.x, float).tolist(),
            "h0": np.asarray(self.h0, float).tolist(),
            "H0": np.asarray(self.H0, float).tolist(),
            "parameter_names": list(self.parameter_names),
            "group_labels": [label_to_native(g) for g in self.group_labels],
            "frailties": {str(k): float(v) for k, v in self.frailties.items()},
            "n_obs": int(self.n_obs),
            "n_events": int(self.n_events),
            "n_groups": int(self.n_groups),
            # The keys every model's dict stores them under (#605).
            "_neg_ll": to_native(self._neg_ll),
            "log_likelihood_no_frailty": to_native(
                self.log_likelihood_no_frailty
            ),
            "k": int(self.k),
            "n_events_weighted": float(self.n_events_weighted),
            "n_obs_weighted": float(self.n_obs_weighted),
            "data_summary": self._data_summary,
            **maximum_entry(self.maximum, self.maximum_gap),
        }
        if self._covariance is not None:
            out["covariance"] = np.asarray(self._covariance, float).tolist()
        serialise_covariate_meta(self, out)
        return stamp_schema(out)

    @classmethod
    def from_dict(cls, model_dict: dict) -> "CoxFrailtyModel":
        """Rebuild a model from a :meth:`to_dict` dictionary."""
        require_model_tag(model_dict, "CoxFrailtyModel", "a Cox frailty model")
        out = cls()
        out.family = model_dict.get("family", "gamma")
        out.tie_method = model_dict["tie_method"]
        out.beta = np.array(model_dict["beta"], dtype=float)
        out.theta = float(model_dict["theta"])
        # (a dict saved before #794 has its baseline at Z = 0)
        out.center = np.array(
            model_dict.get("center", np.zeros(out.beta.size)), dtype=float
        )
        out.x = np.array(model_dict["x"], dtype=float)
        out.h0 = np.array(model_dict["h0"], dtype=float)
        out.H0 = np.array(model_dict["H0"], dtype=float)
        # A dict saved before v0.23 named the coefficients beta_j: they
        # load with the names the model has now (#614).
        out.parameter_names = loaded_coefficient_names(
            model_dict["parameter_names"],
            0,
            out.beta.size,
            model_dict.get("feature_names"),
        )
        out.group_labels = list(model_dict.get("group_labels", []))
        out.frailties = {
            k: float(v) for k, v in model_dict.get("frailties", {}).items()
        }
        out.n_obs = int(model_dict.get("n_obs", 0))
        out.n_events = int(model_dict.get("n_events", 0))
        out.n_groups = int(model_dict.get("n_groups", 0))
        # "loglik" and "loglik_no_frailty" are the keys of a dict written
        # before v0.23, which stored neither k nor the weighted counts.
        if "_neg_ll" in model_dict:
            out._neg_ll = float(model_dict["_neg_ll"])
        else:
            out.log_likelihood = float(model_dict.get("loglik", np.nan))
        out.log_likelihood_no_frailty = float(
            model_dict.get(
                "log_likelihood_no_frailty",
                model_dict.get("loglik_no_frailty", np.nan),
            )
        )
        out.k = int(
            model_dict.get(
                "k",
                np.isfinite(out.beta).sum() + (1 if out.theta > 0 else 0),
            )
        )
        out.n_events_weighted = float(
            model_dict.get("n_events_weighted", out.n_events)
        )
        out.n_obs_weighted = float(model_dict.get("n_obs_weighted", out.n_obs))
        out._data_summary = model_dict.get("data_summary")
        if "covariance" in model_dict:
            out._covariance = np.array(model_dict["covariance"], dtype=float)
        restore_covariate_meta(out, model_dict)
        out.maximum = restored_maximum(model_dict)
        out.maximum_gap = restored_gap(model_dict)
        return out


CoxFrailty = CoxFrailtyFitter()
