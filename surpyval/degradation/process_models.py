"""Stochastic-process degradation models: Wiener and Gamma processes.

Unlike the general-path (pseudo-failure-time) approach in
:mod:`surpyval.degradation.degradation_analysis`, these model the degradation
*increments* directly as a stochastic process. Each has a first-passage
failure-time distribution derived analytically from the process, so the life
distribution comes straight from the fitted process rather than via noisy
pseudo failure times, and irregular measurement spacing is handled naturally
(every increment carries its own ``dt``).

Two complementary processes are provided, chosen by the physics of the
degradation:

* :class:`WienerProcess` -- Brownian motion with drift, ``W(t) = mu*t +
  sigma*B(t)``. Increments are Gaussian and may go up or down, so it suits
  *non-monotone* / noisy degradation signals (sensor drift, measurement noise).
  Its first passage to a threshold is a closed-form **Inverse Gaussian** law.
* :class:`GammaProcess` -- a sum of independent non-negative increments, so the
  path is *strictly monotone increasing*. It suits genuinely irreversible
  damage (wear, corrosion, crack growth, fatigue). Its first-passage
  distribution comes from the (regularised) incomplete gamma function.

Accelerated and step-stress tests
---------------------------------
Both fitters take an optional stress ``Z``, one row per measurement, which may
change *during* a unit's test (a step-stress profile) as well as between units.
Stress acts by speeding up the process clock -- the cumulative-exposure
principle: with the acceleration factor ``AF(z) = exp(gamma' (z - z_ref))``,
the process runs on the effective time ``tau(t) = integral of AF(z(s)) ds``, so
an increment over ``dt`` at stress ``z`` is an increment over ``AF(z) dt`` at
the reference stress ``z_ref``. For the Wiener process this is the time-scale
transformation of Whitmore and Schenkelberg (1997) -- drift and variance both
scale with ``AF`` -- and for the gamma process the shape accrues at
``alpha * AF(z)``. Because only the clock changes, the life under *any*
piecewise-constant stress profile is the reference-stress first-passage law
evaluated at ``tau(t)``: closed form for both processes. With ``z = 1/T`` the
acceleration factor is the Arrhenius relationship.
"""

from __future__ import annotations

import copy
import functools
import inspect
from collections.abc import Callable
from typing import Any, ClassVar

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy.integrate import quad
from scipy.optimize import OptimizeResult, minimize
from scipy.special import (
    erfcx,
    gammainc,
    gammaincc,
    gammaincinv,
    log_ndtr,
    ndtr,
    ndtri_exp,
)
from scipy.stats import gamma as gamma_dist
from scipy.stats import norm

from surpyval._parameter_bounds import ParameterBoundsMixin
from surpyval.serialisation import (
    SerialisableMixin,
    require_model_tag,
    stamp_schema,
)
from surpyval.univariate.information_criteria import InformationCriteriaMixin
from surpyval.utils.covariance_state import says_its_state
from surpyval.utils.dataframe import refuse_column_names
from surpyval.utils.fitter_repr import ToldApart
from surpyval.utils.linalg import (
    delta_method_se,
    numerical_hessian,
    scale_free_hessian,
    sf_link_bound,
    standard_errors_of,
    wald_bound_on_support,
)
from surpyval.utils.maximum_check import MaximumCheck
from surpyval.utils.maximum_proof import PROVEN_WITHIN
from surpyval.utils.no_bayes import refuses_fit_bayes
from surpyval.utils.no_maximum import (
    PASSED_CHECKS,
    NoFiniteMaximumError,
    estimates_only_active,
    fitted_anyway,
    maximum_entry,
    no_maximum_refusal,
    quiet_maximum_warnings,
    reached,
    restored_gap,
    restored_maximum,
    warn_no_maximum,
)
from surpyval.utils.numeric import solve_bracketed
from surpyval.utils.readings_entry import readings_column, takes_readings
from surpyval.utils.rng import as_generator
from surpyval.utils.shapes import keeps_query_shape
from surpyval.utils.units import takes_unit
from surpyval.utils.validation import (
    BOUNDS,
    check_alpha_ci,
    check_bound_method,
    check_option,
    warn_outside_unit_interval,
    warn_past_tested,
)
from surpyval.utils.wald_maximum import wald_needs_a_maximum
from surpyval.utils.warnings import ignoring_warnings

from ._clock import StressClock, covariates_by_name, stress_row
from ._maximum import refusal_wanted, verified_search
from ._measurements import validate_xy
from ._process_proof import (
    Gamma,
    Wiener,
    _eta,
    _rho,
    exact_increments,
    gamma_covariance,
    gamma_exists,
    gamma_rate,
    lower_start,
    nearly_noise_free,
    noise_free_exists,
    prove,
    settle,
    wiener_exists,
)
from ._zero_proof import prove_zeros

__all__ = [
    "WienerProcess",
    "WienerProcessModel",
    "GammaProcess",
    "GammaProcessModel",
    "ProcessLevel",
    "ProcessRUL",
]


def _increments(
    x: npt.ArrayLike, y: npt.ArrayLike, i: npt.ArrayLike
) -> tuple[npt.NDArray, npt.NDArray]:
    """
    Validate degradation data and return the pooled per-unit increments.

    Returns ``(dt, dy)`` arrays of the time and degradation increments between
    consecutive (time-ordered) measurements within each unit, pooled across
    units. Requires strictly increasing times within a unit.
    """
    dt, dy, _ = _increments_and_stress(x, y, i, None)
    return dt, dy


def _increments_and_stress(
    x: npt.ArrayLike, y: npt.ArrayLike, i: npt.ArrayLike, Z: Any
) -> tuple[npt.NDArray, npt.NDArray, npt.NDArray | None]:
    """
    :func:`_increments`, plus the stress in force over each increment.

    ``Z`` has one row per measurement (or is ``None``). The stress over the
    interval ``(x[j-1], x[j]]`` is the row of the measurement that ends it --
    the stress applied since the previous measurement -- so a step change
    taken just after a measurement is exact. Returns ``(dt, dy, z)`` with
    ``z`` one row per increment, or ``None`` without ``Z``.
    """
    x, y, i = validate_xy(x, y, i)
    Z_arr = None
    if Z is not None:
        Z_arr = np.asarray(Z, dtype=float)
        if Z_arr.ndim == 1:
            Z_arr = Z_arr.reshape(-1, 1)
        if Z_arr.ndim != 2 or len(Z_arr) != len(x):
            raise ValueError(
                "Z must have one row per measurement (same length as x, y "
                "and i); got shape {} for {} measurements".format(
                    np.shape(Z), len(x)
                )
            )
        if Z_arr.shape[1] == 0 or not np.isfinite(Z_arr).all():
            raise ValueError(
                "Z must have at least one column and only finite values"
            )

    dts, dys, zs = [], [], []
    for unit in np.unique(i):
        mask = i == unit
        xu, yu = x[mask], y[mask]
        order = np.argsort(xu)
        xu, yu = xu[order], yu[order]
        if len(xu) < 2:
            continue
        if Z_arr is not None:
            zs.append(Z_arr[mask][order][1:])
        dt = np.diff(xu)
        dy = np.diff(yu)
        if np.any(dt <= 0):
            raise ValueError(
                "unit {!r} has repeated or non-increasing measurement "
                "times; times must be strictly increasing within a "
                "unit".format(unit)
            )
        dts.append(dt)
        dys.append(dy)

    if not dts:
        raise ValueError(
            "no unit has two or more measurements; at least one increment "
            "is required to fit a process model"
        )
    z_int = None if Z_arr is None else np.concatenate(zs)
    return np.concatenate(dts), np.concatenate(dys), z_int


def _starting_level(
    x: npt.ArrayLike,
    y: npt.ArrayLike,
    i: npt.ArrayLike,
    rate: float,
    af: Callable[[npt.NDArray], npt.NDArray] | None = None,
    Z: Any = None,
) -> float:
    """
    The degradation level a unit starts at, at time zero, estimated from
    the readings (#574): each unit's first reading less the degradation
    the fitted process accrues on average up to it, ``rate`` per unit time
    (on the stress clock, at the stress of that reading, given ``af`` and
    ``Z``), averaged over the units. A unit read at time zero contributes
    its reading there, so with every unit read at time zero this is the
    mean of those readings; a unit with a single reading counts too.
    """
    x, y, i = validate_xy(x, y, i)
    _, unit = np.unique(i, return_inverse=True)
    # each unit's earliest reading
    order = np.lexsort((x, unit))
    rows = order[np.searchsorted(unit[order], np.arange(unit.max() + 1))]
    exposure = x[rows]
    if af is not None:
        Z_arr = np.asarray(Z, dtype=float).reshape(len(x), -1)
        exposure = exposure * af(Z_arr[rows])
    return float(np.mean(y[rows] - rate * exposure))


def _fitted_y0(
    y0: float | None,
    x: npt.ArrayLike,
    y: npt.ArrayLike,
    i: npt.ArrayLike,
    rate: float,
    gamma: npt.NDArray | None = None,
    z_ref: npt.NDArray | None = None,
    Z: Any = None,
) -> float:
    """The fitted model's ``y0``: as given, or estimated from the readings
    by :func:`_starting_level` at the fitted mean ``rate`` (and, with
    stress, the fitted coefficients ``gamma`` and reference ``z_ref``)."""
    if y0 is not None:
        return y0
    if gamma is None or z_ref is None:
        return _starting_level(x, y, i, rate)

    def af(z: npt.NDArray) -> npt.NDArray:
        return np.exp((z - z_ref) @ gamma)

    return _starting_level(x, y, i, rate, af, Z)


def _stress_design(
    z_int: npt.NDArray, stress_ref: Any
) -> tuple[npt.NDArray, npt.NDArray, npt.NDArray]:
    """
    Centre and scale the per-increment stresses for the optimiser.

    Returns ``(s, z_ref, scale)`` with ``s = (z - z_ref) / scale``, so the
    fitted coefficient on the original scale is ``g / scale``. The reference
    stress defaults to the mean stress over the increments. Raises when the
    coefficients are not identifiable: with a single stress level (or a
    covariate that is constant, or a combination of the others) the stress
    effect is confounded with the reference-stress parameters.
    """
    q = z_int.shape[1]
    design = np.column_stack([np.ones(len(z_int)), z_int])
    if np.linalg.matrix_rank(design) < q + 1:
        raise ValueError(
            "the stress coefficients cannot be estimated: Z needs at least "
            "two distinct stress levels across the measurement intervals, "
            "and no covariate may be constant or a combination of the others"
        )
    if stress_ref is None:
        z_ref = z_int.mean(axis=0)
    else:
        z_ref = stress_row(stress_ref, q)
    scale = z_int.std(axis=0)
    return (z_int - z_ref) / scale, z_ref, scale


def _fit_from_df(
    fitter: Any,
    df: pd.DataFrame,
    x_col: str,
    y_col: str | None,
    i_col: str,
    Z_cols: str | list[str] | None,
    fit_kwargs: dict,
    m_col: str | None = None,
) -> Any:
    """The shared body of the process fitters' ``fit_from_df``: fit from
    the columns of ``df`` and record the covariate names on the model.
    The readings' column is ``m_col`` or its other name ``y_col``."""
    from surpyval.utils.dataframe import as_pandas as _as_pandas

    df = _as_pandas(df)
    refuse_column_names(fit_kwargs, "x", "y", "i")
    y_col = readings_column(m_col, y_col)
    cols = None
    if Z_cols is not None:
        cols = [Z_cols] if isinstance(Z_cols, str) else list(Z_cols)
        fit_kwargs["Z"] = df[cols].to_numpy(dtype=float)
    model = fitter.fit(
        df[x_col].to_numpy(),
        df[y_col].to_numpy(),
        df[i_col].to_numpy(),
        **fit_kwargs,
    )
    model.Z_cols = cols
    return model


def _minimise(
    fun: Callable, x0: npt.NDArray, jac: str | None = None
) -> OptimizeResult:
    """BFGS, falling back to (and polishing with) Nelder-Mead; the result
    (its ``x`` and ``fun``) for :func:`verified_search` to check.

    ``jac="3-point"`` takes central-difference gradients, for an objective
    whose round-off noise swamps forward differences (BFGS then stops on
    "precision loss" and the slow fallback does the work)."""
    best = minimize(fun, x0, method="BFGS", jac=jac)
    if not (best.success and np.isfinite(best.fun)):
        nm = minimize(
            fun,
            best.x if np.isfinite(best.fun) else x0,
            method="Nelder-Mead",
            options={"xatol": 1e-10, "fatol": 1e-12, "maxiter": 20_000},
        )
        if np.isfinite(nm.fun) and (
            not np.isfinite(best.fun) or nm.fun <= best.fun
        ):
            best = nm
    if not np.isfinite(best.fun):
        raise ValueError(
            "the process fit did not converge to a finite likelihood"
        )
    return best


def _records_fit(method: Callable) -> Callable:
    """Keep on the fitted model the call that fitted it (``_fit_call``:
    the fitter and its arguments), which its bootstrap repeats on each
    resample of the paths, and from which an unpickled model rebuilds its
    likelihood."""
    signature = inspect.signature(method)

    @functools.wraps(method)
    def wrapper(cls: Any, *args: Any, **kwargs: Any) -> Any:
        model = method(cls, *args, **kwargs)
        call = dict(signature.bind(cls, *args, **kwargs).arguments)
        call.pop("cls")
        # a copy: the caller's arrays may change after the fit
        model._fit_call = (cls, copy.deepcopy(call))
        if cls.__module__ != __name__ and model.maximum == "verified":
            # a process of the user's own: nothing is known of its likelihood
            model.maximum, model.maximum_gap = reached(True), None
        return model

    return wrapper


def _covariance_of(
    neg_ll: Callable[[npt.NDArray], float],
    v_hat: npt.ArrayLike,
    jac: npt.ArrayLike,
    step: npt.NDArray | None = None,
) -> npt.NDArray | None:
    """
    The covariance of a process model's parameters (#666): the inverse of
    the observed information, the numerical Hessian of ``neg_ll`` in the
    coordinates ``v`` the fit searched, at the fitted ``v_hat``, carried
    to the model's parameters by the delta method, with ``jac`` the
    diagonal of ``d parameter / d v``. ``None`` where the Hessian is not
    finite or not invertible.

    Without a ``step`` the Hessian is taken in steps found from the
    likelihood's own curvature (``scale_free_hessian``): a Wiener drift
    is a level per unit of time, and stepped by a fraction of itself
    floored at ``1e-2`` its standard error moved with the time unit. A
    caller whose likelihood carries round-off noise (the quantised gamma
    process) passes its own, larger ``step``.
    """
    v_hat = np.asarray(v_hat, dtype=float)
    with np.errstate(all="ignore"):
        if step is None:
            H = scale_free_hessian(neg_ll, v_hat)
        else:
            H = numerical_hessian(neg_ll, v_hat, step)
    if not np.all(np.isfinite(H)):
        return None
    try:
        cov_v = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        return None
    if not np.all(np.isfinite(cov_v)):
        return None
    J = np.diag(np.asarray(jac, dtype=float))
    return J @ cov_v @ J


def _settled(
    likelihood: Any,
    g: npt.NDArray,
    checked: Callable[[], tuple[npt.NDArray, str]],
) -> tuple[npt.NDArray, str, float | None]:
    """The stress coefficients that a search ended at, ``g``, taken to the
    peak next to them, with the fit's ``maximum`` and ``maximum_gap``: proven
    for a Wiener process with one stress, which is cheap enough for every
    fit. Where there is no peak so near the answer is what ``checked`` makes
    of it."""
    peak = settle(likelihood, g)
    if peak is None:
        g, maximum = checked()
        return g, maximum, None
    if g.size == 1 and isinstance(likelihood, Wiener):
        if not estimates_only_active():
            at, gap = prove(likelihood, peak)
            if gap is not None and gap <= PROVEN_WITHIN:
                return at, reached(True, proven=True), gap
    return peak, reached(True), None


def _wiener_neg_ll(
    dt: npt.NDArray, dy: npt.NDArray, s: npt.NDArray | None
) -> Callable[[npt.NDArray], float]:
    """The Wiener process's negative log-likelihood of ``v = [mu, log
    sigma, g]`` (``g`` the scaled stress coefficients, none without
    stress): independent increments ``dy ~ Normal(mu dtau, sigma**2
    dtau)`` over clock steps ``dtau = dt exp(s g)``."""

    def neg_ll(v: npt.NDArray) -> float:
        mu, sigma2 = v[0], np.exp(2.0 * v[1])
        dtau = dt if s is None else dt * np.exp(s @ v[2:])
        return float(
            0.5
            * np.sum(
                np.log(2.0 * np.pi * sigma2 * dtau)
                + (dy - mu * dtau) ** 2 / (sigma2 * dtau)
            )
        )

    return neg_ll


def _gamma_terms(log_k: npt.NDArray, log_by: npt.NDArray) -> float:
    """The negative log-likelihood of gamma increments ``y``, less the sum
    of ``log y``: ``by eta + rho`` summed over them, ``by`` the rate times
    ``y``, ``eta = x log x - x + 1`` at ``x = k / by`` and ``rho = log
    Gamma(k) - k log k + k``. Nothing in it is large and cancels, as ``k
    log(by) - log Gamma(k)`` is: with precise readings ``k`` is in the
    millions, and that kept few digits."""
    each = np.exp(log_by) * _eta(log_k - log_by) + _rho(np.exp(log_k))
    return float(np.sum(each))


def _log_below(log_k: npt.NDArray, log_b: Any) -> npt.NDArray:
    """``log P(X <= b)`` of gamma increments ``X`` of shape ``k`` and rate
    1. Where that is too small for a double, by the first term of its series
    and the geometric one that the rest lies below, which is as good as
    exact so far down; held at the smallest double instead, an increment
    that was not seen to move cost the same however far off it was."""
    log_b = np.broadcast_to(log_b, np.shape(log_k))
    k, b = np.exp(log_k), np.exp(log_b)
    below = gammainc(k, b)
    seen = below > 1e-300
    out = np.log(np.where(seen, below, 1.0))
    if not np.all(seen):
        far, log_b, b = log_k[~seen], log_b[~seen], b[~seen]
        first = -b * _eta(far - log_b) - _rho(np.exp(far)) - far
        out[~seen] = first - np.log1p(-b / (np.exp(far) + 1.0))
    return out


#: The largest shape of a step of average length that a search starts from.
MOST_SHAPE = 1e6
#: And that a gauge's search starts from where the fit before it went past
#: that: with a coarse gauge its likelihood is flat, or noise, so far out.
MOST_GAUGE_SHAPE = 1e3


def capped_start(
    alpha: float, beta: float, dt: npt.NDArray, most: float = MOST_SHAPE
) -> tuple[float, float]:
    """``(alpha, beta)`` for a search to start at: with a shape of no more
    than ``most`` a step, and the same mean rate. A fit to readings without a
    maximum ends anywhere up to 1e308, where every likelihood is lost."""
    top = most / float(np.mean(dt))
    if not alpha > top:
        return alpha, beta
    return top, top * (beta / alpha)


def _refuse_no_maximum(
    name: str,
    exists: Callable[[], tuple["bool | None", str]],
) -> None:
    """Refuse increments on which ``exists`` proves that the process has no
    maximum (``_process_proof``), unless the caller wants the fit all the
    same (a bootstrap, which counts such resamples, and
    :meth:`GammaProcess._run_off`)."""
    if not refusal_wanted():
        return
    found, why = exists()
    if found is not False:
        return
    if why == "noise-free above 0":
        raise NoFiniteMaximumError(
            no_maximum_refusal(
                name,
                "every increment above 0 is proportional to its time step "
                "(on some stress clock, with stress), and at that rate the "
                "others, below the resolution, can read 0 (readings that are "
                "noise-free but for what a gauge did not show), so the "
                "likelihood keeps rising as the increments' variance shrinks "
                "to 0",
                "The rounding hides how much the increments vary: provide "
                "the readings with more digits, or say what is known of the "
                "parameters (`GammaProcess.fit_bayes` with a prior for each)",
            )
        )
    if why == "noise-free":
        raise NoFiniteMaximumError(
            no_maximum_refusal(
                name,
                "every increment is proportional to its time step (on some "
                "stress clock, with stress; noise-free readings), so the "
                "likelihood keeps rising as the increments' variance shrinks "
                "to 0",
                "The degradation is a deterministic path that reaches the "
                "threshold at a fixed time: model it as such, or provide "
                "the readings with more digits if they were rounded",
            )
        )
    raise NoFiniteMaximumError(
        no_maximum_refusal(
            name,
            "the degradation did not move at some stress, or combination of "
            "stresses, where the readings are alike (increments of 0), so "
            "the likelihood keeps rising as the clock there slows to a stop, "
            "and a stress coefficient with it",
            "Leave out those stresses, or provide readings there, over a "
            "longer time or with more digits, that do move",
        )
    )


def _gamma_neg_ll(
    dt: npt.NDArray,
    dy: npt.NDArray,
    zero: npt.NDArray,
    resolution: float,
    s: npt.NDArray | None,
) -> Callable[[npt.NDArray], float]:
    """The gamma process's negative log-likelihood of ``v = [log alpha,
    log beta, g]`` (``g`` the scaled stress coefficients, none without
    stress): each increment ``dy ~ Gamma(alpha dtau, beta)`` over its
    clock step ``dtau = dt exp(s g)``, a ``zero`` one censored at the
    ``resolution`` (``P(increment <= resolution)``)."""
    pos = ~zero
    log_dy = np.log(dy[pos])
    log_dt = np.log(dt)
    constant = float(np.sum(log_dy))

    def neg_ll(v: npt.NDArray) -> float:
        log_k = v[0] + (log_dt if s is None else log_dt + s @ v[2:])
        ll = -_gamma_terms(log_k[pos], v[1] + log_dy) - constant
        if zero.any():
            ll += np.sum(_log_below(log_k[zero], v[1] + np.log(resolution)))
        return float(-ll)

    return neg_ll


def _gamma_covariance(
    neg_ll: Callable[[npt.NDArray], float],
    alpha: float,
    beta: float,
    g: npt.NDArray | None = None,
    scale: npt.NDArray | None = None,
    step: npt.NDArray | None = None,
) -> npt.NDArray | None:
    """The covariance of a fitted gamma process's ``(alpha, beta,
    gamma)`` from ``neg_ll`` of ``v = [log alpha, log beta, g]``
    (:func:`_covariance_of`); ``gamma = g / scale``."""
    g = np.zeros(0) if g is None else np.asarray(g, dtype=float)
    jac = np.array([alpha, beta])
    if scale is not None:
        jac = np.concatenate([jac, 1.0 / np.asarray(scale, dtype=float)])
    v_hat = np.concatenate([[np.log(alpha), np.log(beta)], g])
    return _covariance_of(neg_ll, v_hat, jac, step)


def _unit_steps(i: npt.ArrayLike) -> tuple[npt.NDArray, npt.NDArray]:
    """
    For each pooled increment of :func:`_increments`, its unit (numbered
    ``0, 1, ...`` over the units that have increments) and its position
    along that unit's path (``0`` for the first increment).
    """
    _, counts = np.unique(np.atleast_1d(np.asarray(i)), return_counts=True)
    counts = counts[counts >= 2] - 1
    unit = np.repeat(np.arange(len(counts)), counts)
    step = np.concatenate([np.arange(c) for c in counts])
    return unit, step


def _per_row(beta: Any, shape: tuple) -> npt.NDArray:
    """The rate ``beta`` (a number, or one a row) broadcast to ``shape``."""
    beta = np.asarray(beta, dtype=float)
    return np.broadcast_to(beta[:, None] if beta.ndim else beta, shape)


def _gauge_cell_probabilities(
    delta: npt.NDArray,
    k: npt.NDArray,
    beta: float | npt.NDArray,
    h: float,
    m: int,
) -> npt.NDArray:
    """
    Cell-to-cell step probabilities of the quantised gamma likelihood.

    For each increment (recorded difference ``delta`` between the bins,
    gamma shape ``k``), the probability that a level uniform over a cell
    of width ``h`` moves into the cell ``d = delta + r h`` above it, for
    ``r = -(m - 1), ..., m - 1``: ``(H(d + h) - 2 H(d) + H(d - h)) / h``,
    with ``H(x)`` the integral from 0 to ``x`` of the ``Gamma(k, beta)``
    CDF. Returns an array of shape ``(len(delta), 2 m - 1)``. ``beta`` is
    one rate, or one for each increment.

    ``H`` is used in the lower tail, where it is small. In the upper tail
    ``H(x)`` is ``x - k / beta`` plus a tiny remainder that its second
    difference would cancel away, so there the stencil uses that remainder,
    ``S(x) = E[(W - x)+]``, instead: the two differ by a linear function,
    which second differences ignore. Each form is evaluated only where a
    stencil needs it, and ``H(x) = 0`` (``S(x) = k / beta - x``) for
    ``x <= 0`` without special functions -- half the points of a zero
    increment.
    """
    r = np.arange(-m, m + 1)
    x = delta[:, None] + r[None, :] * h
    kk = np.broadcast_to(k[:, None], x.shape)
    bb = _per_row(beta, x.shape)
    mean = np.broadcast_to((k / beta)[:, None], x.shape)
    H = np.zeros(x.shape)
    S = mean - x
    lo = (x > 0) & (x < mean + h)
    bx = bb[lo] * x[lo]
    H[lo] = x[lo] * gammainc(kk[lo], bx) - mean[lo] * gammainc(
        kk[lo] + 1.0, bx
    )
    hi = (x > 0) & (x >= mean - h)
    bx = bb[hi] * x[hi]
    S[hi] = mean[hi] * gammaincc(kk[hi] + 1.0, bx) - x[hi] * gammaincc(
        kk[hi], bx
    )
    d2_H = H[:, 2:] - 2.0 * H[:, 1:-1] + H[:, :-2]
    d2_S = S[:, 2:] - 2.0 * S[:, 1:-1] + S[:, :-2]
    # one form per stencil, chosen by its centre
    upper = x[:, 1:-1] >= mean[:, 1:-1]
    return np.maximum(np.where(upper, d2_S, d2_H), 0.0) / h


def _gauge_point_probabilities(
    offset: npt.NDArray,
    k: npt.NDArray,
    beta: float | npt.NDArray,
    h: float,
    m: int,
) -> npt.NDArray:
    """
    The probabilities that a gamma increment of shape ``k`` from a known
    level lands in each of the ``m`` cells of width ``h`` of a bin whose
    bottom is ``offset`` above that level. Shape ``(len(offset), m)``;
    ``beta`` is one rate, or one for each increment.
    """
    x = np.maximum(offset[:, None] + np.arange(m + 1)[None, :] * h, 0.0)
    kk = np.broadcast_to(k[:, None], x.shape)
    bx = _per_row(beta, x.shape) * x
    lower = gammainc(kk, bx)
    upper = gammaincc(kk, bx)
    # differences of the CDF below the mean, of the survival function above
    # it, so neither tail cancels away
    by_cdf = lower[:, 1:] - lower[:, :-1]
    by_sf = upper[:, :-1] - upper[:, 1:]
    below = x[:, 1:] <= (k / beta)[:, None]
    return np.maximum(np.where(below, by_cdf, by_sf), 0.0)


def _quantised_log_likelihood(
    delta: npt.NDArray,
    i: npt.ArrayLike,
    gauge: float,
    m: int,
    start: float | None,
) -> Callable[[npt.NDArray, float], float]:
    """
    The log-likelihood of gauge-rounded gamma-process readings, as a
    function of the increments' shapes ``k`` (pooled order, as from
    :func:`_increments`) and the rate ``beta``: the sum over the units of
    :func:`_quantised_unit_log_likelihood` at one parameter point.
    """
    by_unit = _quantised_unit_log_likelihood(delta, i, gauge, m, start)

    def log_lik(k: npt.NDArray, beta: float) -> float:
        return float(np.sum(by_unit(k[None, :], np.array([float(beta)]))))

    return log_lik


def _quantised_unit_log_likelihood(
    delta: npt.NDArray,
    i: npt.ArrayLike,
    gauge: float,
    m: int,
    start: float | None,
) -> Callable[[npt.NDArray, npt.NDArray], npt.NDArray]:
    """
    Each unit's log-likelihood of gauge-rounded gamma-process readings,
    at rows of parameters: a function of the increments' shapes ``k``
    (``(N, n)``, one row a parameter point, the increments in pooled
    order as from :func:`_increments`) and the rates ``beta`` (``(N,)``),
    returning ``(N, units)``.

    ``delta`` holds the recorded increments (whole multiples of
    ``gauge``) and ``i`` the unit labels of the readings. Each bin is split
    into ``m`` cells, and the probability of the path is carried forward
    one reading at a time -- all units and parameter points together -- as
    a distribution over the cells of the current bin. It starts uniform
    over the first bin, or, with ``start``, at the point ``start`` above
    the first bin's bottom.
    """
    unit, step = _unit_steps(i)
    n_units = int(unit.max()) + 1
    # sort by position along the path, then unit: the recursion advances
    # every unit one reading at a time, over contiguous blocks of rows
    order = np.lexsort((unit, step))
    unit, delta = unit[order], delta[order]
    n = delta.size
    bounds = np.searchsorted(step[order], np.arange(step.max() + 2))
    h = gauge / m
    # T[a, b], the step from cell a to cell b, is the cell probability at
    # offset b - a: column b - a + m - 1
    toeplitz = np.arange(m)[None, :] - np.arange(m)[:, None] + (m - 1)
    # the first increment of each unit, from a known start, is from a point
    n_point = int(bounds[1]) if start is not None else 0
    tiny = np.finfo(float).tiny

    def log_lik(k: npt.NDArray, beta: npt.NDArray) -> npt.NDArray:
        k = np.atleast_2d(np.asarray(k, dtype=float))[:, order]
        beta = np.asarray(beta, dtype=float)
        N = len(k)
        rest = n - n_point
        b_rest = np.repeat(beta, rest)
        steps = _gauge_cell_probabilities(
            np.tile(delta[n_point:], N),
            k[:, n_point:].ravel(),
            b_rest,
            h,
            m,
        )[:, toeplitz].reshape(N, rest, m, m)
        prob = np.full((N, n_units, m), 1.0 / m)
        ll = np.zeros((N, n_units))
        for lo, hi in zip(bounds[:-1], bounds[1:]):
            u = unit[lo:hi]
            if lo < n_point:
                assert start is not None
                new = _gauge_point_probabilities(
                    np.tile(delta[lo:hi] - start, N),
                    k[:, lo:hi].ravel(),
                    np.repeat(beta, hi - lo),
                    h,
                    m,
                ).reshape(N, hi - lo, m)
            else:
                first, last = lo - n_point, hi - n_point
                new = np.einsum(
                    "Nua,Nuab->Nub", prob[:, u], steps[:, first:last]
                )
            total = new.sum(axis=2)
            ll[:, u] += np.log(np.maximum(total, tiny))
            # keep the filtered distribution, normalised so a long path
            # does not underflow; its scale is already in ``ll``
            prob[:, u] = new / np.maximum(total, tiny)[:, :, None]
        return ll

    return log_lik


class ProcessRUL:
    """Remaining-useful-life summary from a fitted process model.

    Attributes
    ----------
    rul : float
        Median remaining useful life from the current state.
    rul_interval : tuple of float
        Equal-tailed ``1 - alpha_ci`` interval for the remaining life.
    prob_already_failed : float
        ``1.0`` when the current degradation is at or beyond the threshold
        (the remaining life and its interval are then ``0``), else ``0.0``.
    alpha_ci : float
        The tail probability of ``rul_interval``.

    Examples
    --------
    ``predict_rul`` of a process model returns one. A unit that has
    degraded to 60 of a failure threshold of 100, drifting at 0.5 per
    unit time:

    >>> from surpyval.degradation import WienerProcessModel
    >>> model = WienerProcessModel(mu=0.5, sigma=1.0, threshold=100)
    >>> rul = model.predict_rul(60.0)
    >>> rul
    ProcessRUL(rul=78.06, interval=(50.7, 120.3), prob_already_failed=0)
    >>> round(rul.rul, 2)
    78.06
    """

    def __init__(
        self,
        rul: float,
        rul_interval: tuple,
        prob_already_failed: float,
        alpha_ci: float,
    ) -> None:
        self.rul = rul
        self.rul_interval = rul_interval
        self.prob_already_failed = prob_already_failed
        self.alpha_ci = alpha_ci

    def __repr__(self) -> str:
        lo, hi = self.rul_interval
        return (
            "ProcessRUL(rul={:.4g}, interval=({:.4g}, {:.4g}), "
            "prob_already_failed={:.4g})".format(
                self.rul, lo, hi, self.prob_already_failed
            )
        )

    def to_dict(self) -> dict:
        """The summary as a plain dict of native floats, ready for
        ``json.dumps`` (#666): ``rul``, ``rul_interval`` (a list of two),
        ``prob_already_failed`` and ``alpha_ci``.

        Examples
        --------
        >>> from surpyval.degradation import WienerProcessModel
        >>> model = WienerProcessModel(mu=0.5, sigma=1.0, threshold=100)
        >>> sorted(model.predict_rul(60.0).to_dict())
        ['alpha_ci', 'prob_already_failed', 'rul', 'rul_interval']
        """
        return {
            "rul": float(self.rul),
            "rul_interval": [float(v) for v in self.rul_interval],
            "prob_already_failed": float(self.prob_already_failed),
            "alpha_ci": float(self.alpha_ci),
        }


# Steps of the Wiener level's quantile search: Newton steps inside a
# bracket that each step narrows, a halving where a Newton step would leave
# it. Newton settles in a handful; the cap is only a guard, enough for
# halvings alone to close any double-precision bracket.
_LEVEL_STEPS = 200
# A quantile has settled when a step moves it by at most this fraction of
# its size (or of the level's spread, for a level near 0): a few units in
# the last place.
_LEVEL_TOL = 4.0 * np.finfo(float).eps
# Probabilities at most this many are solved one at a time on floats, which
# skips numpy's per-call cost on small arrays; more are solved together.
_LEVEL_SCALAR_MAX = 8
_INV_SQRT_2PI = 1.0 / np.sqrt(2.0 * np.pi)


def _wiener_below_and_density(
    y: Any, m: float, s: float, shift: float, log_weight: float
) -> tuple[Any, Any]:
    """P(level <= y and no crossing by t), and its density times ``s``,
    for a Wiener level given survival (see :class:`ProcessLevel`), at
    ``y`` at most the threshold: floats or arrays alike, by the same
    operations, so one value and an array of them agree to the bit."""
    a = (y - m) / s
    b = (y - m - shift) / s
    free = ndtr(a)
    image = np.exp(log_weight + log_ndtr(b))
    density = (np.exp(-0.5 * a * a) - np.exp(log_weight - 0.5 * b * b)) * (
        _INV_SQRT_2PI
    )
    return np.maximum(free - image, 0.0), density


def _wiener_quantile_one(
    target: float,
    lo: float,
    hi: float,
    m: float,
    s: float,
    shift: float,
    log_weight: float,
) -> float:
    """The level ``y`` in ``[lo, hi]`` at which the Wiener level given
    survival's ``below`` (P(level <= y and no crossing)) reaches
    ``target``, for one value on floats: Newton steps from ``lo`` on the
    closed-form density, each step narrowing the bracket, with a halving
    wherever a Newton step would leave it. :func:`_wiener_quantile_many`
    is the same search on arrays."""
    x = lo
    for _ in range(_LEVEL_STEPS):
        below, density = _wiener_below_and_density(x, m, s, shift, log_weight)
        if below < target:
            lo = x
        else:
            hi = x
        nxt = 0.5 * (lo + hi)
        if density > 0.0:
            newton = x - (below - target) * s / density
            if lo <= newton <= hi:
                nxt = newton
        if abs(nxt - x) <= _LEVEL_TOL * max(abs(nxt), s) or hi - lo <= (
            _LEVEL_TOL * max(abs(nxt), s)
        ):
            return float(nxt)
        x = nxt
    return float(0.5 * (lo + hi))


def _wiener_quantile_many(
    target: npt.NDArray,
    lo: npt.NDArray,
    hi: npt.NDArray,
    m: float,
    s: float,
    shift: float,
    log_weight: float,
) -> npt.NDArray:
    """:func:`_wiener_quantile_one` for arrays: the same steps on each
    element, stopping each once it has settled."""
    lo, hi = lo.copy(), hi.copy()
    x = lo.copy()
    out = 0.5 * (lo + hi)
    live = np.arange(x.size)
    for _ in range(_LEVEL_STEPS):
        xl, tl, lol, hil = x[live], target[live], lo[live], hi[live]
        below, density = _wiener_below_and_density(xl, m, s, shift, log_weight)
        low = below < tl
        lol = np.where(low, xl, lol)
        hil = np.where(low, hil, xl)
        nxt = 0.5 * (lol + hil)
        with np.errstate(divide="ignore", invalid="ignore"):
            newton = xl - (below - tl) * s / density
        take = (density > 0.0) & (lol <= newton) & (newton <= hil)
        nxt = np.where(take, newton, nxt)
        tol = _LEVEL_TOL * np.maximum(np.abs(nxt), s)
        done = (np.abs(nxt - xl) <= tol) | (hil - lol <= tol)
        out[live[done]] = nxt[done]
        lo[live], hi[live], x[live] = lol, hil, nxt
        out[live[~done]] = 0.5 * (lol + hil)[~done]
        live = live[~done]
        if live.size == 0:
            break
    return out


class ProcessLevel:
    """The distribution of a process model's degradation level at one time.

    ``level_at`` of a :class:`WienerProcessModel` or
    :class:`GammaProcessModel` returns one. The level is a number, not a
    time, so its functions take levels ``y``: ``sf(y)`` is the probability
    the level is above ``y`` at time ``t``, ``ff(y)`` the probability it is
    at or below ``y``, ``df(y)`` its density and ``qf(p)`` its quantile.

    For a Wiener process the level is normal, with mean ``y0 + mu *
    exposure`` and variance ``sigma**2 * exposure``; for a gamma process it
    is ``y0`` plus a gamma variable of shape ``alpha * exposure`` and rate
    ``beta``. ``exposure`` is the time from ``t0`` to ``t`` on the
    process clock: ``t - t0`` without stress, and that time scaled by the
    acceleration factor (integrated over a stress profile) with stress.

    ``level_at(..., given_survival=True)`` returns the level of a unit
    known not to have failed by ``t``: the paths that reached the
    threshold between ``t0`` and ``t`` are left out, and the rest
    renormalised, so all of its mass is below the threshold. For a gamma
    process (a rising path) that is the gamma increase truncated at the
    distance to the threshold. For a Wiener process it is the normal
    density less its reflection in the threshold (the method of images):
    with ``m = y0 + mu * exposure`` and ``s = sigma * sqrt(exposure)``,
    the density at ``y`` below the threshold ``L`` is proportional to
    ``phi((y - m) / s) - exp(2 mu (L - y0) / sigma**2) phi((y - m - 2 (L
    - y0)) / s)``, and its total is the first-passage survival. ``qf``
    is closed form for the gamma process; for the Wiener process it is
    Newton's method on ``ff`` (whose density is closed form), kept inside
    a bracket that each step narrows.

    Attributes
    ----------
    t : float
        The time the level is at.
    t0 : float
        The time of the starting level ``y0`` (0 for a new unit).
    y0 : float
        The level at ``t0``.
    exposure : float
        The process-clock time from ``t0`` to ``t``.
    family : str
        ``"normal"`` (Wiener process) or ``"gamma"`` (gamma process).
    params : dict
        The distribution's parameters: ``loc`` and ``scale`` (mean and
        standard deviation) for ``"normal"``; ``shape`` and ``rate`` of
        the increase over ``y0`` for ``"gamma"``. With ``given_survival``
        these are the distribution before the paths that failed are left
        out.
    given_survival : bool
        Whether the level is that of a unit that has not reached the
        threshold by ``t``.
    threshold : float or None
        The failure threshold the level is conditioned on, with
        ``given_survival``; ``None`` otherwise.

    Examples
    --------
    A unit drifting at 0.5 per hour with diffusion 1, measured at a level
    of 30 at 50 hours: its level at 100 hours is normal with mean 55 and
    standard deviation ``sqrt(50)``.

    >>> from surpyval.degradation import WienerProcessModel
    >>> model = WienerProcessModel(mu=0.5, sigma=1.0, threshold=100)
    >>> level = model.level_at(100.0, y0=30.0, t0=50.0)
    >>> level
    ProcessLevel(t=100, family='normal', mean=55, sd=7.071)
    >>> round(float(level.sf(60.0)), 4)  # P(above 60 at 100 hours)
    0.2398
    >>> round(float(level.qf(0.9)), 2)
    64.06

    The same unit, known still to be working at 100 hours (below a
    threshold of 60, here): the paths that reached 60 are left out.

    >>> model = WienerProcessModel(mu=0.5, sigma=1.0, threshold=60)
    >>> working = model.level_at(100.0, y0=30.0, t0=50.0, given_survival=True)
    >>> float(working.ff(60.0))
    1.0
    >>> round(float(working.qf(0.9)), 2)
    57.76
    """

    def __init__(
        self,
        t: float,
        t0: float,
        y0: float,
        exposure: float,
        family: str,
        params: dict,
        threshold: float | None = None,
    ) -> None:
        self.t = float(t)
        self.t0 = float(t0)
        self.y0 = float(y0)
        self.exposure = float(exposure)
        self.family = family
        self.params = {k: float(v) for k, v in params.items()}
        self.threshold = None if threshold is None else float(threshold)
        if self.threshold is not None and not self.y0 < self.threshold:
            raise ValueError(
                "y0 = {:.6g} is at or past the threshold {:.6g}: a unit "
                "read there has failed, so it has no level given that it "
                "has not failed. Use given_survival=False for the level "
                "of every path.".format(self.y0, self.threshold)
            )
        if self.given_survival and not self._degenerate:
            self._log_surv = self._log_survival()
            if not np.isfinite(self._log_surv):
                raise ValueError(
                    "the chance that the unit has not failed by t = {:.6g} "
                    "is 0 to double precision, so its level given "
                    "survival is not defined; use an earlier t, or "
                    "given_survival=False".format(self.t)
                )

    @property
    def given_survival(self) -> bool:
        return self.threshold is not None

    def _limit(self) -> float:
        # The threshold of a level given survival.
        if self.threshold is None:
            raise AssertionError("only a level given survival has one")
        return self.threshold

    # -- conditioned on no crossing of the threshold ------------------------

    def _wiener_terms(self) -> tuple[float, float, float, float]:
        # The free path's mean and sd, the image's extra shift 2 (L - y0)
        # and the log of its weight exp(2 mu (L - y0) / sigma**2), written
        # through the free path's parameters: mu = (m - y0) / exposure and
        # sigma**2 = s**2 / exposure.
        m, s = self.params["loc"], self.params["scale"]
        gap = self._limit() - self.y0
        log_weight = 2.0 * (m - self.y0) * gap / s**2
        return m, s, 2.0 * gap, log_weight

    def _below(self, y: npt.NDArray) -> npt.NDArray:
        """P(level <= y and no crossing by t), for y at most the
        threshold."""
        if self.family == "normal":
            m, s, shift, log_weight = self._wiener_terms()
            free = ndtr((y - m) / s)
            image = np.exp(log_weight + log_ndtr((y - m - shift) / s))
            return np.clip(free - image, 0.0, None)
        a, rate = self.params["shape"], self.params["rate"]
        return gammainc(a, rate * np.maximum(y - self.y0, 0.0))

    def _log_survival(self) -> float:
        """log P(no crossing of the threshold by t)."""
        L = self._limit()
        if self.family == "normal":
            m, s, shift, log_weight = self._wiener_terms()
            log_free = float(log_ndtr((L - m) / s))
            log_image = log_weight + float(log_ndtr((L - m - shift) / s))
            ratio = min(log_image - log_free, 0.0)
            with np.errstate(divide="ignore"):
                return log_free + float(np.log(-np.expm1(ratio)))
        with np.errstate(divide="ignore"):
            return float(np.log(self._below(np.array(L))))

    def _surviving_ff(self, y: npt.NDArray) -> npt.NDArray:
        L = self._limit()
        below = self._below(np.minimum(y, L))
        return np.minimum(below / np.exp(self._log_surv), 1.0)

    def _surviving_sf(self, y: npt.NDArray) -> npt.NDArray:
        L = self._limit()
        surv = np.exp(self._log_surv)
        above = np.clip(surv - self._below(np.minimum(y, L)), 0.0, None)
        return np.where(y >= L, 0.0, above / surv)

    def _surviving_df(self, y: npt.NDArray) -> npt.NDArray:
        L = self._limit()
        log_surv = self._log_surv
        if self.family == "normal":
            m, s, shift, log_weight = self._wiener_terms()
            free = norm.pdf((y - m) / s)
            image = np.exp(
                log_weight - 0.5 * ((y - m - shift) / s) ** 2
            ) / np.sqrt(2.0 * np.pi)
            out = np.clip(free - image, 0.0, None) / (s * np.exp(log_surv))
        else:
            # at L at most: the pdf at inf is inf - inf in scipy
            out = self._dist().pdf(np.minimum(y, L)) / np.exp(log_surv)
        return np.where(y < L, out, 0.0)

    def _surviving_qf(self, p: npt.NDArray) -> npt.NDArray:
        L = self._limit()
        with np.errstate(divide="ignore"):
            log_target = np.log(p) + self._log_surv
        if self.family == "gamma":
            a, rate = self.params["shape"], self.params["rate"]
            out = self.y0 + gammaincinv(a, np.exp(log_target)) / rate
            return np.where(np.isnan(p), np.nan, np.minimum(out, L))
        m, s, shift, log_weight = self._wiener_terms()
        # Bracket: below(y) <= Phi((y - m) / s), so the quantile is at
        # or above the free path's quantile of p * S; and below L.
        ok = np.isfinite(log_target)
        lo = np.where(ok, m + s * ndtri_exp(np.where(ok, log_target, 0.0)), L)
        lo = np.minimum(lo, L)
        target = np.exp(log_target)
        if p.size <= _LEVEL_SCALAR_MAX:
            out = np.array(
                [
                    _wiener_quantile_one(
                        float(target_i),
                        float(lo_i),
                        L,
                        m,
                        s,
                        shift,
                        log_weight,
                    )
                    for target_i, lo_i in zip(target, lo)
                ]
            ).reshape(p.shape)
        else:
            out = _wiener_quantile_many(
                target, lo, np.full_like(lo, L), m, s, shift, log_weight
            )
        out = np.where(p == 0.0, -np.inf, out)
        out = np.where(p == 1.0, L, out)
        return np.where(np.isnan(p), np.nan, out)

    def _surviving_moments(self) -> tuple[float, float]:
        """The mean and sd of the level given survival."""
        L = self._limit()
        surv = np.exp(self._log_surv)
        if self.family == "gamma":
            a, rate = self.params["shape"], self.params["rate"]
            c = rate * (L - self.y0)
            p0 = surv
            m1 = a / rate * gammainc(a + 1.0, c) / p0
            m2 = a * (a + 1.0) / rate**2 * gammainc(a + 2.0, c) / p0
            return self.y0 + m1, float(np.sqrt(max(m2 - m1**2, 0.0)))
        # In the free path's units around its mean m: X = (level - m) / s
        # is a standard normal less its image, a normal at d = shift / s
        # weighted by exp(log_weight), both cut at z = (L - m) / s. The
        # image's weighted density at z equals phi(z) (the reflection
        # identity), which the terms below use.
        m, s, shift, log_weight = self._wiener_terms()
        z = (L - m) / s
        d = shift / s
        phi = norm.pdf(z)
        big_phi = ndtr(z)
        w = np.exp(log_weight + log_ndtr(z - d))  # weight * Phi(z - d)
        # E[X; X < z] of N(0, 1) is -phi(z); of N(d, 1) it is
        # d Phi(z - d) - phi(z - d).
        e1 = (-phi - (d * w - phi)) / surv
        # E[X**2; X < z] of N(0, 1) is Phi(z) - z phi(z); of N(d, 1) it is
        # (1 + d**2) Phi(z - d) - (z + d) phi(z - d).
        e2 = (big_phi - z * phi - ((1.0 + d**2) * w - (z + d) * phi)) / surv
        var = max(float(e2 - e1**2), 0.0)
        return float(m + s * e1), float(s * np.sqrt(var))

    @property
    def _degenerate(self) -> bool:
        # No time on the clock since t0: the level is y0 exactly.
        return self.exposure == 0.0

    def _dist(self) -> Any:
        if self.family == "normal":
            return norm(loc=self.params["loc"], scale=self.params["scale"])
        return gamma_dist(
            a=self.params["shape"],
            loc=self.y0,
            scale=1.0 / self.params["rate"],
        )

    @keeps_query_shape
    def sf(self, y: npt.ArrayLike) -> npt.NDArray:
        """The probability the level is above ``y`` (``nan`` for a missing
        ``y``).

        Examples
        --------
        >>> from surpyval.degradation import GammaProcessModel
        >>> model = GammaProcessModel(alpha=2.0, beta=4.0, threshold=100)
        >>> model.level_at(200.0).sf([90.0, 100.0]).round(4)
        array([0.98  , 0.4934])
        """
        y = np.asarray(y, dtype=float)
        if self._degenerate:
            out = np.where(y < self.y0, 1.0, 0.0)
        elif self.given_survival:
            out = self._surviving_sf(y)
        else:
            out = self._dist().sf(y)
        return np.where(np.isnan(y), np.nan, out)

    @keeps_query_shape
    def ff(self, y: npt.ArrayLike) -> npt.NDArray:
        """The probability the level is at or below ``y`` (``nan`` for a
        missing ``y``).

        Examples
        --------
        >>> from surpyval.degradation import GammaProcessModel
        >>> model = GammaProcessModel(alpha=2.0, beta=4.0, threshold=100)
        >>> round(float(model.level_at(200.0).ff(100.0)), 4)
        0.5066
        """
        y = np.asarray(y, dtype=float)
        if self._degenerate:
            out = np.where(y < self.y0, 0.0, 1.0)
        elif self.given_survival:
            out = self._surviving_ff(y)
        else:
            out = self._dist().cdf(y)
        return np.where(np.isnan(y), np.nan, out)

    @keeps_query_shape
    def df(self, y: npt.ArrayLike) -> npt.NDArray:
        """The density of the level at ``y`` (``nan`` for a missing ``y``).
        Refused at ``t = t0``, where the level is ``y0`` exactly and has
        no density.

        Examples
        --------
        >>> from surpyval.degradation import WienerProcessModel
        >>> model = WienerProcessModel(mu=0.5, sigma=1.0, threshold=100)
        >>> round(float(model.level_at(100.0).df(50.0)), 4)
        0.0399
        """
        if self._degenerate:
            raise ValueError(
                "the level at t = t0 is y0 = {:.6g} exactly, so it has no "
                "density; use sf or ff, or a time after t0".format(self.y0)
            )
        y = np.asarray(y, dtype=float)
        if self.given_survival:
            return np.where(np.isnan(y), np.nan, self._surviving_df(y))
        return np.where(np.isnan(y), np.nan, self._dist().pdf(y))

    @keeps_query_shape
    def qf(self, p: npt.ArrayLike) -> npt.NDArray:
        """The quantile of the level: the level below which it is with
        probability ``p`` (``nan`` for a missing probability, and ``nan``
        with a warning for one outside [0, 1]).

        Examples
        --------
        >>> from surpyval.degradation import WienerProcessModel
        >>> model = WienerProcessModel(mu=0.5, sigma=1.0, threshold=100)
        >>> model.level_at(100.0).qf([0.05, 0.5, 0.95]).round(2)
        array([33.55, 50.  , 66.45])
        """
        p = np.asarray(p, dtype=float)
        p = np.where(warn_outside_unit_interval(p), np.nan, p)
        if self._degenerate:
            return np.where(np.isnan(p), np.nan, self.y0)
        if self.given_survival:
            return self._surviving_qf(p)
        return self._dist().ppf(p)

    def random(
        self, size: int, random_state: int | None = None
    ) -> npt.NDArray:
        """
        Draw levels at time ``t``.

        The draws are ``qf(U)`` for uniform ``U``, so the same
        ``random_state`` gives common random numbers across models.

        Parameters
        ----------
        size : int
            Number of draws.
        random_state : int or numpy.random.Generator, optional
            Seed or generator for reproducible draws. ``None`` (the
            default) seeds from numpy's global RNG.

        Returns
        -------
        numpy.ndarray
            ``size`` levels.

        Examples
        --------
        >>> from surpyval.degradation import GammaProcessModel
        >>> model = GammaProcessModel(alpha=2.0, beta=4.0, threshold=100)
        >>> model.level_at(200.0).random(3, random_state=1).round(2)
        array([100.06, 108.39,  94.7 ])
        """
        rng = as_generator(random_state)
        return self.qf(rng.uniform(size=size))

    def mean(self) -> float:
        """The mean level at time ``t``.

        Examples
        --------
        >>> from surpyval.degradation import GammaProcessModel
        >>> model = GammaProcessModel(alpha=2.0, beta=4.0, threshold=100)
        >>> model.level_at(200.0, y0=5.0, t0=10.0).mean()
        100.0
        """
        if self.given_survival and not self._degenerate:
            return self._surviving_moments()[0]
        if self._degenerate:
            return self.y0
        if self.family == "normal":
            return self.params["loc"]
        return self.y0 + self.params["shape"] / self.params["rate"]

    def _sd(self) -> float:
        if self._degenerate:
            return 0.0
        if self.given_survival:
            return self._surviving_moments()[1]
        if self.family == "normal":
            return self.params["scale"]
        return float(np.sqrt(self.params["shape"]) / self.params["rate"])

    def __repr__(self) -> str:
        given = ", given_survival=True" if self.given_survival else ""
        return (
            "ProcessLevel(t={:.4g}, family={!r}{}, mean={:.4g}, "
            "sd={:.4g})".format(
                self.t, self.family, given, self.mean(), self._sd()
            )
        )

    def to_dict(self) -> dict:
        """The distribution as a plain dict of native values, ready for
        ``json.dumps``: ``t``, ``t0``, ``y0``, ``exposure``, ``family``,
        ``params`` (a dict), ``given_survival``, ``threshold`` (``None``
        unless ``given_survival``), ``mean`` and ``sd``.

        Examples
        --------
        >>> from surpyval.degradation import WienerProcessModel
        >>> model = WienerProcessModel(mu=0.5, sigma=1.0, threshold=100)
        >>> model.level_at(100.0).to_dict()["params"]
        {'loc': 50.0, 'scale': 10.0}
        """
        return {
            "t": self.t,
            "t0": self.t0,
            "y0": self.y0,
            "exposure": self.exposure,
            "family": self.family,
            "params": dict(self.params),
            "given_survival": self.given_survival,
            "threshold": self.threshold,
            "mean": float(self.mean()),
            "sd": float(self._sd()),
        }


# --------------------------------------------------------------------------
# Shared first-passage machinery
# --------------------------------------------------------------------------


class FirstPassageProcessModel(
    ParameterBoundsMixin, InformationCriteriaMixin, SerialisableMixin
):
    """
    The machinery shared by the fitted process models.

    Both models reduce their failure-time distribution to one hook,
    ``_ff_distance(t, distance)`` -- the probability the process has
    crossed ``distance`` by time ``t``. Everything expressible in terms
    of that CDF lives here once: ``ff``/``sf``, the hazard identities,
    the bracket-and-solve quantile (each subclass supplies only its
    starting bracket via ``_quantile_hi0``), ``predict_rul`` (independent
    increments make the remaining passage over the residual distance a
    fresh copy of the same law), and the ``to_dict``/``from_dict`` pair,
    driven by ``parameter_names``. The density, the mean, sampling and the
    repr stay on the subclasses: those genuinely differ (closed form
    against numeric derivative, closed form against quadrature, Wald
    sampling against inverse-CDF).

    ``WienerProcessModel`` and ``GammaProcessModel`` carried all of this
    verbatim twice -- ``predict_rul``, ``qf`` and the wrappers were the
    largest within-file duplicates in the package.
    """

    # Subclasses set these classattrs for serialisation and messages.
    _model_tag: ClassVar[str]
    _human_name: str

    parameter_names: list
    #: ``(low, high)`` of each of ``parameter_names`` (``None``: unbounded).
    _process_bounds: tuple
    #: The model's parameters, in the order of ``parameter_names``.
    params: npt.NDArray
    threshold: float
    #: The degradation level a new unit starts at, at time zero: its life
    #: is the first passage over ``threshold - y0`` (#574).
    y0: float
    #: Stress coefficients and the reference stress, for a model fitted
    #: with ``Z``; both ``None`` otherwise.
    gamma: npt.NDArray | None
    stress_ref: npt.NDArray | None
    #: The covariate columns of a model fitted with ``fit_from_df``, by
    #: which a DataFrame ``Z`` is read; ``None`` for a model fitted from
    #: arrays.
    Z_cols: list[str] | None = None
    #: What the maximum-likelihood fit reached, one of ``MAXIMUM_STATES``
    #: (``surpyval.utils.no_maximum``), as its warnings say: set by the
    #: fit; "not applicable" for a model built from its parameters,
    #: "unknown" for one restored from a dict saved without it (#564).
    maximum: str = "not applicable"
    #: The most the log-likelihood can be below its maximum, where that is
    #: proven (0 for a closed form)
    maximum_gap: "float | None" = None

    def __init__(
        self,
        *params_then_threshold: float,
        gamma: Any = None,
        stress_ref: Any = None,
        y0: float = 0.0,
    ) -> None:
        # Subclasses define their own named-parameter __init__; this
        # signature exists so ``from_dict`` type-checks against the base.
        raise NotImplementedError

    #: The likelihood the fit maximised, ``(neg_ll, scale)`` (see
    #: :meth:`_to_search`), and the call that fitted the model, for its
    #: likelihood-ratio and bootstrap bounds; ``None`` for a model built
    #: from its parameters or restored, which offers the Wald bounds alone.
    _likelihood: tuple | None = None
    _fit_call: tuple | None = None

    @property
    def _fit_data(self) -> tuple | None:
        # what ``offered_without_data`` reads: the data the bounds refit
        return self._fit_call

    def _to_search(
        self, theta: npt.NDArray, scale: npt.NDArray | None
    ) -> npt.NDArray:
        """The parameters ``theta`` (in the order of
        :attr:`covariance_names`) in the coordinates ``v`` the fit's
        likelihood takes (``gamma = g / scale``)."""
        raise NotImplementedError

    def _fit_likelihood(self) -> tuple | None:
        """The likelihood the fit maximised (``_likelihood``); an
        unpickled model, which keeps the fit's call but not the closure,
        rebuilds it by repeating the call."""
        if self._likelihood is None and self._fit_call is not None:
            fitter, call = self._fit_call
            # (quietly: this model was fitted, on readings without a
            # maximum too where a Bayesian fit began from it)
            with ignoring_warnings(), quiet_maximum_warnings():
                self._likelihood = fitter.fit(**call)._likelihood
        return self._likelihood

    def __getstate__(self) -> dict:
        # the fit's likelihood is a closure over its data, and the
        # bounds' searches and refits are kept results: the data stay (in
        # the fit's call), and these are rebuilt from them
        state = dict(self.__dict__)
        for key in ("_likelihood", "_lr_search", "_refit_bounds"):
            state.pop(key, None)
        return state

    def __setstate__(self, state: dict) -> None:
        # A model pickled before ``y0`` existed (0.22) starts at 0, as its
        # model did and as ``from_dict`` reads a dict saved without it;
        # every method used to fail on the missing attribute (#664).
        state = dict(state)
        state.setdefault("y0", 0.0)
        self.__dict__.update(state)

    def _init_y0(self, y0: float) -> None:
        self.y0 = self._checked_y0(y0)

    def _checked_y0(self, y0: Any) -> float:
        """``y0`` as a float, refused unless it is finite and below the
        threshold (a unit starting at or past it has failed before it
        starts, and has no life to describe)."""
        try:
            value = float(y0)
        except (TypeError, ValueError):
            raise ValueError(
                "y0 must be a number, the degradation level at time zero; "
                "got {!r}".format(y0)
            ) from None
        if not np.isfinite(value):
            raise ValueError(
                "y0 must be finite, the degradation level at time zero; "
                "got {!r}".format(y0)
            )
        if value >= self.threshold:
            raise ValueError(
                "y0 = {:.6g}, the degradation level at time zero, is at or "
                "past the threshold {:.6g}: a unit that starts there has "
                "failed before it starts. Check the threshold (it is a "
                "level, not a distance from the start) or y0.".format(
                    value, self.threshold
                )
            )
        return value

    def _distance(self, y0: float | None = None) -> float:
        """The distance to the threshold from ``y0`` (the model's own
        starting level when ``None``)."""
        start = self.y0 if y0 is None else self._checked_y0(y0)
        return self.threshold - start

    def _init_stress(self, gamma: Any, stress_ref: Any) -> None:
        if (gamma is None) != (stress_ref is None):
            raise ValueError("gamma and stress_ref must be given together")
        if gamma is None:
            self.gamma = None
            self.stress_ref = None
            return
        self.gamma = np.atleast_1d(np.asarray(gamma, dtype=float))
        self.stress_ref = np.atleast_1d(np.asarray(stress_ref, dtype=float))
        if self.gamma.shape != self.stress_ref.shape or self.gamma.ndim != 1:
            raise ValueError(
                "gamma and stress_ref must be one-dimensional and the same "
                "length"
            )

    def _ff_distance(self, t: npt.ArrayLike, distance: float) -> npt.NDArray:
        raise NotImplementedError

    def _sf_distance(self, t: npt.ArrayLike, distance: float) -> npt.NDArray:
        """Survival over ``distance``; subclasses override it where ``1 - ff``
        loses the upper tail."""
        return 1.0 - self._ff_distance(t, distance)

    def _log_sf_distance(
        self, t: npt.ArrayLike, distance: float
    ) -> npt.NDArray:
        """Log survival over ``distance`` (``-inf`` once it underflows)."""
        with np.errstate(divide="ignore"):
            return np.log(self._sf_distance(t, distance))

    def _log_df0(self, t: npt.NDArray, distance: float) -> npt.NDArray:
        """Log first-passage density over ``distance`` at the reference
        stress."""
        with np.errstate(divide="ignore"):
            return np.log(self._df0(t, distance))

    def _quantile_hi0(self, distance: float) -> float:
        """Starting upper bracket for the quantile search."""
        raise NotImplementedError

    def _df0(self, t: npt.NDArray, distance: float) -> npt.NDArray:
        """First-passage density over ``distance`` at the reference stress
        (clock time)."""
        raise NotImplementedError

    def _mean0(self, distance: float) -> float:
        """Mean first-passage time over ``distance`` at the reference
        stress."""
        raise NotImplementedError

    def _random0(
        self, size: int, rng: np.random.Generator, distance: float
    ) -> npt.NDArray:
        """First-passage draws over ``distance`` at the reference stress
        (clock time)."""
        raise NotImplementedError

    # -- stress -------------------------------------------------------------

    @property
    def is_accelerated(self) -> bool:
        """True for a model fitted with a stress ``Z``."""
        return self.gamma is not None

    def acceleration_factor(self, Z: Any) -> float:
        """
        How much faster the process runs at stress ``Z`` than at the
        reference stress: ``exp(gamma' (z - stress_ref))``.

        A life at the reference stress divides by this to give the life
        at ``Z``, and a unit at ``Z`` accumulates degradation this many
        times faster.

        Parameters
        ----------
        Z : array like or DataFrame
            One stress row (``nan`` for a missing value gives ``nan``). A
            model fitted with ``fit_from_df`` also takes a one-row
            DataFrame, read by column name.
        """
        if self.gamma is None or self.stress_ref is None:
            raise ValueError(
                "This process model was fitted without stress, so it has no "
                "acceleration factor"
            )
        z = stress_row(self._covariates(Z), self.gamma.size, allow_nan=True)
        return float(np.exp(self.gamma @ (z - self.stress_ref)))

    def _covariates(self, Z: Any) -> Any:
        """``Z`` as an array; a DataFrame is read by the fitted names."""
        refit = type(self).__name__.replace("Model", "") + ".fit_from_df"
        return covariates_by_name(Z, self.Z_cols, refit)

    def _clock(self, Z: Any) -> StressClock | None:
        """The clock for stress ``Z``, validating the argument."""
        if not self.is_accelerated:
            if Z is not None:
                raise ValueError(
                    "This process model was fitted without stress; do not "
                    "pass Z."
                )
            return None
        if Z is None:
            raise ValueError(
                "This process model depends on stress; pass Z -- one stress "
                "row for a constant stress, or a StepSchedule for a stress "
                "profile."
            )
        assert self.gamma is not None
        return StressClock(
            self.acceleration_factor, self.gamma.size, self._covariates(Z)
        )

    @staticmethod
    def _missing(res: npt.NDArray, *times: npt.NDArray) -> npt.NDArray:
        """``res`` with ``nan`` wherever a time is ``nan`` -- the calendar
        time, or the clock time, which a missing stress makes ``nan``. The
        first-passage hooks read a ``nan`` time as not yet positive, so
        without this it gave ``sf = 1`` and ``ff = df = 0``."""
        missing = np.zeros(np.shape(res), dtype=bool)
        for t in times:
            missing |= np.isnan(np.asarray(t, dtype=float))
        return np.where(missing, np.nan, res)

    def _stress_repr(self) -> str:
        if self.gamma is None or self.stress_ref is None:
            return ""
        return (
            "Stress coefficients : {}\n"
            "Reference stress    : {}\n".format(
                np.array2string(self.gamma, precision=6),
                np.array2string(self.stress_ref, precision=6),
            )
        )

    def _y0_repr(self) -> str:
        return f"Start level (y0)    : {self.y0:.6g}\n"

    def _mean_label(self) -> str:
        mean = self._mean0(self._distance())
        if self.is_accelerated:
            return f"Mean life (ref.)    : {mean:.6g}"
        return f"Mean time to failure: {mean:.6g}"

    # -- inference (#666) ---------------------------------------------------

    #: The covariance of the fitted parameters (see :meth:`covariance`),
    #: set by the fit; ``None`` for a model built from its parameters.
    _covariance: npt.NDArray | None = None

    @property
    def covariance_names(self) -> list[str]:
        """The names of the rows (and columns) of :meth:`covariance`, in
        its order, which :meth:`param_cb` takes: the model's parameters
        (``parameter_names``), then, for a model fitted with stress, the
        stress coefficients ``gamma`` -- by the covariate column names of
        a model fitted with ``fit_from_df``, else ``gamma_0``,
        ``gamma_1``, ...

        Examples
        --------
        >>> from surpyval.degradation import WienerProcessModel
        >>> WienerProcessModel(0.5, 1.0, threshold=100).covariance_names
        ['mu', 'sigma']
        """
        names = list(self.parameter_names)
        if self.gamma is not None:
            cols = self.Z_cols
            if cols is not None and len(cols) == self.gamma.size:
                names += [str(c) for c in cols]
            else:
                names += [f"gamma_{j}" for j in range(self.gamma.size)]
        return names

    def _declared_bounds(self) -> list:
        """The process's ranges (:attr:`_process_bounds`), then the stress
        coefficients, unbounded."""
        k = len(self.covariance_names) - len(self.parameter_names)
        return [*self._process_bounds, *[(None, None)] * k]

    def _estimates(self) -> npt.NDArray:
        """The fitted parameters in the order of :attr:`covariance_names`."""
        values = [float(getattr(self, n)) for n in self.parameter_names]
        if self.gamma is not None:
            values += list(self.gamma)
        return np.asarray(values, dtype=float)

    def _with_estimates(self, values: npt.NDArray) -> FirstPassageProcessModel:
        """A copy of this model with the parameters ``values`` (in the
        order of :attr:`covariance_names`), for the delta method."""
        k = len(self.parameter_names)
        model = type(self).__new__(type(self))
        model.__dict__.update(self.__dict__)
        model.__dict__.pop("_lr_search", None)
        model.__dict__.pop("_refit_bounds", None)
        for name, value in zip(self.parameter_names, values[:k]):
            setattr(model, name, float(value))
        model.params = np.asarray(values[:k], dtype=float)
        if self.gamma is not None:
            model.gamma = np.asarray(values[k:], dtype=float)
        return model

    @says_its_state
    def covariance(self) -> npt.NDArray:
        """
        The covariance of the fitted parameters, in the order of
        :attr:`covariance_names`: the inverse of the observed information
        (the numerical Hessian of the log-likelihood of the increments at
        the fitted maximum, taken in the coordinates the fit searched and
        carried to the parameters by the delta method). The starting level
        ``y0`` is not a parameter of the likelihood and is held fixed.

        Raises a ``ValueError`` where there is none: a model built from its
        parameters, restored from a dict saved without it, or fitted where
        the likelihood has no finite maximum or its information could not
        be inverted.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval.degradation import WienerProcess
        >>> rng = np.random.default_rng(1)
        >>> t = np.tile(np.arange(0, 110, 10.0), 5)
        >>> i = np.repeat(np.arange(5), 11)
        >>> steps = rng.normal(0.5 * 10, 1.0 * np.sqrt(10), size=(5, 10))
        >>> y = np.hstack([np.r_[0.0, np.cumsum(s)] for s in steps])
        >>> model = WienerProcess.fit(t, y, i, threshold=100)
        >>> model.covariance().shape
        (2, 2)
        """
        if self._covariance is None:
            if self.maximum == "no finite maximum":
                why = "its likelihood has no finite maximum"
            elif self.maximum in (*PASSED_CHECKS, "unverified"):
                why = (
                    "the observed information at the fit could not be "
                    "evaluated or inverted"
                )
            else:
                why = (
                    "it was built from its parameters, or restored from a "
                    "dict saved without its covariance; refit it to the data"
                )
            raise ValueError(
                f"This {self._human_name} model has no parameter "
                f"covariance: {why}."
            )
        return np.array(self._covariance, dtype=float)

    @says_its_state
    def standard_errors(self) -> npt.NDArray:
        """
        The standard errors of the fitted parameters, the square roots of
        the diagonal of :meth:`covariance`, in the order of
        :attr:`covariance_names`; ``nan`` where a variance is not
        positive. Raises the ``ValueError`` of :meth:`covariance` where
        the model has none.
        """
        return standard_errors_of(self.covariance())

    #: The bound methods a fitted model's ``param_cb`` and ``cb`` offer.
    _bound_methods = ("wald", "lr", "bootstrap", "bca")

    def _check_method(self, name: str, method: Any) -> str:
        """``method`` as offered (:func:`check_bound_method`): a model
        without its data (built from its parameters or restored) offers
        the Wald bound alone, from its stored covariance."""
        from surpyval.univariate.regression._inference import (
            offered_without_data,
        )

        offered, reasons = offered_without_data(
            self, name, self._bound_methods
        )
        return check_bound_method(self, name, method, offered, **reasons)

    @wald_needs_a_maximum
    def param_cb(
        self,
        name: str,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "wald",
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> npt.NDArray:
        """
        A confidence bound on one fitted parameter.

        ``method="wald"`` (the default): from :meth:`standard_errors`, on
        a scale that keeps it in the parameter's support: the log of a
        positive parameter (the drift ``mu`` and diffusion ``sigma``, or
        ``alpha`` and ``beta``) and the natural scale of a stress
        coefficient. Where the variance is not positive the bound is
        ``nan``, with a warning saying why.

        ``method="lr"``: the profile-likelihood interval, ``{value :
        2[l_hat - l_profile(value)] <= c}`` with ``c`` the chi-squared
        critical value with one degree of freedom (Meeker & Escobar 1998,
        section 8.3 and Appendix B), over the likelihood of the increments
        the fit maximised.

        ``method="bootstrap"`` and ``"bca"``: the percentile and BCa
        intervals of the path bootstrap, the units' paths drawn with
        replacement, each with all its readings (a path drawn twice is two
        units), and the model refitted to each as it was fitted (``n_boot``
        refits, seeded by ``random_state``; Davison & Hinkley 1997,
        sections 3.8 and 5.3). With fewer than 10 units they are too
        narrow, and a warning says by how much.

        A model built from its parameters, or restored from a dict, keeps
        no data, and offers the Wald bound alone (from a stored
        covariance).

        Parameters
        ----------
        name : str
            The parameter, one of :attr:`covariance_names`.
        alpha_ci : float, optional
            The total tail probability: 0.05 (the default) gives a 95%
            bound.
        bound : {'two-sided', 'lower', 'upper'}, optional
            Two-sided bounds are returned as ``[lower, upper]``.
        method : {'wald', 'lr', 'bootstrap', 'bca'}, optional
            The kind of bound, as above. Default ``'wald'``.
        n_boot : int, optional
            The number of bootstrap refits. Default 1000.
        random_state : int or numpy.random.Generator, optional
            The seed or generator of the resampling.

        Returns
        -------
        numpy.ndarray
            The bound(s) on the parameter.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval.degradation import WienerProcess
        >>> rng = np.random.default_rng(1)
        >>> t = np.tile(np.arange(0, 110, 10.0), 5)
        >>> i = np.repeat(np.arange(5), 11)
        >>> steps = rng.normal(0.5 * 10, 1.0 * np.sqrt(10), size=(5, 10))
        >>> y = np.hstack([np.r_[0.0, np.cumsum(s)] for s in steps])
        >>> model = WienerProcess.fit(t, y, i, threshold=100)
        >>> model.param_cb("mu", method="lr").round(4)
        array([0.4099, 0.5673])
        """
        check_alpha_ci(alpha_ci)
        check_option("bound", bound, BOUNDS)
        names = self.covariance_names
        check_option("name", name, names)
        method = self._check_method("param_cb", method)
        warn_past_tested(alpha_ci, method)
        idx = names.index(name)
        if method == "lr":
            from . import _process_bounds as bounds_of

            return bounds_of.lr_param_cb(self, name, alpha_ci, bound)
        if method != "wald":
            from . import _process_bounds as bounds_of

            return bounds_of.boot(
                self,
                method,
                lambda fit: fit._estimates()[idx],
                alpha_ci,
                bound,
                n_boot,
                random_state,
            )
        var = float(self.covariance()[idx, idx])
        positive = idx < len(self.parameter_names)
        return wald_bound_on_support(
            float(self._estimates()[idx]),
            var,
            0.0 if positive else None,
            None,
            alpha_ci,
            bound,
            name=name,
        )

    @wald_needs_a_maximum
    def cb(
        self,
        x: npt.ArrayLike,
        Z: Any = None,
        on: str = "sf",
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        *,
        y0: float | None = None,
        method: str = "wald",
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> npt.NDArray:
        """
        Confidence bounds on the first-passage ``sf``, ``ff`` or ``Hf`` at
        times ``x``. The starting level ``y0`` is held fixed.

        ``method="wald"`` (the default): by the delta method from
        :meth:`covariance`, formed on the logit of ``ff`` so they stay in
        [0, 1] (as the univariate models' Wald bands).

        ``method="lr"``: the likelihood-ratio bound, the extreme of ``Hf``
        at each time over the region ``{deviance <= c}``, ``c`` the
        chi-squared critical value with one degree of freedom (Meeker &
        Escobar 1998, section 8.3.2), mapped to ``sf`` and ``ff``.

        ``method="bootstrap"`` and ``"bca"``: the percentile and BCa
        intervals of the path bootstrap (see :meth:`param_cb`).

        Parameters
        ----------
        x : array_like
            The times.
        Z : optional
            The stress, as for :meth:`ff`.
        on : {'sf', 'ff', 'Hf'}, optional
            The function to bound (``'R'`` and ``'F'`` are accepted for
            ``'sf'`` and ``'ff'``). Default ``'sf'``.
        alpha_ci : float, optional
            The total tail probability. Default 0.05.
        bound : {'two-sided', 'lower', 'upper'}, optional
            Two-sided bounds put ``[lower, upper]`` on the last axis, with
            ``alpha_ci / 2`` in each tail. Default ``'two-sided'``.
        y0 : float, optional
            The starting level, as for :meth:`ff`.
        method : {'wald', 'lr', 'bootstrap', 'bca'}, optional
            The kind of bound, as above. Default ``'wald'``.
        n_boot : int, optional
            The number of bootstrap refits. Default 1000.
        random_state : int or numpy.random.Generator, optional
            The seed or generator of the resampling.

        Returns
        -------
        numpy.ndarray
            The bound(s), the shape of ``x`` (with a last axis of 2 for
            two-sided bounds).
        """
        check_option("on", on, ("sf", "R", "ff", "F", "Hf"))
        on = {"R": "sf", "F": "ff"}.get(on, on)
        check_alpha_ci(alpha_ci)
        check_option("bound", bound, BOUNDS)
        method = self._check_method("cb", method)
        warn_past_tested(alpha_ci, method)
        x_arr = np.asarray(x, dtype=float)
        flat = np.atleast_1d(x_arr).ravel()
        shape = x_arr.shape + ((2,) if bound == "two-sided" else ())
        # the starting level is held fixed, the refits' included
        y0 = self.y0 if y0 is None else y0
        if method != "wald":
            from . import _process_bounds as bounds_of

            # a missing time has a missing bound
            out = np.full(
                (flat.size, 2 if bound == "two-sided" else 1), np.nan
            )
            at = flat[~np.isnan(flat)]
            if at.size == 0:
                return out.reshape(shape)[()]
            if method == "lr":
                cb = bounds_of.lr_cb(self, at, Z, y0, on, alpha_ci, bound)
            else:
                cb = bounds_of.boot(
                    self,
                    method,
                    lambda fit: getattr(fit, on)(at, Z, y0=y0),
                    alpha_ci,
                    bound,
                    n_boot,
                    random_state,
                )
            out[~np.isnan(flat)] = np.reshape(cb, (at.size, -1))
            return out.reshape(shape)[()]
        cov = self.covariance()
        sf_hat = np.atleast_1d(self.sf(flat, Z, y0=y0))
        ff_hat = np.atleast_1d(self.ff(flat, Z, y0=y0))

        # The standard error of sf, which is that of ff: differenced on
        # the smaller of the two at each time, which keeps its digits.
        # Differenced on sf near 1, the difference was rounding noise
        # wherever ff is below about 1e-9, and the band read 1 at isolated
        # points there (and so on ff near 1).
        on_ff = ff_hat <= sf_hat

        def small_of(values: npt.NDArray) -> npt.NDArray:
            model = self._with_estimates(values)
            ff = np.atleast_1d(model.ff(flat, Z, y0=y0))
            sf = np.atleast_1d(model.sf(flat, Z, y0=y0))
            return np.where(on_ff, ff, sf)

        with np.errstate(all="ignore"):
            se = delta_method_se(
                small_of, self._estimates(), cov, scale_free=True
            )
        out = sf_link_bound(
            sf_hat, se, alpha_ci, bound, "logit", ff_hat=ff_hat, on=on
        )
        return out.reshape(shape)[()]

    @keeps_query_shape
    @wald_needs_a_maximum
    def quantile_cb(
        self,
        p: npt.ArrayLike,
        Z: Any = None,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        *,
        y0: float | None = None,
        method: str = "wald",
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> npt.NDArray:
        """
        Confidence bounds on the quantiles :meth:`qf` of the first-passage
        time (the B10 life at ``p=0.1``). The starting level ``y0`` is held
        fixed.

        ``method="wald"`` (the default) is the delta method from
        :meth:`covariance`, on the log of the time; ``"lr"`` the extremes
        of the quantile over the likelihood-ratio region (Meeker and
        Escobar 1998, section 8.3), and ``"bootstrap"`` and ``"bca"`` the
        intervals of the path bootstrap, as for :meth:`param_cb`. An upper
        likelihood-ratio bound is ``inf`` where the data do not rule out a
        unit in ``p`` never crossing the threshold.

        Parameters
        ----------
        p : array_like
            The probabilities, in (0, 1); ``nan`` elsewhere.
        Z, y0 : optional
            The stress and the starting level, as for :meth:`qf`.
        alpha_ci, bound, method, n_boot, random_state : optional
            As for :meth:`cb`.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval.degradation import WienerProcess
        >>> rng = np.random.default_rng(1)
        >>> t = np.tile(np.arange(0, 110, 10.0), 5)
        >>> i = np.repeat(np.arange(5), 11)
        >>> steps = rng.normal(0.5 * 10, 1.0 * np.sqrt(10), size=(5, 10))
        >>> y = np.hstack([np.r_[0.0, np.cumsum(s)] for s in steps])
        >>> model = WienerProcess.fit(t, y, i, threshold=100)
        >>> model.qf(0.1).round(1)
        np.float64(172.9)
        >>> model.quantile_cb(0.1).round(1)
        array([149. , 200.5])
        """
        check_alpha_ci(alpha_ci)
        method = self._check_life_bound("quantile_cb", method, alpha_ci, bound)
        from ._process_bounds import life_bounds

        u = np.asarray(p, dtype=float).reshape(-1)
        warn_outside_unit_interval(u, "quantile_cb", closed=False)
        # (0 and 1 are the ends of the support, which are not bounded)
        u = np.where((u > 0) & (u < 1), u, np.nan)
        y0 = self.y0 if y0 is None else y0
        return life_bounds(
            self,
            lambda model: model.qf(u, Z, y0=y0),
            u.size,
            method,
            alpha_ci,
            bound,
            n_boot,
            random_state,
            [f"p = {v:g}" for v in u],
        )

    @wald_needs_a_maximum
    def mean_cb(
        self,
        Z: Any = None,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        *,
        y0: float | None = None,
        method: str = "wald",
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> npt.NDArray:
        """
        Confidence bounds on :meth:`mean`, the mean time to failure; the
        rest is as for :meth:`quantile_cb`. The mean of a Wiener process is
        infinite at a drift of 0, so its upper likelihood-ratio bound is
        ``inf`` where the data do not rule that out.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval.degradation import GammaProcess
        >>> rng = np.random.default_rng(1)
        >>> t = np.tile(np.arange(0, 60, 10.0), 5)
        >>> i = np.repeat(np.arange(5), 6)
        >>> steps = rng.gamma(4.0, 1.0, size=(5, 5))
        >>> y = np.hstack([np.r_[0.0, np.cumsum(s)] for s in steps])
        >>> model = GammaProcess.fit(t, y, i, threshold=40)
        >>> round(model.mean(), 1)
        111.0
        >>> model.mean_cb().round(1)
        array([ 91.8, 134.2])
        """
        check_alpha_ci(alpha_ci)
        method = self._check_life_bound("mean_cb", method, alpha_ci, bound)
        from ._process_bounds import life_bounds

        y0 = self.y0 if y0 is None else y0
        return life_bounds(
            self,
            lambda model: model.mean(Z, y0=y0),
            1,
            method,
            alpha_ci,
            bound,
            n_boot,
            random_state,
            ["the mean life"],
        )[0]

    def _check_life_bound(
        self, name: str, method: Any, alpha_ci: float, bound: str
    ) -> str:
        """The kind of bound asked of ``quantile_cb`` or ``mean_cb``."""
        check_alpha_ci(alpha_ci)
        check_option("bound", bound, BOUNDS)
        method = self._check_method(name, method)
        warn_past_tested(alpha_ci, method, depth=1)
        return method

    # -- information criteria (#711) ----------------------------------------

    def _set_fit_stats(self, neg_ll: float, n_increments: int) -> None:
        """Record the fit's negative log-likelihood at its estimates and
        the number of increments it was fitted to (the sample size of
        :meth:`bic` and :meth:`aic_c`)."""
        self._neg_ll = float(neg_ll)
        self._ic_n = float(n_increments)

    def _no_likelihood(self) -> ValueError:
        return ValueError(
            f"This {self._human_name} model has no likelihood: it was "
            "built from its parameters, or restored from a dict saved "
            "without it; refit it to the data for neg_ll, aic and bic."
        )

    def _ic_k(self) -> int:
        # The estimated parameters: the model's, and the stress
        # coefficients of a model fitted with stress; y0 is not a
        # parameter of the likelihood.
        return len(self.covariance_names)

    def _ic_sample_size_from_data(self) -> float:
        # Reached only when the fit recorded no sample size.
        raise self._no_likelihood()

    def neg_ll(self) -> float:
        """
        The negative log-likelihood of the fitted model: that of the
        increments between each unit's readings, at the fitted
        parameters (and stress coefficients). Raises a ``ValueError`` for
        a model built from its parameters, or restored from a dict saved
        without it.

        The likelihood is of the increments ``dy``, so two process models
        fitted to the same readings -- a Wiener and a gamma process on the
        same paths -- can be ranked by :meth:`aic` or :meth:`bic`. A gamma
        process fitted with ``gauge`` (the probability of the rounded
        readings) or with zero increments censored at a ``resolution``
        has a likelihood partly or wholly of probabilities, not
        densities: compare it only with fits of the same kind to the
        same readings.

        Examples
        --------
        Five units whose wear grows in skewed gamma increments (mean 0.5
        per unit time), fitted as a Wiener and as a gamma process: the
        gamma process has the lower AIC.

        >>> import numpy as np
        >>> from surpyval.degradation import GammaProcess, WienerProcess
        >>> rng = np.random.default_rng(1)
        >>> t = np.tile(np.arange(0, 110, 10.0), 5)
        >>> i = np.repeat(np.arange(5), 11)
        >>> steps = rng.gamma(shape=0.2 * 10, scale=2.5, size=(5, 10))
        >>> y = np.hstack([np.r_[0.0, np.cumsum(s)] for s in steps])
        >>> wiener = WienerProcess.fit(t, y, i, threshold=100)
        >>> gamma = GammaProcess.fit(t, y, i, threshold=100)
        >>> round(wiener.neg_ll(), 2), round(gamma.neg_ll(), 2)
        (118.06, 112.01)
        >>> round(wiener.aic(), 2), round(gamma.aic(), 2)
        (240.12, 228.01)
        """
        value = getattr(self, "_neg_ll", None)
        if value is None:
            raise self._no_likelihood()
        return float(value)

    def aic(self) -> float:
        """
        Akaike's information criterion, ``2 k + 2 neg_ll()``, with ``k``
        the number of estimated parameters: the two of the process, and
        the stress coefficients of a model fitted with stress (the
        starting level ``y0`` is not counted). Lower is better. Raises the
        ``ValueError`` of :meth:`neg_ll` where the model has no
        likelihood.
        """
        return float(super().aic())

    def bic(self) -> float:
        """
        The Bayesian information criterion, ``k ln n + 2 neg_ll()``, with
        the ``k`` of :meth:`aic` and ``n`` the number of increments the
        model was fitted to (one fewer than each unit's readings, summed
        over the units). Lower is better. Raises the ``ValueError`` of
        :meth:`neg_ll` where the model has no likelihood.
        """
        return float(super().bic())

    def aic_c(self) -> float:
        """
        The small-sample corrected AIC, ``aic() + (2k^2 + 2k) / (n - k -
        1)``, with the ``k`` of :meth:`aic` and the ``n`` of :meth:`bic`;
        ``nan`` where ``n <= k + 1``, as on every other model.
        """
        return float(super().aic_c())

    # -- serialisation ------------------------------------------------------

    def _maximum_exists(self) -> tuple[bool | None, str]:
        """Whether the likelihood that this model was fitted by has a
        highest point (``_process_proof``): ``True``; ``False``, proven,
        with the reason; or ``None``, not known, with what is missing."""
        call = getattr(self, "_fit_call", None)
        if call is None:
            return None, "not fitted, or restored without its data"
        fitter, given = call
        if fitter not in (GammaProcess, WienerProcess):
            return None, "a process of the user's own"
        if given.get("gauge") is not None:
            return None, "readings off a gauge"
        x, y, i = given["x"], given["y"], given["i"]
        dt, dy, z = _increments_and_stress(x, y, i, given.get("Z"))

        def exact() -> Any:
            return exact_increments(x, y, i)

        if fitter is GammaProcess:
            resolution = given.get("resolution")
            return gamma_exists(dt, dy, dy == 0, resolution, z, exact)
        if z is not None:
            return wiener_exists(dt, dy, z, exact)
        # (the fit refuses a sigma of 0)
        return True, ""

    def _maximum_check(self, cells: int = 200_000) -> MaximumCheck:
        """The proof, limited by a count of ``cells`` (seconds, with three
        stresses), that this fit is the maximum of its likelihood
        (``_process_proof``, ``_zero_proof``). The model is left as it is."""
        known = MaximumCheck.not_known
        call = getattr(self, "_fit_call", None)
        if call is None:
            return known("not fitted, or restored without its data")
        fitter, given = call
        if fitter not in (GammaProcess, WienerProcess):
            return known("a process of the user's own")
        if given.get("gauge") is not None:
            return known("no ceiling is known for readings off a gauge")
        if self.maximum not in PASSED_CHECKS:
            return known("the fit is not at a peak that passes its checks")
        dt, dy, z = _increments_and_stress(
            given["x"], given["y"], given["i"], given.get("Z")
        )
        whole = "all parameter values are covered by cells, each with a floor"
        if fitter is GammaProcess and np.any(dy == 0):
            if z is not None:
                return known(
                    "no ceiling is known for increments of 0 with a stress"
                )
            gap = prove_zeros(
                dt,
                dy,
                GammaProcess._zero_increments(dy, given.get("resolution"))[1],
                (float(self.params[0]), float(self.params[1])),
                _log_below,
            )
            if gap is None or gap > PROVEN_WITHIN:
                return known("the triangles did not settle it")
            return MaximumCheck.proven(gap, whole, exists=None)
        if z is None:
            return known("rounding hides too much of the likelihood")
        s, _, scale = _stress_design(z, given.get("stress_ref"))
        likelihood = (Gamma if fitter is GammaProcess else Wiener)(dt, dy, s)
        g = np.asarray(self.gamma, dtype=float) * scale
        at, gap = prove(likelihood, g, cells)
        if not np.array_equal(at, g):
            by = likelihood.value(g)[0] - likelihood.value(at)[0]
            return MaximumCheck.beaten(
                (at / scale).tolist(),
                by / likelihood.scale,
                "params are the coefficients gamma of the stresses alone: the "
                "likelihood has another, higher peak there",
            )
        if gap is None or gap > PROVEN_WITHIN:
            return known("the cells ran out before all were settled")
        return MaximumCheck.proven(gap, whole, exists=None)

    def to_dict(self) -> dict:
        """Serialise this fitted process model to a plain dict (with the
        parameter covariance of a fitted model, so a restored one keeps
        :meth:`covariance`, :meth:`param_cb` and :meth:`cb`)."""
        out: dict = {"model": self._model_tag}
        for name in self.parameter_names:
            out[name] = getattr(self, name)
        out["threshold"] = self.threshold
        out["y0"] = self.y0
        if self.gamma is not None and self.stress_ref is not None:
            out["gamma"] = self.gamma.tolist()
            out["stress_ref"] = self.stress_ref.tolist()
        if self.Z_cols is not None:
            out["Z_cols"] = list(self.Z_cols)
        if self._covariance is not None:
            out["covariance"] = np.asarray(
                self._covariance, dtype=float
            ).tolist()
        if getattr(self, "_neg_ll", None) is not None:
            # The keys every model's dict stores them under (#605): the
            # restored model keeps neg_ll, aic and bic.
            out["_neg_ll"] = float(self._neg_ll)
            out["ic_n"] = self._ic_n
        out.update(maximum_entry(self.maximum, self.maximum_gap))
        return stamp_schema(out)

    @classmethod
    def from_dict(cls, model_dict: dict) -> FirstPassageProcessModel:
        """Rebuild a fitted process model from a :meth:`to_dict` dict (one
        saved before ``y0`` was stored starts at 0, as its model did)."""
        require_model_tag(
            model_dict,
            cls._model_tag,
            f"a {cls._human_name} model",
        )
        model = cls(
            *(model_dict[name] for name in cls.parameter_names),
            model_dict["threshold"],
            gamma=model_dict.get("gamma"),
            stress_ref=model_dict.get("stress_ref"),
            y0=model_dict.get("y0", 0.0),
        )
        model.Z_cols = model_dict.get("Z_cols")
        model.maximum = restored_maximum(model_dict)
        model.maximum_gap = restored_gap(model_dict)
        if model_dict.get("covariance") is not None:
            model._covariance = np.asarray(
                model_dict["covariance"], dtype=float
            )
        if model_dict.get("_neg_ll") is not None:
            model._set_fit_stats(model_dict["_neg_ll"], model_dict["ic_n"])
        return model

    # -- the failure-time distribution --------------------------------------

    @keeps_query_shape
    def ff(
        self, x: npt.ArrayLike, Z: Any = None, *, y0: float | None = None
    ) -> npt.NDArray:
        """
        Failure (CDF) of the first-passage time to the threshold.

        For a model fitted with stress, ``Z`` is required: one stress row for a
        constant stress, or a
        :class:`~surpyval.univariate.regression.tvc_schedule.StepSchedule` for
        a stress profile; a model fitted with ``fit_from_df`` also takes a
        one-row DataFrame, read by column name. ``y0`` is the degradation
        level the unit starts at, at time zero, for a unit whose starting
        level is known (default: the model's ``y0``); it must be below the
        threshold. The same applies to every method below. A missing
        (``nan``) time or stress gives ``nan``.
        """
        clock = self._clock(Z)
        distance = self._distance(y0)
        t_in = np.asarray(x, dtype=float)
        tt = t_in if clock is None else clock.tau(t_in)
        res = self._missing(self._ff_distance(tt, distance), t_in, tt)
        return res

    @keeps_query_shape
    def sf(
        self, x: npt.ArrayLike, Z: Any = None, *, y0: float | None = None
    ) -> npt.NDArray:
        """Survival function of the first-passage time."""
        clock = self._clock(Z)
        distance = self._distance(y0)
        t_in = np.asarray(x, dtype=float)
        tt = t_in if clock is None else clock.tau(t_in)
        res = self._missing(self._sf_distance(tt, distance), t_in, tt)
        return res

    @keeps_query_shape
    def df(
        self, x: npt.ArrayLike, Z: Any = None, *, y0: float | None = None
    ) -> npt.NDArray:
        """
        Density of the first-passage time. Under a stress path it is the
        reference-stress density at the clock time ``tau(x)`` times the
        clock's rate, ``AF`` of the stress in force at ``x``.
        """
        clock = self._clock(Z)
        distance = self._distance(y0)
        tt = np.asarray(x, dtype=float)
        if clock is None:
            res = self._missing(self._df0(tt, distance), tt)
        else:
            tau = clock.tau(tt)
            res = self._missing(
                self._df0(tau, distance) * clock.rate_at(tt), tt, tau
            )
        return res

    @keeps_query_shape
    def hf(
        self, x: npt.ArrayLike, Z: Any = None, *, y0: float | None = None
    ) -> npt.NDArray:
        """Hazard function of the first-passage time."""
        clock = self._clock(Z)
        distance = self._distance(y0)
        tt = np.asarray(x, dtype=float)
        tau = tt if clock is None else clock.tau(tt)
        # In log space: far in the upper tail the density and the survival
        # both underflow to zero, and their plain ratio is 0/0 = nan, while
        # the hazard itself stays finite.
        log_df = self._log_df0(tau, distance)
        log_sf = self._log_sf_distance(tau, distance)
        # (a zero density with a positive survival -- e.g. before t = 0 --
        # is a zero hazard; where both have underflowed the ratio is
        # unknown, nan)
        with np.errstate(invalid="ignore"):
            res = np.where(
                np.isneginf(log_df) & ~np.isneginf(log_sf),
                0.0,
                np.exp(log_df - log_sf),
            )
        if clock is not None:
            res = res * clock.rate_at(tt)
        res = self._missing(res, tt, tau)
        return res

    @keeps_query_shape
    def Hf(
        self, x: npt.ArrayLike, Z: Any = None, *, y0: float | None = None
    ) -> npt.NDArray:
        """Cumulative hazard of the first-passage time."""
        clock = self._clock(Z)
        distance = self._distance(y0)
        t_in = np.asarray(x, dtype=float)
        tt = t_in if clock is None else clock.tau(t_in)
        # 0.0 - log sf, not -log sf: where sf is 1 (before any wear can
        # reach the threshold) -0.0 would be returned (#746).
        res = self._missing(
            0.0 - self._log_sf_distance(tt, distance), t_in, tt
        )
        return res

    @keeps_query_shape
    def qf(
        self, p: npt.ArrayLike, Z: Any = None, *, y0: float | None = None
    ) -> npt.NDArray:
        """Quantile (inverse CDF) of the first-passage time (``nan`` for a
        missing probability or stress, and ``nan`` with a warning for a
        probability outside [0, 1], as every model's ``qf`` gives; #611)."""
        clock = self._clock(Z)
        distance = self._distance(y0)
        p = np.asarray(p, dtype=float)
        # It was 0 below 0 and inf above 1, in silence.
        p = np.where(warn_outside_unit_interval(p), np.nan, p)
        out = self._quantiles(p, distance)
        if clock is not None:
            out = clock.inverse(out)
        return out

    def mean(self, Z: Any = None, *, y0: float | None = None) -> float:
        """
        Mean time to failure. At a constant stress it is the
        reference-stress mean divided by the acceleration factor; under a
        stress profile it is the integral of the survival function.
        ``y0`` is as for :meth:`ff`.
        """
        clock = self._clock(Z)
        distance = self._distance(y0)
        if clock is None:
            return self._mean0(distance)
        if clock.rate is not None:
            return self._mean0(distance) / clock.rate
        # As in the gamma process's ``_mean0``: integrate where ``sf``
        # falls (between its extreme quantiles, split at the interior ones
        # and at the profile's steps) rather than over (0, inf), which
        # misses a sharp drop.
        qs = np.atleast_1d(
            self.qf(
                [1e-12, 0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 1.0 - 1e-10],
                Z,
                y0=y0,
            )
        )
        lo, hi = float(qs[0]), float(qs[-1])
        if not np.isfinite(hi):
            return np.inf
        assert clock.schedule is not None
        steps = clock.schedule.edges
        steps = steps[np.isfinite(steps) & (steps > lo) & (steps < hi)]
        edges = np.unique(np.concatenate([qs, steps]))
        total = lo
        for a, b in zip(edges[:-1], edges[1:]):
            val, _ = quad(
                lambda t: float(np.ravel(self.sf(t, Z, y0=y0))[0]),
                float(a),
                float(b),
                limit=200,
            )
            total += val
        return float(total)

    def random(
        self,
        size: int,
        Z: Any = None,
        random_state: int | None = None,
        *,
        y0: float | None = None,
    ) -> npt.NDArray:
        """
        Draw first-passage (failure) times from the fitted model.

        Parameters
        ----------
        size : int
            Number of draws.
        Z : array like or StepSchedule, optional
            The stress, for a model fitted with ``Z`` (required then);
            each reference-stress draw is carried to calendar time along
            its clock.
        random_state : int or numpy.random.Generator, optional
            Seed or generator for reproducible draws. ``None`` (the default)
            seeds from numpy's global RNG, so ``np.random.seed`` controls it.
        y0 : float, optional
            The degradation level the units start at, at time zero.
            Default: the model's ``y0``.
        """
        clock = self._clock(Z)
        distance = self._distance(y0)
        rng = as_generator(random_state)
        draws = self._random0(size, rng, distance)
        return draws if clock is None else clock.inverse(draws)

    def _quantile(self, p: float, distance: float) -> float:
        """The quantile ``p`` of the first passage over ``distance``."""
        return float(self._quantiles(np.array([p]), distance)[0])

    def _quantiles(self, p: npt.ArrayLike, distance: float) -> npt.NDArray:
        """
        The quantiles ``p`` of the first passage over ``distance``, all
        searched at once (``nan`` for a missing probability, ``0`` at or
        below 0, ``inf`` at or above 1 and past a time of ``1e12``).

        Each bracket ``[1e-12, hi]`` starts at the subclass's scale and
        doubles until it contains the quantile, then is solved to
        ``brentq``'s default tolerance (``2e-12`` plus ``4 eps`` relative)
        by ``solve_bracketed``. A quantile below ``1e-12`` is bracketed
        from 0. One ``brentq`` per probability cost about a dozen scalar
        evaluations each (#585).
        """
        p = np.asarray(p, dtype=float)
        # a missing probability used to fall through to ``inf``
        out = np.where(p <= 0.0, 0.0, np.inf)
        out[np.isnan(p)] = np.nan
        inner = np.flatnonzero((p > 0.0) & (p < 1.0))
        if not inner.size:
            return out
        target = p.ravel()[inner]
        # Bracket from the subclass's starting scale and expand until it
        # contains the quantile. The expansion is bounded whatever the
        # start: a nan start (from a nan distance) doubled forever, as
        # ``nan > 1e12`` is never true, and hung predict_rul.
        hi0 = self._quantile_hi0(distance)
        hi = np.full(target.shape, hi0 if hi0 > 0 else 1.0)
        found = np.zeros(target.shape, dtype=bool)
        active = np.arange(target.size)
        for _ in range(2000):
            if not active.size:
                break
            reached = self._ff_distance(hi[active], distance) >= target[active]
            found[active[reached]] = True
            active = active[~reached]
            hi[active] *= 2.0
            active = active[hi[active] <= 1e12]
        roots = np.full(target.shape, np.inf)
        k = np.flatnonzero(found)
        lo = np.full(k.shape, 1e-12)
        g_lo = self._ff_distance(lo, distance) - target[k]
        g_hi = self._ff_distance(hi[k], distance) - target[k]
        # below 1e-12 already (``brentq`` refused the bracket): from 0,
        # where nothing has failed
        lo = np.where(g_lo > 0, 0.0, lo)
        g_lo = np.where(g_lo > 0, -target[k], g_lo)
        roots[k] = np.where(g_lo == 0, lo, hi[k])
        open_ = (g_lo < 0) & (g_hi > 0)
        if open_.any():
            sel = k[open_]
            roots[sel] = solve_bracketed(
                lambda t, s: self._ff_distance(t, distance) - target[sel[s]],
                lo[open_],
                hi[sel],
                g_lo[open_],
                g_hi[open_],
                xtol=2e-12,
            )
        out.reshape(-1)[inner] = roots
        return out

    def predict_rul(
        self,
        current_degradation: float,
        *,
        Z: Any = None,
        alpha_ci: float = 0.05,
    ) -> ProcessRUL:
        """
        Remaining useful life given the current degradation level.

        Increments are independent for both processes, so the remaining
        first passage over the residual distance ``threshold -
        current_degradation`` follows the same law as a fresh process;
        its median and equal-tailed interval are returned: the quantiles
        ``qf(p, Z, y0=current_degradation)`` of a unit starting now at its
        current level. The model's own ``y0`` does not enter.

        Parameters
        ----------
        current_degradation : float
            The unit's current degradation level (not ``nan``).
        Z : array like or StepSchedule, optional
            For a model fitted with stress: the stress the unit will run at
            from now on -- one row for a constant stress, or a
            :class:`~surpyval.univariate.regression.tvc_schedule.StepSchedule`
            whose time zero is *now* (or, for a model fitted with
            ``fit_from_df``, a one-row DataFrame). It describes this one
            unit, so a missing value is refused.
        alpha_ci : float, optional
            Tail probability of the returned interval, between 0 and 1.
            Default ``0.05``.

        Returns
        -------
        ProcessRUL
            The median remaining life and its equal-tailed interval.
        """
        # 1.5 used to give an inverted interval
        check_alpha_ci(alpha_ci)
        current = float(current_degradation)
        if np.isnan(current):
            # it used to hang the quantile search
            raise ValueError(
                "current_degradation must be a number, got nan: the "
                "remaining life of a unit needs its current degradation"
            )
        clock = self._clock(Z)
        if clock is not None and clock.rate is not None:
            if np.isnan(clock.rate):
                raise ValueError(
                    "Z must contain only finite values: predict_rul needs "
                    "the stress this unit will run at, and it has a "
                    "missing (nan) value"
                )
        distance = self.threshold - current
        if distance <= 0:
            return ProcessRUL(0.0, (0.0, 0.0), 1.0, alpha_ci)
        med, lo, hi = (
            float(v)
            for v in self._quantiles(
                [0.5, alpha_ci / 2.0, 1.0 - alpha_ci / 2.0], distance
            )
        )
        if clock is not None:
            med, lo, hi = (
                float(v) for v in clock.inverse(np.array([med, lo, hi]))
            )
        return ProcessRUL(med, (lo, hi), 0.0, alpha_ci)

    # -- the degradation level ----------------------------------------------

    def _level_start(self, y0: Any, t0: Any) -> tuple[float, float]:
        """The starting level and its time, checked: the model's ``y0`` at
        time 0 by default, or a level ``y0`` measured at age ``t0``."""
        try:
            t0 = float(t0)
        except (TypeError, ValueError):
            raise ValueError(
                "t0 must be a number, the age at which the level y0 was "
                "measured; got {!r}".format(t0)
            ) from None
        if not (np.isfinite(t0) and t0 >= 0.0):
            raise ValueError(
                "t0 must be a finite age at or after 0, the time of the "
                "reading y0; got {!r}".format(t0)
            )
        if y0 is None:
            if t0 != 0.0:
                raise ValueError(
                    "t0 = {:.6g} needs y0, the level measured at that age; "
                    "without y0 the level is that of a new unit, from the "
                    "model's y0 at t0 = 0".format(t0)
                )
            return self.y0, 0.0
        try:
            start = float(y0)
        except (TypeError, ValueError):
            raise ValueError(
                "y0 must be a number, the level measured at t0; got "
                "{!r}".format(y0)
            ) from None
        if not np.isfinite(start):
            raise ValueError(
                "y0 must be finite, the level measured at t0; got "
                "{!r}".format(y0)
            )
        return start, t0

    def _exposure(self, times: npt.NDArray, Z: Any, t0: float) -> npt.NDArray:
        """The process-clock time from ``t0`` to each of ``times``: the
        elapsed time, scaled by the stress along the clock of ``Z``."""
        clock = self._clock(Z)
        if clock is None:
            return times - t0
        tau = clock.tau(np.concatenate([[t0], times]))
        if np.isnan(tau).any():
            raise ValueError(
                "Z must contain only finite values: the level of a unit "
                "needs the stress it runs at, and it has a missing (nan) "
                "value"
            )
        return tau[1:] - tau[0]

    def _level(
        self, t: float, t0: float, start: float, exposure: float
    ) -> ProcessLevel:
        """The level's distribution after ``exposure`` on the clock from
        ``start``; set by each subclass."""
        raise NotImplementedError

    def _path_increments(
        self, dtau: npt.NDArray, size: int, rng: np.random.Generator
    ) -> npt.NDArray:
        """Independent increments over the clock steps ``dtau``, an array
        ``(size, len(dtau))``; set by each subclass."""
        raise NotImplementedError

    def level_at(
        self,
        t: float,
        Z: Any = None,
        *,
        y0: float | None = None,
        t0: float = 0.0,
        given_survival: bool = False,
    ) -> ProcessLevel:
        """
        The distribution of the degradation level at time ``t``.

        From new (the model's ``y0`` at time 0) by default, or given a
        level ``y0`` measured at an earlier age ``t0``: the increments are
        independent, so the level at ``t`` depends on the past only
        through the reading at ``t0``. For a Wiener process the level is
        normal, with mean ``y0 + mu * (t - t0)`` and variance ``sigma**2
        * (t - t0)``; for a gamma process it is ``y0`` plus a gamma
        variable of shape ``alpha * (t - t0)`` and rate ``beta``. With
        stress, ``t - t0`` is replaced by the time on the process clock,
        as in the life: the elapsed time multiplied by the acceleration
        factor at ``Z``.

        For a gamma process the path only rises, so the unit has failed
        by ``t`` exactly when its level at ``t`` is at or past the
        threshold: ``level_at(t).ff(threshold) == sf(t)``. For a Wiener
        process the path can cross the threshold and come back below it,
        so ``level_at(t).sf(threshold)`` is less than ``ff(t)``: the
        level at ``t`` misses the units that crossed and fell back.

        ``given_survival=True`` gives instead the level of a unit known
        not to have failed by ``t`` (not to have reached the threshold
        between ``t0`` and ``t``): the level an inspection at ``t`` finds
        on a unit still working. All of its mass is below the threshold.
        For a gamma process it is the increase truncated at the distance
        to the threshold; for a Wiener process the normal less its
        reflection in the threshold (see :class:`ProcessLevel`). Far from
        the threshold the two agree.

        Parameters
        ----------
        t : float
            The age, on the same time axis as the fit (from new), at or
            after ``t0``.
        Z : array like or StepSchedule, optional
            For a model fitted with stress (required then): one stress
            row, or a
            :class:`~surpyval.univariate.regression.tvc_schedule.StepSchedule`
            from age 0, as for :meth:`ff` (for a model fitted with
            ``fit_from_df``, a one-row DataFrame). A missing value is
            refused.
        y0 : float, optional
            The level measured at age ``t0``. Default: the model's ``y0``
            at age 0. Any finite level is taken, including one at or past
            the threshold.
        t0 : float, optional
            The age of the reading ``y0``. Default 0; a later ``t0``
            needs ``y0``.
        given_survival : bool, optional
            ``True`` for the level of a unit that has not reached the
            threshold by ``t``; ``y0`` must then be below the threshold.
            Default ``False``: the level of every path, failed or not.

        Returns
        -------
        ProcessLevel
            The level's distribution, with ``sf``, ``ff``, ``df``,
            ``qf``, ``random``, ``mean`` and ``to_dict``.

        Examples
        --------
        A gamma process whose wear fails the unit at 100. The chance a
        new unit is past a preventive limit of 80 at 150 hours, and past
        failure, which is the chance it has failed:

        >>> from surpyval.degradation import GammaProcessModel
        >>> model = GammaProcessModel(alpha=2.0, beta=4.0, threshold=100)
        >>> level = model.level_at(150.0)
        >>> round(float(level.sf(80.0)), 4), round(float(level.sf(100.0)), 4)
        (0.1252, 0.0)
        >>> bool(abs(level.ff(100.0) - model.sf(150.0)) < 1e-12)
        True

        A unit read at 60 at 100 hours, at 150 hours:

        >>> round(float(model.level_at(150.0, y0=60.0, t0=100.0).sf(80.0)), 4)
        0.9829

        At 200 hours about half the new units have failed. Of those still
        working, the share past 90, against the share of all units:

        >>> working = model.level_at(200.0, given_survival=True)
        >>> round(float(working.sf(90.0)), 4), float(working.sf(100.0))
        (0.9606, 0.0)
        >>> round(float(model.level_at(200.0).sf(90.0)), 4)
        0.98
        """
        if given_survival not in (True, False):
            raise ValueError(
                "given_survival must be True (the level of a unit that has "
                "not failed by t) or False (every path); got "
                "{!r}".format(given_survival)
            )
        start, t0 = self._level_start(y0, t0)
        if np.ndim(t) != 0 and np.size(t) != 1:
            raise ValueError(
                "level_at takes one time t; for the levels at several "
                "times call it once per time, or draw whole paths with "
                "random_path"
            )
        t = float(np.ravel(t)[0]) if np.ndim(t) else float(t)
        if not np.isfinite(t):
            raise ValueError(
                "t must be a finite time, the age at which to describe the "
                "level; got {!r}".format(t)
            )
        if t < t0:
            raise ValueError(
                "t = {:.6g} is before t0 = {:.6g}: the level is described "
                "from the reading y0 at t0 onwards".format(t, t0)
            )
        exposure = float(self._exposure(np.array([t]), Z, t0)[0])
        level = self._level(t, t0, start, exposure)
        if not given_survival:
            return level
        return ProcessLevel(
            level.t,
            level.t0,
            level.y0,
            level.exposure,
            level.family,
            level.params,
            threshold=self.threshold,
        )

    def random_path(
        self,
        times: npt.ArrayLike,
        size: int,
        Z: Any = None,
        random_state: Any = None,
        *,
        y0: float | None = None,
        t0: float = 0.0,
    ) -> npt.NDArray:
        """
        Draw degradation paths: the levels at ``times``.

        Each path starts at ``y0`` at age ``t0`` and adds independent
        increments between consecutive times, each distributed as the
        process's increment over that step (normal for a Wiener process,
        gamma for a gamma process), so the level at each time has the
        distribution of :meth:`level_at`. Use it to simulate inspections:
        the readings at the inspection times, from which a preventive
        limit and the failure threshold can be checked.

        Parameters
        ----------
        times : array_like
            The ages, strictly increasing, at or after ``t0``.
        size : int
            The number of paths.
        Z : array like or StepSchedule, optional
            The stress, for a model fitted with it, as for
            :meth:`level_at`.
        random_state : int or numpy.random.Generator, optional
            Seed or generator for reproducible draws. ``None`` (the
            default) seeds from numpy's global RNG.
        y0 : float, optional
            The level at age ``t0``. Default: the model's ``y0`` at 0.
        t0 : float, optional
            The age the paths start at. Default 0; a later ``t0`` needs
            ``y0``.

        Returns
        -------
        numpy.ndarray
            The levels, an array of shape ``(size, len(times))``: one row
            per path.

        Examples
        --------
        Three wear paths read every 50 hours:

        >>> from surpyval.degradation import GammaProcessModel
        >>> model = GammaProcessModel(alpha=2.0, beta=4.0, threshold=100)
        >>> paths = model.random_path([50, 100, 150], 3, random_state=1)
        >>> paths.shape
        (3, 3)
        >>> bool((paths[:, 1:] >= paths[:, :-1]).all())  # wear only rises
        True
        """
        start, t0 = self._level_start(y0, t0)
        times = np.asarray(times, dtype=float)
        if times.ndim != 1 or times.size == 0:
            raise ValueError(
                "times must be a one-dimensional array of at least one age; "
                "got shape {}".format(times.shape)
            )
        if not np.isfinite(times).all():
            raise ValueError("times must be finite ages, with no nan or inf")
        if np.any(np.diff(times) <= 0):
            raise ValueError("times must be strictly increasing")
        if times[0] < t0:
            raise ValueError(
                "the first time {:.6g} is before t0 = {:.6g}: paths start "
                "at the reading y0 at t0".format(times[0], t0)
            )
        if isinstance(size, bool) or int(size) != size or size < 1:
            raise ValueError(
                "size must be a positive whole number of paths; got "
                "{!r}".format(size)
            )
        exposure = self._exposure(times, Z, t0)
        dtau = np.diff(np.concatenate([[0.0], exposure]))
        rng = as_generator(random_state)
        steps = self._path_increments(dtau, int(size), rng)
        return start + np.cumsum(steps, axis=1)

    # -- parameters (#116) ---------------------------------------------------

    def with_params(self, params: npt.ArrayLike) -> FirstPassageProcessModel:
        """
        The same model with other parameters.

        The threshold, starting level ``y0``, reference stress, covariate
        names and unit are kept; the parameters change. Use it to turn
        draws from :meth:`covariance` into models, to carry the fit's
        parameter uncertainty into anything computed from it.

        Parameters
        ----------
        params : array like
            A flat vector in the order of :attr:`covariance_names`: the
            process's two parameters, then, for a model fitted with
            stress, its stress coefficients (as a draw from
            :meth:`covariance` comes). They are checked as the model's
            constructor checks them.

        Returns
        -------
        WienerProcessModel or GammaProcessModel
            A model built from parameters: it has no covariance or fitted
            likelihood, since those belong to the fit of the original
            parameters, so :meth:`covariance`, :meth:`cb`, :meth:`neg_ll`
            and the information criteria refuse on it.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval.degradation import WienerProcess
        >>> rng = np.random.default_rng(1)
        >>> t = np.tile(np.arange(0, 110, 10.0), 5)
        >>> i = np.repeat(np.arange(5), 11)
        >>> steps = rng.normal(0.5 * 10, 1.0 * np.sqrt(10), size=(5, 10))
        >>> y = np.hstack([np.r_[0.0, np.cumsum(s)] for s in steps])
        >>> model = WienerProcess.fit(t, y, i, threshold=100)
        >>> draw = rng.multivariate_normal(model.params, model.covariance())
        >>> other = model.with_params(draw)
        >>> other.covariance_names == model.covariance_names
        True
        >>> bool(model.with_params(model.params).sf(200.0) == model.sf(200.0))
        True

        A model fitted with stress takes its stress coefficients last,
        ``np.r_[model.params, model.gamma]``.
        """
        names = self.covariance_names
        values = np.asarray(params, dtype=float)
        if values.ndim != 1 or values.size != len(names):
            raise ValueError(
                "params must be a flat vector of {} values, in the order of "
                "covariance_names {}; got shape {}".format(
                    len(names), names, np.shape(params)
                )
            )
        if not np.isfinite(values).all():
            raise ValueError(f"params must be finite; got {values.tolist()}")
        k = len(self.parameter_names)
        cls: Any = type(self)
        model = cls(
            *values[:k],
            self.threshold,
            gamma=None if self.gamma is None else values[k:],
            stress_ref=self.stress_ref,
            y0=self.y0,
        )
        model.Z_cols = None if self.Z_cols is None else list(self.Z_cols)
        model.unit = getattr(self, "unit", None)
        return model


# --------------------------------------------------------------------------
# Wiener process
# --------------------------------------------------------------------------


class WienerProcessModel(FirstPassageProcessModel):
    """
    A fitted Wiener-process degradation model, ``W(t) = y0 + mu*t +
    sigma*B(t)``.

    The first passage of the process from its starting level ``y0`` to the
    failure ``threshold`` is Inverse-Gaussian distributed with mean ``D /
    mu`` and shape ``D**2 / sigma**2``, where ``D = threshold - y0`` is the
    distance to failure, and the failure-time methods below evaluate that
    distribution. With a drift ``mu`` at or below zero the life is still
    described exactly, but it is no longer a proper distribution of a
    finite time: at zero drift every unit crosses eventually (``ff(inf)
    = 1``, the Levy law) but the mean life is infinite, and with a
    negative drift a unit crosses only with probability ``exp(2 mu D /
    sigma**2)`` (``ff(inf)``), so the mean life is infinite, quantiles
    past that probability are ``inf``, and :meth:`random` draws ``inf``
    for the units that never cross.

    Parameters
    ----------
    mu : float
        Fitted drift (mean degradation rate).
    sigma : float
        Fitted diffusion (volatility) coefficient.
    threshold : float
        The degradation level defining failure.
    gamma, stress_ref : array like, optional
        For a model fitted with stress ``Z``: the stress coefficients and
        the reference stress at which ``mu`` and ``sigma`` apply. At stress
        ``z`` the process clock runs ``exp(gamma' (z - stress_ref))`` times
        faster, scaling both the drift and the variance per unit time.
    y0 : float, optional
        The degradation level a new unit starts at, at time zero; below
        ``threshold``. Default ``0``. ``WienerProcess.fit`` estimates it
        from the readings.

    Examples
    --------
    ``WienerProcess.fit`` returns one; it can also be built from known
    parameters:

    >>> from surpyval.degradation import WienerProcessModel
    >>> model = WienerProcessModel(mu=0.5, sigma=1.0, threshold=100)
    >>> model
    Wiener Process Degradation Model
    ================================
    Drift (mu)          : 0.5
    Diffusion (sigma)   : 1
    Threshold           : 100
    Start level (y0)    : 0
    Mean time to failure: 200
    >>> model.sf([150, 200, 250]).round(4)
    array([0.9759, 0.4719, 0.0489])

    A unit that starts at a level of 10 has 90 to go:

    >>> model.mean(y0=10.0)
    180.0
    """

    _model_tag = "WienerProcessModel"
    _human_name = "Wiener-process"
    parameter_names = ["mu", "sigma"]
    _process_bounds: tuple = ((None, None), (0, None))

    def _to_search(
        self, theta: npt.NDArray, scale: npt.NDArray | None
    ) -> npt.NDArray:
        # v = [mu, log sigma, g] (:func:`_wiener_neg_ll`)
        g = theta[2:] if scale is None else theta[2:] * scale
        return np.concatenate([[theta[0], np.log(theta[1])], g])

    def __init__(
        self,
        mu: float,
        sigma: float,
        threshold: float,
        gamma: Any = None,
        stress_ref: Any = None,
        y0: float = 0.0,
    ) -> None:
        self.mu = float(mu)
        self.sigma = float(sigma)
        if not np.isfinite(self.mu):
            raise ValueError(f"the drift mu must be finite, got {mu!r}")
        if not (np.isfinite(self.sigma) and self.sigma > 0):
            # sigma = 0 is a deterministic path (first passage exactly at
            # threshold / mu), outside the Inverse-Gaussian family; it used
            # to surface later as a bare ZeroDivisionError.
            raise ValueError(
                "the diffusion sigma must be positive and finite, got "
                "{!r}".format(sigma)
            )
        self.threshold = float(threshold)
        self.params = np.array([self.mu, self.sigma])
        self._init_stress(gamma, stress_ref)
        self._init_y0(y0)

    def _ig_terms(
        self, t: npt.NDArray, distance: float
    ) -> tuple[npt.NDArray, npt.NDArray]:
        """
        The two pieces of the Inverse-Gaussian CDF at ``t > 0``,
        ``F = Phi(a) + exp(2 mu D / sigma**2) Phi(-b)`` with ``a = (mu t -
        D) / (sigma sqrt(t))`` and ``b = (mu t + D) / (sigma sqrt(t))``:
        returns ``a`` and the log of the second term, ``2 mu D / sigma**2
        + log Phi(-b)``.

        It is written in the drift itself, not the Inverse-Gaussian mean
        ``D / mu``, so it holds for any drift: at zero it is the Levy law
        ``2 Phi(-D / (sigma sqrt(t)))`` (the mean form divided by zero),
        and with a negative drift it is the defective law that tends to
        ``exp(2 mu D / sigma**2)``. The second term is formed in log space
        because ``exp(2 mu D / sigma**2)`` overflows once it passes ~709 (a
        low-noise or high-threshold process), which made ``sf``/``ff``
        nan. The log is always at most about ``-log(b)``: ``2 mu D /
        sigma**2 = (b**2 - a**2) / 2``, so for ``b > 0`` it is ``-a**2 / 2``
        and the log of ``Phi(-b) exp(b**2 / 2)``, with no difference of
        two large numbers and no ``sigma**2`` (a likelihood-ratio search
        tries spreads whose square is not a float).
        """
        with np.errstate(all="ignore"):
            root = np.float64(self.sigma) * np.sqrt(t)
            a = (self.mu * t - distance) / root
            b = (self.mu * t + distance) / root
            log_second = np.where(
                b > 0,
                np.log(erfcx(np.maximum(b, 0.0) / np.sqrt(2.0)) / 2.0)
                - 0.5 * a**2,
                self._log_never(distance) + log_ndtr(-b),
            )
        return a, log_second

    def _log_never(self, distance: float) -> float:
        """``2 mu D / sigma**2``, the log of the chance that a process
        drifting away ever crosses ``distance``."""
        if self.mu == 0:
            return 0.0
        with np.errstate(all="ignore"):
            each = np.float64(distance) / self.sigma
            return 2.0 * (self.mu / np.float64(self.sigma)) * each

    def _ff_distance(self, t: npt.ArrayLike, distance: float) -> npt.NDArray:
        # Inverse-Gaussian first-passage CDF over ``distance``.
        t = np.asarray(t, dtype=float)
        out = np.zeros_like(t, dtype=float)
        pos = (t > 0) & np.isfinite(t)
        a, log_second = self._ig_terms(t[pos], distance)
        out[pos] = np.minimum(norm.cdf(a) + np.exp(log_second), 1.0)
        out[np.isposinf(t)] = self._ff_at_infinity(distance)
        return out

    def _ff_at_infinity(self, distance: float) -> float:
        # The probability of ever crossing ``distance``: 1 with a positive
        # drift, and exp(2 mu D / sigma**2) below 1 otherwise. Set at
        # t = inf directly, where the Inverse-Gaussian terms are inf * 0
        # (#665: sf, ff and Hf at inf were nan with a RuntimeWarning).
        if self.mu > 0:
            return 1.0
        return float(np.exp(self._log_never(distance)))

    def _log_sf_distance(
        self, t: npt.ArrayLike, distance: float
    ) -> npt.NDArray:
        # log S = log(Phi(-a) - exp(log_second))
        #       = log Phi(-a) + log(1 - exp(log_second - log Phi(-a))),
        # accurate far into the upper tail where both terms underflow and
        # ``1 - F`` is lost to rounding.
        t = np.asarray(t, dtype=float)
        out = np.zeros_like(t, dtype=float)
        pos = (t > 0) & np.isfinite(t)
        a, log_second = self._ig_terms(t[pos], distance)
        log_upper = log_ndtr(-a)
        ratio = np.minimum(log_second - log_upper, 0.0)
        with np.errstate(divide="ignore"):
            out[pos] = log_upper + np.log(-np.expm1(ratio))
            out[np.isposinf(t)] = np.log1p(-self._ff_at_infinity(distance))
        return out

    def _sf_distance(self, t: npt.ArrayLike, distance: float) -> npt.NDArray:
        return np.exp(self._log_sf_distance(t, distance))

    def _log_df0(self, t: npt.NDArray, distance: float) -> npt.NDArray:
        # Log density of the first-passage time, ``D / (sigma sqrt(2 pi
        # t**3)) exp(-(D - mu t)**2 / (2 sigma**2 t))``: the
        # Inverse-Gaussian density for a positive drift, and the same
        # formula (the Levy density at zero, a defective one below) for
        # any other.
        out = np.full_like(t, -np.inf, dtype=float)
        pos = (t > 0) & np.isfinite(t)
        tp = t[pos]
        with np.errstate(all="ignore"):
            sigma = np.float64(self.sigma)
            apart = (distance - self.mu * tp) / (sigma * np.sqrt(tp))
            out[pos] = (
                np.log(distance / sigma)
                - 0.5 * np.log(2.0 * np.pi * tp**3)
                - 0.5 * apart**2
            )
        return out

    def _df0(self, t: npt.NDArray, distance: float) -> npt.NDArray:
        # Density of the first-passage (Inverse-Gaussian) time.
        return np.exp(self._log_df0(t, distance))

    def _mean0(self, distance: float) -> float:
        # Mean time to failure, ``distance / mu`` for a positive drift.
        # At zero drift every unit crosses but the mean of the Levy law is
        # infinite, and below zero some units never cross: infinite both
        # ways. ``distance / mu`` divided by zero, or was negative.
        if self.mu > 0:
            return distance / self.mu
        return np.inf

    def _quantile_hi0(self, distance: float) -> float:
        # bracket around the first-passage mean, or around the time scale
        # ``D**2 / sigma**2`` of the diffusion when there is no mean
        if self.mu > 0:
            return distance / self.mu
        with np.errstate(all="ignore"):
            each = np.float64(distance) / self.sigma
            return float(np.clip(each * each, 1e-300, 1e300))

    def _random0(
        self, size: int, rng: np.random.Generator, distance: float
    ) -> npt.NDArray:
        lam = (distance / self.sigma) ** 2
        if self.mu > 0:
            return rng.wald(distance / self.mu, lam, size=size)
        if self.mu == 0:
            # the Levy law: D**2 / (sigma**2 Z**2), Z standard normal
            return lam / rng.standard_normal(size) ** 2
        # Below zero a unit crosses with probability exp(2 mu D /
        # sigma**2), and given that it crosses its time is the
        # Inverse-Gaussian of drift |mu| (the density with drift mu is
        # that one times the probability); the rest never cross: inf.
        crosses = rng.uniform(size=size) < self._ff_at_infinity(distance)
        draws = np.full(size, np.inf)
        draws[crosses] = rng.wald(
            distance / -self.mu, lam, size=int(crosses.sum())
        )
        return draws

    def _level(
        self, t: float, t0: float, start: float, exposure: float
    ) -> ProcessLevel:
        # Normal: y0 + mu * dtau, variance sigma**2 * dtau.
        return ProcessLevel(
            t,
            t0,
            start,
            exposure,
            "normal",
            {
                "loc": start + self.mu * exposure,
                "scale": self.sigma * np.sqrt(exposure),
            },
        )

    def _path_increments(
        self, dtau: npt.NDArray, size: int, rng: np.random.Generator
    ) -> npt.NDArray:
        return rng.normal(
            self.mu * dtau, self.sigma * np.sqrt(dtau), size=(size, dtau.size)
        )

    def __repr__(self) -> str:
        return (
            "Wiener Process Degradation Model\n"
            "================================\n"
            "Drift (mu)          : {:.6g}\n"
            "Diffusion (sigma)   : {:.6g}\n"
            "Threshold           : {:.6g}\n"
            "{}{}{}".format(
                self.mu,
                self.sigma,
                self.threshold,
                self._y0_repr(),
                self._stress_repr(),
                self._mean_label(),
            )
        )


@refuses_fit_bayes(
    "WienerProcess",
    "its Bayesian fit takes arrays",
    "Use WienerProcess.fit_bayes with the DataFrame's columns.",
    methods=("fit_bayes_from_df",),
)
class WienerProcess(ToldApart):
    """Fitter for the Wiener-process degradation model (see
    :class:`WienerProcessModel`)."""

    @classmethod
    @takes_unit
    @takes_readings
    @_records_fit
    def fit(
        cls,
        x: Any,
        y: npt.ArrayLike = None,  # type: ignore[assignment]
        i: npt.ArrayLike = None,  # type: ignore[assignment]
        threshold: float = None,  # type: ignore[assignment]
        Z: npt.ArrayLike | None = None,
        stress_ref: npt.ArrayLike | None = None,
        y0: float | None = None,
    ) -> WienerProcessModel:
        """
        Fit a Wiener-process degradation model by maximum likelihood.

        The parameters are fitted to the increments between each unit's
        readings, so they do not depend on where the readings start. The
        life of a unit does: it is the first passage from the level the
        unit starts at, ``y0``, to ``threshold``.

        Parameters
        ----------
        x : array_like, Measurements or SurpyvalData
            Measurement times, from the start of each unit's life; or
            the readings themselves, as a :class:`~surpyval.Measurements`
            (one measurement, ``{i: {x: value}}``) or a
            :class:`~surpyval.SurpyvalData` holding them as ``data.m``,
            with ``y``, ``i`` and ``Z`` left out. A SurpyvalData's
            covariates ``Z`` are each unit's stress, held over all its
            readings; its life times and censoring are not used.
        y : array_like
            Degradation measurements (with arrays).
        i : array_like
            Unit identifier for each measurement (with arrays).
        threshold : float
            The degradation level defining failure (a level, not a
            distance from the start), reached from below: for a signal
            that falls to a lower threshold (a capacity, a thickness), fit
            ``-y`` with ``threshold=-threshold``.
        Z : array_like, optional
            Stress covariates, one row per measurement, for an accelerated
            or step-stress test. The stress may differ between units and
            change during a unit's test: the stress on a measurement is the
            stress applied since the previous one. Stress speeds up the
            process clock by ``exp(gamma' (z - stress_ref))``, scaling the
            drift and the variance per unit time together (the time-scale
            transformation of Whitmore and Schenkelberg, 1997); ``gamma``
            is estimated with ``mu`` and ``sigma`` by maximum likelihood.
            At least two distinct stress levels are needed.
        stress_ref : array_like, optional
            The reference stress at which the fitted ``mu`` and ``sigma``
            apply. Defaults to the mean stress over the measurement
            intervals; pass the use conditions to read the model at them.
        y0 : float, optional
            The degradation level a unit starts at, at time zero. The
            default, ``None``, estimates it from the readings: each unit's
            first reading less the degradation the fitted drift accrues
            before it (none for a reading at time zero; on the stress
            clock, at that reading's stress), averaged over the units --
            with every unit read at time zero, the mean of those readings.
            Pass it when it is known: a healthy baseline, or ``0.0`` for a
            life measured from zero as before v0.23. It must be below
            ``threshold``. The estimate can be below zero (readings that
            start low, or a drift that overshoots the first readings); pass
            ``y0=0.0`` for paths known to start at zero.

        Returns
        -------
        WienerProcessModel
            The fitted model, whose life-distribution methods (``sf``,
            ``ff``, ``mean``, ...) give the first-passage time from ``y0``
            to ``threshold``. Its ``maximum`` says what the fit reached:
            ``"verified"`` for the closed form, and with ``Z`` of one
            column, where the search is proven to have found the maximum;
            otherwise ``"not proven"`` or ``"unverified"``.

        Raises
        ------
        NoFiniteMaximumError
            (A ``ValueError``.) Every increment is proportional to its time
            step, or, with ``Z``, the degradation did not move at some
            stress: the likelihood has no maximum.

        Warns
        -----
        UserWarning
            With ``Z``, when the search did not reach a verified maximum (a
            zero gradient and a positive-definite Hessian of the profile
            likelihood); ``maximum`` is then ``"unverified"``.

        Examples
        --------
        Five units whose degradation drifts upwards at 0.5 per unit time
        with Brownian noise:

        >>> import numpy as np
        >>> from surpyval.degradation import WienerProcess
        >>> rng = np.random.default_rng(1)
        >>> t = np.tile(np.arange(0, 110, 10.0), 5)  # 5 units, 11 readings
        >>> i = np.repeat(np.arange(5), 11)
        >>> steps = rng.normal(0.5 * 10, 1.0 * np.sqrt(10), size=(5, 10))
        >>> y = np.hstack([np.r_[0.0, np.cumsum(s)] for s in steps])
        >>> model = WienerProcess.fit(t, y, i, threshold=100)
        >>> model
        Wiener Process Degradation Model
        ================================
        Drift (mu)          : 0.488591
        Diffusion (sigma)   : 0.88113
        Threshold           : 100
        Start level (y0)    : 0
        Mean time to failure: 204.67
        >>> model.sf([150, 200]).round(4)
        array([0.9922, 0.548 ])

        The same units read from a baseline of 5 have the same drift and
        diffusion, and, with failure at 105, the same life: the starting
        level is read off the readings at time zero.

        >>> raised = WienerProcess.fit(t, y + 5.0, i, threshold=105)
        >>> print(raised.y0, round(raised.mean(), 2))
        5.0 204.67
        """
        if Z is None:
            if stress_ref is not None:
                raise ValueError("stress_ref is only meaningful with Z")
            dt, dy = _increments(x, y, i)
            # Increments dy | dt ~ Normal(mu*dt, sigma**2 * dt), independent.
            # Closed-form MLE:
            mu = dy.sum() / dt.sum()
            sigma2 = np.mean((dy - mu * dt) ** 2 / dt)
            sigma = np.sqrt(sigma2)
            cls._check_drift(mu)
            _refuse_no_maximum(
                "Wiener process",
                lambda: noise_free_exists(
                    dt, dy, lambda: exact_increments(x, y, i)
                ),
            )
            cls._check_noise(sigma2, dy, dt)
            model = WienerProcessModel(
                mu, sigma, threshold, y0=_fitted_y0(y0, x, y, i, mu)
            )
            # the closed form is the maximum: the drift is the best one
            # whatever the noise, and with it the log-likelihood rises up
            # to this noise and falls after it
            model.maximum, model.maximum_gap = "verified", 0.0
            neg_ll = _wiener_neg_ll(dt, dy, None)
            model._covariance = _covariance_of(
                neg_ll,
                [mu, np.log(sigma)],
                [1.0, sigma],
            )
            model._set_fit_stats(
                neg_ll(np.array([mu, np.log(sigma)])), dy.size
            )
            model._likelihood = (neg_ll, None)
            return model

        dt, dy, z_int = _increments_and_stress(x, y, i, Z)
        assert z_int is not None
        s, z_ref, scale = _stress_design(z_int, stress_ref)
        if dy.sum() > 0:
            _refuse_no_maximum(
                "Wiener process",
                lambda: wiener_exists(
                    dt, dy, z_int, lambda: exact_increments(x, y, i)
                ),
            )

        def profile(g: npt.NDArray) -> tuple[float, float, float]:
            # dy ~ Normal(mu * dtau, sigma**2 * dtau) with dtau = AF * dt;
            # mu and sigma**2 have closed forms given the clock.
            dtau = dt * np.exp(s @ g)
            mu = dy.sum() / dtau.sum()
            sigma2 = np.mean((dy - mu * dtau) ** 2 / dtau)
            neg = 0.5 * (np.sum(np.log(dtau)) + len(dy) * np.log(sigma2))
            return float(neg), float(mu), float(sigma2)

        def neg_profile(g: npt.NDArray) -> float:
            return profile(g)[0]

        res = _minimise(neg_profile, np.zeros(z_int.shape[1]))
        _, mu, sigma2 = profile(res.x)
        cls._check_drift(mu)
        cls._check_noise(sigma2, dy, dt * np.exp(s @ res.x))
        # The profile likelihood of the stress coefficients (mu and sigma
        # at their closed forms) is maximised where the full one is.
        g, maximum, gap = _settled(
            Wiener(dt, dy, s),
            res.x,
            lambda: verified_search(
                neg_profile, res, len(dy), "The Wiener process fit"
            ),
        )
        _, mu, sigma2 = profile(g)
        model = WienerProcessModel(
            mu,
            np.sqrt(sigma2),
            threshold,
            gamma=g / scale,
            stress_ref=z_ref,
            y0=_fitted_y0(y0, x, y, i, mu, g / scale, z_ref, Z),
        )
        model.maximum, model.maximum_gap = maximum, gap
        neg_ll = _wiener_neg_ll(dt, dy, s)
        v_hat = np.concatenate([[mu, 0.5 * np.log(sigma2)], g])
        model._covariance = _covariance_of(
            neg_ll,
            v_hat,
            np.concatenate([[1.0, np.sqrt(sigma2)], 1.0 / scale]),
        )
        model._set_fit_stats(neg_ll(v_hat), dy.size)
        model._likelihood = (neg_ll, scale)
        return model

    @classmethod
    @takes_unit
    @takes_readings
    def fit_bayes(
        cls,
        x: Any,
        y: npt.ArrayLike = None,  # type: ignore[assignment]
        i: npt.ArrayLike = None,  # type: ignore[assignment]
        threshold: float = None,  # type: ignore[assignment]
        Z: npt.ArrayLike | None = None,
        stress_ref: npt.ArrayLike | None = None,
        y0: float | None = None,
        *,
        priors: Any = None,
        method: str = "auto",
        points: int | None = None,
        importance: bool = False,
    ) -> Any:
        """
        Fit the Wiener process by Bayes' rule: priors on ``mu`` and
        ``sigma`` (and the stress coefficients) times the likelihood of
        the increments :meth:`fit` maximises.

        In words: the readings say how fast the units degrade and how
        much their paths wander; a prior says what was believed before
        (a drift from an earlier fleet, or a life: "B10 about 2000
        hours"); the posterior combines them, and gives a credible
        interval on the life and on a unit's remaining life.

        The posterior is computed on a grid for up to three free
        parameters (exact, to its stated error), and by the checked
        Laplace approximation beyond. With no priors (flat on ``mu`` and
        on ``log sigma``) it is the textbook normal-inverse-gamma
        posterior: ``sigma**2`` scaled inverse chi-squared, ``mu`` a
        Student t about the maximum-likelihood drift.

        Parameters
        ----------
        x, y, i, threshold, Z, stress_ref, y0
            The readings and the model, as for :meth:`fit`. ``y0`` is
            held at the maximum-likelihood fit's value (given, or
            estimated from the readings).
        priors : dict, joint prior or list, optional
            A prior for each parameter named (``mu``, ``sigma``,
            ``gamma_0``, ...); for example
            ``prior.from_model(earlier_fit, param="mu", weight=0.5)``,
            an earlier fleet's drift counted at half weight, or
            ``prior.on_quantities(WienerProcess, B10=..., instead_of=
            ["mu"])``, a belief about the life. A parameter left out is
            flat on its unconstrained scale.
        method : {'auto', 'grid', 'laplace'}, optional
            The engine. Default ``'auto'``.
        points, importance
            The grid's starting points per parameter; reweighting of the
            Laplace draws.

        Returns
        -------
        surpyval.degradation.bayes.BayesianProcessModel

        Examples
        --------
        >>> import numpy as np
        >>> import surpyval as sp
        >>> from surpyval.degradation import WienerProcess
        >>> rng = np.random.default_rng(1)
        >>> t = np.tile(np.arange(0, 110, 10.0), 3)
        >>> i = np.repeat(np.arange(3), 11)
        >>> steps = rng.normal(0.5 * 10, 1.0 * np.sqrt(10), size=(3, 10))
        >>> y = np.hstack([np.r_[0.0, np.cumsum(s)] for s in steps])
        >>> model = WienerProcess.fit_bayes(
        ...     t, y, i, threshold=100,
        ...     priors={"mu": sp.prior.around(0.5, between=(0.4, 0.6))})
        >>> lo, hi = model.param_cri("mu")
        >>> bool(0.4 < lo < hi < 0.65)
        True
        """
        from surpyval.degradation import bayes

        return bayes.fit(
            cls,
            x,
            y,
            i,
            threshold,
            Z,
            stress_ref,
            y0,
            priors=priors,
            method=method,
            points=points,
            importance=importance,
        )

    @classmethod
    @takes_unit
    def fit_from_df(
        cls,
        df: pd.DataFrame,
        x_col: str = "x",
        y_col: str | None = None,
        i_col: str = "i",
        Z_cols: str | list[str] | None = None,
        m_col: str | None = None,
        **fit_kwargs: Any,
    ) -> WienerProcessModel:
        """
        Fit a Wiener-process degradation model from the columns of a DataFrame.

        Parameters
        ----------
        df : DataFrame
            The degradation data, one row per measurement.
        x_col, y_col, i_col : str, optional
            The columns of the measurement times, the measurements and the
            unit identifiers. Default ``"x"``, ``"y"`` and ``"i"`` (every
            DataFrame entry point names its columns with a ``_col``
            suffix, principle 21).
        m_col : str, optional
            The measurements' column by the name
            ``Measurements.from_dataframe`` gives it (unit ``i_col``, time
            ``x_col``, value ``m_col``): ``y_col``'s other name, the same
            in every way; giving both is a TypeError.
        Z_cols : str or list of str, optional
            The stress column(s), passed to :meth:`fit` as ``Z``. Their
            names are recorded on the model (as ``Z_cols``, kept by
            ``to_dict``), so its methods also take the stress as a one-row
            DataFrame and select these columns by name.
        **fit_kwargs
            The remaining arguments of :meth:`fit`: ``threshold``
            (required), and optionally ``stress_ref`` and the others.

        Returns
        -------
        WienerProcessModel
            The fitted model.
        """
        from surpyval.utils.dataframe import as_pandas as _as_pandas

        df = _as_pandas(df)
        return _fit_from_df(
            cls, df, x_col, y_col, i_col, Z_cols, fit_kwargs, m_col
        )

    @staticmethod
    def _check_noise(
        sigma2: float, dy: npt.NDArray, dtau: npt.NDArray
    ) -> None:
        # Increments exactly proportional to the elapsed time (noise-free
        # data) give sigma = 0: a deterministic path, not a Wiener process.
        # Compare against the size of the increments so round-off in the
        # measurements and in ``dy - mu * dt`` does not count as noise.
        floor = 1e-20 * float(np.mean(dy**2 / dtau))
        if not sigma2 > floor:
            raise ValueError(
                "the fitted diffusion sigma is 0: every increment is exactly "
                "proportional to its time step (noise-free data), so the "
                "degradation is a deterministic line reaching the threshold "
                "at threshold / mu, not a Wiener process"
            )

    @staticmethod
    def _check_drift(mu: float) -> None:
        if mu <= 0:
            # A signal that falls to a lower threshold (a capacity, a
            # thickness) does reach it: say how to fit it (#663).
            raise ValueError(
                "fitted drift mu = {:.4g} is not positive: the process "
                "models degradation that rises to the threshold, and does "
                "not reliably reach it, so the first-passage life "
                "distribution is defective. For a signal that falls to a "
                "lower threshold, negate y and the threshold (fit -y with "
                "threshold=-threshold; the life distribution is the same); "
                "otherwise check the threshold.".format(mu)
            )


# --------------------------------------------------------------------------
# Gamma process
# --------------------------------------------------------------------------


class GammaProcessModel(FirstPassageProcessModel):
    """
    A fitted Gamma-process degradation model with stationary independent
    increments: over an interval ``dt`` the degradation increment is
    ``Gamma(shape = alpha * dt, rate = beta)``. The path starts at ``y0``
    and is monotone increasing.

    Because the path is monotone, the first passage to the failure
    ``threshold`` has failure CDF ``P(W(t) >= threshold - y0)``, evaluated
    with the regularised upper incomplete gamma function.

    Parameters
    ----------
    alpha : float
        Fitted shape rate (shape accrues as ``alpha * t``).
    beta : float
        Fitted rate parameter of the increments.
    threshold : float
        The degradation level defining failure.
    gamma, stress_ref : array like, optional
        For a model fitted with stress ``Z``: the stress coefficients and
        the reference stress at which ``alpha`` applies. At stress ``z``
        the shape accrues at ``alpha * exp(gamma' (z - stress_ref))``.
    y0 : float, optional
        The degradation level a new unit starts at, at time zero; below
        ``threshold``. Default ``0``. ``GammaProcess.fit`` estimates it
        from the readings.

    Examples
    --------
    ``GammaProcess.fit`` returns one; it can also be built from known
    parameters. Wear accruing at a mean ``alpha / beta = 0.5`` per unit
    time, with failure at 100:

    >>> from surpyval.degradation import GammaProcessModel
    >>> model = GammaProcessModel(alpha=2.0, beta=4.0, threshold=100)
    >>> model.sf([150, 200, 250]).round(4)
    array([1.    , 0.5066, 0.    ])
    >>> round(model.mean(), 2)
    200.25

    A unit that starts with 10 of wear already has 90 to go:

    >>> round(model.mean(y0=10.0), 2)
    180.25
    """

    _model_tag = "GammaProcessModel"
    _human_name = "gamma-process"
    parameter_names = ["alpha", "beta"]
    _process_bounds: tuple = ((0, None), (0, None))

    def _to_search(
        self, theta: npt.NDArray, scale: npt.NDArray | None
    ) -> npt.NDArray:
        # v = [log alpha, log beta, g] (:func:`_gamma_neg_ll`)
        g = theta[2:] if scale is None else theta[2:] * scale
        return np.concatenate([np.log(theta[:2]), g])

    def __init__(
        self,
        alpha: float,
        beta: float,
        threshold: float,
        gamma: Any = None,
        stress_ref: Any = None,
        y0: float = 0.0,
    ) -> None:
        self.alpha = float(alpha)
        self.beta = float(beta)
        for name, value in (("alpha", self.alpha), ("beta", self.beta)):
            if not (np.isfinite(value) and value > 0):
                # A negative or zero shape rate or rate is not a gamma
                # process (a draw from a covariance can give one).
                raise ValueError(
                    "the gamma process's {} must be positive and finite, "
                    "got {!r}".format(name, value)
                )
        self.threshold = float(threshold)
        self.params = np.array([self.alpha, self.beta])
        self._init_stress(gamma, stress_ref)
        self._init_y0(y0)

    def _ff_distance(self, t: npt.ArrayLike, distance: float) -> npt.NDArray:
        # P(T <= t) = P(W(t) >= distance) with W(t) ~ Gamma(alpha t, beta).
        t = np.asarray(t, dtype=float)
        out = np.zeros_like(t, dtype=float)
        pos = t > 0
        out[pos] = gammaincc(self.alpha * t[pos], self.beta * distance)
        return out

    def _df0(self, t: npt.NDArray, distance: float) -> npt.NDArray:
        # Density of the first-passage time (numeric derivative of ``ff``,
        # and of ``sf`` past the median: near 1 the two values of ``ff``
        # agree to all their digits, and the density was 0 there, #2276),
        # in central steps of a millionth of the time: steps of at least
        # 1e-6 (and a lower end of at least 1e-12) were most of a time
        # measured in millionths of the unit, and the density and hazard
        # moved with the unit by 1%.
        h = 1e-6
        out = np.zeros_like(t)
        pos = t > 0
        tp = t[pos]
        step = tp * h
        f_hi = self._ff_distance(tp + step, distance)
        f_lo = self._ff_distance(tp - step, distance)
        change = f_hi - f_lo
        late = f_lo > 0.5
        if late.any():
            tl, sl = tp[late], step[late]
            change[late] = self._sf_distance(
                tl - sl, distance
            ) - self._sf_distance(tl + sl, distance)
        out[pos] = change / ((tp + step) - (tp - step))
        out = np.clip(out, 0.0, None)
        return out

    def _sf_distance(self, t: npt.ArrayLike, distance: float) -> npt.NDArray:
        # P(T > t) = P(W(t) < distance), the regularised lower incomplete
        # gamma function (exact in its own tail, unlike ``1 - ff``).
        t = np.asarray(t, dtype=float)
        out = np.ones_like(t, dtype=float)
        pos = t > 0
        out[pos] = gammainc(self.alpha * t[pos], self.beta * distance)
        return out

    def _mean0(self, distance: float) -> float:
        # Mean time to failure, the integral of the survival function. A
        # quadrature over (0, inf) misses the drop of ``sf`` when it is
        # sharp next to its location (large ``beta * distance``: the
        # failure time is then concentrated around ``beta * distance /
        # alpha``) and returned garbage (even -1). So integrate where ``sf``
        # actually falls -- between its extreme quantiles, split at the
        # interior ones -- and add the stretch before it, where ``sf`` is 1
        # to within the tail probability.
        qs = self._quantiles(
            [1e-12, 0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 1.0 - 1e-10],
            distance,
        )
        lo, hi = float(qs[0]), float(qs[-1])
        if not np.isfinite(hi):
            return np.inf
        edges = np.unique(qs)
        total = float(lo)
        for a, b in zip(edges[:-1], edges[1:]):
            val, _ = quad(
                lambda t: float(self._sf_distance(t, distance)),
                float(a),
                float(b),
                limit=200,
            )
            total += val
        return total

    def _quantile_hi0(self, distance: float) -> float:
        # rough starting scale from the mean increment rate
        rate = self.alpha / self.beta  # mean degradation per unit time
        return max(distance / rate, 1.0)

    def _random0(
        self, size: int, rng: np.random.Generator, distance: float
    ) -> npt.NDArray:
        # Inverse-CDF sampling.
        u = rng.uniform(size=size)
        return self._quantiles(u, distance)

    def _level(
        self, t: float, t0: float, start: float, exposure: float
    ) -> ProcessLevel:
        # y0 plus Gamma(shape alpha * dtau, rate beta).
        return ProcessLevel(
            t,
            t0,
            start,
            exposure,
            "gamma",
            {"shape": self.alpha * exposure, "rate": self.beta},
        )

    def _path_increments(
        self, dtau: npt.NDArray, size: int, rng: np.random.Generator
    ) -> npt.NDArray:
        return rng.gamma(
            self.alpha * dtau, 1.0 / self.beta, size=(size, dtau.size)
        )

    def __repr__(self) -> str:
        return (
            "Gamma Process Degradation Model\n"
            "===============================\n"
            "Shape rate (alpha)  : {:.6g}\n"
            "Rate (beta)         : {:.6g}\n"
            "Threshold           : {:.6g}\n"
            "{}{}{}".format(
                self.alpha,
                self.beta,
                self.threshold,
                self._y0_repr(),
                self._stress_repr(),
                self._mean_label(),
            )
        )


@refuses_fit_bayes(
    "GammaProcess",
    "its Bayesian fit takes arrays",
    "Use GammaProcess.fit_bayes with the DataFrame's columns.",
    methods=("fit_bayes_from_df",),
)
class GammaProcess(ToldApart):
    """Fitter for the Gamma-process degradation model (see
    :class:`GammaProcessModel`)."""

    @classmethod
    @takes_unit
    @takes_readings
    @_records_fit
    def fit(
        cls,
        x: Any,
        y: npt.ArrayLike = None,  # type: ignore[assignment]
        i: npt.ArrayLike = None,  # type: ignore[assignment]
        threshold: float = None,  # type: ignore[assignment]
        Z: npt.ArrayLike | None = None,
        stress_ref: npt.ArrayLike | None = None,
        resolution: float | None = None,
        gauge: float | None = None,
        rounding: str = "nearest",
        exact_start: bool = False,
        gauge_method: str = "exact",
        y0: float | None = None,
    ) -> GammaProcessModel:
        """
        Fit a Gamma-process degradation model by maximum likelihood.

        The parameters are fitted to the increments between each unit's
        readings, so they do not depend on where the readings start. The
        life of a unit does: it is the first passage from the level the
        unit starts at, ``y0``, to ``threshold``.

        The degradation must be monotone increasing (all increments
        non-negative); an increment that decreases raises an error pointing to
        the Wiener model for non-monotone signals.

        A gamma increment is zero with probability zero, so an increment
        recorded as exactly zero means the change was below the measurement
        resolution: it enters the likelihood as censored,
        ``P(increment <= resolution)``. Data without zero increments is
        fitted by the ordinary likelihood.

        That treats every *non-zero* increment as exact, which is fine when
        the readings are much finer than the increments. When they come
        from a coarse gauge -- a step comparable to the increments -- every
        increment is rounded, and the fit is biased (``alpha`` can come out
        at double or half its value, see the example below). Pass
        the gauge step as ``gauge`` to fit the quantised likelihood
        instead: a reading ``r`` then means the true level lies somewhere
        in the gauge bin around ``r``, and the likelihood of a unit is the
        probability that its whole path passes through its recorded bins.
        The increments of a path are not independent once rounded (two
        consecutive increments share the rounding error of the reading
        between them), so ``gauge_method="exact"`` evaluates that path
        probability by a forward recursion over each unit's readings,
        carrying the distribution of the true level across its bin (on a
        grid of cells, integrated exactly within each cell).
        ``gauge_method="independent"`` is a cheaper approximation that
        multiplies the exact probabilities of the single recorded increments,
        ignoring their dependence; it is nearly unbiased too, but less
        efficient. The true level at a unit's first reading is taken to be
        uniform over its bin, unless ``exact_start`` says it is known.

        A gauge coarser than the scatter a unit's degradation builds up
        over the whole test leaves the readings unable to tell a random
        path from a straight line: ``alpha`` and ``beta`` then run off to
        large values together, while their ratio (the mean rate) and the
        mean life stay well estimated.

        Parameters
        ----------
        x : array_like, Measurements or SurpyvalData
            Measurement times; or the readings themselves, as a
            :class:`~surpyval.Measurements` (one measurement, ``{i: {x:
            value}}``) or a :class:`~surpyval.SurpyvalData` holding them
            as ``data.m``, with ``y``, ``i`` and ``Z`` left out. A
            SurpyvalData's covariates ``Z`` are each unit's stress, held
            over all its readings; its life times and censoring are not
            used.
        y : array_like
            Degradation measurements (with arrays).
        i : array_like
            Unit identifier for each measurement (with arrays).
        threshold : float
            The degradation level defining failure, reached from below:
            for a signal that falls to a lower threshold, fit ``-y`` with
            ``threshold=-threshold``.
        Z : array_like, optional
            Stress covariates, one row per measurement, for an accelerated
            or step-stress test. The stress may differ between units and
            change during a unit's test: the stress on a measurement is the
            stress applied since the previous one. Stress speeds up the
            process clock, so the shape accrues at ``alpha * exp(gamma'
            (z - stress_ref))`` per unit time with ``beta`` unchanged;
            ``gamma`` is estimated with ``alpha`` and ``beta`` by maximum
            likelihood. At least two distinct stress levels are needed.
        stress_ref : array_like, optional
            The reference stress at which the fitted ``alpha`` applies.
            Defaults to the mean stress over the measurement intervals.
        resolution : float, optional
            The measurement resolution: an increment recorded as zero is
            taken to be somewhere in ``[0, resolution]``. Defaults to the
            smallest positive increment in the data (for readings rounded to
            a grid, the grid step). Only used when some increment is zero,
            and not with ``gauge``, which models the zeros itself.
        gauge : float, optional
            The step of the gauge the readings were rounded to. Given, the
            fit uses the quantised likelihood described above; the
            differences between readings of a unit must then be whole
            multiples of it. The default, ``None``, keeps the likelihood
            above (exact non-zero increments, censored zeros).
        rounding : {"nearest", "floor"}, optional
            How the gauge rounds, with ``gauge``: ``"nearest"`` (the
            default) means a reading ``r`` stands for a true level in
            ``[r - gauge/2, r + gauge/2)``; ``"floor"`` (a gauge that
            truncates, or a counter that ticks once a whole step is
            complete) means ``[r, r + gauge)``. Only differences between
            bins enter the likelihood, so the convention changes the fit
            only together with ``exact_start``.
        exact_start : bool, optional
            With ``gauge``: ``True`` if each unit's first reading is its
            exact true level (for instance new units at zero wear, not read
            off the gauge), so that later bins are placed relative to it by
            ``rounding``. The default, ``False``, treats the first reading
            as a gauge reading like the rest.
        gauge_method : {"exact", "independent"}, optional
            With ``gauge``: ``"exact"`` (the default) for the path
            likelihood, ``"independent"`` for the cheaper approximation
            that treats the rounded increments as independent. The exact
            method costs several times as much: a few hundred increments
            take a fraction of a second, ten thousand a few seconds.
        y0 : float, optional
            The degradation level a unit starts at, at time zero. The
            default, ``None``, estimates it from the readings: each unit's
            first reading less the degradation the fitted process accrues
            on average before it, ``alpha / beta`` per unit time (none for
            a reading at time zero; on the stress clock, at that reading's
            stress), averaged over the units -- with every unit read at
            time zero, the mean of those readings. Pass it when it is
            known: a healthy baseline, or ``0.0`` for a life measured from
            zero as before v0.23. It must be below ``threshold``. The
            estimate can be below zero (readings that start low); pass
            ``y0=0.0`` for paths known to start at zero.

        Returns
        -------
        GammaProcessModel
            The fitted model, whose life-distribution methods (``sf``,
            ``ff``, ``mean``, ...) give the first-passage time from ``y0``
            to ``threshold``.

        Raises
        ------
        NoFiniteMaximumError
            (A ``ValueError``.) Every increment is exactly proportional to
            its time step (on some stress clock, with ``Z``), or, with
            ``Z``, the degradation did not move at some stress: the
            likelihood has no maximum.

        Warns
        -----
        UserWarning
            "No finite maximum" when every increment is proportional to its
            time step but for rounding (noise-free readings), so the
            likelihood keeps increasing with ``alpha``: the returned
            ``alpha`` and ``beta`` are meaningless, and the model's
            ``maximum`` is ``"no finite maximum"``. (Readings that are
            exactly so are refused.) Without a stress, and with no
            increment of 0, the answer is otherwise proven to be the
            maximum (``maximum`` is ``"verified"``). With them the
            answer is checked as a maximum (a zero gradient and a
            positive-definite Hessian of the likelihood in the space the
            fit searched); one that is not warns that the fit "did not
            reach a verified maximum", and ``maximum`` is ``"unverified"``
            (``"not proven"`` when it is).

        Examples
        --------
        Five units whose wear accumulates in non-negative gamma-distributed
        increments (mean 0.5 per unit time):

        >>> import numpy as np
        >>> from surpyval.degradation import GammaProcess
        >>> rng = np.random.default_rng(1)
        >>> t = np.tile(np.arange(0, 110, 10.0), 5)  # 5 units, 11 readings
        >>> i = np.repeat(np.arange(5), 11)
        >>> steps = rng.gamma(shape=2.0 * 10, scale=0.25, size=(5, 10))
        >>> y = np.hstack([np.r_[0.0, np.cumsum(s)] for s in steps])
        >>> model = GammaProcess.fit(t, y, i, threshold=100)
        >>> model
        Gamma Process Degradation Model
        ===============================
        Shape rate (alpha)  : 2.61045
        Rate (beta)         : 5.45561
        Threshold           : 100
        Start level (y0)    : 0
        Mean time to failure: 209.183
        >>> model.sf([150, 200]).round(4)
        array([1.    , 0.8477])

        Wear that starts at an as-built 5 has 95 to go before 100. The
        increments, and so ``alpha`` and ``beta``, are the same, and the
        starting level is read off the readings at time zero:

        >>> worn = GammaProcess.fit(t, y + 5.0, i, threshold=100)
        >>> print(worn.y0, round(worn.mean(), 3))
        5.0 198.733

        The same wear read off a gauge with a step of 2. Rounding turns
        increments of about 5 into 4s and 6s, so fitted as exact increments
        they look far more variable than they are and ``alpha`` halves;
        the quantised likelihood puts it back near the 2.61 of the
        unrounded readings:

        >>> y_gauge = np.round(y / 2.0) * 2.0
        >>> naive = GammaProcess.fit(t, y_gauge, i, threshold=100)
        >>> quantised = GammaProcess.fit(t, y_gauge, i, 100, gauge=2.0)
        >>> print(round(naive.alpha, 2), round(quantised.alpha, 2))
        1.07 2.16
        """
        data = (x, y, i, Z)
        if gauge is not None:
            return cls._quantised_fit(
                x,
                y,
                i,
                threshold,
                Z,
                stress_ref,
                resolution,
                float(gauge),
                rounding,
                exact_start,
                gauge_method,
                y0,
            )
        if rounding != "nearest" or exact_start or gauge_method != "exact":
            raise ValueError(
                "rounding, exact_start and gauge_method describe the gauge, "
                "so they are only meaningful with gauge"
            )
        if Z is None:
            if stress_ref is not None:
                raise ValueError("stress_ref is only meaningful with Z")
            dt, dy = _increments(x, y, i)
            cls._check_monotone(dy)
            zero, delta = cls._zero_increments(dy, resolution)

            def found() -> tuple["bool | None", str]:
                return gamma_exists(
                    dt,
                    dy,
                    zero,
                    resolution,
                    None,
                    lambda: exact_increments(x, y, i),
                )

            _refuse_no_maximum("gamma process", found)
            gap = None
            if (
                zero.any()
                and (fitted_anyway() or estimates_only_active())
                and found()[0] is False
            ):
                # a bootstrap's refit: there is nothing to search for (a
                # posterior starts from the search's answer, as it can have
                # one where the likelihood has no maximum)
                alpha, beta = cls._run_off(dt[~zero], dy[~zero], " above 0")
                maximum = "no finite maximum"
            elif zero.any():
                alpha, beta, _, maximum = cls._censored_fit(
                    dt, dy, zero, delta, None
                )
            else:
                alpha, beta, gap = cls._profile_fit(dt, dy)
                if nearly_noise_free(dt, dy, None):
                    alpha, beta = cls._run_off(dt, dy)
                    maximum, gap = "no finite maximum", None
                elif gap is not None and gap <= PROVEN_WITHIN:
                    maximum = reached(True, proven=True)
                else:
                    gap = None
                    alpha, beta, maximum = cls._verified_profile(dt, dy, alpha)
            neg_ll = _gamma_neg_ll(dt, dy, zero, delta, None)
            cov = None
            if maximum != "no finite maximum":
                cov = None
                if not zero.any():
                    cov = gamma_covariance(
                        Gamma(dt, dy, None),
                        np.zeros(0),
                        np.zeros(0),
                        np.zeros(0),
                    )
                if cov is None:
                    cov = _gamma_covariance(neg_ll, alpha, beta)
                else:
                    cov = cov * np.outer([alpha, beta], [alpha, beta])
            return cls._model(
                alpha,
                beta,
                threshold,
                y0,
                data,
                maximum,
                covariance=cov,
                fit_stats=(neg_ll(np.log([alpha, beta])), dy.size),
                likelihood=(neg_ll, None),
                gap=gap,
            )
        return cls._stress_fit(data, threshold, stress_ref, resolution, y0)

    @classmethod
    def _stress_fit(
        cls,
        data: tuple,
        threshold: float,
        stress_ref: Any,
        resolution: float | None,
        y0: float | None,
    ) -> GammaProcessModel:
        """:meth:`fit` with a stress ``Z`` (and no gauge): ``alpha`` and
        the stress coefficients by maximum likelihood, ``beta`` profiled
        out, or all three jointly when zero increments are censored."""
        x, y, i, Z = data
        dt, dy, z_int = _increments_and_stress(x, y, i, Z)
        assert z_int is not None
        cls._check_monotone(dy)
        zero, delta = cls._zero_increments(dy, resolution)
        s, z_ref, scale = _stress_design(z_int, stress_ref)
        _refuse_no_maximum(
            "gamma process",
            lambda: gamma_exists(
                dt,
                dy,
                zero,
                resolution,
                z_int,
                lambda: exact_increments(x, y, i),
            ),
        )
        full_neg_ll = _gamma_neg_ll(dt, dy, zero, delta, s)
        if zero.any():
            alpha, beta, g, maximum = cls._censored_fit(dt, dy, zero, delta, s)
            cov = _gamma_covariance(full_neg_ll, alpha, beta, g, scale)
            return cls._model(
                alpha,
                beta,
                threshold,
                y0,
                data,
                maximum,
                g / scale,
                z_ref,
                covariance=cov,
                fit_stats=(
                    full_neg_ll(np.r_[np.log([alpha, beta]), g]),
                    dy.size,
                ),
                likelihood=(full_neg_ll, scale),
            )
        sum_dy = dy.sum()
        log_dy = np.log(dy)

        def neg_ll(v: npt.NDArray) -> float:
            # v = [log alpha, g]; beta profiled out given the clock
            dtau = dt * np.exp(s @ v[1:])
            log_beta = v[0] + np.log(dtau.sum() / sum_dy)
            return _gamma_terms(v[0] + np.log(dtau), log_beta + log_dy) + (
                float(np.sum(log_dy))
            )

        # the stress-free fit is the starting point (g = 0)
        alpha0 = cls._start(dt, dy)[0]
        v0 = np.concatenate([[np.log(alpha0)], np.zeros(z_int.shape[1])])
        res = _minimise(neg_ll, v0)
        start = lower_start(Gamma(dt, dy, s), res.x[1:])
        if start is not None:
            # another peak, and a higher one
            other = _minimise(neg_ll, np.r_[res.x[0], start])
            res = other if other.fun < res.fun else res
        v = np.asarray(res.x, dtype=float)
        dtau = dt * np.exp(s @ v[1:])
        alpha = float(np.exp(v[0]))
        beta = alpha * float(dtau.sum()) / sum_dy
        cov = None
        if nearly_noise_free(dt, dy, z_int):
            cls._warn_noise_free(alpha, beta, " on the fitted stress clock")
            maximum = "no finite maximum"
        else:
            likelihood = Gamma(dt, dy, s)
            g, maximum, _ = _settled(
                likelihood,
                v[1:],
                lambda: cls._checked_stress(neg_ll, res, len(dt)),
            )
            tau = float((dt * np.exp(s @ g)).sum())
            alpha = float(np.exp(likelihood.value(g)[1])) / tau
            beta = alpha * tau / sum_dy
            v = np.r_[np.log(alpha), g]
            cov = gamma_covariance(likelihood, g, s.mean(axis=0), scale)
            if cov is not None:
                each = np.r_[alpha, beta, np.ones(g.size)]
                cov = cov * np.outer(each, each)
        return cls._model(
            alpha,
            beta,
            threshold,
            y0,
            data,
            maximum,
            v[1:] / scale,
            z_ref,
            covariance=cov,
            fit_stats=(
                full_neg_ll(np.r_[np.log([alpha, beta]), v[1:]]),
                dy.size,
            ),
            likelihood=(full_neg_ll, scale),
        )

    @classmethod
    def _checked_stress(
        cls, neg_ll: Callable, res: Any, n: int
    ) -> tuple[npt.NDArray, str]:
        """The stress coefficients of the search's answer, and what
        :func:`verified_search` says of it."""
        v, maximum = verified_search(neg_ll, res, n, cls._WHAT)
        return v[1:], maximum

    #: The subject of the warning that a fit did not reach a verified
    #: maximum.
    _WHAT = "The gamma process fit"

    @staticmethod
    def _model(
        alpha: float,
        beta: float,
        threshold: float,
        y0: float | None,
        data: tuple,
        maximum: str,
        gamma: npt.NDArray | None = None,
        z_ref: npt.NDArray | None = None,
        covariance: npt.NDArray | None = None,
        fit_stats: tuple[float, int] | None = None,
        likelihood: tuple | None = None,
        gap: float | None = None,
    ) -> GammaProcessModel:
        """The fitted model, its ``y0`` as given or estimated from the
        ``data`` ``(x, y, i, Z)`` at the mean rate ``alpha / beta``, the
        ``maximum`` the fit reached, the parameter ``covariance``, the
        ``fit_stats`` (the negative log-likelihood at the estimates and
        the number of increments) and the ``likelihood`` the fit
        maximised, ``(neg_ll, scale)``: ``neg_ll`` of ``v = [log alpha,
        log beta, g]`` and the stress scale ``gamma = g / scale``
        (``None`` without stress), for the likelihood-ratio bounds; ``gap``
        is its ``maximum_gap``."""
        x, y, i, Z = data
        start = _fitted_y0(y0, x, y, i, alpha / beta, gamma, z_ref, Z)
        model = GammaProcessModel(
            alpha, beta, threshold, gamma=gamma, stress_ref=z_ref, y0=start
        )
        model.maximum, model.maximum_gap = maximum, gap
        # a fit with no finite maximum has no information to invert
        if maximum != "no finite maximum":
            model._covariance = covariance
        if fit_stats is not None:
            model._set_fit_stats(*fit_stats)
        model._likelihood = likelihood
        return model

    @classmethod
    @takes_unit
    @takes_readings
    def fit_bayes(
        cls,
        x: Any,
        y: npt.ArrayLike = None,  # type: ignore[assignment]
        i: npt.ArrayLike = None,  # type: ignore[assignment]
        threshold: float = None,  # type: ignore[assignment]
        Z: npt.ArrayLike | None = None,
        stress_ref: npt.ArrayLike | None = None,
        resolution: float | None = None,
        y0: float | None = None,
        *,
        gauge: float | None = None,
        rounding: str = "nearest",
        exact_start: bool = False,
        gauge_method: str = "exact",
        priors: Any = None,
        method: str = "auto",
        points: int | None = None,
        importance: bool = False,
    ) -> Any:
        """
        Fit the gamma process by Bayes' rule: priors on ``alpha`` and
        ``beta`` (and the stress coefficients) times the likelihood of
        the increments :meth:`fit` maximises (zero increments censored
        at the ``resolution``, as there).

        Readings off a coarse gauge (``gauge=``, with ``rounding``,
        ``exact_start`` and ``gauge_method`` as for :meth:`fit`) take the
        quantised likelihood :meth:`fit` maximises with them: the
        probability that each unit's true path passes through the gauge
        bins of its readings. Treating such readings as exact makes the
        increments look more scattered than they are, which pulls
        ``alpha`` down; the quantised likelihood does not.

        The posterior is computed on a grid for up to three free
        parameters (exact, to its stated error), and by the checked
        Laplace approximation beyond; see
        :meth:`WienerProcess.fit_bayes` for the priors and the result.

        Returns
        -------
        surpyval.degradation.bayes.BayesianProcessModel

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval.degradation import GammaProcess
        >>> rng = np.random.default_rng(1)
        >>> t = np.tile(np.arange(0, 110, 10.0), 5)
        >>> i = np.repeat(np.arange(5), 11)
        >>> steps = rng.gamma(shape=2.0 * 10, scale=0.25, size=(5, 10))
        >>> y = np.hstack([np.r_[0.0, np.cumsum(s)] for s in steps])
        >>> model = GammaProcess.fit_bayes(t, y, i, threshold=100)
        >>> lo, hi = model.mean_cri()
        >>> bool(lo < model.mean() < hi)
        True

        The same wear read off a gauge with a step of 2:

        >>> y_gauge = np.round(y / 2.0) * 2.0
        >>> read = GammaProcess.fit_bayes(t, y_gauge, i, 100, gauge=2.0)
        >>> lo, hi = read.param_cri("alpha")
        >>> bool(lo < 2.0 < hi)
        True
        """
        from surpyval.degradation import bayes

        settings = None
        if gauge is not None:
            settings = {
                "step": gauge,
                "rounding": rounding,
                "exact_start": exact_start,
                "method": gauge_method,
            }
        elif rounding != "nearest" or exact_start or gauge_method != "exact":
            raise ValueError(
                "rounding, exact_start and gauge_method describe the gauge, "
                "so they are only meaningful with gauge"
            )
        return bayes.fit(
            cls,
            x,
            y,
            i,
            threshold,
            Z,
            stress_ref,
            y0,
            resolution,
            gauge=settings,
            priors=priors,
            method=method,
            points=points,
            importance=importance,
        )

    @classmethod
    @takes_unit
    def fit_from_df(
        cls,
        df: pd.DataFrame,
        x_col: str = "x",
        y_col: str | None = None,
        i_col: str = "i",
        Z_cols: str | list[str] | None = None,
        m_col: str | None = None,
        **fit_kwargs: Any,
    ) -> GammaProcessModel:
        """
        Fit a Gamma-process degradation model from the columns of a DataFrame.

        Parameters
        ----------
        df : DataFrame
            The degradation data, one row per measurement.
        x_col, y_col, i_col : str, optional
            The columns of the measurement times, the measurements and the
            unit identifiers. Default ``"x"``, ``"y"`` and ``"i"`` (every
            DataFrame entry point names its columns with a ``_col``
            suffix, principle 21).
        m_col : str, optional
            The measurements' column by the name
            ``Measurements.from_dataframe`` gives it (unit ``i_col``, time
            ``x_col``, value ``m_col``): ``y_col``'s other name, the same
            in every way; giving both is a TypeError.
        Z_cols : str or list of str, optional
            The stress column(s), passed to :meth:`fit` as ``Z``. Their
            names are recorded on the model (as ``Z_cols``, kept by
            ``to_dict``), so its methods also take the stress as a one-row
            DataFrame and select these columns by name.
        **fit_kwargs
            The remaining arguments of :meth:`fit`: ``threshold``
            (required), and optionally ``stress_ref`` and the others.

        Returns
        -------
        GammaProcessModel
            The fitted model.
        """
        from surpyval.utils.dataframe import as_pandas as _as_pandas

        df = _as_pandas(df)
        return _fit_from_df(
            cls, df, x_col, y_col, i_col, Z_cols, fit_kwargs, m_col
        )

    @staticmethod
    def _zero_increments(
        dy: npt.NDArray, resolution: float | None
    ) -> tuple[npt.NDArray, float]:
        """The zero increments (changes below the measurement resolution)
        and the resolution they are censored at."""
        positive = dy[dy > 0]
        if positive.size == 0:
            raise ValueError(
                "every increment is zero, so the degradation never moves "
                "and a gamma process cannot be fitted"
            )
        if resolution is None:
            return dy == 0, float(positive.min())
        resolution = float(resolution)
        if not (np.isfinite(resolution) and resolution > 0):
            raise ValueError(
                "resolution must be a positive, finite number, got "
                "{!r}".format(resolution)
            )
        return dy == 0, resolution

    @classmethod
    def _censored_fit(
        cls,
        dt: npt.NDArray,
        dy: npt.NDArray,
        zero: npt.NDArray,
        resolution: float,
        s: npt.NDArray | None,
        verify: bool = True,
    ) -> tuple[float, float, npt.NDArray, str]:
        """
        Maximum likelihood with the zero increments censored at the
        resolution: each contributes ``P(increment <= resolution)``, the
        regularised lower incomplete gamma function, instead of a density.

        An exact zero has no gamma density (its log is ``-inf``); nudging
        it to a tiny positive value, as this fit used to, lets the arbitrary
        nudge drive the estimates (a data set rounded to its resolution had
        its shape cut twenty-fold). Returns ``(alpha, beta, g, maximum)``
        with ``g`` the scaled stress coefficients (empty without stress)
        and ``maximum`` what the search reached (:func:`verified_search`;
        ``"unverified"``, unchecked and without a warning, for the starting
        point of the quantised fit, ``verify=False``).
        """
        pos = ~zero
        dy_pos = dy[pos]
        q = 0 if s is None else s.shape[1]
        neg_ll = _gamma_neg_ll(dt, dy, zero, resolution, s)

        # start from the fit to the positive increments alone
        alpha0, beta0 = cls._start(dt[pos], dy_pos)
        v0 = np.concatenate([[np.log(alpha0), np.log(beta0)], np.zeros(q)])
        res = _minimise(neg_ll, v0)
        v, maximum = np.asarray(res.x, dtype=float), "unverified"
        if verify:
            v, maximum = verified_search(neg_ll, res, len(dt), cls._WHAT)
        alpha, beta = float(np.exp(v[0])), float(np.exp(v[1]))
        if not np.isfinite([alpha, beta]).all():
            # (run off beyond the largest double, without a maximum)
            alpha, beta = alpha0, beta0
        return alpha, beta, v[2:], maximum

    @classmethod
    def _verified_profile(
        cls, dt: npt.NDArray, dy: npt.NDArray, alpha: float
    ) -> tuple[float, float, str]:
        """The stationary fit's ``(alpha, beta)`` checked as a maximum of
        the profile likelihood of ``log alpha`` (``beta`` at its closed
        form), and the ``maximum`` reached (:func:`verified_search`)."""
        neg_ll = cls._profile_neg_ll(dt, dy)

        def fun(v: npt.NDArray) -> float:
            return float(neg_ll(np.exp(v[0])))

        x = np.array([np.log(alpha)])
        res = OptimizeResult(x=x, fun=fun(x))
        v, maximum = verified_search(fun, res, len(dt), cls._WHAT)
        alpha = float(np.exp(v[0]))
        return alpha, alpha * float(dt.sum()) / float(dy.sum()), maximum

    #: Cells each gauge bin is split into by the exact quantised
    #: likelihood. The discretisation error falls as the square of the cell
    #: width; sixteen puts the log-likelihood within about 1e-4 per
    #: increment of the limit (checked against Monte Carlo path
    #: probabilities), far inside the sampling error of the estimates.
    _GAUGE_CELLS = 16

    @classmethod
    def _gauge_increments(cls, dy: npt.NDArray, gauge: float) -> npt.NDArray:
        """The recorded increments, snapped to whole gauge steps (readings
        such as 12.3 - 12.2 carry floating-point noise), and checked: a
        difference that is not a whole number of steps cannot come from
        this gauge, which usually means the wrong step (or units) was
        given."""
        steps = dy / gauge
        whole = np.round(steps)
        if np.any(np.abs(steps - whole) > 1e-6 * np.maximum(1.0, whole)):
            raise ValueError(
                "the readings are not on the grid of gauge = {:g}: the "
                "differences between a unit's readings must be whole "
                "multiples of the gauge step".format(gauge)
            )
        delta = whole * gauge
        cls._check_monotone(delta)
        return delta

    @classmethod
    def _gauge_design(
        cls, gauge: float, rounding: str, exact_start: bool, gauge_method: str
    ) -> tuple[int, float | None]:
        """The cells a gauge bin is split into, and the point of the first
        bin a unit starts at (``None``: anywhere in it, uniformly). With an
        exact start the level begins at a point of the first bin: its
        middle when rounding to nearest, its bottom when flooring."""
        m = cls._GAUGE_CELLS if gauge_method == "exact" else 1
        start = None
        if exact_start:
            start = 0.5 * gauge if rounding == "nearest" else 0.0
        return m, start

    @classmethod
    def _quantised_fit(
        cls,
        x: npt.ArrayLike,
        y: npt.ArrayLike,
        i: npt.ArrayLike,
        threshold: float,
        Z: Any,
        stress_ref: Any,
        resolution: float | None,
        gauge: float,
        rounding: str,
        exact_start: bool,
        gauge_method: str,
        y0: float | None = None,
    ) -> GammaProcessModel:
        """
        Maximum likelihood for readings rounded to a gauge of step
        ``gauge``: the probability that each unit's true path passes
        through the gauge bins of its readings.

        The level at a unit's ``j``-th reading lies in a bin of width
        ``gauge``, and the bins of consecutive readings are ``Delta_j`` (the
        recorded increment) apart. Split every bin into ``m`` cells of
        width ``h``, and carry the probability of each cell forward along
        the path; within a cell the level is taken as uniform, so the
        step from cell ``a`` of one bin to cell ``b`` of the next is an
        increment into a window ``d = Delta_j + (b - a) h`` away, with
        probability ``(H(d + h) - 2 H(d) + H(d - h)) / h`` where ``H`` is
        the integral of the gamma CDF (:func:`_gauge_cell_probabilities`).
        The uniform level within a cell is the only approximation -- the
        increment's distribution is integrated exactly, even the singular
        density of a shape below one -- and its error falls as ``h**2``.
        With one cell per bin (``gauge_method="independent"``) the
        recursion reduces to the product of the single-increment
        probabilities.
        """
        if resolution is not None:
            raise ValueError(
                "resolution and gauge are alternatives: resolution censors "
                "the zero increments alone, while gauge models every reading "
                "as rounded (zeros included), so pass only gauge"
            )
        if not (np.isfinite(gauge) and gauge > 0):
            raise ValueError(
                "gauge must be a positive, finite number, got {!r}".format(
                    gauge
                )
            )
        check_option("rounding", rounding, ("nearest", "floor"))
        check_option("gauge_method", gauge_method, ("exact", "independent"))
        s: npt.NDArray | None = None
        if Z is None:
            if stress_ref is not None:
                raise ValueError("stress_ref is only meaningful with Z")
            dt, dy = _increments(x, y, i)
        else:
            dt, dy, z_int = _increments_and_stress(x, y, i, Z)
            assert z_int is not None
            s, z_ref, scale = _stress_design(z_int, stress_ref)

        delta = cls._gauge_increments(dy, gauge)
        zero, _ = cls._zero_increments(delta, gauge)
        m, start = cls._gauge_design(
            gauge, rounding, exact_start, gauge_method
        )
        log_lik = _quantised_log_likelihood(delta, i, gauge, m, start)

        def neg_ll(v: npt.NDArray) -> float:
            # per increment, so the optimiser's absolute gradient tolerance
            # does not tighten with the size of the data (see below)
            dtau = dt if s is None else dt * np.exp(s @ v[2:])
            ll = log_lik(np.exp(v[0]) * dtau, float(np.exp(v[1])))
            return -ll / len(dt)

        # the censored fit (zeros censored at the gauge step, every other
        # increment exact) is the starting point
        alpha0, beta0, g0, _ = cls._censored_fit(
            dt, delta, zero, gauge, s, verify=False
        )
        if alpha0 * float(np.mean(dt)) > MOST_SHAPE:
            # (it ran off; a large shape with a fine gauge is where to start)
            alpha0, beta0 = capped_start(alpha0, beta0, dt, MOST_GAUGE_SHAPE)
        v0 = np.concatenate([[np.log(alpha0), np.log(beta0)], g0])
        # The recursion sums many second differences, so the log-likelihood
        # carries round-off noise (around 1e-13 for a few hundred
        # increments, growing with their number) -- enough to spoil forward
        # difference gradients, and to stall BFGS short of an absolute
        # gradient tolerance on a large data set, leaving the slow
        # Nelder-Mead fallback to finish. Central differences on the
        # per-increment log-likelihood avoid both.
        res = _minimise(neg_ll, v0, jac="3-point")
        # (the objective is already per increment)
        v, maximum = verified_search(neg_ll, res, 1.0, cls._WHAT)
        alpha, beta = float(np.exp(v[0])), float(np.exp(v[1]))
        data = (x, y, i, Z)
        # The quantised likelihood carries round-off noise (see above), so
        # its Hessian is taken with a step well above it.
        cov = _gamma_covariance(
            lambda u: len(dt) * neg_ll(u),
            alpha,
            beta,
            v[2:] if s is not None else None,
            scale if s is not None else None,
            step=1e-4 * np.maximum(np.abs(v), 1.0),
        )
        fit_stats = (len(dt) * neg_ll(v), len(dt))

        def full_neg_ll(u: npt.NDArray) -> float:
            return len(dt) * neg_ll(u)

        if s is None:
            return cls._model(
                alpha,
                beta,
                threshold,
                y0,
                data,
                maximum,
                covariance=cov,
                fit_stats=fit_stats,
                likelihood=(full_neg_ll, None),
            )
        return cls._model(
            alpha,
            beta,
            threshold,
            y0,
            data,
            maximum,
            v[2:] / scale,
            z_ref,
            covariance=cov,
            fit_stats=fit_stats,
            likelihood=(full_neg_ll, scale),
        )

    @staticmethod
    def _check_monotone(dy: npt.NDArray) -> None:
        if np.any(dy < 0):
            # A falling signal is the common case: say how to fit it (#663).
            falling = (
                "For a signal that falls to a lower threshold, negate y and "
                "the threshold (fit -y with threshold=-threshold; the life "
                "distribution is the same). "
                if np.sum(dy) < 0
                else ""
            )
            raise ValueError(
                "the degradation decreases over at least one interval, but a "
                f"Gamma process is monotone increasing. {falling}Use "
                "WienerProcess for non-monotone / noisy signals."
            )

    @staticmethod
    def _profile_neg_ll(dt: npt.NDArray, dy: npt.NDArray) -> Callable:
        """The negative log-likelihood of ``alpha`` with ``beta`` profiled
        out, for strictly positive increments ``dy`` over time steps (or
        clock steps) ``dt``."""
        log_dt, log_dy = np.log(dt), np.log(dy)
        log_rate = np.log(dt.sum() / dy.sum())
        constant = float(np.sum(log_dy))

        def neg_ll(alpha: float) -> float:
            # Profile out beta: d/dbeta -> beta = alpha * sum_dt / sum_dy.
            log_alpha = np.log(alpha)
            return constant + _gamma_terms(
                log_alpha + log_dt, log_alpha + log_rate + log_dy
            )

        return neg_ll

    @classmethod
    def _profile_fit(
        cls, dt: npt.NDArray, dy: npt.NDArray
    ) -> tuple[float, float, float | None]:
        """The stationary (stress-free) fit to strictly positive increments
        (zeros go through :meth:`_censored_fit`): ``(alpha, beta, gap)``,
        with the most that the log-likelihood can be above it anywhere
        (``_process_proof.gamma_rate``). Infinite where the increments are
        proportional to their steps."""
        alpha, gap = gamma_rate(dt, dy)
        return alpha, alpha * float(dt.sum() / dy.sum()), gap

    @classmethod
    def _start(cls, dt: npt.NDArray, dy: npt.NDArray) -> tuple[float, float]:
        """:meth:`_profile_fit`'s ``(alpha, beta)`` for a search to start
        at, with a shape of no more than a million a step."""
        alpha = min(gamma_rate(dt, dy)[0], MOST_SHAPE / float(np.mean(dt)))
        return alpha, alpha * float(dt.sum() / dy.sum())

    @classmethod
    def _run_off(
        cls, dt: npt.NDArray, dy: npt.NDArray, those: str = ""
    ) -> tuple[float, float]:
        """``(alpha, beta)``, with a warning, for increments proportional to
        their steps: the best mean rate, and a shape so large that the life
        is all but one time, short of where the rounding of the readings
        would stop it. (At least 1e6 a unit of time, and a million a
        step.)"""
        alpha = max(cls._start(dt, dy)[0], min(gamma_rate(dt, dy)[0], 1e6))
        beta = alpha * float(dt.sum() / dy.sum())
        cls._warn_noise_free(alpha, beta, those=those)
        return alpha, beta

    @staticmethod
    def _warn_noise_free(
        alpha: float, beta: float, clock: str = "", those: str = ""
    ) -> None:
        """Warn that the readings are noise-free to rounding (#392).

        Increments exactly proportional to their time steps (on some stress
        ``clock``, with stress) are a deterministic path: a gamma process
        fits them ever better as ``alpha`` grows (the increments' variance
        ``alpha / beta^2`` per unit time shrinking to 0), so its likelihood
        has no finite maximum. Those are refused before the search
        (``_process_proof.gamma_exists``). Here are those that are so but
        for the last digits of a double, whose fit is of their rounding.
        """
        warn_no_maximum(
            f"every increment{those} is proportional to its time step{clock} "
            "(noise-free readings), so the gamma process likelihood keeps "
            "increasing as the shape rate alpha grows, the increments' "
            "variance shrinking to 0",
            f"The reported alpha = {alpha:.4g} and beta = {beta:.4g} "
            "(where the search stopped) are meaningless",
            "the degradation is a deterministic path (a mean rate of "
            f"{alpha / beta:.4g} per unit time{clock}) that reaches the "
            "threshold at a fixed time; model it as such rather than as a "
            "gamma process",
        )
