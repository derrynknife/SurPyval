"""The accelerated (AFT) survival part of the joint likelihood: the
marker speeds up an item's ageing rather than multiplying its hazard.

Item ``i``'s clock runs at the rate

    psi_i(s) = exp(gamma'z_i + eta_i(s)),

``eta_i`` the marker's part (:func:`~._likelihood.predictor`: the
value's effect times the path less its centre, the slope's effect times
its slope), so that by age ``t`` it has used up the *effective age*

    A_i(t) = int_0^t psi_i(s) ds,

and its survival and hazard are those of the baseline at that age,

    S_i(t) = S0(A_i(t)),     h_i(t) = h0(A_i(t)) psi_i(t).

An hour at a high reading uses more than an hour of life, and that life
is not given back when the reading falls (the cumulative-exposure model
of step-stress testing, with the marker as the stress). With a marker
that never changes and a Weibull baseline this is the proportional
hazards model with every effect multiplied by ``beta``; otherwise the
two differ.

The effective age is by the cumulative hazard's rule of
:mod:`._likelihood`: ``s = lo + (hi - lo) w^4`` and 15-point
Gauss-Legendre in ``w`` (the path at fixed fractions of the age, and a
path whose slope is singular at age 0 kept accurate). An interval's
cumulative hazard ``H0(A(hi)) - H0(A(lo))`` is taken from the effective
age at ``lo`` and the age used up over ``(lo, hi]``, integrated
directly, so a narrow interval late in life keeps its precision.

The baseline enters through three functions of the log effective age
(``_log_H0``, ``_log_h0`` and ``_log_H0_between``), the Weibull's
here; another baseline (a log-normal or log-logistic one) is those three
functions.

Everything else -- the paths, the prior, the readings, the adaptive
Gauss-Hermite nodes and the fit -- is the joint model's own
(:mod:`._likelihood`); this module gives the lifetime's terms of the
integrand and of the search for each item's mode.
"""

from __future__ import annotations

from typing import Any

import autograd.numpy as anp
import numpy as np
import numpy.typing as npt
from autograd.extend import defjvp, defvjp, primitive
from autograd.scipy.special import logsumexp
from autograd.tracer import getval

from ._likelihood import (
    JointArrays,
    PathFunction,
    _between,
    age_rule,
    log1mexp,
    predictor,
)

# -- the baseline (Weibull), as functions of the log effective age ------------


@primitive
def _inverse(x: Any) -> Any:
    return 1.0 / x


@primitive
def _log(x: Any) -> Any:
    """``log x``, with a second derivative for an ``x`` whose square is past
    the largest double: ``alpha`` is, on the way to a shape of 0."""
    return np.log(x)


defvjp(_inverse, lambda ans, x: lambda g: -(g * _inverse(x)) * _inverse(x))
defjvp(_inverse, lambda g, ans, x: -(g * _inverse(x)) * _inverse(x))
defvjp(_log, lambda ans, x: lambda g: g * _inverse(x))
defjvp(_log, lambda g, ans, x: g * _inverse(x))


def _log_H0(log_a: Any, theta: dict) -> Any:
    """``log H0(a)``: the Weibull's ``beta (log a - log alpha)``."""
    return theta["beta"] * (log_a - _log(theta["alpha"]))


def _log_h0(log_a: Any, theta: dict) -> Any:
    """``log h0(a)``: the Weibull's ``log(beta / alpha) + (beta - 1)
    (log a - log alpha)``."""
    beta, log_alpha = theta["beta"], _log(theta["alpha"])
    return anp.log(beta) - log_alpha + (beta - 1) * (log_a - log_alpha)


#: The log of a share below which 1 plus it is 1.
_LOST = -40.0


def _log_expm1(x: Any) -> Any:
    """``log(exp(x) - 1)`` for ``x > 0``, accurate for a small and a
    large ``x`` (finite derivatives on both branches)."""
    small = anp.maximum(anp.minimum(x, 1.0), 1e-300)
    big = anp.maximum(x, 1.0)
    return anp.where(
        x > 1.0,
        big + anp.log1p(-anp.exp(-big)),
        anp.log(anp.expm1(small)),
    )


def _log_H0_between(
    log_lo: Any, log_width: Any, theta: dict, start: npt.NDArray
) -> Any:
    """``log (H0(a + da) - H0(a))``, ``a = exp(log_lo)`` the effective
    age at an interval's start and ``da = exp(log_width)`` the age used
    up over it; where ``start`` is ``False`` the interval starts at age
    0 (``a = 0``, ``log_lo`` ignored). For the Weibull, ``H0(a) (expm1(
    beta log1p(da / a)))``, which keeps its digits when ``da`` is small
    beside ``a``, and is ``H0(a) beta da / a`` where it is lost in it."""
    beta = theta["beta"]
    from_zero = _log_H0(log_width, theta)
    lo = anp.where(start[:, None], log_lo, 0.0)
    ratio = anp.where(start[:, None], log_width - lo, 0.0)
    lost = getval(ratio) < _LOST
    grown = beta * anp.logaddexp(0.0, anp.where(lost, 0.0, ratio))
    later = _log_H0(lo, theta) + anp.where(
        lost, anp.log(beta) + ratio, _log_expm1(grown)
    )
    return anp.where(start[:, None], later, from_zero)


# -- the effective age --------------------------------------------------------


def _log_rate(
    theta: dict,
    path: PathFunction,
    params: Any,
    arrays: JointArrays,
    ages: npt.NDArray,
    centre: float,
) -> Any:
    """``log psi`` at ``ages`` ``(N, A)`` for parameters ``(N, K, P)``:
    ``(N, K, A)``, the covariates' part and the marker's."""
    lin = anp.dot(arrays.Z, theta["gamma"])
    return lin[:, None, None] + predictor(theta, path, params, ages, centre)


def log_age_between(
    theta: dict,
    path: PathFunction,
    params: Any,
    arrays: JointArrays,
    lo: npt.NDArray,
    hi: npt.NDArray,
    centre: float,
) -> Any:
    """``log int_lo^hi psi(s) ds`` at the nodes ``(N, K)``, the age used
    up over ``(lo_i, hi_i]``, for ``0 <= lo < hi`` (finite); with a lag,
    split there, and as finely as the path says
    (:func:`~._likelihood.age_rule`)."""
    rule = age_rule(lo, hi, path.cuts, path.finer)
    log_psi = _log_rate(theta, path, params, arrays, rule.ages, centre)
    return logsumexp(rule.logw[:, None, :] + log_psi, axis=-1)


def log_age(
    theta: dict,
    path: PathFunction,
    params: Any,
    arrays: JointArrays,
    t: npt.NDArray,
    centre: float,
) -> Any:
    """``log A(t_i | theta)``, the effective age, at the nodes ``(N, K)``:
    finite everywhere (the age 1's where ``t_i`` is 0, for the caller to
    mask), so a derivative through a mask is never ``0 * inf``."""
    safe = np.where(t > 0, t, 1.0)
    return log_age_between(
        theta, path, params, arrays, np.zeros(safe.size), safe, centre
    )


# -- the lifetime's terms of the integrand ------------------------------------


def log_cumhaz(
    theta: dict,
    path: PathFunction,
    params: Any,
    arrays: JointArrays,
    t: npt.NDArray,
    centre: float,
) -> Any:
    """``log H(t_i | theta) = log H0(A(t_i))`` at the nodes ``(N, K)``
    (``-inf`` where ``t_i`` is 0)."""
    out = _log_H0(log_age(theta, path, params, arrays, t, centre), theta)
    return anp.where((t > 0)[:, None], out, -anp.inf)


def log_event(
    theta: dict,
    path: PathFunction,
    params: Any,
    arrays: JointArrays,
    centre: float,
) -> Any:
    """``log h(T_i | theta) = log h0(A(T_i)) + log psi(T_i)`` at the
    nodes (at age 1 where ``T_i`` is 0, a left censored item's, which has
    no event there)."""
    T = np.where(arrays.T > 0, arrays.T, 1.0)
    log_a = log_age(theta, path, params, arrays, T, centre)
    log_psi = _log_rate(theta, path, params, arrays, T[:, None], centre)
    return _log_h0(log_a, theta) + log_psi[..., 0]


def log_fails_between(
    theta: dict,
    path: PathFunction,
    params: Any,
    arrays: JointArrays,
    lo: npt.NDArray,
    hi: npt.NDArray,
    centre: float,
) -> Any:
    """``log (1 - S(hi | theta) / S(lo | theta))`` at the nodes ``(N,
    K)``, the probability of failing in ``(lo, hi]`` having reached
    ``lo``; 0 for a row whose ``hi`` is ``inf``. The interval's
    cumulative hazard is the baseline's between the effective age at
    ``lo`` and that plus the age used up over the interval."""
    rows, lo_s, hi_s = _between(lo, hi)
    if not rows.any():
        return anp.zeros(params.shape[:2])
    log_width = log_age_between(
        theta, path, params, arrays, lo_s, hi_s, centre
    )
    start = lo_s > 0
    log_lo = log_age(theta, path, params, arrays, lo_s, centre)
    log_dH = _log_H0_between(log_lo, log_width, theta, start)
    return anp.where(rows[:, None], log1mexp(log_dH), 0.0)


# -- the lifetime's terms of the search for each item's mode ------------------


def mode_terms(
    theta: dict,
    arrays: JointArrays,
    d: npt.NDArray,
    t: npt.NDArray,
    upper: npt.NDArray | None,
    followed: Any,
    log_effect: Any,
    weighted: Any,
    rule: Any = age_rule,
) -> tuple:
    """The lifetime's part of ``-log`` the integrand at one point of the
    varying parameters per row, its gradient and its (Gauss-Newton)
    curvature: ``(f, g, H)`` of shapes ``(N,)``, ``(N, q)``, ``(N, q,
    q)``. ``followed``, ``log_effect`` and ``weighted`` are the
    links' values and Jacobians at given ages, the marker's part of the
    log rate, and the gradient and Gauss-Newton curvature of a weighted
    sum of the rate in the varying parameters (as
    :func:`~._likelihood._mode_objective` defines them); ``rule(lo,
    hi)`` is the rule over each row's ages (:func:`~._likelihood.age_rule`).

    With the effective age ``A``, the shares ``lam`` of it at the rule's
    ages, the mean ``a = sum lam g`` of the gradient ``g`` of the log rate
    there and ``S = sum lam g g'``, the Weibull's ``H = (A / alpha)^beta``
    has gradient ``beta H a`` and curvature ``beta H (S - a a') + beta^2 H a
    a'``, both parts positive semi-definite (Cauchy-Schwarz). An event adds
    ``-(beta - 1) log A - log psi(T)``, whose curvature ``(1 - beta) (S - a
    a')`` is joined to the first part, its weight held at 0 or above. An
    interval's term is as in the proportional hazards search: ``-log(1 -
    exp(-Delta))`` with a Gauss-Newton curvature along ``Delta``'s
    gradient. ``A`` is only ever its logarithm: it is past the largest
    double where a marker with a large effect has a small shape, at a
    hazard that is quite ordinary."""
    alpha = float(theta["alpha"])
    beta = float(theta["beta"])
    lin = arrays.Z @ np.asarray(theta["gamma"], dtype=float)

    def age(lo: npt.NDArray, width: npt.NDArray) -> tuple:
        """The log of the age used up over ``(lo, lo + width]``, and over
        its shares at the rule's ages the mean gradient of the log rate and
        ``S``."""
        over = rule(lo, lo + width)
        terms = followed(over.ages)
        log_lam = lin[:, None] + over.logw + log_effect(terms)
        log_A = np.asarray(logsumexp(log_lam, axis=1))
        grad, curve = weighted(np.exp(log_lam - log_A[:, None]), terms)
        return log_A, grad, curve

    positive = t > 0
    safe = np.where(positive, t, 1.0)
    log_A, a, S = age(np.zeros(safe.size), safe)
    log_A = np.where(positive, log_A, 0.0)
    a = np.where(positive[:, None], a, 0.0)
    S = np.where(positive[:, None, None], S, 0.0)
    log_alpha = np.log(alpha)
    H_t = np.where(positive, np.exp(beta * (log_A - log_alpha)), 0.0)
    outer = np.einsum("ni,nj->nij", a, a)
    f = H_t.copy()
    g = (beta * H_t)[:, None] * a
    weight = np.maximum(beta * H_t - d * (beta - 1.0), 0.0)
    H = (
        weight[:, None, None] * (S - outer)
        + (beta**2 * H_t)[:, None, None] * outer
    )
    if np.any(d > 0):
        f = f - d * (beta - 1.0) * log_A
        g = g - (d * (beta - 1.0))[:, None] * a
        at_T = followed(safe[:, None])
        f = f - d * log_effect(at_T)[:, 0]
        for effect, _, JT in at_T:
            g = g - (d * effect)[:, None] * JT[:, 0]
    if upper is not None:
        rows, lo, hi = _between(t, upper)
        if rows.any():
            log_dA, da, _ = age(lo, hi - lo)
            start = rows & (lo > 0)
            log_lo = np.where(start, log_A, 0.0)
            a_lo = np.where(start[:, None], a, 0.0)
            grown = np.logaddexp(0.0, log_dA - log_lo)
            H_lo = np.exp(beta * (log_lo - log_alpha))
            H_own = np.exp(beta * (log_dA - log_alpha))
            delta = np.where(start, H_lo * np.expm1(beta * grown), H_own)
            delta = np.where(rows, delta, 1.0)
            # d Delta = h0(A_hi) dA_hi - h0(A_lo) dA_lo, with dA_hi =
            # dA_lo + d(dA): the difference of the two hazards taken
            # from expm1, so a narrow interval keeps its digits
            by_dA = beta * np.where(
                start,
                H_lo * np.exp((beta - 1.0) * grown + log_dA - log_lo),
                H_own,
            )
            by_lo = beta * np.where(
                start, H_lo * np.expm1((beta - 1.0) * grown), 0.0
            )
            g_delta = by_dA[:, None] * da + by_lo[:, None] * a_lo
            g_delta = np.where(rows[:, None], g_delta, 0.0)
            small = -np.expm1(-delta)
            f = f - np.where(rows, np.log(small), 0.0)
            g = g - np.where(rows, 1.0 / np.expm1(delta), 0.0)[:, None] * (
                g_delta
            )
            curve = np.where(rows, np.exp(-delta) / small**2, 0.0)
            H = H + curve[:, None, None] * np.einsum(
                "ni,nj->nij", g_delta, g_delta
            )
    return f, g, H
