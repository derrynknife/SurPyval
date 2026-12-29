"""
The joint frailty model of recurrent events and a terminal event.

Many units have events that repeat -- repairs of a machine, readmissions
of a patient -- until an event that ends the history for good: the
machine is scrapped, the patient dies. Where the units that have many
recurrences also tend to reach the terminal event sooner, the terminal
event is not independent censoring of the recurrent events, and a model
of the recurrent events alone (which treats it as such) is biased. The
joint frailty model (Liu, Wolfe and Huang 2004; Rondeau, Mathoulin-Pelissier,
Jacqmin-Gadda, Brouste and Soubeyran 2007) gives each unit one
unobserved frailty ``u`` that acts on both processes:

.. math::
    r_i(t \\mid u) = u \\, r_0(t) \\, e^{\\beta' Z_i}, \\qquad
    \\lambda_i(t \\mid u) = u^{\\alpha} \\, \\lambda_0(t) \\,
    e^{\\gamma' Z_i},

the recurrent intensity and the terminal hazard. ``theta``, the variance
of ``u``, says how much the units differ; ``alpha`` says how the frailty
acts on the terminal event: ``alpha > 0`` when units with more
recurrences reach it sooner, ``alpha = 0`` when it is independent of
them. Both baselines are Weibull, :math:`R_0(t) = (t / \\eta_r)^{k_r}`
and :math:`\\Lambda_0(t) = (t / \\eta_t)^{k_t}`; the recurrent baseline is
then the power-law (Crow-AMSAA) intensity. With ``baseline=SplineNHPP(knots)``
the log of ``R_0`` is that model's restricted cubic spline instead.

The parameters are the recurrent baseline's (two, or the spline's
coefficients), the terminal scale and shape, ``theta``, ``alpha``, and the
coefficients. Below, ``more`` is by how many the recurrent baseline has more
than the Weibull's two, and so how far the rest are moved.

The marginal likelihood integrates the frailty out of each unit's
likelihood by adaptive Gauss-Hermite quadrature over ``w = log u``,
centred on the mode of each unit's integrand and scaled by its curvature
there, for the gamma frailty (mean 1, variance ``theta``) and the
log-normal one (``log u ~ N(0, theta)``).
"""

from __future__ import annotations

import contextlib
import contextvars
import functools
import warnings
from collections import deque
from collections.abc import Iterator
from typing import Any

import numpy as np
import numpy.typing as npt
from autograd import grad as _ag_grad
from autograd import hessian as _ag_hessian
from autograd.scipy.special import gammaln, logsumexp
from autograd.tracer import getval
from numpy.typing import ArrayLike
from scipy.optimize import minimize
from scipy.special import digamma, roots_legendre
from scipy.stats import chi2

import surpyval.utils.boxed_numpy as anp
from surpyval._parameter_bounds import ParameterBoundsMixin
from surpyval.recurrent._baseline_slopes import _LEAST
from surpyval.recurrent.inference import (
    LikelihoodInferenceMixin,
    check_alpha_ci,
)
from surpyval.recurrent.parametric._no_best_fit import run_offs_kept
from surpyval.recurrent.parametric.spline_nhpp import SplineNHPP
from surpyval.recurrent.regression._separation import refuse_or_flag
from surpyval.recurrent.regression.proportional_intensity import (
    alias_covariates,
)
from surpyval.recurrent.serialisation import intensity_dist_by_name
from surpyval.serialisation import (
    SerialisableMixin,
    dict_numbers,
    require_model_tag,
    stamp_schema,
)
from surpyval.univariate.regression._aliasing import (
    aliased_bound,
    covariate_columns,
    dataframe_covariates,
    fit_columns,
)
from surpyval.utils.fitter import singleton_fitter
from surpyval.utils.fitter_repr import FitterRepr
from surpyval.utils.linalg import no_wald_at_an_end
from surpyval.utils.model_data import event_data
from surpyval.utils.no_bayes import refuses_fit_bayes
from surpyval.utils.no_maximum import (
    PASSED_CHECKS,
    maximum_entry,
    quiet_maximum_warnings,
    reached,
    restored_maximum,
    warn_unverified,
)
from surpyval.utils.no_maximum_proof import (
    Model,
    raising_direction,
    rows_of,
)
from surpyval.utils.recurrent_data import (
    accepts_terminal_surpyval_data,
    notes_text,
    terminal_event_rows,
    unit_ends,
)
from surpyval.utils.rng import as_generator
from surpyval.utils.shapes import keeps_query_shape, numeric_array
from surpyval.utils.units import takes_unit
from surpyval.utils.validation import (
    check_bound_method,
    check_option,
    not_a_caller,
    warn_past_tested,
)
from surpyval.utils.wald_maximum import wald_needs_a_maximum
from surpyval.utils.warnings import caller_stacklevel, ignoring_warnings
from surpyval.utils.ways_out import (
    names_its_missing_bounds,
    refuses_other_letters,
    who_takes,
)

__all__ = ["JointFrailty", "JointFrailtyModel"]

FAMILIES = ("gamma", "lognormal")
TIME_SCALES = ("calendar", "gap")
BOUNDS = ("two-sided", "lower", "upper")
BASELINE_NAMES = [
    "recurrent_scale",
    "recurrent_shape",
    "terminal_scale",
    "terminal_shape",
]
#: The number of nodes of the frailty integral, a trapezoid rule in
#: ``w = log u`` over each unit's own range: from its integrand's mode out
#: to where the integrand has fallen by a factor ``e^-_DROP`` on either
#: side. The gamma frailty's integrand has an exponential (not Gaussian)
#: left tail in ``w`` -- ``u^(D + 1/theta)`` near 0 -- which Gauss-Hermite
#: quadrature, even adaptive, follows badly (an error of 4e-4 in the
#: log-integral at theta = 2 with no events); the trapezoid rule on a
#: smooth integrand that has died away at both ends converges
#: geometrically. Against scipy's adaptive quadrature the log-integral is
#: within 1e-10 (``test_joint_frailty.py``).
N_NODES = 64
_DROP = 36.0
#: The integral over age in ``mcf``: Gauss-Legendre nodes per panel of
#: the log of age, the panels' width in units of ``1 / max(shape)`` (the
#: log of age over which either cumulative hazard grows by a factor
#: ``e``), the head's cumulative terminal hazard below which a series in
#: it is exact to rounding, the fall (in nats) below its peak at which
#: the integrand is taken to have died away, and the panels taken at a
#: time.
N_TIME_NODES = 16
_MCF_PANEL = 1.0
_MCF_HEAD = 1e-8
_MCF_DROP = 40.0
_MCF_BATCH = 32
_EXP_CAP = 700.0
#: What a warning of a likelihood-ratio bound that is not confirmed says to
#: do about it.
_LR_CHECK = "Check it with method='bootstrap'"

#: How many times the frailty integral could not be resolved in double
#: precision: its integrand's mode not found, its range not found within
#: the doublings searched, or its integral not resolved by the adaptive
#: rule within ``_MAX_PANELS`` panels (#1800). The likelihood-ratio
#: searches read it (``guard_hits``, ``LikelihoodProblem.guard_count``),
#: and do not keep a crossing whose check met it. (A unit with no value
#: at all, its integrand overflowing at an optimiser's trial step or its
#: integral divergent, is nan, which a search steps back from: not lost
#: precision, and not counted.)
_GUARD_HITS = [0]


def guard_hits() -> int:
    """How many times the frailty integral could not be resolved so far
    (``_GUARD_HITS``)."""
    return _GUARD_HITS[0]


#: The most nodes the frailty integral's uniform (trapezoid) rule takes;
#: past it the adaptive rule (``_adaptive_panels``) is used (#1800)
_MAX_NODES = 4000

#: The adaptive rule's tolerance: each panel's estimated error within
#: this share of the unit's integral (its share of the range, at least
#: 1e-3), so the integral's relative error is within it, or within the
#: round-off of the log-integrand's terms where that is larger: about
#: 1e-14 times their size at the mode (``1 + |h| + |D w| + |log g|``)
_QUAD_TOL = 1e-13

#: The most panels (of 15 nodes) the adaptive rule takes for a unit; one
#: not resolved within them is said (``FrailtyIntegralWarning``)
_MAX_PANELS = 400

#: The most safeguarded Newton steps the frailty integrand's mode takes
#: (``_mode``); a mode not found within them is ``nan``.
_MODE_STEPS = 500


class FrailtyIntegralWarning(UserWarning):
    """The joint frailty model's frailty integral could not find its
    integrand's mode for some unit, so the likelihood there is ``nan``, or
    could not resolve it to its tolerance, so it may be off."""


#: The not-found modes met in the public call under way, collected so that
#: the call warns once, at its end (``_summarising_not_found``): ``None``
#: outside one, where each integral warns for itself. A context variable,
#: so that calls in other threads (or tasks) keep their own.
_NOT_FOUND: contextvars.ContextVar[list[Any] | None] = contextvars.ContextVar(
    "joint_frailty_not_found", default=None
)


#: What each likelihood of the likelihood-ratio search under way met
#: (``_said_of_the_region``): ``(parameters, value, entries)``, ``value``
#: ``None`` for a function of the parameters. ``None`` outside a search.
_TRIALS: contextvars.ContextVar[list[Any] | None] = contextvars.ContextVar(
    "joint_frailty_trials", default=None
)


def _at_trial(evaluate: Any, params: Any, keep: bool = True) -> Any:
    """``evaluate(params)``; in a likelihood-ratio search, what its frailty
    integrals could not resolve is kept with the parameters (``keep``), not
    recorded."""
    trials = _TRIALS.get()
    if trials is None:
        return evaluate(params)
    met: list[Any] = []
    token = _NOT_FOUND.set(met)
    try:
        value = evaluate(params)
    finally:
        _NOT_FOUND.reset(token)
    if met and keep:
        at = np.array(params, dtype=float)
        trials.append((at, value if isinstance(value, float) else None, met))
    return value


@contextlib.contextmanager
def _said_of_the_region(
    region: Any, alpha_ci: float, bound: str
) -> Iterator[None]:
    """A likelihood-ratio search, of whose frailty integrals that could not
    be resolved only those that bear on the bound are said: at parameters
    the level allows, or, where there is no likelihood to tell (``nan``),
    at parameters among those it allows (in the box about every such point
    the searches met, half as wide again on each side). A search's trial
    step can go far out, to a shape of 1e54, and step back: the bound does
    not rest on it."""
    outer = _NOT_FOUND.get()
    trials: list[Any] = []
    token = _TRIALS.set(trials)
    try:
        yield
    finally:
        _TRIALS.reset(token)
        if trials and outer is not None:
            best = float(region.neg_ll(region.params))
            tail = alpha_ci if bound == "two-sided" else 2.0 * alpha_ci
            most = best + 0.5 * chi2.ppf(1.0 - min(tail, 1.0), 1) + 0.01
            kept = region.__dict__.get("_lr_nll_memo", (None, {}))[1]
            allowed = [region.params]
            allowed += [np.frombuffer(k) for k, v in kept.items() if v <= most]
            positive = region.on_logs
            box = _on_logs(np.array(allowed), positive)
            low, high = box.min(axis=0), box.max(axis=0)
            width = 0.5 * (high - low)
            for at, value, met in trials:
                if value is None:
                    value = kept.get(at.tobytes(), np.nan)
                there = _on_logs(at, positive)
                among = np.all(
                    (there >= low - width) & (there <= high + width)
                )
                if value <= most or (np.isnan(value) and among):
                    outer.extend(met)


def _on_logs(params: npt.NDArray, positive: list[int]) -> npt.NDArray:
    """The parameters with the baselines' ``positive`` ones on their logs."""
    out = np.array(params, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        out[..., positive] = np.log(out[..., positive])
    return out


def _not_found(
    count: int,
    first: tuple[float, float, float],
    alpha: float,
    theta: float,
    resolved: bool = True,
) -> None:
    """Record (in a public call) or warn of ``count`` units whose mode was
    not found (or, ``resolved`` False, whose integral the adaptive rule did
    not resolve within ``_MAX_PANELS`` panels), ``first`` the first one's
    ``(D, A, B)``."""
    seen = _NOT_FOUND.get()
    entry = (count, first, alpha, theta, resolved)
    if seen is not None:
        seen.append(entry)
        return
    _warn_not_found([entry])


def _warn_not_found(seen: list[Any]) -> None:
    for kind in (True, False):
        mine = [e for e in seen if e[4] is kind]
        if not mine:
            continue
        count, (D, A, B), alpha, theta, _ = mine[0]
        alphas = [e[2] for e in mine]
        many = (
            f" (in {len(mine)} evaluations, {sum(e[0] for e in mine)} unit "
            f"integrals in all, at alpha from {min(alphas):.6g} to "
            f"{max(alphas):.6g})"
            if len(mine) > 1
            else ""
        )
        where = (
            f"the first: D = {D:.6g}, A = {A:.6g}, B = {B:.6g}) at alpha = "
            f"{alpha:.6g}, theta = {theta:.6g}"
        )
        text = (
            "The joint frailty model's frailty integral could not find its "
            f"integrand's mode for {count} unit(s) ({where}, within "
            f"{_MODE_STEPS} steps{many}; the likelihood there is nan, not a "
            "value. A fit or bound that reaches these parameters is not "
            "computed there"
            if kind
            else "The joint frailty model's frailty integral could not be "
            f"resolved to a relative error of {_QUAD_TOL:g} for {count} "
            f"unit(s) ({where}, within {_MAX_PANELS} panels of 15 nodes"
            f"{many}; the likelihood there is computed, but may be off by "
            "more. A fit or bound that reaches these parameters may not be "
            "accurate there"
        )
        warnings.warn(
            text + ": refit from another start (init=...), or use "
            "method='wald' or method='bootstrap' for its bounds.",
            FrailtyIntegralWarning,
            stacklevel=caller_stacklevel(),
        )


def _summarising_not_found(method: Any) -> Any:
    """Wrap a public method so that the modes not found in it, however
    many evaluations met them (a fit's trial steps, a profile's solves),
    are said once, at its end, outside any warnings its searches
    silence."""

    @not_a_caller
    @functools.wraps(method)
    def wrapped(*args: Any, **kwargs: Any) -> Any:
        if _NOT_FOUND.get() is not None:
            return method(*args, **kwargs)
        seen: list[Any] = []
        token = _NOT_FOUND.set(seen)
        try:
            return method(*args, **kwargs)
        finally:
            _NOT_FOUND.reset(token)
            if seen:
                _warn_not_found(seen)

    return wrapped


# Gauss-Kronrod 7-15 on [-1, 1] (QUADPACK's qk15): the Kronrod nodes
# and weights, and the Gauss weights on its every other node
_GK_X = np.array(
    [
        -0.991455371120812639206854697526329,
        -0.949107912342758524526189684047851,
        -0.864864423359769072789712788640926,
        -0.741531185599394439863864773280788,
        -0.586087235467691130294144845693013,
        -0.405845151377397166906606412076961,
        -0.207784955007898467600689403773245,
        0.0,
        0.207784955007898467600689403773245,
        0.405845151377397166906606412076961,
        0.586087235467691130294144845693013,
        0.741531185599394439863864773280788,
        0.864864423359769072789712788640926,
        0.949107912342758524526189684047851,
        0.991455371120812639206854697526329,
    ]
)
_GK_WK = np.array(
    [
        0.022935322010529224963732008058970,
        0.063092092629978553290700663189204,
        0.104790010322250183839876322541518,
        0.140653259715525918745189590510238,
        0.169004726639267902826583426598550,
        0.190350578064785409913256402421014,
        0.204432940075298892414161999234649,
        0.209482141084727828012999174891714,
        0.204432940075298892414161999234649,
        0.190350578064785409913256402421014,
        0.169004726639267902826583426598550,
        0.140653259715525918745189590510238,
        0.104790010322250183839876322541518,
        0.063092092629978553290700663189204,
        0.022935322010529224963732008058970,
    ]
)
_GK_WG = np.zeros(15)
_GK_WG[[1, 3, 5, 7, 9, 11, 13]] = [
    0.129484966168869693270611432679082,
    0.279705391489276667901467771423780,
    0.381830050505118944950369775488975,
    0.417959183673469387755102040816327,
    0.381830050505118944950369775488975,
    0.279705391489276667901467771423780,
    0.129484966168869693270611432679082,
]


# ---------------------------------------------------------------------------
# The frailty integral
# ---------------------------------------------------------------------------
def _expm1_minus(w: Any) -> Any:
    """``exp(w) - 1 - w`` without cancellation near 0."""
    wv = getval(w)
    if wv is w:
        # (a plain array: the same steps with nothing asked of autograd)
        xp: Any = np
    else:
        xp = anp
    if np.all(np.abs(wv) >= 0.05):
        return xp.expm1(w) - w
    series = w**2 * (
        0.5
        + w
        * (
            1.0 / 6
            + w * (1.0 / 24 + w * (1.0 / 120 + w * (1.0 / 720 + w / 5040)))
        )
    )
    small = np.abs(wv) < 0.05
    return xp.where(small, series, xp.expm1(w) - w)


def _gamma_constant(k: Any) -> Any:
    """``log Gamma(k) - k log k + k``, the normalising constant of the
    gamma frailty's log-density in ``w = log u`` (shape and rate ``k =
    1 / theta``), by its Stirling series where ``k`` is large, where the
    direct form loses its digits to cancellation."""
    if float(getval(k)) < 30.0:
        return gammaln(k) - k * anp.log(k) + k
    inv = 1.0 / k
    inv2 = inv * inv
    return (
        0.5 * np.log(2 * np.pi)
        - 0.5 * anp.log(k)
        + inv
        * (
            1.0 / 12
            - inv2 * (1.0 / 360 - inv2 * (1.0 / 1260 - inv2 * (1.0 / 1680)))
        )
    )


def _gamma_constant_slope(k: float) -> float:
    """The slope of ``_gamma_constant`` in ``k``, ``digamma(k) - log k``, by
    its series where ``k`` is large."""
    if k < 30.0:
        return float(digamma(k) - np.log(k))
    inv = 1.0 / k
    inv2 = inv * inv
    return -0.5 * inv - inv2 * (
        1.0 / 12 - inv2 * (1.0 / 120 - inv2 * (1.0 / 252 - inv2 / 240))
    )


def _log_density(w: Any, theta: Any, family: str) -> Any:
    """The log-density of ``w = log u``."""
    if family == "gamma":
        k = 1.0 / theta
        return -k * _expm1_minus(w) - _gamma_constant(k)
    return -(w**2) / (2.0 * theta) - 0.5 * anp.log(2.0 * np.pi * theta)


def _terminal_term(log_B: npt.NDArray, alpha: float, w: Any) -> Any:
    """``B e^{alpha w}`` as ``e^{log B + alpha w}``, capped at
    ``e^700``: exact where a tiny ``B`` (a steep terminal baseline
    short of its scale) meets a large ``alpha w``, which ``B`` times a
    capped ``e^{alpha w}`` lost."""
    return np.exp(np.minimum(log_B + alpha * w, _EXP_CAP))


def _mode(
    D: npt.NDArray,
    A: npt.NDArray,
    log_B: npt.NDArray,
    alpha: float,
    theta: float,
    family: str,
) -> tuple[npt.NDArray, npt.NDArray, npt.NDArray]:
    """The mode ``w*`` of ``D w - A e^w - B e^{alpha w} + log g(w)``, its
    curvature ``-h''(w*)`` (the function is concave), and where it was not
    found, by safeguarded Newton steps. ``B`` is given by its log, so
    that the terminal term ``e^{log B + alpha w}`` is exact where ``B``
    itself would underflow.

    The slope ``h'`` falls strictly (``h'' < 0`` for any ``alpha``), so
    its root is bracketed by stepping out from the start, and each Newton
    step that leaves the bracket is replaced by its midpoint, to a step of
    1e-12 relative. The start is the least of the mode's upper bounds:
    ``log((D + k) / (A + k))`` (gamma), and for ``alpha > 0``,
    ``log((D + k) / (alpha B)) / alpha``, where the terminal term alone
    takes the slope to zero. From the first alone, with ``alpha w`` near
    230, each Newton step moved by about ``1 / alpha`` and 200 of them
    fell short of the mode: from ``alpha`` near 109 a unit with ``D`` =
    113 and ``B`` = 4.8e-8 had its integral's nodes off its peak, a
    gamma log-integral of -5578 at ``alpha`` = 110 where it is 11.80
    (#1798). A mode not found
    within ``_MODE_STEPS`` steps is ``nan``, and flagged in the third
    array, so the integral has no value there rather than a wrong one,
    and says so (``log_frailty_integral``)."""
    if family == "gamma":
        k = 1.0 / theta
        # (``D + k`` is not positive for a unit with a terminal event and
        # ``alpha`` at or below ``-(n + k)``: the mode is then held up by
        # the terminal term alone, and the bracket is stepped out from 0)
        with np.errstate(divide="ignore", invalid="ignore"):
            start = np.where(D + k > 0, np.log((D + k) / (A + k)), 0.0)
    else:
        k = 0.0
        start = np.zeros_like(D, dtype=float)

    def slope(w: npt.NDArray) -> tuple[npt.NDArray, npt.NDArray]:
        ew = np.exp(np.clip(w, -_EXP_CAP, _EXP_CAP))
        beaw = _terminal_term(log_B, alpha, w)
        if family == "gamma":
            g1 = D - A * ew - alpha * beaw + k * (1.0 - ew)
            g2 = -(A + k) * ew - alpha**2 * beaw
        else:
            g1 = D - A * ew - alpha * beaw - w / theta
            g2 = -A * ew - alpha**2 * beaw - 1.0 / theta
        return g1, g2

    w = np.array(np.broadcast_to(start, np.shape(D)), dtype=float)
    if alpha > 0:
        # (an upper bound of the mode: always for the gamma, ``D + k`` >
        # 0; for the log-normal, whose slope has ``-w / theta`` in place
        # of ``k (1 - e^w)``, only where it is not negative)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            side = (np.log(D + k) - np.log(alpha) - log_B) / alpha
        bound = np.isfinite(side) & (log_B > -np.inf) & (D + k > 0)
        if family != "gamma":
            bound &= side >= 0
        w = np.where(bound, np.minimum(w, side), w)
    # The bracket: ``lo`` where the slope is positive, ``hi`` where it is
    # not, stepped out from the start in doubling steps
    g1, g2 = slope(w)
    # (terms that overflow at the start: an optimiser's trial step; and
    # for the gamma, ``D + k`` not above 0 with no terminal term to hold
    # the integrand up as ``w`` falls, ``B`` of 0 or ``alpha`` not below
    # 0, where the integral diverges and there is no mode)
    with np.errstate(invalid="ignore"):
        overflow = ~(np.isfinite(g1) & np.isfinite(g2))
    # No mode to find at all: for the gamma, ``D + k`` not above 0 with no
    # terminal term to hold the integrand up; for any family, ``alpha`` so
    # large (``alpha^2`` past 1e308: the walk's probe of the edge of the
    # space, 1.8e308) that the terminal term is a step no double resolves
    none = np.zeros(np.shape(w), dtype=bool)
    if family == "gamma":
        none |= (D + k <= 0) & ~((alpha < 0) & (log_B > -np.inf))
    if not np.isfinite(alpha * alpha):
        none |= log_B > -np.inf
    overflow |= none
    lo = np.where(g1 > 0, w, np.nan)
    hi = np.where(g1 > 0, np.nan, w)
    # (no bracket, and no steps, where there is no mode to find: such a
    # unit was searched for its 500 steps, 22 ms an evaluation for 60 units
    # at alpha of 1.8e308)
    lo, hi = np.where(none, w, lo), np.where(none, w, hi)
    reach = 1.0
    for _ in range(80):
        need_lo, need_hi = np.isnan(lo), np.isnan(hi)
        if not (np.any(need_lo) or np.any(need_hi)):
            break
        probe = np.where(need_lo, w - reach, w + reach)
        gp, _ = slope(probe)
        lo = np.where(need_lo & (gp > 0), probe, lo)
        hi = np.where(need_hi & ~(gp > 0), probe, hi)
        reach *= 2.0
    # Newton's steps, safeguarded as ``rtsafe`` (Press et al., Numerical
    # Recipes, 9.4): the midpoint of the bracket wherever a step leaves it
    # or would not halve the step before it, so a step of about
    # ``1 / |alpha|`` where an exponential term dominates (alpha of -100,
    # or 1000 for the log-normal) gives way to bisection
    done = np.array(none, dtype=bool)
    before = hi - lo
    for _ in range(_MODE_STEPS):
        g1, g2 = slope(w)
        lo = np.where(g1 > 0, w, lo)
        hi = np.where(g1 > 0, hi, w)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            newton = w - g1 / g2
            slow = np.abs(2.0 * g1) > np.abs(before * g2)
        # (a curvature that overflows, ``alpha^2 B e^{alpha w}`` past
        # 1e308 at alpha of -300, makes Newton's step zero, not small)
        bisect = ~((newton >= lo) & (newton <= hi)) | slow
        bisect |= ~np.isfinite(newton) | ~np.isfinite(g2)
        new = np.where(bisect, 0.5 * (lo + hi), newton)
        # (absolute near 0: wider than the peak, 1 / sqrt(curvature), only
        # for alpha near 1e13, which a fit does not reach)
        tol = 1e-12 * (1.0 + np.abs(w))
        settled = (np.abs(new - w) <= tol) | (hi - lo <= tol) | (g1 == 0.0)
        before = np.where(done, before, new - w)
        w = np.where(done, w, np.where(g1 == 0.0, w, new))
        done = done | settled
        if np.all(done):
            break
    # Not found: the search ran out of steps, or had no bracket. Where the
    # slope itself is not finite (parameters so extreme, an optimiser's
    # trial step, that its terms overflow, at the start or where the
    # search ended) there is no mode to find, and no value, which a
    # search steps back from, as before.
    g1, g2 = slope(w)
    with np.errstate(invalid="ignore"):
        overflow |= np.isfinite(w) & ~(np.isfinite(g1) & np.isfinite(g2))
    unfound = ~done & ~overflow & np.isfinite(D) & np.isfinite(A)
    unfound &= ~np.isnan(log_B) & (log_B < np.inf)
    w = np.where(done & ~none, w, np.nan)
    ew = np.exp(np.clip(w, -_EXP_CAP, _EXP_CAP))
    beaw = _terminal_term(log_B, alpha, w)
    if family == "gamma":
        curv = (A + k) * ew + alpha**2 * beaw
    else:
        curv = A * ew + alpha**2 * beaw + 1.0 / theta
    return w, curv, unfound


def log_frailty_integral(
    D: Any,
    A: Any,
    B: Any,
    alpha: Any,
    theta: Any,
    family: str = "gamma",
    n_nodes: int = N_NODES,
    *,
    log_B: Any = None,
) -> Any:
    """
    The frailty integral of the joint frailty model, elementwise,

    .. math::
        \\log \\int_0^\\infty u^D e^{-A u - B u^\\alpha} \\, dG_\\theta(u),

    with ``G`` the gamma (mean 1, variance ``theta``) or log-normal
    (``log u ~ N(0, theta)``) frailty distribution, by an ``n_nodes``-point
    trapezoid rule in ``w = log u`` over the range where the integrand
    matters: from its mode (found by Newton's method; the log-integrand is
    concave) out to where it has fallen by ``e^-36`` on either side.
    Where that rule would need more than 4000 nodes (a terminal term
    ``e^(alpha w)`` steep over a wide range, a long gamma tail) it is an
    adaptive Gauss-Kronrod rule in its place, to a relative error of
    1e-13, or the round-off of the log-integrand's terms where larger
    (about 1e-14 times their size at its mode), said with a
    ``FrailtyIntegralWarning`` where not met within 400 panels. The
    mode, the range and the panels only place the nodes, so they are not
    differentiated: autograd's derivatives are those of the rule with the
    nodes held, which is a valid quadrature wherever they are.
    ``theta <= 0`` is the model without frailty, ``u = 1``:
    ``-A - B``.

    Parameters
    ----------
    D, A, B : array_like
        Broadcast together: a unit's count of events (``n + alpha delta``,
        its recurrent events and ``alpha`` times its terminal flag), its
        cumulative recurrent intensity at ``u = 1`` and its cumulative
        terminal hazard at ``u = 1``.
    alpha : float
        The power of the frailty in the terminal hazard.
    theta : float
        The variance of the frailty (gamma) or of its logarithm
        (log-normal).
    family : {'gamma', 'lognormal'}, optional
        The frailty distribution. Default ``'gamma'``.
    n_nodes : int, optional
        The least number of nodes of the trapezoid rule. Default 64; more
        are taken where a unit's integrand is wide, for steps of at most
        0.3 in ``w`` (and ``0.3 / |alpha|``).
    log_B : array_like, optional
        The log of ``B``, given in its place (``B`` is then ``None``):
        the terminal term is ``e^(log B + alpha w)``, so a ``B`` too
        small for a double (a steep terminal baseline well short of its
        scale), which matters where ``alpha`` is large, keeps its
        value. The model's likelihood passes it.

    Returns
    -------
    numpy.ndarray
        The log-integral, of the broadcast shape.

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval.recurrent.joint_frailty import log_frailty_integral
    >>> # A gamma frailty with alpha = 1 has a closed form:
    >>> # log E[u^D e^{-(A + B) u}] for theta = 0.5, D = 2, A + B = 1.5
    >>> value = log_frailty_integral(2.0, 1.0, 0.5, 1.0, 0.5)
    >>> from scipy.special import gammaln
    >>> k = 2.0
    >>> exact = (gammaln(k + 2) - gammaln(k) + k * np.log(k)
    ...          - (k + 2) * np.log(k + 1.5))
    >>> bool(abs(value - exact) < 1e-12)
    True
    """
    # The terminal term is carried as ``e^(log B + alpha w)``: ``B`` times
    # ``e^(alpha w)`` capped at e^700 lost it where ``B`` is tiny and
    # ``alpha w`` past 700 (a gamma log-integral of 3114 for 700 at
    # alpha = 961, B = 5.7e-310), and a ``B`` that underflows loses it
    # altogether. (The likelihood-ratio profiles of the joint frailty fit
    # reach such parameters, and read the wrong values as a likelihood
    # above the fit's.)
    by_log = log_B is not None
    if by_log:
        B_in = log_B
        LBv = np.asarray(getval(log_B), dtype=float)
    else:
        B_in = B
        Bv = np.asarray(getval(B), dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            LBv = np.where(Bv > 0, np.log(np.where(Bv > 0, Bv, 1.0)), -np.inf)
            LBv = np.where(np.isnan(Bv) | (Bv < 0), np.nan, LBv)
            LBv = np.where(Bv == np.inf, np.inf, LBv)
    Dv, Av, LBv = np.broadcast_arrays(
        np.asarray(getval(D), dtype=float),
        np.asarray(getval(A), dtype=float),
        LBv,
    )
    missing = ~(np.isfinite(Dv) & np.isfinite(Av) & (LBv < np.inf))
    if (
        np.any(missing)
        and not np.all(missing)
        and Dv.shape == np.shape(D)
        and Dv.shape == np.shape(A)
        and Dv.shape == np.shape(B_in)
    ):
        # A missing value (a nan covariate in a query) gives nan there
        # only: the others are computed on their own, so one row's nan
        # does not place the nodes of the rest.
        out = np.full(Dv.shape, np.nan)
        keep = ~missing
        out[keep] = log_frailty_integral(
            Dv[keep],
            Av[keep],
            None,
            getval(alpha),
            getval(theta),
            family,
            n_nodes,
            log_B=LBv[keep],
        )
        return out
    tv = np.float64(getval(theta))
    av = np.float64(getval(alpha))
    if not (np.isfinite(tv) and np.isfinite(av)):
        return 0.0 * D + 0.0 * A + 0.0 * B_in + np.nan
    if tv <= 0.0:
        return -1.0 * A - (anp.exp(log_B) if by_log else 1.0 * B) + 0.0 * D
    shape = Dv.shape
    placed = _placed(
        Dv.ravel(), Av.ravel(), LBv.ravel(), av, tv, family, n_nodes
    )
    if placed is None:
        return 0.0 * D + 0.0 * A + 0.0 * B_in + np.nan
    nodes, log_step, adaptive, blank = placed
    nodes = nodes.reshape(shape + nodes.shape[-1:])
    log_step = log_step.reshape(shape + log_step.shape[1:])
    Dx = anp.expand_dims(D + 0.0 * Dv, -1)
    Ax = anp.expand_dims(A + 0.0 * Av, -1)
    with np.errstate(
        over="ignore", under="ignore", invalid="ignore", divide="ignore"
    ):
        if by_log:
            log_Bx = anp.expand_dims(log_B + 0.0 * Dv, -1)
        else:
            # (the log where B > 0; where it is 0, B e^(alpha w) itself,
            # whose derivative in B is kept)
            positive = LBv > -np.inf
            Bx = anp.expand_dims(B + 0.0 * Dv, -1)
            log_Bx = anp.log(anp.where(positive[..., None], Bx, 1.0))
        terminal = anp.exp(anp.minimum(log_Bx + alpha * nodes, _EXP_CAP))
        if not by_log:
            e_aw = anp.exp(anp.clip(alpha * nodes, -_EXP_CAP, _EXP_CAP))
            terminal = anp.where(positive[..., None], terminal, Bx * e_aw)
        e_w = np.exp(np.clip(nodes, -_EXP_CAP, _EXP_CAP))
        h = Dx * nodes - Ax * e_w - terminal
        h = h + _log_density(nodes, theta, family)
        if adaptive:
            value = logsumexp(h + log_step, axis=-1)
        else:
            value = log_step + logsumexp(h, axis=-1)
    if np.any(blank):
        value = value + np.where(blank.reshape(shape), np.nan, 0.0)
    return value


#: The last placings of the nodes (``_placed``), and the most nodes of one that
#: is kept
_KEPT: deque[tuple] = deque(maxlen=2)
_KEPT_NODES = 1_000_000


def _placed(
    Dr: npt.NDArray,
    Ar: npt.NDArray,
    LBr: npt.NDArray,
    av: Any,
    tv: Any,
    family: str,
    n_nodes: int,
) -> tuple[npt.NDArray, npt.NDArray, bool, npt.NDArray] | None:
    """The nodes in ``w = log u`` of each unit's integral
    (``log_frailty_integral``), one row a unit, the logs of their weights
    (one a unit for the uniform rule, one a node for the adaptive one),
    whether the rule is the adaptive one, and the units that have no value.
    ``None`` where no unit has one.

    A search asks for the slopes where it has just asked for the value, so
    the last two placings are kept (the integral to each unit's end and the
    one to its entry). One with a unit whose mode or integral was not found
    is not: it is said of each time.
    """
    # (as asked, and with the limits that the work is held to)
    limits = (_MODE_STEPS, _MAX_NODES, _MAX_PANELS)
    at = (av, tv, family, n_nodes, limits)
    given = (Dr, Ar, LBr)
    for key, arrays, placed in list(_KEPT):
        if key == at and all(map(np.array_equal, arrays, given)):
            return placed
    before = _GUARD_HITS[0]
    placed = _place(Dr, Ar, LBr, av, tv, family, n_nodes)
    if (
        placed is not None
        and _GUARD_HITS[0] == before
        and placed[0].size <= _KEPT_NODES
    ):
        _KEPT.append((at, tuple(np.array(v) for v in given), placed))
    return placed


def _place(
    Dr: npt.NDArray,
    Ar: npt.NDArray,
    LBr: npt.NDArray,
    av: Any,
    tv: Any,
    family: str,
    n_nodes: int,
) -> tuple[npt.NDArray, npt.NDArray, bool, npt.NDArray] | None:
    """The nodes that ``_placed`` gives."""
    with np.errstate(all="ignore"):
        m, curv, unfound = _mode(Dr, Ar, LBr, av, tv, family)
    if np.any(unfound):
        _GUARD_HITS[0] += 1
        rows = np.flatnonzero(unfound)
        _not_found(
            int(rows.size),
            (
                float(Dr[rows[0]]),
                float(Ar[rows[0]]),
                float(np.exp(LBr[rows[0]])),
            ),
            float(av),
            float(tv),
        )
    with np.errstate(divide="ignore", invalid="ignore"):
        s = 1.0 / np.sqrt(curv)
    # No value for a unit whose mode was not found, whose integrand
    # overflows (an optimiser's trial step) or whose integral diverges:
    # nan there, which a search steps back from, and only there
    blank = unfound | ~(np.isfinite(m) & np.isfinite(s) & (s > 0))
    if np.all(blank):
        return None
    if np.any(blank):
        # (the others' integrals are placed and computed as ever, about a
        # stand-in mode for these)
        m = np.where(blank, 0.0, m)
        s = np.where(blank, 1.0, s)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        top = _h_values(m, Dr, Ar, LBr, av, tv, family)
        ends = []
        for side in (-1.0, 1.0):
            t = np.ones_like(m)
            for _ in range(14):
                drop = top - _h_values(
                    m + side * t * s, Dr, Ar, LBr, av, tv, family
                )
                # (a stand-in for a unit with no value is not searched)
                short = ~(drop > _DROP) & ~blank
                if not np.any(short):
                    break
                t = np.where(short, 2.0 * t, t)
            else:
                # (the range not found within the doublings searched)
                _GUARD_HITS[0] += 1
            ends.append(t)
    left, right = ends
    # (a stand-in's range, one scale each way, costs no nodes)
    left, right = np.where(blank, 1.0, left), np.where(blank, 1.0, right)
    # The trapezoid rule's error falls as exp(-2 pi d / step), with d the
    # half-width of the strip about the real line where the integrand is
    # analytic and bounded: pi / 2 for the e^w term, pi / (2 |alpha|) for
    # the e^(alpha w) one. Steps of 0.3 / max(1, |alpha|) keep it below
    # 1e-14, and a quarter of the integrand's scale at its mode resolves
    # its peak where the frailty is narrow.
    h_max = np.minimum(0.3 / max(1.0, abs(av)), 0.25 * s)
    want = (left + right) * s / h_max
    if not np.all(np.isfinite(want)):
        return None
    adaptive = bool(np.max(want, initial=1.0) > _MAX_NODES)
    if adaptive:
        # More nodes than the uniform rule takes: the adaptive rule, its
        # nodes only where its error estimate wants them (#1800). (Chosen
        # for the whole array: one wide unit takes every unit of its call
        # onto the adaptive rule, which resolves each to its tolerance.)
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            scale = 1.0 + np.abs(top) + np.abs(Dr * m)
            scale = scale + np.abs(_log_density(m, tv, family))

            def h_of(w: npt.NDArray, unit: npt.NDArray) -> npt.NDArray:
                return _h_values(
                    w,
                    Dr[unit][:, None],
                    Ar[unit][:, None],
                    LBr[unit][:, None],
                    av,
                    tv,
                    family,
                )

            # (where the terminal term, and the e^w term, rise from e^-40
            # to e^4)
            k_w = 1.0 / tv if family == "gamma" else 0.0
            with np.errstate(divide="ignore"):
                log_a = np.log(Ar + k_w)
            none = np.full_like(m, np.nan)
            cliff = []
            for level in (-40.0, 4.0):
                c = (level - LBr) / av if av != 0.0 else none
                cliff.append(np.where(np.isfinite(c), c, np.nan))
                c = level - log_a
                cliff.append(np.where(np.isfinite(c), c, np.nan))
            flat, log_w, unresolved = _adaptive_panels(
                h_of,
                top,
                m - left * s,
                m + right * s,
                scale,
                2.0 * s,
                m,
                cliff,
            )
        unresolved &= ~blank
        if np.any(unresolved):
            _GUARD_HITS[0] += 1
            rows = np.flatnonzero(unresolved)
            _not_found(
                int(rows.size),
                (
                    float(Dr[rows[0]]),
                    float(Ar[rows[0]]),
                    float(np.exp(LBr[rows[0]])),
                ),
                float(av),
                float(tv),
                resolved=False,
            )
        return flat, log_w, True, blank
    n_nodes = int(
        np.clip(np.ceil(np.max(want, initial=1.0)), n_nodes, _MAX_NODES)
    )
    grid = np.linspace(-1.0, 1.0, n_nodes)
    half = 0.5 * (left + right) * s
    centre = m + 0.5 * (right - left) * s
    nodes = centre[:, None] + half[:, None] * grid
    step = half * (grid[1] - grid[0])
    return nodes, np.log(step), False, blank


def log_frailty_slopes(
    D: npt.NDArray,
    A: npt.NDArray,
    alpha: float,
    theta: float,
    family: str,
    log_B: npt.NDArray,
) -> tuple[npt.NDArray, ...]:
    """The slopes of ``log_frailty_integral`` in ``D``, ``A``, ``log_B``,
    ``alpha`` (with ``D`` held) and ``theta``, for arrays of one shape and in
    arrays, with nothing traced.

    With the nodes held, as autograd's derivatives of the integral hold them,
    each is an average over the nodes of the slope of the integrand's log,
    weighted by the integrand: ``w``, ``-u``, ``-B u^alpha``,
    ``-w B u^alpha``, and the slope of the log-density. ``nan`` where the
    integral has no value.

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval.recurrent.joint_frailty import log_frailty_slopes
    >>> # Without a terminal term, minus the slope in A is the mean of the
    >>> # frailty given its events: for a gamma, (D + 1/theta)/(A + 1/theta)
    >>> D, A, no_B = np.array([2.0]), np.array([1.5]), np.array([-np.inf])
    >>> _, by_A, *_ = log_frailty_slopes(D, A, 1.0, 0.5, "gamma", no_B)
    >>> bool(abs(-by_A[0] - (2 + 2) / (1.5 + 2)) < 1e-12)
    True
    """
    missing = ~(np.isfinite(D) & np.isfinite(A) & (log_B < np.inf))
    av, tv = np.float64(alpha), np.float64(theta)
    none = tuple(np.full(D.shape, np.nan) for _ in range(5))
    if np.any(missing) or not (np.isfinite(tv) and np.isfinite(av)):
        return none
    if tv <= 0.0:
        zero = np.zeros(D.shape)
        return zero, zero - 1.0, -np.exp(log_B), zero, zero
    placed = _placed(D, A, log_B, av, tv, family, N_NODES)
    if placed is None:
        return none
    w, log_step, adaptive, blank = placed
    with np.errstate(all="ignore"):
        u = np.exp(np.clip(w, -_EXP_CAP, _EXP_CAP))
        exponent = log_B[:, None] + av * w
        terminal = np.exp(np.minimum(exponent, _EXP_CAP))
        h = D[:, None] * w - A[:, None] * u - terminal
        h = h + _log_density(w, tv, family)
        if adaptive:
            h = h + log_step
        share = np.exp(h - np.max(h, axis=1, keepdims=True))
        share = share / np.sum(share, axis=1, keepdims=True)
        # (a term at its cap does not move)
        moving = share * np.where(exponent < _EXP_CAP, terminal, 0.0)
        if family == "gamma":
            k = 1.0 / tv
            by_theta = k * k * (np.sum(share * _expm1_minus(w), axis=1))
            by_theta = by_theta + k * k * _gamma_constant_slope(k)
        else:
            by_theta = np.sum(share * w * w, axis=1) / (2.0 * tv * tv)
            by_theta = by_theta - 0.5 / tv
        out = (
            np.sum(share * w, axis=1),
            -np.sum(share * u, axis=1),
            -np.sum(moving, axis=1),
            -np.sum(moving * w, axis=1),
            by_theta,
        )
    return tuple(np.where(blank, np.nan, v) for v in out)


def _adaptive_panels(
    h_of: Any,
    top: npt.NDArray,
    lo: npt.NDArray,
    hi: npt.NDArray,
    noise_scale: npt.NDArray,
    width: npt.NDArray,
    mode: npt.NDArray,
    cliff: list[npt.NDArray],
) -> tuple[npt.NDArray, npt.NDArray, npt.NDArray]:
    """Nodes and log-weights of a Gauss-Kronrod (7-15) rule on panels of
    ``[lo, hi]`` per unit, each split in two until its error is within
    ``_QUAD_TOL`` of the unit's integral (its share by width, at least
    1e-3 of it) or the round-off of the terms of ``h``, for the units
    whose integrand the uniform rule would need more than ``_MAX_NODES``
    nodes for (#1800): a terminal term ``e^(alpha w)`` steep over a range
    much wider than ``1 / alpha``, or a long gamma tail.

    ``h_of(w, unit)`` is the log-integrand at nodes ``w`` of units
    ``unit``, ``top`` its value at the ``mode``; ``noise_scale`` the size
    of its terms, whose round-off is noise no rule removes; ``width`` the
    first panels' width (twice the peak's scale). ``cliff`` the ends of
    where the terms ``B e^(alpha w)`` and ``(A + k) e^w`` rise from
    ``e^-40`` to ``e^4`` (``nan`` where there is none): panel edges are
    placed there, so that no panel has a cliff between its edge and its
    first node, all of its nodes past it, an integral of 0 and an error
    of 0 (accepted, and the sliver before the cliff lost, by up to 6e-3
    at ``alpha`` of -600 or 4000), nor its onset in a corner no node
    reaches (a long gamma tail, 3.5e-10 off). A unit whose range has no
    width (its peak narrower than the doubles at its mode) is the
    Laplace value there: one node at the mode, of weight
    ``sqrt(2 pi)`` times the peak's scale (``width / 2``). A panel whose
    nodes all underflow is accepted only where the integrand's largest
    value on it (concave: at the mode, or the edge nearest it) is below
    ``e^-60`` of the top. Returns the nodes
    and log-weights (padded per unit with weight 0) and where the error
    was not met within ``_MAX_PANELS`` panels."""
    n = lo.size
    first = np.clip(np.ceil((hi - lo) / width), 2, 32)
    first = np.where(np.isfinite(first), first, 2)
    edges = [
        lo[:, None]
        + (hi - lo)[:, None]
        * np.minimum(np.arange(33)[None, :] / first[:, None], 1.0)
    ]
    for end in cliff:
        edges.append(np.where(np.isfinite(end), end, hi)[:, None])
    edge = np.sort(
        np.clip(np.concatenate(edges, axis=1), lo[:, None], hi[:, None]),
        axis=1,
    )
    real = edge[:, 1:] > edge[:, :-1]
    unit = np.nonzero(real)[0]
    a, b = edge[:, :-1][real], edge[:, 1:][real]
    count = np.bincount(unit, minlength=n)
    point = count == 0
    unresolved = np.zeros(n, dtype=bool)
    eps = np.finfo(float).eps
    # (the integral of the panels accepted so far, per unit)
    accepted = np.zeros(n)
    kept_u, kept_a, kept_b = [], [], []
    while unit.size:
        mid, half = 0.5 * (a + b), 0.5 * (b - a)
        f = np.exp(
            h_of(mid[:, None] + half[:, None] * _GK_X, unit)
            - top[unit][:, None]
        )
        K = half * (f @ _GK_WK)
        raw = np.abs(K - half * (f @ _GK_WG))
        # QUADPACK's estimate: |K - G| scaled down where the panel is
        # smooth, and not below the round-off of the terms of h
        asc = half * (np.abs(f - (K / (2.0 * half))[:, None]) @ _GK_WK)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            err = np.where(
                asc > 0, asc * np.minimum(1.0, (200.0 * raw / asc) ** 1.5), raw
            )
        noise = 50.0 * eps * half * (np.abs(f) @ _GK_WK) * noise_scale[unit]
        # (the unit's integral: its accepted panels and these)
        total = accepted + np.bincount(unit, K, minlength=n)
        share = np.maximum((b - a) / (hi - lo)[unit], 1e-3)
        ok = ~(err > np.maximum(_QUAD_TOL * total[unit] * share, noise))
        # A panel whose every node underflows says nothing of its integral
        # (its error reads 0): accepted only where the integrand's largest
        # value on it is negligible
        empty = ~(K > 0)
        if np.any(empty):
            peak = np.clip(mode[unit[empty]], a[empty], b[empty])
            with np.errstate(over="ignore", invalid="ignore"):
                high = h_of(peak[:, None], unit[empty])[:, 0]
            ok[empty] &= ~(high - top[unit[empty]] > -60.0)
        # (the panel count is that before this pass's splits: a unit may
        # end with up to twice ``_MAX_PANELS``)
        full = count[unit] >= _MAX_PANELS
        unresolved[unit[~ok & full]] = True
        keep = ok | full
        accepted += np.bincount(unit[keep], K[keep], minlength=n)
        kept_u.append(unit[keep])
        kept_a.append(a[keep])
        kept_b.append(b[keep])
        split = ~keep
        unit, a, b, mid = unit[split], a[split], b[split], mid[split]
        count += np.bincount(unit, minlength=n)
        unit = np.concatenate([unit, unit])
        a, b = np.concatenate([a, mid]), np.concatenate([mid, b])
    U = np.concatenate(kept_u + [np.zeros(0, dtype=int)])
    order = np.argsort(U, kind="stable")
    U = U[order]
    A_ = np.concatenate(kept_a + [np.zeros(0)])[order]
    B_ = np.concatenate(kept_b + [np.zeros(0)])[order]
    per = np.bincount(U, minlength=n)
    slot = np.arange(U.size) - np.repeat(np.cumsum(per) - per, per)
    mid, half = 0.5 * (A_ + B_), 0.5 * (B_ - A_)
    nodes = np.zeros((n, max(int(per.max(initial=0)), 1), _GK_X.size))
    log_w = np.full(nodes.shape, -np.inf)
    nodes[U, slot] = mid[:, None] + half[:, None] * _GK_X
    with np.errstate(divide="ignore"):
        log_w[U, slot] = np.log(half[:, None] * _GK_WK)
    # (the Laplace value where the range has no width)
    nodes[point, 0, 0] = mode[point]
    log_w[point, 0, 0] = np.log(np.sqrt(2.0 * np.pi) * 0.5 * width[point])
    return nodes.reshape(n, -1), log_w.reshape(n, -1), unresolved


def _h_values(
    w: npt.NDArray,
    D: npt.NDArray,
    A: npt.NDArray,
    log_B: npt.NDArray,
    alpha: float,
    theta: float,
    family: str,
) -> npt.NDArray:
    """The log-integrand ``D w - A e^w - B e^{alpha w} + log g(w)``."""
    e_w = np.exp(np.clip(w, -_EXP_CAP, _EXP_CAP))
    return (
        D * w
        - A * e_w
        - _terminal_term(log_B, alpha, w)
        + _log_density(w, theta, family)
    )


# ---------------------------------------------------------------------------
# The data
# ---------------------------------------------------------------------------
class _Units:
    """Each unit's history, as the likelihood reads it."""

    def __init__(
        self,
        ids: npt.NDArray,
        entry: npt.NDArray,
        end: npt.NDArray,
        delta: npt.NDArray,
        Z: npt.NDArray,
        event_times: npt.NDArray,
        event_unit: npt.NDArray,
        time_scale: str,
    ) -> None:
        self.ids = ids
        self.entry = entry
        self.end = end
        self.delta = delta
        self.Z = Z
        self.event_times = event_times
        self.event_unit = event_unit
        self.time_scale = time_scale
        m = ids.size
        self.n_events = np.bincount(event_unit, minlength=m).astype(float)
        if time_scale == "gap":
            # the gaps of each unit, then its open gap to the end
            starts = np.zeros_like(event_times)
            same = np.r_[False, event_unit[1:] == event_unit[:-1]]
            starts[same] = event_times[:-1][same[1:]]
            gaps = event_times - starts
            last = np.zeros(m)
            has = self.n_events > 0
            last_idx = np.cumsum(self.n_events).astype(int) - 1
            last[has] = event_times[last_idx[has]]
            self.gaps = gaps
            self.open_gap = end - last
            order_units = np.r_[event_unit, np.arange(m)]
            pieces = np.r_[gaps, self.open_gap]
            order = np.argsort(order_units, kind="stable")
            self.pieces = pieces[order]
            counts = np.bincount(order_units, minlength=m)
            self.piece_end = np.cumsum(counts) - 1
            self.piece_start = self.piece_end - counts + 1

    @property
    def n_units(self) -> int:
        return int(self.ids.size)


def _rows_of(arg: str, values: Any, n: int) -> npt.NDArray:
    out = np.asarray(values)
    if out.ndim == 0:
        out = np.full(n, out.item())
    if out.shape[0] != n:
        raise ValueError(
            f"'{arg}' must have one value per row of x ({n}); got "
            f"{out.shape[0]}."
        )
    return out


def _pairs_refused() -> ValueError:
    return ValueError(
        "'x' holds pairs [left, right], events counted in an interval "
        "(c = 2), which the joint frailty model does not take: give the "
        "exact event times. " + who_takes("inspected", "recurrent-regression")
    )


def _checked_rows(
    x: Any, i: Any, c: Any, terminal: Any
) -> tuple[npt.NDArray, npt.NDArray, npt.NDArray]:
    """``x``, ``i`` and ``c`` as arrays, checked."""
    x = numeric_array(x, "x")
    if x.ndim == 2 and x.shape[1] == 2:
        raise _pairs_refused()
    x = x.reshape(-1)
    n = x.size
    if n == 0:
        raise ValueError(
            "'x' is empty: give each unit's event times and "
            "the end of its observation."
        )
    if i is None:
        raise ValueError(
            "'i' is needed: the unit each row belongs to. The joint frailty "
            "model compares units, so give each unit's rows its id."
        )
    if c is None:
        raise ValueError(
            "'c' is needed: 0 on a recurrent event, 1 on the row that "
            "closes a unit's observation (its end, or its terminal event)."
        )
    if terminal is None:
        raise ValueError(
            "'terminal' is needed: 1 on the row that closes a unit's "
            "observation where the terminal event closed it, 0 where the "
            "observation simply ended (or a dict {unit: 0 or 1})."
        )
    i = _rows_of("i", i, n)
    c = _rows_of("c", c, n)
    if np.any(np.isnan(x)):
        raise ValueError(
            "'x' has missing values at rows "
            f"{np.flatnonzero(np.isnan(x)).tolist()}: each row is part of a "
            "unit's history, so a missing time cannot be dropped; remove "
            "the unit or give the time."
        )
    try:
        c = c.astype(float)
    except (TypeError, ValueError):
        raise ValueError(
            "'c' must be 0 (an event) or 1 (the end of a "
            "unit's observation)."
        ) from None
    bad = ~np.isin(c, (0.0, 1.0))
    if np.any(bad):
        raise ValueError(
            "'c' must be 0 (a recurrent event) or 1 (the end of a unit's "
            f"observation); rows {np.flatnonzero(bad).tolist()} are not. "
            "Left- and interval-censored counts are not modelled by the "
            "joint frailty model: give the exact event times. "
            + who_takes("inspected", "recurrent-regression")
        )
    c = c.astype(int)
    if not np.all(np.isfinite(x)) or np.any(x <= 0):
        raise ValueError(
            "'x' must be finite and positive: the ages of the events and "
            "of the end of each unit's observation, from its origin at 0."
        )
    return x, i, c


def _entries(
    tl: Any,
    x: npt.NDArray,
    c: npt.NDArray,
    inv: npt.NDArray,
    end: npt.NDArray,
    time_scale: str,
) -> npt.NDArray:
    """Each unit's age at entry, checked."""
    n, m = x.size, end.size
    events = np.flatnonzero(c == 0)
    if tl is None:
        entry = np.zeros(m)
    else:
        tl_arr = np.asarray(tl, dtype=float)
        if tl_arr.ndim == 0:
            entry = np.full(m, float(tl_arr))
        elif tl_arr.size == n:
            entry = np.zeros(m)
            entry[inv] = tl_arr
            if np.any(entry[inv] != tl_arr):
                raise ValueError(
                    "'tl' must be the same on every row of a unit: its age "
                    "when its observation began."
                )
        elif tl_arr.size == m:
            entry = tl_arr.reshape(-1)
        else:
            raise ValueError(
                f"'tl' must be a scalar, one value per row ({n}) or one per "
                f"unit ({m}); got {tl_arr.size}."
            )
        if not np.all(np.isfinite(entry)) or np.any(entry < 0):
            raise ValueError("'tl' must be finite and at least 0.")
        if time_scale == "gap" and np.any(entry > 0):
            raise ValueError(
                "Left truncation ('tl') is not available with "
                "time_scale='gap': the time since the last event before "
                "entry is not known. Use time_scale='calendar'."
            )
        early = x[events] <= entry[inv[events]]
        if np.any(early) or np.any(end <= entry):
            raise ValueError(
                "Every event and end of observation must come after the "
                "unit's entry 'tl'."
            )
    return entry


def _unit_covariates(Z: Any, inv: npt.NDArray, m: int) -> npt.NDArray:
    """One covariate row per unit, checked."""
    n = inv.size
    if Z is None:
        Zr = np.zeros((n, 0))
    else:
        Zr = np.asarray(Z, dtype=float)
        if Zr.ndim == 1:
            Zr = Zr[:, None]
        if Zr.shape[0] != n:
            raise ValueError(
                f"'Z' must have one row per row of x ({n}); got "
                f"{Zr.shape[0]}."
            )
    p = Zr.shape[1]
    if np.any(np.isnan(Zr)):
        rows = np.flatnonzero(np.isnan(Zr).any(axis=1)).tolist()
        raise ValueError(
            f"'Z' has missing values at rows {rows}: a covariate describes "
            "the whole unit, so its rows cannot be dropped one by one; "
            "remove the unit or give the value."
        )
    if not np.all(np.isfinite(Zr)):
        raise ValueError("'Z' must be finite.")
    Zu = np.zeros((m, p))
    Zu[inv] = Zr
    if np.any(Zu[inv] != Zr):
        raise ValueError(
            "'Z' must be the same on every row of a unit: the joint frailty "
            "model's covariates describe the unit (they are fixed in time)."
        )
    return Zu


def _prepare(
    x: Any,
    Z: Any,
    i: Any,
    c: Any,
    terminal: Any,
    tl: Any,
    time_scale: str,
) -> tuple[_Units, int]:
    """Check the rows and gather each unit's history, with the number of
    covariate columns."""
    x, i, c = _checked_rows(x, i, c, terminal)
    ids, inv = np.unique(i, return_inverse=True)
    m = ids.size
    end, delta = unit_ends(x, c, terminal, ids, inv)
    events = np.flatnonzero(c == 0)
    late = x[events] > end[inv[events]]
    if np.any(late):
        raise ValueError(
            f"Rows {events[late].tolist()} are events after the end of their "
            "unit's observation (its row with c=1): the end must be at or "
            "after every event of the unit."
        )
    entry = _entries(tl, x, c, inv, end, time_scale)
    Zu = _unit_covariates(Z, inv, m)
    p = Zu.shape[1]
    order = np.lexsort((x[events], inv[events]))
    event_times = x[events][order]
    event_unit = inv[events][order]
    if time_scale == "gap":
        same = np.r_[False, event_unit[1:] == event_unit[:-1]]
        tied = same & (np.r_[0.0, np.diff(event_times)] == 0)
        if np.any(tied):
            raise ValueError(
                "Two events of one unit at the same age have a gap of 0, "
                "which a Weibull gap-time baseline cannot take: use "
                "time_scale='calendar', or separate the ages."
            )
    units = _Units(
        ids, entry, end, delta, Zu, event_times, event_unit, time_scale
    )
    return units, p


# ---------------------------------------------------------------------------
# The likelihood
# ---------------------------------------------------------------------------
def _power(t: npt.NDArray, scale: Any, shape: Any) -> Any:
    """``(t / scale) ** shape``, 0 at ``t = 0`` with finite derivatives
    there (``0 ** shape`` has a ``nan`` derivative in ``shape``)."""
    t = np.asarray(t, dtype=float)
    positive = t > 0
    if np.all(positive):
        return (t / scale) ** shape
    safe = np.where(positive, t, 1.0)
    return anp.where(positive, (safe / scale) ** shape, 0.0)


def _window(
    start: npt.NDArray, end: npt.NDArray, scale: Any, shape: Any
) -> Any:
    """``(end / scale) ** shape - (start / scale) ** shape`` without the
    cancellation of the difference where ``start`` is near ``end`` or the
    shape is small: ``(start / scale) ** shape * expm1(shape *
    log(end / start))``."""
    start = np.asarray(start, dtype=float)
    positive = start > 0
    if not np.any(positive):
        return (end / scale) ** shape
    safe = np.where(positive, start, end)
    late = _power(safe, scale, shape) * anp.expm1(shape * np.log(end / safe))
    return anp.where(positive, late, (end / scale) ** shape)


def _more(spline: "SplineNHPP | None") -> int:
    """By how many the recurrent baseline has more parameters than the
    Weibull's two."""
    return 0 if spline is None else spline.n_knots


class _Likelihood:
    """The negative log marginal likelihood of the natural parameters
    ``[recurrent_scale, recurrent_shape, terminal_scale, terminal_shape,
    theta, alpha, *beta, *gamma]`` of the data ``units`` with covariates
    ``Z`` (one row per unit), differentiable by autograd. A class rather
    than a closure, so that a fitted model pickles. With a ``spline`` (a
    ``SplineNHPP`` with its knots) its coefficients take the place of the
    first two parameters."""

    def __init__(
        self,
        units: _Units,
        Z: npt.NDArray,
        family: str,
        spline: "SplineNHPP | None" = None,
    ) -> None:
        self.units = units
        self.Z = np.asarray(Z, dtype=float)
        self.family = family
        self.spline = spline
        self.more = _more(spline)
        if spline is not None:
            entered = units.entry > 0
            late = np.where(entered, units.entry, 1.0)
            self._entered = entered
            self._event = spline._rows(units.event_times)
            self._event_slope = spline._rows(units.event_times, 1)
            self._end = spline._rows(units.end)
            self._late = spline._rows(late)

    def _recurrent(self, params: Any) -> tuple[Any, Any]:
        """The log of the baseline intensity at each event, and the
        cumulative baseline intensity over each unit's watch."""
        d = self.units
        if self.spline is not None:
            g = params[: 2 + self.more]
            log_r0 = (
                anp.dot(self._event, g)
                + anp.log(anp.dot(self._event_slope, g))
                - np.log(d.event_times)
            )
            R = anp.exp(anp.dot(self._end, g))
            late = anp.exp(anp.dot(self._late, g))
            return log_r0, R - anp.where(self._entered, late, 0.0)
        rs, rk = params[0], params[1]
        if d.time_scale == "calendar":
            at = d.event_times
            R = _window(d.entry, d.end, rs, rk)
        else:
            at = d.gaps
            cs = anp.cumsum(_power(d.pieces, rs, rk))
            prior = anp.concatenate([anp.zeros(1), cs])
            R = prior[d.piece_end + 1] - prior[d.piece_start]
        log_r0 = (
            anp.log(rk)
            - anp.log(rs)
            + (rk - 1.0) * (anp.log(at) - anp.log(rs))
        )
        return log_r0, R

    def log_terms(self, params: Any) -> tuple[Any, Any, Any, Any, Any]:
        """``(constant, D, A, log B)`` per unit, and ``log C``, the log of
        the terminal cumulative hazard at entry (``-inf`` for a unit
        that entered at age 0). The terminal hazards are kept as their
        logs: with a steep terminal baseline (a shape in the hundreds, as
        a likelihood-ratio profile reaches) they underflow short of its
        scale, and with a large ``alpha`` they still matter."""
        d = self.units
        p = self.Z.shape[1]
        after = 2 + self.more
        ts, tk, _, alpha = (params[j] for j in range(after, after + 4))
        beta = params[after + 4 : after + 4 + p]
        gamma = params[after + 4 + p : after + 4 + 2 * p]
        eta_r = anp.dot(self.Z, beta) if p else 0.0 * d.end
        eta_t = anp.dot(self.Z, gamma) if p else 0.0 * d.end
        log_r0, R = self._recurrent(params)
        log_lam_end = (
            anp.log(tk)
            - anp.log(ts)
            + (tk - 1.0) * (anp.log(d.end) - anp.log(ts))
        )
        log_H_end = tk * (anp.log(d.end) - anp.log(ts))
        entered = d.entry > 0
        log_entry = np.log(np.where(entered, d.entry, 1.0))
        log_H_entry = anp.where(
            entered, tk * (log_entry - anp.log(ts)), -np.inf
        )
        const = (
            anp.sum(d.n_events * eta_r)
            + anp.sum(log_r0)
            + anp.sum(d.delta * (eta_t + log_lam_end))
        )
        D = d.n_events + alpha * d.delta
        A = anp.exp(eta_r) * R
        # The terminal hazard from age 0: the units are those that had not
        # reached the terminal event by their entry, which the likelihood
        # divides out (``__call__``) -- given the frailty, the ratio is
        # exp(-u^alpha (Lambda_0(X) - Lambda_0(entry))).
        log_B = eta_t + log_H_end
        log_C = eta_t + log_H_entry
        return const, D, A, log_B, log_C

    def __call__(self, params: Any) -> Any:
        if self.spline is not None and not self.spline._rises(
            [getval(params[j]) for j in range(2 + self.more)]
        ):
            # (no cumulative intensity; in terms of the parameters, for
            # autograd)
            return np.nan * params[0]
        theta, alpha = params[4 + self.more], params[5 + self.more]
        const, D, A, log_B, log_C = self.log_terms(params)
        ll = const + anp.sum(
            log_frailty_integral(
                D, A, None, alpha, theta, self.family, log_B=log_B
            )
        )
        entered = self.units.entry > 0
        if np.any(entered):
            zero = 0.0 * D[entered]
            ll = ll - anp.sum(
                log_frailty_integral(
                    zero,
                    zero,
                    None,
                    alpha,
                    theta,
                    self.family,
                    log_B=log_C[entered],
                )
            )
        return -ll

    def _recurrent_slopes(
        self, params: npt.NDArray, weight: npt.NDArray
    ) -> npt.NDArray:
        """The slope in the recurrent baseline's parameters of
        ``sum(log_r0) - sum(weight * R)`` (``_recurrent``)."""
        d = self.units
        if self.spline is not None:

            def total(g: Any) -> Any:
                log_r0, R = self._recurrent(g)
                return anp.sum(log_r0) - anp.sum(weight * R)

            return np.asarray(_ag_grad(total)(params[: 2 + self.more]))
        rs, rk = params[0], params[1]
        if d.time_scale == "calendar":
            at = d.event_times
            entered = d.entry > 0
            start = np.where(entered, d.entry, d.end)
            R = _window(d.entry, d.end, rs, rk)
            by_shape = R * np.log(d.end / rs) + np.where(
                entered, (start / rs) ** rk * np.log(d.end / start), 0.0
            )
        else:
            at = d.gaps
            piece = np.asarray(_power(d.pieces, rs, rk))
            logs = np.log(np.where(d.pieces > 0, d.pieces, rs) / rs)
            sums = np.zeros((2, piece.size + 1))
            np.cumsum(piece, out=sums[0, 1:])
            np.cumsum(piece * logs, out=sums[1, 1:])
            R, by_shape = sums[:, d.piece_end + 1] - sums[:, d.piece_start]
        n = float(at.size)
        return np.array(
            [
                -n * rk / rs + rk / rs * (weight @ R),
                n / rk + np.sum(np.log(at / rs)) - weight @ by_shape,
            ]
        )

    def slopes(self, params: npt.NDArray) -> npt.NDArray:
        """The slope of the negative log-likelihood at a plain array, in
        arrays: autograd's, its integrals' nodes held as there
        (``log_frailty_slopes``)."""
        d, k = self.units, 2 + self.more
        at = np.asarray(params, dtype=float)
        p = self.Z.shape[1]
        if self.spline is not None and not self.spline._rises(list(at[:k])):
            return np.full(at.size, np.nan)
        if self.spline is None and min(at[:2]) < _LEAST:
            # (run to 0: left to differences, as ``baseline_slopes`` does)
            return np.full(at.size, np.nan)
        ts, tk, theta, alpha = at[k : k + 4]
        _, D, A, log_B, log_C = self.log_terms(at)
        by_D, by_A, by_B, by_alpha, by_theta = log_frailty_slopes(
            D, A, alpha, theta, self.family, log_B
        )
        out = np.zeros(at.size)
        # (what a rise of each unit's log terminal hazard brings)
        risen = d.delta + by_B
        out[k + 1] = np.sum(d.delta) / tk + risen @ np.log(d.end / ts)
        out[k + 2] = np.sum(by_theta)
        out[k + 3] = d.delta @ by_D + np.sum(by_alpha)
        late = d.entry > 0
        if np.any(late):
            zero = np.zeros(int(np.sum(late)))
            _, _, by_C, by_alpha, by_theta = log_frailty_slopes(
                zero, zero, alpha, theta, self.family, log_C[late]
            )
            risen[late] -= by_C
            out[k + 1] -= by_C @ np.log(d.entry[late] / ts)
            out[k + 2] -= np.sum(by_theta)
            out[k + 3] -= np.sum(by_alpha)
        out[k] = -tk / ts * np.sum(risen)
        weight = -by_A
        if p:
            weight = weight * np.exp(self.Z @ at[k + 4 : k + 4 + p])
            out[k + 4 : k + 4 + p] = self.Z.T @ (d.n_events + by_A * A)
            out[k + 4 + p :] = self.Z.T @ risen
        out[:k] = self._recurrent_slopes(at, weight)
        return -out

    def posterior_frailty(self, params: npt.NDArray) -> npt.NDArray:
        """Each unit's posterior mean frailty ``E[u | its history]``."""
        theta, alpha = (float(params[j + self.more]) for j in (4, 5))
        _, D, A, log_B, _ = self.log_terms(params)
        if theta <= 0:
            return np.ones(self.units.n_units)
        return np.exp(
            log_frailty_integral(
                D + 1.0, A, None, alpha, theta, self.family, log_B=log_B
            )
            - log_frailty_integral(
                D, A, None, alpha, theta, self.family, log_B=log_B
            )
        )


class _FloatLikelihood:
    """The negative log-likelihood as a float of a plain array: what the
    likelihood-ratio searches call (a class, so a model pickles after a
    likelihood-ratio bound)."""

    def __init__(self, lik: _Likelihood) -> None:
        self.lik = lik

    def __call__(self, params: Any) -> float:
        return _at_trial(self._value, np.asarray(params, dtype=float))

    def _value(self, params: npt.NDArray) -> float:
        return float(self.lik(params))


#: ``theta`` counts as 0 for its own derivative (``_LikelihoodGradient``)
#: where it is below this share of the ``theta`` at which the frailty
#: changes some unit's likelihood by its own size.
_SMALL_THETA = 1e-7


class _LikelihoodGradient:
    """The gradient of the negative log-likelihood at a plain array
    (``_Likelihood.slopes``): what the likelihood-ratio searches take in
    place of differences, 2 likelihoods a parameter (#1837; a class, as
    ``_FloatLikelihood`` is).

    The integral's nodes are held, which is the integral's own derivative
    to the rule's accuracy (``log_frailty_integral``). In ``theta`` near 0
    it is the slope at 0 in closed form: at 0 the likelihood is the model's
    without frailty, whose expression has no ``theta`` in it (its slope
    reads 0 where the slope is -23.5 on one fixture), and just above it
    the density's terms in ``1 / theta`` cancel (24,652 at 1e-18)."""

    def __init__(self, lik: _Likelihood) -> None:
        self.lik = lik

    def _near_zero(self, at: npt.NDArray) -> float | None:
        """The slope in ``theta`` at 0, where ``theta`` is near enough to
        it, else ``None``.

        A unit's integral is ``E[q(u)]``, ``q(u) = u^D e^{-A u - B
        u^alpha}``, and for a ``u`` of mean 1 and small variance ``theta``
        (gamma) its log is ``log q(1) + theta q''(1) / (2 q(1))``; for a
        ``w = log u`` of mean 0 (log-normal) the same with the derivatives
        in ``w``. The next term is ``theta`` times the size of these again,
        so near enough is a ``theta`` small beside that size, which grows
        as ``alpha^2``: a million times nearer at an ``alpha`` of 1000,
        as a profile reaches, than at 1. (A difference with one step for
        every ``alpha`` had the wrong sign there, and a side that is open
        ended at 1,016,928.)"""
        theta, alpha = at[4 + self.lik.more], at[5 + self.lik.more]
        _, D, A, log_B, log_C = self.lik.log_terms(at)
        gamma = self.lik.family == "gamma"
        total, size = 0.0, 1.0
        # (less, for the units that entered late, their survival to entry)
        for sign, D_, A_, log_H in (
            (1.0, D, A, log_B),
            (-1.0, 0.0 * D, 0.0 * A, log_C),
        ):
            H = np.exp(log_H)
            square = (D_ - A_ - alpha * H) ** 2
            curve = D_ + alpha * (alpha - 1.0) * H
            if not gamma:
                curve = A_ + alpha**2 * H
            total += sign * float(np.sum(square - curve)) / 2.0
            size = max(size, float(np.max(square + A_ + alpha**2 * H)))
        return -total if theta * size < _SMALL_THETA else None

    def __call__(self, params: Any) -> npt.NDArray:
        # (its integrals are the likelihood's at the same parameters)
        return _at_trial(
            self._value, np.asarray(params, dtype=float), keep=False
        )

    def _value(self, at: npt.NDArray) -> npt.NDArray:
        with np.errstate(all="ignore"):
            out = self.lik.slopes(at)
            near = self._near_zero(at)
            if near is not None:
                out[4 + self.lik.more] = near
        return out


class _Search:
    """The negative log-likelihood on the search scale: logs of the
    positive parameters, the coefficients of the standardised columns;
    ``fixed`` holds entries of the natural vector at given values."""

    def __init__(
        self,
        lik: _Likelihood,
        p: int,
        fixed: dict[int, float] | None = None,
    ) -> None:
        self.lik = lik
        self.p = p
        self.fixed = dict(fixed or {})
        self.size = 6 + lik.more + 2 * p
        self.free = [j for j in range(self.size) if j not in self.fixed]
        # The parameters searched on their logs, and the units of the rest
        self.on_logs = set(range(5))
        self.units = np.ones(self.size)
        if lik.spline is not None:
            k = 2 + lik.more
            self.on_logs = set(range(k, k + 3))
            self.units[:k] = lik.spline._search_units(None)

    def natural(self, u: Any) -> Any:
        out = []
        k = 0
        for j in range(self.size):
            if j in self.fixed:
                out.append(self.fixed[j] + 0.0 * u[0])
                continue
            out.append(
                anp.exp(u[k]) if j in self.on_logs else u[k] * self.units[j]
            )
            k += 1
        return anp.array(out)

    def search(self, natural: npt.NDArray) -> npt.NDArray:
        nat = np.asarray(natural, dtype=float)
        return np.array(
            [
                np.log(nat[j]) if j in self.on_logs else nat[j] / self.units[j]
                for j in self.free
            ]
        )

    def __call__(self, u: Any) -> Any:
        with np.errstate(all="ignore"):
            value = self.lik(self.natural(u))
        return value


# ---------------------------------------------------------------------------
# The fitter
# ---------------------------------------------------------------------------
def _standardise(Z: npt.NDArray) -> tuple[npt.NDArray, npt.NDArray]:
    """The columns' means and standard deviations (1 where constant)."""
    if Z.shape[1] == 0:
        return np.zeros(0), np.ones(0)
    mean = Z.mean(axis=0)
    sd = Z.std(axis=0)
    sd = np.where(sd > 0, sd, 1.0)
    return mean, sd


def _to_natural(
    std_params: npt.NDArray,
    mean: npt.NDArray,
    sd: npt.NDArray,
    spline: "SplineNHPP | None" = None,
) -> npt.NDArray:
    """Parameters of the standardised columns as those of the original
    columns: the coefficients divided by the scales, the baselines' scales
    (a spline's constant) moved by the means."""
    out = np.array(std_params, dtype=float)
    p = mean.size
    first, ts = 6 + _more(spline), 2 + _more(spline)
    beta = out[first : first + p] / sd
    gamma = out[first + p :] / sd
    out[first : first + p] = beta
    out[first + p :] = gamma
    if spline is not None:
        out[0] = out[0] - float(mean @ beta)
    else:
        out[0] = out[0] * np.exp(float(mean @ beta) / out[1])
    out[ts] = out[ts] * np.exp(float(mean @ gamma) / out[ts + 1])
    return out


def _to_standard(
    params: npt.NDArray,
    mean: npt.NDArray,
    sd: npt.NDArray,
    spline: "SplineNHPP | None" = None,
) -> npt.NDArray:
    """The inverse of :func:`_to_natural`."""
    out = np.array(params, dtype=float)
    p = mean.size
    first, ts = 6 + _more(spline), 2 + _more(spline)
    beta = out[first : first + p]
    gamma = out[first + p :]
    if spline is not None:
        out[0] = out[0] + float(mean @ beta)
    else:
        out[0] = out[0] * np.exp(-float(mean @ beta) / out[1])
    out[ts] = out[ts] * np.exp(-float(mean @ gamma) / out[ts + 1])
    out[first : first + p] = beta * sd
    out[first + p :] = gamma * sd
    return out


def minimise(search: Any, start: npt.NDArray) -> Any:
    """BFGS on autograd's gradient, finite answers only."""
    jac = _ag_grad(search)

    def fun(u: npt.NDArray) -> float:
        value = float(search(u))
        return value if np.isfinite(value) else 1e300

    def gradient(u: npt.NDArray) -> npt.NDArray:
        with np.errstate(all="ignore"):
            g = np.asarray(jac(u), dtype=float)
        return np.where(np.isfinite(g), g, 0.0)

    with np.errstate(all="ignore"), ignoring_warnings(RuntimeWarning):
        res = minimize(
            fun,
            start,
            jac=gradient,
            method="BFGS",
            options={"gtol": 1e-8, "maxiter": 2000},
        )
        if not np.isfinite(res.fun) or res.fun >= 1e300:
            return res
        # A Newton polish on autograd's Hessian: BFGS stops on its
        # gradient tolerance a little short of the maximum.
        hess = _ag_hessian(search)
        x = np.asarray(res.x, dtype=float)
        f = res.fun
        for _ in range(20):
            g = gradient(x)
            H = np.asarray(hess(x), dtype=float)
            if not np.all(np.isfinite(H)):
                break
            try:
                if np.any(np.linalg.eigvalsh(H) <= 0):
                    break
                step = np.linalg.solve(H, g)
            except np.linalg.LinAlgError:
                break
            t = 1.0
            while t > 1e-4:
                trial = x - t * step
                ft = fun(trial)
                if ft <= f:
                    break
                t /= 2
            else:
                break
            if (
                f - ft < 1e-13 * max(1.0, abs(f))
                and np.max(np.abs(t * step)) < 1e-10
            ):
                x, f = trial, ft
                break
            x, f = trial, ft
        res.x, res.fun = x, f
    return res


def _is_maximum(search: Any, u: npt.NDArray, n_obs: float) -> bool:
    """A zero gradient (relative to the number of events) and a
    positive-definite Hessian of the negative log-likelihood."""
    with np.errstate(all="ignore"):
        g = np.asarray(_ag_grad(search)(u), dtype=float)
        H = np.asarray(_ag_hessian(search)(u), dtype=float)
    if not (np.all(np.isfinite(g)) and np.all(np.isfinite(H))):
        return False
    try:
        if np.any(np.linalg.eigvalsh(0.5 * (H + H.T)) <= 0):
            return False
        # The Newton decrement: the log-likelihood still to gain
        decrement = float(g @ np.linalg.solve(H, g))
    except np.linalg.LinAlgError:
        return False
    return decrement < 1e-6 * max(1.0, 1e-3 * n_obs)


def _boundary_p(statistic: float) -> float:
    """The p-value of the likelihood-ratio statistic of no frailty: a
    50:50 mixture of chi-square on one and on two degrees of freedom.

    Near ``theta = 0`` the frailty enters the likelihood through the
    variance of the recurrent part's random effect, ``theta``, and that of
    the terminal part's, ``alpha^2 theta``, which the free ``alpha`` lets
    differ: two variances on the edge of their space, not one. The 50:50
    mixture of a point mass at 0 and chi-square(1) (Self and Liang 1987),
    the reference of a single variance, rejected a true null 18% of the
    time at the 5% level in the calibration study; this mixture is that
    of a variance on its edge tested together with a second parameter
    (Self and Liang 1987, case 7; Stram and Lee 1994)."""
    if not np.isfinite(statistic):
        return float("nan")
    if statistic <= 1e-9:
        return 1.0
    return float(0.5 * chi2.sf(statistic, 1) + 0.5 * chi2.sf(statistic, 2))


def _run_off(
    units: _Units, Z: npt.NDArray, names: list[str]
) -> tuple[str | None, str | None]:
    """Why the likelihood has no maximum on ``units`` with the covariates
    ``Z`` (those estimated, named ``names``), where that is proven, and
    otherwise why it may have none: each ``None`` where there is no reason.

    Given its frailty ``u`` a unit's likelihood is the product of the rates
    of its events, recurrent and terminal, times ``exp(-u A - u**alpha B)``,
    for the cumulative intensity ``A`` and hazard ``B`` over the time
    watched. Take a direction of one part's coefficients, and of its scale,
    along which no unit's rate rises, some unit's falls, and that of no unit
    with an event of that part moves: a group of units without such an event
    is the usual case. The rates of the events stay as they are, and ``A``
    (or ``B``) only falls, so the mean of the likelihood over ``u`` rises,
    whatever the law of ``u``, its variance and ``alpha``.

    A unit that entered late (``entry`` above 0) is known to have been
    without the terminal event until then, and its likelihood is divided by
    the chance of that, ``E[exp(-u**alpha B0)]``, which rises too as the
    hazard falls. So the terminal part is proven only along a direction that
    leaves such units as they are. The chance does not depend on the
    recurrent events, whose directions need no such care."""
    if not Z.shape[1]:
        return None, None

    def moved(still: npt.NDArray) -> list[str]:
        # (one age for all: no direction here depends on it)
        at = np.ones(len(Z))
        until = np.where(still, at, np.inf)
        found = raising_direction(
            Model(True, False), rows_of(at, until, Z), False
        )
        return (
            [] if found is None else [names[j] for j in np.flatnonzero(found)]
        )

    ended, late = units.delta > 0, units.entry > 0
    proven = [("recurrent", moved(units.n_events > 0))]
    proven.append(("terminal", moved(ended | late)))
    maybe = []
    if late.any() and not proven[1][1]:
        maybe.append(("terminal", moved(ended)))
    out: list[str | None] = []
    for parts, rises in ((proven, "keeps rising"), (maybe, "may keep rising")):
        parts = [(part, gone) for part, gone in parts if gone]
        if not parts:
            out.append(None)
            continue
        what = " and ".join(
            f"the {part} coefficient{'' if len(gone) == 1 else 's'} of "
            f"{', '.join(map(repr, gone))}"
            for part, gone in parts
        )
        kinds = " or ".join(part for part, _ in parts)
        out.append(
            f"the likelihood {rises} as {what} "
            f"run{'s' if sum(len(g) for _, g in parts) == 1 else ''} off (a "
            f"covariate separates the units with a {kinds} event from others, "
            "as a group of units without one does)"
        )
    return out[0], out[1]


_WAY_OUT = "Merge the group with another, or leave the covariate out"


@singleton_fitter
@refuses_fit_bayes(
    "JointFrailty",
    (
        "its likelihood integrates every unit's random effects (by "
        "quadrature or Laplace's approximation), and a normal approximation "
        "of the posterior of the variance components on top of that is not "
        "one the Bayesian engines check"
    ),
    "Use fit and its bounds. The Bayesian fits of its two halves "
    "are WeibullFrailty.fit_bayes (a shared frailty on the terminal "
    "event alone) and the recurrent models' own "
    "(CrowAMSAA.fit_bayes, ProportionalIntensityNHPP.fit_bayes).",
)
class JointFrailty(FitterRepr):
    """
    The joint frailty model of recurrent events and a terminal event
    (Liu, Wolfe and Huang 2004; Rondeau et al. 2007), with Weibull
    baselines for both. ``JointFrailty`` is an instance of this class;
    its ``fit`` returns a :class:`JointFrailtyModel`.

    In plain words: each unit (a machine, a patient) has repeated events
    until its history is ended by a terminal event (scrapping, death) or
    by the end of follow-up. Every unit carries an unobserved frailty
    ``u`` that raises its rate of recurrent events by the factor ``u`` and
    its hazard of the terminal event by ``u ** alpha``. ``theta``, the
    frailty's variance, measures how much units differ beyond their
    covariates; ``alpha`` measures how the terminal event depends on that
    difference: positive when the units with many recurrences reach the
    terminal event sooner. With the terminal event treated as ordinary
    censoring that dependence biases the recurrent-event rate, which this
    model corrects.

    .. math::
        r_i(t \\mid u) = u \\, r_0(t) \\, e^{\\beta' Z_i}, \\qquad
        \\lambda_i(t \\mid u) = u^{\\alpha} \\lambda_0(t) \\,
        e^{\\gamma' Z_i},

    with :math:`R_0(t) = (t / \\eta_r)^{k_r}` (the power-law intensity)
    and :math:`\\Lambda_0(t) = (t / \\eta_t)^{k_t}`.

    **A recurrent rate that is no power law.** ``baseline=SplineNHPP(knots=2)``
    makes the log of ``R_0`` a restricted cubic spline in the log of age, for
    a rate that falls and rises again (see :class:`SplineNHPP`, whose notes
    on knots, forecasts and splines that fall hold here too). Its
    coefficients ``gamma_0``, ``gamma_1``, ... take the place of
    ``recurrent_scale`` and ``recurrent_shape``. The terminal hazard stays
    Weibull. In 20 simulated fleets of 50 systems with about 4 events each
    and a bathtub rate, ``theta`` was told as well with a spline of 2 knots
    as with the power law (its standard error was no larger), and the
    estimates of ``alpha``, which is 1, had a median of 0.96 against 0.51.

    **How the data are given.** The rows of each unit (named by ``i``) are
    its recurrent events (``c = 0``, at the age they happened) and one row
    that closes its observation (``c = 1``, at the age it ended). The
    ``terminal`` flag is 1 on that closing row when the terminal event
    closed it, and 0 when observation simply stopped (the end of the
    study, a unit lost to follow-up). Covariates ``Z`` describe the unit
    and are the same on all its rows; they enter both parts, with their
    own coefficients. ``tl`` is a unit's age when its observation began
    (delayed entry), on the calendar time scale.

    **From a SurpyvalData.** ``fit(data)`` takes a ``SurpyvalData`` with
    units ``i``, in which the terminal event is an event row with the
    terminal flag ``a = 1``: a unit's rows are its recurrent events
    (``c = 0``, ``a = 0``), then its terminal event (``c = 0``, ``a = 1``)
    or a row ``c = 1`` at the end of its record without one. They are
    read as the arrays above (the terminal event becomes the closing row
    with ``terminal = 1``), so the fit is the same. An event on a unit's
    last row with no ``a`` is read as its terminal event, and the
    model's ``notes`` say so: give ``a = 0`` on a last event that was an
    ordinary one. ``fit_from_df(..., a_col=...)`` reads such a table.

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval.recurrent import JointFrailty
    >>> # Draw 150 units from a joint frailty model and fit it back.
    >>> truth = JointFrailty.from_params(
    ...     recurrent=(10.0, 1.2), terminal=(20.0, 1.5),
    ...     theta=0.5, alpha=1.0, beta=[0.5], gamma=[0.3],
    ... )
    >>> rows = truth.random(150, end=15.0, Z=np.tile([[0.0], [1.0]], (75, 1)),
    ...                     random_state=1)
    >>> model = JointFrailty.fit(**rows)
    >>> model.parameter_names[4:6]
    ['theta', 'alpha']
    >>> round(model.theta, 2), round(model.alpha, 2)
    (0.54, 1.68)
    """

    fitter_kind = "joint frailty fitter (recurrent and terminal events)"

    def _repr_details(self) -> list[str]:
        return ["Weibull baselines, or a spline for the recurrent one"]

    @dataframe_covariates
    @takes_unit
    @accepts_terminal_surpyval_data
    @_summarising_not_found
    def fit(
        self,
        x: ArrayLike,
        Z: ArrayLike | None = None,
        i: ArrayLike | None = None,
        c: ArrayLike | None = None,
        terminal: Any = None,
        tl: ArrayLike | None = None,
        time_scale: str = "calendar",
        family: str = "gamma",
        init: ArrayLike | None = None,
        baseline: Any = None,
    ) -> JointFrailtyModel:
        """
        Fit the joint frailty model by maximising the marginal likelihood
        (the frailty integrated out by adaptive Gauss-Hermite quadrature).

        Parameters
        ----------
        x : array_like or SurpyvalData
            The ages of the recurrent events and of the end of each unit's
            observation, pooled over the units. Or a ``SurpyvalData`` with
            units ``i`` holding the whole of the data, the terminal event
            marked by ``a = 1`` on its event row (see the class
            description); the other data arguments are then left out.
        Z : array_like, optional
            Covariates: one row per row of ``x`` (a 1-D array is one
            covariate), the same on every row of a unit, or a DataFrame
            whose column names name the coefficients. They enter both the
            recurrent intensity (``beta``) and the terminal hazard
            (``gamma``). Default: none.
        i : array_like
            The unit each row belongs to.
        c : array_like
            0 on a recurrent event, 1 on the one row per unit that closes
            its observation.
        terminal : array_like or dict
            1 on a unit's closing row (``c = 1``) where the terminal event
            closed its observation, 0 where observation simply stopped;
            0 on every event row. Or a dict ``{unit: 0 or 1}``.
        tl : array_like or float, optional
            Each unit's age when its observation began (delayed entry):
            a scalar, one value per row (the same on a unit's rows) or one
            per unit in the sorted order of the ids. A unit is seen only
            if it had not reached the terminal event by then, which the
            likelihood takes into account. Calendar time scale only.
        time_scale : {'calendar', 'gap'}, optional
            The clock of the recurrent intensity: ``'calendar'`` (the
            default), the unit's age (the Andersen-Gill counting-process
            form, R ``frailtypack``'s ``recurrentAG=TRUE``), or ``'gap'``,
            the time since the unit's last event (each event renews the
            baseline, ``recurrentAG=FALSE``). The terminal hazard is
            always on the unit's age.
        family : {'gamma', 'lognormal'}, optional
            The frailty distribution: gamma with mean 1 and variance
            ``theta`` (the default), or log-normal with ``log u ~ N(0,
            theta)``.
        init : array_like, optional
            Starting values of the natural parameters, in the order of
            ``parameter_names``. The default start (the fits without a
            frailty) is tried as well, and the better answer kept.
        baseline : SplineNHPP, optional
            The recurrent baseline: ``SplineNHPP(knots=2)``, say, for a
            spline whose knots the recurrent events place (or its own, if
            given). Default: the Weibull (power-law) one, which
            ``CrowAMSAA`` names too. Calendar time scale only.

        Returns
        -------
        JointFrailtyModel
            The fitted model.
        """
        check_option("family", family, FAMILIES)
        check_option("time_scale", time_scale, TIME_SCALES)
        spline = _checked_baseline(baseline, time_scale)
        units, p = _prepare(x, Z, i, c, terminal, tl, time_scale)
        return self._fit_units(units, p, family, init, fit_columns(), spline)

    def _fit_units(
        self,
        units: _Units,
        p: int,
        family: str,
        init: Any,
        names: Any,
        spline: "SplineNHPP | None" = None,
    ) -> JointFrailtyModel:
        """The fit to the histories ``units`` (``p`` covariates, named
        ``names``): what :meth:`fit` does once it has read the rows, and
        what the bootstrap refits."""
        if units.n_events.sum() == 0:
            raise ValueError(
                "There are no recurrent events (rows with c=0), so the "
                "recurrent part has no maximum: the joint frailty model needs "
                "both kinds of event."
            )
        if units.delta.sum() == 0:
            raise ValueError(
                "No unit had the terminal event (terminal=1), so the terminal "
                "part has no maximum: fit the recurrent events alone "
                "(ProportionalIntensityNHPP with the CrowAMSAA baseline), or "
                "check the 'terminal' flags."
            )
        aliased: npt.NDArray = np.asarray(
            alias_covariates(units.Z, intercept=True) if p else [], dtype=int
        )
        kept = np.setdiff1d(np.arange(p), aliased)
        Zk = units.Z[:, kept]
        mean, sd = _standardise(Zk)
        Zs = (Zk - mean) / sd
        q = kept.size
        columns = names or [f"coef_{j}" for j in range(p)]
        proven, maybe = _run_off(units, Zk, [columns[j] for j in kept])
        ran_off = refuse_or_flag(
            proven
            and f"The joint frailty fit has no maximum: {proven}. {_WAY_OUT}."
        )
        if spline is not None:
            spline = spline._for_events(units.event_times)
        more = _more(spline)
        th, al, first = 4 + more, 5 + more, 6 + more
        lik_std = _Likelihood(units, Zs, family, spline)
        n_obs = float(units.n_events.sum() + units.delta.sum())

        null_std, ll_null, null_verified = self._null_fit(
            units, Zs, family, spline
        )
        starts = []
        for alpha0 in (1.0, 0.0):
            s = null_std.copy()
            s[th], s[al] = 0.5, alpha0
            starts.append(s)
        if init is not None:
            init = np.asarray(init, dtype=float).reshape(-1)
            two = "four" if spline is None else str(4 + more)
            if init.size != first + 2 * p:
                raise ValueError(
                    f"'init' must have {first + 2 * p} values, in the order "
                    f"of parameter_names ({two} baseline parameters, theta, "
                    f"alpha, then {p} recurrent and {p} terminal "
                    f"coefficients); got {init.size}."
                )
            above = init[:5] if spline is None else init[2 + more : 5 + more]
            if np.any(above <= 0) or not np.all(np.isfinite(init)):
                raise ValueError(
                    "'init' must be finite, with the four baseline "
                    "parameters and theta positive."
                    if spline is None
                    else "'init' must be finite, with the terminal scale "
                    "and shape and theta positive."
                )
            if spline is not None and not spline._rises(init[: 2 + more]):
                raise ValueError(
                    "'init' starts from no cumulative intensity: "
                    f"{spline._said_to_fall(init[: 2 + more])}."
                )
            mask = np.r_[np.arange(first), first + kept, first + p + kept]
            starts.insert(0, _to_standard(init[mask], mean, sd, spline))
        search = _Search(lik_std, q)
        best = None
        for s in starts:
            res = minimise(search, search.search(s))
            if best is None or (np.isfinite(res.fun) and res.fun < best.fun):
                best = res
        assert best is not None
        verified = bool(
            np.isfinite(best.fun)
            and best.fun < 1e300
            and _is_maximum(search, best.x, n_obs)
        )
        std = np.asarray(getval(search.natural(best.x)), dtype=float)
        ll_full = -float(best.fun)
        boundary = False
        if not (ll_full > ll_null + 1e-8) or std[th] < 1e-6:
            # theta at its boundary 0: the model without frailty, where
            # alpha has no meaning.
            boundary = True
            std = null_std.copy()
            std[th], std[al] = 0.0, 0.0
            ll_full = ll_null
            verified = null_verified
            warnings.warn(
                "The frailty variance theta is estimated at its boundary "
                "0: these data show no unit-to-unit differences shared by "
                "the recurrent and the terminal events, so alpha is not "
                "identified and is reported as nan. The model is the two "
                "parts fitted independently; theta's standard error and "
                "bounds are nan.",
                UserWarning,
                stacklevel=caller_stacklevel(),
            )
        out = JointFrailtyModel()
        out.baseline = spline
        nat_kept = _to_natural(std, mean, sd, spline)
        if spline is not None and not ran_off:
            ran_off = spline._ran_to_its_limit(
                nat_kept[: 2 + more], bool(verified)
            )
        params = np.full(first + 2 * p, np.nan)
        params[:first] = nat_kept[:first]
        params[first + kept] = nat_kept[first : first + q]
        params[first + p + kept] = nat_kept[first + q :]
        if boundary:
            params[al] = np.nan
        out.family = family
        out.time_scale = units.time_scale
        out.params = params
        out.feature_names = names
        out.n_covariates = p
        out.maximum = reached(verified and maybe is None)
        if ran_off:
            out.maximum = "no finite maximum"
        elif maybe is not None:
            warn_unverified(
                "The joint frailty fit",
                advice=f"{maybe}, which is not proven where units entered "
                f"late (tl); {_WAY_OUT[0].lower()}{_WAY_OUT[1:]}",
            )
        elif not verified:
            warn_unverified("The joint frailty fit")
        lik = _Likelihood(units, units.Z, family, spline)
        out._lik = lik
        out._neg_ll = lik
        out._mle = params.copy()
        out._held = np.r_[
            [False] * th, [boundary, boundary], np.isnan(params[first:])
        ].astype(bool)
        out._n_obs = n_obs
        out._ll_null = ll_null
        out.data = {
            "ids": units.ids,
            "n_units": units.n_units,
            "n_events": int(units.n_events.sum()),
            "n_terminal": int(units.delta.sum()),
        }
        with np.errstate(all="ignore"):
            post = lik.posterior_frailty(np.nan_to_num(params, nan=0.0))
        out.frailties = dict(zip(units.ids.tolist(), post.tolist()))
        return out

    def _null_fit(
        self,
        units: _Units,
        Zs: npt.NDArray,
        family: str,
        spline: "SplineNHPP | None" = None,
    ) -> tuple[npt.NDArray, float, bool]:
        """The model without frailty (theta = 0): the recurrent and the
        terminal parts fitted independently, from starts read off the
        data. Returns its parameters (theta and alpha 0), its
        log-likelihood and whether a spline's passed the checks of a
        maximum."""
        q = Zs.shape[1]
        lik = _Likelihood(units, Zs, family, spline)
        more = lik.more
        scale = float(np.max(units.end))
        rate_r = units.n_events.sum() / np.sum(units.end - units.entry)
        rate_t = units.delta.sum() / np.sum(units.end - units.entry)
        start = np.r_[
            1.0 / rate_r,
            1.0,
            1.0 / rate_t,
            1.0,
            0.0,
            0.0,
            np.zeros(2 * q),
        ]
        if not np.all(np.isfinite(start[:4])):
            start[:4] = scale
        if spline is not None:
            # The spline of the recurrent events alone, which refuses data
            # whose best spline falls
            alone, others = _spline_alone(units, spline)
            rest = start[2:]
            start = np.r_[alone, rest]
        fixed = {4 + more: 0.0, 5 + more: 0.0}
        search = _Search(lik, q, fixed)
        res = minimise(search, search.search(start))
        out = np.asarray(getval(search.natural(res.x)), dtype=float)
        if spline is not None and spline._is_flat(out[: 2 + more]):
            # (it ran off: is a peak elsewhere higher?)
            for other in others:
                again = minimise(search, search.search(np.r_[other, rest]))
                if np.isfinite(again.fun) and again.fun < res.fun:
                    res = again
            out = np.asarray(getval(search.natural(res.x)), dtype=float)
        passed = spline is None or _is_maximum(
            search, res.x, float(units.n_events.sum() + units.delta.sum())
        )
        return out, -float(res.fun), bool(passed)

    @_summarising_not_found
    @refuses_other_letters()
    def fit_from_df(
        self,
        df: Any,
        x_col: str,
        i_col: str,
        c_col: str,
        terminal_col: str | None = None,
        Z_cols: str | list[str] | None = None,
        tl_col: str | None = None,
        *,
        a_col: str | None = None,
        **fit_options: Any,
    ) -> JointFrailtyModel:
        """
        Fit to an event log held in the columns of a
        :class:`pandas.DataFrame`: the column names in place of the arrays
        of :meth:`fit`, every other option passed to it unchanged.

        Parameters
        ----------
        df : pandas.DataFrame
            The event log: one row per recurrent event and one per unit
            closing its observation.
        x_col, i_col, c_col, terminal_col : str
            The columns of ``x``, ``i``, ``c`` and ``terminal``. Give
            ``terminal_col`` or ``a_col``, not both.
        Z_cols : str or list of str, optional
            The covariate columns, which name the coefficients.
        tl_col : str, optional
            The column of each unit's entry age.
        a_col : str, optional
            In place of ``terminal_col``: the column of terminal flags of
            the data model, 1 on the event row (``c = 0``) of a unit's
            terminal event, 0 on its recurrent events, with a row
            ``c = 1`` at the end of the record of a unit that had none.
            A blank on a unit's last event reads as 1 (its terminal
            event, which the model's ``notes`` say) and as 0 before.
            The table is read by ``SurpyvalData.from_dataframe`` (each
            unit's rows put in time order) and fitted as ``fit(data)``.
        **fit_options
            ``time_scale``, ``family``, ``init``, ``baseline``, ``unit``.

        Returns
        -------
        JointFrailtyModel
            The model :meth:`fit` returns.

        Examples
        --------
        >>> import pandas as pd
        >>> from surpyval.recurrent import JointFrailty
        >>> truth = JointFrailty.from_params(
        ...     recurrent=(10.0, 1.2), terminal=(20.0, 1.5), theta=0.5,
        ...     alpha=1.0,
        ... )
        >>> log = pd.DataFrame(truth.random(100, end=15.0, random_state=2))
        >>> model = JointFrailty.fit_from_df(log, "x", "i", "c", "terminal")
        >>> model.n_covariates
        0
        """
        from surpyval.utils.dataframe import require_frame

        df = require_frame(df)
        if isinstance(x_col, (list, tuple)):
            raise _pairs_refused()  # (the ends of ranges, xl_col and xr_col)
        if (terminal_col is None) == (a_col is None):
            raise TypeError(
                "Give terminal_col (1 on the row c = 1 that closes a "
                "unit's observation where the terminal event closed it) or "
                "a_col (1 on the event row of the terminal event), one of "
                "the two."
            )
        if a_col is not None:
            return self._fit_from_a_col(
                df, x_col, i_col, c_col, a_col, Z_cols, tl_col, fit_options
            )
        cols = [x_col, i_col, c_col, terminal_col]
        if isinstance(Z_cols, str):
            Z_cols = [Z_cols]
        for name in (
            cols
            + list(Z_cols or [])
            + ([tl_col] if tl_col is not None else [])
        ):
            if name not in df.columns:
                raise ValueError(
                    f"{name!r} is not a column of df; its columns are "
                    f"{list(df.columns)}."
                )
        Z = None if not Z_cols else df[Z_cols].to_numpy(dtype=float)
        names = None if not Z_cols else [str(n) for n in Z_cols]
        with covariate_columns(names):
            model = self.fit(
                df[x_col].to_numpy(dtype=float),
                Z=Z,
                i=df[i_col].to_numpy(),
                c=df[c_col].to_numpy(),
                terminal=df[terminal_col].to_numpy(),
                tl=None if tl_col is None else df[tl_col].to_numpy(),
                **fit_options,
            )
        if names is not None:
            model.feature_names = names
        return model

    def _fit_from_a_col(
        self,
        df: Any,
        x_col: str,
        i_col: str,
        c_col: str,
        a_col: str,
        Z_cols: str | list[str] | None,
        tl_col: str | None,
        fit_options: dict,
    ) -> JointFrailtyModel:
        """``fit_from_df`` with ``a_col``: the table as a ``SurpyvalData``
        (each unit's rows in time order, a terminal event after the
        recurrent events at its age), fitted as ``fit(data)``."""
        if isinstance(Z_cols, str):
            Z_cols = [Z_cols]
        cols = [x_col, i_col, c_col, a_col] + list(Z_cols or [])
        for name in cols + ([tl_col] if tl_col is not None else []):
            if name not in df.columns:
                raise ValueError(
                    f"{name!r} is not a column of df; its columns are "
                    f"{list(df.columns)}."
                )
        data = terminal_event_rows(
            df[x_col].to_numpy(dtype=float),
            np.asarray(df[c_col].to_numpy()),
            df[a_col].to_numpy(dtype=float, na_value=np.nan),
            df[i_col].to_numpy(),
            tl=None if tl_col is None else df[tl_col].to_numpy(dtype=float),
            Z=df[Z_cols].to_numpy(dtype=float) if Z_cols else None,
            covariate_names=[str(n) for n in Z_cols] if Z_cols else None,
        )
        return self.fit(data, **fit_options)

    def from_params(
        self,
        recurrent: ArrayLike,
        terminal: ArrayLike,
        theta: float,
        alpha: float,
        beta: ArrayLike | None = None,
        gamma: ArrayLike | None = None,
        family: str = "gamma",
        time_scale: str = "calendar",
        baseline: Any = None,
    ) -> JointFrailtyModel:
        """
        A joint frailty model with the given parameters, to predict from
        or to simulate units with (:meth:`JointFrailtyModel.random`).

        Parameters
        ----------
        recurrent, terminal : (scale, shape)
            The Weibull baselines: ``R_0(t) = (t / scale) ** shape`` and
            ``Lambda_0(t) = (t / scale) ** shape``.
        theta : float
            The frailty's variance (of its log for the log-normal), at
            least 0.
        alpha : float
            The power of the frailty in the terminal hazard.
        beta, gamma : array_like, optional
            The coefficients of the recurrent and the terminal parts, of
            one length. Default: no covariates.
        family : {'gamma', 'lognormal'}, optional
            Default ``'gamma'``.
        time_scale : {'calendar', 'gap'}, optional
            Default ``'calendar'``.
        baseline : SplineNHPP, optional
            A spline for the recurrent baseline, with its knots given
            (``SplineNHPP(np.log([10, 100, 1000]))``); ``recurrent`` is then
            its coefficients.

        Returns
        -------
        JointFrailtyModel
            A model with no data, so no likelihood.

        Examples
        --------
        >>> from surpyval.recurrent import JointFrailty
        >>> model = JointFrailty.from_params(
        ...     (10.0, 1.2), (20.0, 1.5), 0.5, 1.0
        ... )
        >>> float(model.cif(10.0, None))
        1.0
        """
        check_option("family", family, FAMILIES)
        check_option("time_scale", time_scale, TIME_SCALES)
        rec = np.asarray(recurrent, dtype=float).reshape(-1)
        term = np.asarray(terminal, dtype=float).reshape(-1)
        spline = _checked_baseline(baseline, time_scale)
        if spline is not None:
            spline.from_params(rec)  # (which refuses one that falls)
        if (spline is None and rec.size != 2) or term.size != 2:
            raise ValueError(
                "'recurrent' and 'terminal' are each (scale, shape)."
                if spline is None
                else "'terminal' is (scale, shape)."
            )
        above = np.r_[rec, term] if spline is None else term
        if np.any(above <= 0) or not np.all(np.isfinite(np.r_[rec, term])):
            raise ValueError(
                "The Weibull scales and shapes must be finite and positive."
            )
        if not (np.isfinite(theta) and theta >= 0):
            raise ValueError("'theta' must be finite and at least 0.")
        if not np.isfinite(alpha):
            raise ValueError("'alpha' must be finite.")
        b = np.zeros(0) if beta is None else np.asarray(beta, float).ravel()
        g = np.zeros(0) if gamma is None else np.asarray(gamma, float).ravel()
        if beta is None and gamma is not None:
            b = np.zeros(g.size)
        if gamma is None and beta is not None:
            g = np.zeros(b.size)
        if b.size != g.size:
            raise ValueError(
                "'beta' and 'gamma' must have one coefficient per "
                f"covariate each; got {b.size} and {g.size}."
            )
        out = JointFrailtyModel()
        out.baseline = spline
        out.family = family
        out.time_scale = time_scale
        out.params = np.r_[rec, term, float(theta), float(alpha), b, g]
        out.n_covariates = b.size
        out.feature_names = None
        out.maximum = "unknown"
        out.frailties = None
        out.data = None
        return out


# ---------------------------------------------------------------------------
# The model
# ---------------------------------------------------------------------------


def _checked_baseline(baseline: Any, time_scale: str) -> "SplineNHPP | None":
    """The spline asked for as the recurrent baseline, ``None`` for the
    Weibull one."""
    from surpyval.recurrent.parametric.crow_amsaa import CrowAMSAA

    if baseline is None or baseline is CrowAMSAA:
        return None
    if not isinstance(baseline, SplineNHPP):
        raise ValueError(
            "'baseline' is the recurrent baseline of a joint frailty model: "
            "leave it out for the Weibull one (the power law of CrowAMSAA), "
            "or give a spline, SplineNHPP(knots=2), say; got "
            f"{baseline!r}."
        )
    if time_scale == "gap":
        raise ValueError(
            "A spline baseline is not offered with time_scale='gap': its "
            "knots are ages. Use time_scale='calendar', or leave 'baseline' "
            "out for a Weibull baseline of the gaps."
        )
    return baseline


def _spline_alone(
    units: _Units, spline: SplineNHPP
) -> tuple[npt.NDArray, list]:
    """The coefficients of ``spline`` fitted to the recurrent events of
    ``units`` as a Poisson process, and others to start from should the
    search from them run off."""
    rows = np.r_[units.event_unit, np.arange(units.n_units)]
    with quiet_maximum_warnings():
        fit = spline.fit(
            np.r_[units.event_times, units.end],
            rows,
            np.repeat([0, 1], [units.event_times.size, units.n_units]),
            tl=units.entry[rows],
        )
    params = np.asarray(fit.params, dtype=float)
    return params, spline._other_peaks(event_data(fit))


def _coefficients(model: Any) -> npt.NDArray:
    """The model's coefficients, ``nan`` where aliased."""
    return np.asarray(model.beta, dtype=float)


@names_its_missing_bounds
class JointFrailtyModel(
    ParameterBoundsMixin, SerialisableMixin, LikelihoodInferenceMixin
):
    """
    A fitted joint frailty model of recurrent events and a terminal event
    (see :data:`JointFrailty`).

    Its predictions are for a unit with covariates ``Z``: either for the
    population of such units (``frailty=None``, the frailty averaged
    over its distribution) or for one unit of known frailty
    (``frailty=u``; ``model.frailties`` holds each fitted unit's
    estimate). Recurrent events: :meth:`cif` and :meth:`iif`, the
    cumulative intensity and the intensity with no terminal event to
    stop them, and :meth:`mcf`, the expected number of recurrent events
    by each age with the terminal event stopping them (the calendar time
    scale). The terminal event: :meth:`sf`, :meth:`ff`, :meth:`hf`,
    :meth:`Hf` and :meth:`df`.

    Attributes
    ----------
    params : numpy.ndarray
        The parameters, named by ``parameter_names``: the recurrent and
        terminal Weibull scales and shapes (for the recurrent one the
        spline's coefficients, with ``baseline=SplineNHPP(...)``),
        ``theta``, ``alpha``, then the recurrent coefficients ``beta`` and
        the terminal ones ``gamma``.
    baseline : SplineNHPP or None
        The spline of the recurrent baseline, with its knots; ``None`` for
        the Weibull one.
    frailties : dict
        Each fitted unit's predicted frailty, its posterior mean given its
        history (empirical Bayes).
    family, time_scale : str
        As fitted.
    maximum : str
        ``"not proven"`` where the fit's answer passed the checks of a
        maximum (it has no proof that no other fits better), otherwise
        ``"unverified"``.

    Examples
    --------
    >>> from surpyval.recurrent import JointFrailty
    >>> model = JointFrailty.from_params(
    ...     (10.0, 1.2), (20.0, 1.5), 0.5, 1.0
    ... )
    >>> # The population's terminal survival, and that of a frail unit
    >>> s_all = float(model.sf(10.0))
    >>> s_frail = float(model.sf(10.0, frailty=2.0))
    >>> round(s_all, 4), round(s_frail, 4)
    (0.7221, 0.4931)
    """

    params: npt.NDArray
    family: str
    time_scale: str
    n_covariates: int
    feature_names: list[str] | None
    maximum: str
    frailties: dict | None
    data: dict | None
    _held: npt.NDArray
    _lik: _Likelihood
    _ll_null: float
    #: What ``fit(data)`` made of the data's terminal flags ``a`` (empty
    #: from arrays); not serialised.
    notes: tuple = ()
    baseline: "SplineNHPP | None" = None

    @property
    def _more(self) -> int:
        """By how many the parameters after the recurrent baseline's are
        moved from where the Weibull model has them."""
        return _more(self.baseline)

    def __getstate__(self) -> dict:
        """The state to pickle, without the likelihood-ratio searches'
        cache, which is rebuilt when needed."""
        state = dict(vars(self))
        state.pop("_lr_region", None)
        return state

    # -- names and parts ----------------------------------------------------
    def _coefficient_names(self) -> list[str]:
        p = self.n_covariates
        names = self.feature_names
        if names is None or len(names) != p:
            names = [f"coef_{j}" for j in range(p)]
        return [str(n) for n in names]

    def _parameter_names(self) -> list[str]:
        cols = self._coefficient_names()
        first = (
            BASELINE_NAMES[:2]
            if self.baseline is None
            else list(self.baseline.parameter_names)
        )
        return (
            first
            + BASELINE_NAMES[2:]
            + ["theta", "alpha"]
            + [f"recurrent: {c}" for c in cols]
            + [f"terminal: {c}" for c in cols]
        )

    def _parameter_bounds(self) -> list:
        first = [(0, None)] * 2
        if self.baseline is not None:
            first = list(self.baseline.bounds)
        rest = [(None, None)] * (1 + 2 * self.n_covariates)
        return first + [(0, None)] * 3 + rest

    def _estimated(self) -> npt.NDArray:
        held = getattr(self, "_held", None)
        if held is None:
            return ~np.isnan(np.asarray(self._mle, dtype=float))
        return ~np.asarray(held, dtype=bool)

    @property
    def theta(self) -> float:
        """The frailty variance (of ``log u`` for the log-normal)."""
        return float(self.params[4 + self._more])

    @property
    def alpha(self) -> float:
        """The power of the frailty in the terminal hazard: 0 where the
        terminal event is independent of the recurrences given the
        covariates, positive where the units with many recurrences reach
        it sooner. ``nan`` where ``theta`` is 0."""
        return float(self.params[5 + self._more])

    @property
    def beta(self) -> npt.NDArray:
        """The recurrent intensity's coefficients (``nan`` where
        aliased)."""
        first = 6 + self._more
        return self.params[first : first + self.n_covariates].copy()

    @property
    def gamma(self) -> npt.NDArray:
        """The terminal hazard's coefficients (``nan`` where aliased)."""
        return self.params[6 + self._more + self.n_covariates :].copy()

    @property
    def aliased(self) -> npt.NDArray:
        """The columns of ``Z`` whose coefficients the data cannot
        determine (a constant column, the baselines' scales being the
        intercepts, or a combination of the others): ``nan`` in ``beta``
        and ``gamma``, taken as 0 in predictions."""
        return np.flatnonzero(np.isnan(self.beta))

    def _aliased_parameters(self) -> list[str]:
        """The names of the aliased columns' coefficients, in both
        hazards (for ``param_cb``; ``alpha`` is ``nan`` for another
        reason, ``theta`` estimated at 0, so a ``nan`` alone does not
        say a parameter is an aliased coefficient)."""
        names = self.parameter_names
        p = self.n_covariates
        return [
            names[6 + self._more + j + block * p]
            for block in (0, 1)
            for j in self.aliased.tolist()
        ]

    def _p(self) -> npt.NDArray:
        """The parameters as the predictions take them: an aliased
        coefficient, or alpha on the boundary, as 0."""
        return np.nan_to_num(np.asarray(self.params, dtype=float), nan=0.0)

    # -- covariates and frailty --------------------------------------------
    def _rows(self, Z: Any, n: int) -> npt.NDArray:
        p = self.n_covariates
        if p == 0:
            return np.zeros((n, 0))
        if Z is None:
            raise ValueError(
                f"'Z' is needed: the model has {p} covariate(s); give one "
                "row, or one row per time."
            )
        if type(Z).__name__ == "DataFrame":
            names = self.feature_names
            if names is not None:
                Z = Z[names]
            Z = Z.to_numpy(dtype=float)
        Zr = np.asarray(Z, dtype=float)
        if Zr.ndim <= 1:
            Zr = Zr.reshape(1, -1)
        if Zr.shape[1] != p:
            raise ValueError(
                f"'Z' must have {p} column(s), one per covariate; got "
                f"{Zr.shape[1]}."
            )
        if Zr.shape[0] == 1:
            return np.repeat(Zr, n, axis=0)
        if Zr.shape[0] != n and n != 1:
            raise ValueError(
                f"'Z' has {Zr.shape[0]} rows for {n} times: give one row, "
                "or one row per time."
            )
        return Zr

    def _paired(
        self, x: npt.NDArray, Z: Any
    ) -> tuple[npt.NDArray, npt.NDArray]:
        x = np.asarray(x, dtype=float).reshape(-1)
        Zr = self._rows(Z, x.size)
        if Zr.shape[0] != x.size:
            if x.size == 1:
                x = np.repeat(x, Zr.shape[0])
        return x, Zr

    def _frailty(self, frailty: Any, n: int) -> npt.NDArray | None:
        if frailty is None:
            return None
        u = np.asarray(frailty, dtype=float).reshape(-1)
        if u.size == 1:
            u = np.repeat(u, n)
        if u.size != n:
            raise ValueError("'frailty' must be one value, or one per time.")
        if np.any(u < 0):
            raise ValueError("'frailty' must be at least 0.")
        return u

    def _mean_frailty(self, params: npt.NDArray) -> float:
        theta = float(params[4 + self._more])
        return float(np.exp(theta / 2)) if self.family == "lognormal" else 1.0

    # -- the functions (for given parameters) ------------------------------
    def _f(
        self,
        name: str,
        params: npt.NDArray,
        x: npt.NDArray,
        Zr: npt.NDArray,
        u: npt.NDArray | None,
    ) -> npt.NDArray:
        p = self.n_covariates
        after = 2 + self._more
        ts, tk, theta, alpha = (float(v) for v in params[after : after + 4])
        beta = params[after + 4 : after + 4 + p]
        gamma = params[after + 4 + p :]
        er = np.exp(Zr @ beta) if p else np.ones(x.size)
        et = np.exp(Zr @ gamma) if p else np.ones(x.size)
        nan = np.isnan(x)
        xs = np.where(nan | (x < 0), 0.0, x)
        with np.errstate(all="ignore"):
            if name in ("cif", "iif"):
                mult = self._mean_frailty(params) if u is None else u
                if self.baseline is not None:
                    of = getattr(self.baseline, name)
                    out = mult * er * of(xs, *params[:after])
                elif name == "cif":
                    rs, rk = float(params[0]), float(params[1])
                    out = mult * er * (xs / rs) ** rk
                else:
                    rs, rk = float(params[0]), float(params[1])
                    out = mult * er * rk / rs * (xs / rs) ** (rk - 1.0)
            elif name == "mcf":
                out = self._mcf(params, xs, er, et, u)
            else:
                H = et * (xs / ts) ** tk
                h0 = et * tk / ts * (xs / ts) ** (tk - 1.0)
                # an infinite age: no unit is without the terminal event
                # (left out of the integral, as a missing one is, so that
                # the others are worked out as they are without it)
                endless = np.isposinf(H)
                H = np.where(endless, np.nan, H)
                if u is None:
                    zero = np.zeros_like(H)
                    if theta <= 0:
                        log_s = -H
                        ratio = np.ones_like(H)
                    else:
                        log_s = log_frailty_integral(
                            zero, zero, H, alpha, theta, self.family
                        )
                        ratio = np.exp(
                            log_frailty_integral(
                                zero + alpha,
                                zero,
                                H,
                                alpha,
                                theta,
                                self.family,
                            )
                            - log_s
                        )
                    hf = h0 * ratio
                else:
                    ua = u**alpha
                    log_s = -ua * H
                    hf = ua * h0
                log_s = np.where(endless, -np.inf, log_s)
                if name == "sf":
                    out = np.exp(log_s)
                elif name == "ff":
                    out = -np.expm1(log_s)
                elif name == "Hf":
                    out = -log_s
                elif name == "hf":
                    out = hf
                else:
                    out = hf * np.exp(log_s)
            if name in ("iif", "hf", "df"):
                out = np.where(x < 0, 0.0, out)
            else:
                out = np.where(x < 0, 0.0 if name != "sf" else 1.0, out)
        return np.where(nan, np.nan, out)

    def _mcf(
        self,
        params: npt.NDArray,
        x: npt.NDArray,
        er: npt.NDArray,
        et: npt.NDArray,
        u: npt.NDArray | None,
    ) -> npt.NDArray:
        """``E[N(x)] = e^{beta'Z} int_0^x r_0(s) g(s) ds`` with ``g(s) =
        E[u e^{-u^alpha H(s)}]`` and ``H(s) = e^{gamma'Z} Lambda_0(s)``
        (``u`` itself, not the expectation, for a given frailty).

        The head, the ages where ``H`` is below ``_MCF_HEAD`` (scaled
        down by ``E[u^(1 + alpha)] / E[u]``), is the series ``E[u] R_0(b)
        - E[u^(1 + alpha)] R_0(b) H(b) k_r / (k_r + k_t)``, exact to
        rounding. The rest is integrated over the log of age, ``z = log
        s``, where ``r_0(s) s g(s)`` is smooth, on panels of fixed width
        from the head's end (16-point Gauss-Legendre each), with ``log g``
        from :func:`log_frailty_integral` (so it never underflows). The
        panels do not depend on ``x``: ``x`` cuts the last one short, so
        the expected count can only grow with ``x``. Past its peak, once
        the integrand has fallen by ``e^-40`` (the units have reached the
        terminal event), the rest is negligible and the count stays at
        its limit. Until 0.28 a fixed rule over ``[0, x]`` lost the
        integrand's peak far beyond the terminal event's ages, and the
        count went wrong there (too high, then towards 0).

        With a spline baseline the head ends at the first knot at the
        latest, as up to there the spline is a power law, and the rest is
        integrated from knot to knot, between which it is smooth."""
        if self.time_scale != "calendar":
            raise ValueError(
                "mcf is the expected count of recurrent events on the "
                "calendar time scale; with time_scale='gap' each event "
                "renews the intensity, and the expected count has no "
                "closed form: simulate it with random()."
            )
        spline, after = self.baseline, 2 + self._more
        ts, tk, theta, alpha = (float(v) for v in params[after : after + 4])
        g = params[:after].tolist()
        if spline is None:
            rs, rk = float(params[0]), float(params[1])
            knots, steep = np.zeros(0), rk

            def log_rate(z: npt.NDArray) -> npt.NDArray:
                return np.log(rk) + rk * (z - np.log(rs))

        else:
            if not spline._rises(g):
                return np.full(x.size, np.nan)
            rk = float(g[1])
            knots = np.asarray(spline.knots, dtype=float)
            among = np.linspace(knots[0], knots[-1], 200)
            steep = float(np.max(spline._sum(among, g, 1)))

            def log_rate(z: npt.NDArray) -> npt.NDArray:
                return spline._sum(z, g, 0) + np.log(spline._sum(z, g, 1))

        n = x.size
        er = np.broadcast_to(np.asarray(er, dtype=float), (n,))
        et = np.broadcast_to(np.asarray(et, dtype=float), (n,))
        # The moments of the head's series and the log of g
        if u is None:
            if theta <= 0:
                m1 = np.ones(n)
                m2 = np.ones(n)
            else:
                m1 = np.full(n, self._mean_frailty(params))
                m2 = np.full(
                    n,
                    float(
                        np.exp(
                            log_frailty_integral(
                                1.0 + alpha,
                                0.0,
                                0.0,
                                alpha,
                                theta,
                                self.family,
                            )
                        )
                    ),
                )
        else:
            m1 = np.asarray(u, dtype=float)
            m2 = m1 ** (1.0 + alpha)

        def log_g(H: npt.NDArray, rows: npt.NDArray) -> npt.NDArray:
            if u is not None:
                ua = (m1[rows] ** alpha)[:, None]
                return np.log(m1[rows])[:, None] - ua * H
            if theta <= 0:
                return -H
            zero = np.zeros_like(H)
            return log_frailty_integral(
                zero + 1.0, zero, H, alpha, theta, self.family
            )

        out = np.zeros(n)
        with np.errstate(all="ignore"):
            log_x = np.log(x)
            # The head ends where H(b) = h_b, at log age z0
            ratio = np.where(m1 > 0, m2 / m1, 1.0)
            log_h = np.log(_MCF_HEAD) - np.log(np.maximum(1.0, ratio))
            z0 = np.log(ts) + (log_h - np.log(et)) / tk
            if spline is not None:
                z0 = np.minimum(z0, knots[0])
            zb = np.minimum(log_x, z0)
            if spline is None:
                R_b = np.exp(rk * (zb - np.log(rs)))
            else:
                R_b = np.exp(g[0] + rk * zb)
            H_b = np.exp(np.log(et) + tk * (zb - np.log(ts)))
            out = m1 * R_b - m2 * R_b * H_b * rk / (rk + tk)
            out = np.where(x > 0, out, 0.0)
        live = np.flatnonzero((x > 0) & (log_x > z0) & (m1 > 0))
        width = _MCF_PANEL / max(steep, tk)
        for low, high in zip(np.r_[-np.inf, knots], np.r_[knots, np.inf]):
            here = live[(log_x[live] > low) & (z0[live] < high)]
            if here.size:
                out[here] += self._mcf_tail(
                    here,
                    np.minimum(log_x[here], high),
                    np.maximum(z0[here], low),
                    et[here],
                    ts,
                    tk,
                    width,
                    log_rate,
                    log_g,
                )
        return er * out

    @staticmethod
    def _mcf_tail(
        rows: npt.NDArray,
        z_end: npt.NDArray,
        z0: npt.NDArray,
        et: npt.NDArray,
        ts: float,
        tk: float,
        dz: float,
        log_rate: Any,
        log_g: Any,
    ) -> npt.NDArray:
        """``int r_0(s) g(s) ds`` from ``e^z0`` to ``e^z_end``, over ``z =
        log s`` on panels of the width ``dz`` from ``z0`` (see ``_mcf``);
        ``log_rate`` is the log of ``r_0(s) s``."""
        y, wt = roots_legendre(N_TIME_NODES)
        y = 0.5 * (y + 1.0)
        wt = 0.5 * wt
        n = rows.size
        total = np.zeros(n)
        peak = np.full(n, -np.inf)
        active = np.arange(n)
        j = 0
        # The integral is taken no further than the largest float age.
        z_cap = float(np.log(np.finfo(float).max))
        while active.size:
            js = np.arange(j, j + _MCF_BATCH)
            a_ = z0[active, None] + js * dz
            lo = np.minimum(a_, z_end[active, None])
            hi = np.minimum(a_ + dz, z_end[active, None])
            lo = np.minimum(lo, z_cap)
            hi = np.minimum(hi, z_cap)
            width = hi - lo
            z = lo[:, :, None] + width[:, :, None] * y
            with np.errstate(all="ignore"):
                log_H = np.log(et[active])[:, None, None] + tk * (
                    z - np.log(ts)
                )
                H = np.exp(log_H)
                lg = log_g(H.reshape(active.size, -1), rows[active]).reshape(
                    z.shape
                )
                log_f = log_rate(z) + lg
                f = np.where(np.isfinite(log_f), np.exp(log_f), 0.0)
                panel = width * np.sum(wt * f, axis=-1)
            # Panels in order, so the count is a running sum of
            # non-negative terms; a row stops at x, or once its integrand
            # has died away past its peak.
            top = np.where(np.isfinite(log_f), log_f, -np.inf).max(axis=-1)
            done = np.zeros(active.size, dtype=bool)
            for k in range(js.size):
                still = ~done
                total[active[still]] += panel[still, k]
                peak[active] = np.where(
                    still, np.maximum(peak[active], top[:, k]), peak[active]
                )
                ends = hi[:, k] >= np.minimum(z_end[active], z_cap)
                died = (
                    (top[:, k] < peak[active] - _MCF_DROP)
                    & (log_f[:, k, -1] <= log_f[:, k, 0])
                ) | ~np.isfinite(top[:, k])
                done |= still & (ends | died)
            active = active[~done]
            j += _MCF_BATCH
        return total

    def _evaluate(
        self, name: str, x: Any, Z: Any, frailty: Any, params: Any = None
    ) -> npt.NDArray:
        xs, Zr = self._paired(x, Z)
        u = self._frailty(frailty, xs.size)
        par = self._p() if params is None else params
        return self._f(name, par, xs, Zr, u)

    # -- the public functions ---------------------------------------------
    @keeps_query_shape
    @_summarising_not_found
    def cif(self, x: ArrayLike, Z: Any = None, frailty: Any = None) -> Any:
        """
        The cumulative intensity of recurrent events at age ``x`` (the
        time since the last event with ``time_scale='gap'``): the
        expected number of recurrent events by ``x`` were there no
        terminal event to stop them. ``frailty=None`` averages over the
        frailty (``E[u] R_0(x) e^{beta' Z}``, ``E[u]`` 1 for the gamma
        frailty and ``e^{theta / 2}`` for the log-normal); ``frailty=u``
        is that of a unit of frailty ``u``.

        Parameters
        ----------
        x : array_like
            Ages.
        Z : array_like, optional
            Covariates: one row for every age, or one per age.
        frailty : float or array_like, optional
            A unit's frailty; default the population average.

        Returns
        -------
        numpy.ndarray
            The cumulative intensity, of the shape of ``x``.

        Examples
        --------
        >>> from surpyval.recurrent import JointFrailty
        >>> model = JointFrailty.from_params(
        ...     (10.0, 2.0), (20.0, 1.5), 0.5, 1.0
        ... )
        >>> float(model.cif(20.0))
        4.0
        >>> float(model.cif(20.0, frailty=2.0))
        8.0
        """
        return self._evaluate("cif", x, Z, frailty)

    @keeps_query_shape
    @_summarising_not_found
    def iif(self, x: ArrayLike, Z: Any = None, frailty: Any = None) -> Any:
        """
        The intensity of recurrent events at age ``x`` (or time since the
        last event, ``time_scale='gap'``), averaged over the frailty
        (``frailty=None``) or for a unit of frailty ``u``: the derivative
        of :meth:`cif`.

        Examples
        --------
        >>> from surpyval.recurrent import JointFrailty
        >>> model = JointFrailty.from_params(
        ...     (10.0, 2.0), (20.0, 1.5), 0.5, 1.0
        ... )
        >>> float(model.iif(10.0))
        0.2
        """
        return self._evaluate("iif", x, Z, frailty)

    @keeps_query_shape
    @_summarising_not_found
    def mcf(self, x: ArrayLike, Z: Any = None, frailty: Any = None) -> Any:
        """
        The mean cumulative function: the expected number of recurrent
        events by age ``x``, the terminal event stopping them,

        .. math::
            E[N(x)] = e^{\\beta' Z} \\int_0^x r_0(s)\\,
            E\\big[u\\, e^{-u^\\alpha e^{\\gamma' Z} \\Lambda_0(s)}\\big]\\,ds

        (for one unit of frailty ``u``, ``u`` in place of the
        expectation). Below :meth:`cif` wherever units reach the terminal
        event. Calendar time scale only.

        Examples
        --------
        >>> from surpyval.recurrent import JointFrailty
        >>> model = JointFrailty.from_params(
        ...     (10.0, 1.0), (20.0, 1.0), 0.0, 1.0
        ... )
        >>> # no frailty, constant rates 0.1 and 0.05: 2 (1 - e^{-0.05 x})
        >>> round(float(model.mcf(20.0)), 6)
        1.264241
        """
        return self._evaluate("mcf", x, Z, frailty)

    @keeps_query_shape
    @_summarising_not_found
    def sf(self, x: ArrayLike, Z: Any = None, frailty: Any = None) -> Any:
        """
        The survival function of the terminal event: the probability that
        a unit has not reached it by age ``x``, averaged over the frailty
        (``frailty=None``, :math:`E[e^{-u^\\alpha e^{\\gamma' Z}
        \\Lambda_0(x)}]`) or for a unit of frailty ``u``.

        Examples
        --------
        >>> from surpyval.recurrent import JointFrailty
        >>> model = JointFrailty.from_params(
        ...     (10.0, 1.2), (20.0, 1.0), 0.5, 1.0
        ... )
        >>> # gamma frailty, alpha = 1: (1 + theta H)^(-1 / theta)
        >>> round(float(model.sf(20.0)), 6), round((1 + 0.5) ** -2, 6)
        (0.444444, 0.444444)
        """
        return self._evaluate("sf", x, Z, frailty)

    @keeps_query_shape
    @_summarising_not_found
    def ff(self, x: ArrayLike, Z: Any = None, frailty: Any = None) -> Any:
        """The probability of the terminal event by age ``x``, ``1 -
        sf``.

        Examples
        --------
        >>> from surpyval.recurrent import JointFrailty
        >>> model = JointFrailty.from_params(
        ...     (10.0, 1.2), (20.0, 1.0), 0.5, 1.0
        ... )
        >>> round(float(model.ff(20.0)), 6)
        0.555556
        """
        return self._evaluate("ff", x, Z, frailty)

    @keeps_query_shape
    @_summarising_not_found
    def Hf(self, x: ArrayLike, Z: Any = None, frailty: Any = None) -> Any:
        """The cumulative hazard of the terminal event, ``-log sf``.

        Examples
        --------
        >>> from surpyval.recurrent import JointFrailty
        >>> model = JointFrailty.from_params(
        ...     (10.0, 1.2), (20.0, 1.0), 0.5, 1.0
        ... )
        >>> round(float(model.Hf(20.0)), 6)
        0.81093
        """
        return self._evaluate("Hf", x, Z, frailty)

    @keeps_query_shape
    @_summarising_not_found
    def hf(self, x: ArrayLike, Z: Any = None, frailty: Any = None) -> Any:
        """The hazard of the terminal event: for the population of units
        alive at ``x`` (``frailty=None``), which falls behind the
        conditional hazard as the frail units leave, or for one unit.

        Examples
        --------
        >>> from surpyval.recurrent import JointFrailty
        >>> model = JointFrailty.from_params(
        ...     (10.0, 1.2), (20.0, 1.0), 0.5, 1.0
        ... )
        >>> # gamma, alpha = 1: h0 / (1 + theta H) = 0.05 / 1.5
        >>> round(float(model.hf(20.0)), 6)
        0.033333
        """
        return self._evaluate("hf", x, Z, frailty)

    @keeps_query_shape
    @_summarising_not_found
    def df(self, x: ArrayLike, Z: Any = None, frailty: Any = None) -> Any:
        """The density of the age at the terminal event, ``hf * sf``.

        Examples
        --------
        >>> from surpyval.recurrent import JointFrailty
        >>> model = JointFrailty.from_params(
        ...     (10.0, 1.2), (20.0, 1.0), 0.5, 1.0
        ... )
        >>> round(float(model.df(20.0)), 6)
        0.014815
        """
        return self._evaluate("df", x, Z, frailty)

    # -- confidence bounds ---------------------------------------------------
    # -- the likelihood ratio and the bootstrap ------------------------------
    def _bound_kind(self, name: str, method: Any) -> str:
        """The ``method`` of the bound method ``name``, checked: the
        delta method, the likelihood ratio and the bootstrap over the
        units. The two last need the data, which a model restored from a
        dict (or built from parameters) does not keep."""
        method = check_bound_method(
            self, name, method, ("wald", "lr", "bootstrap", "bca")
        )
        if method != "wald" and getattr(self, "_lik", None) is None:
            raise ValueError(
                f"method={method!r} needs the data the model was fitted "
                "to, which a model restored from a dict (or built from "
                "parameters) does not keep: refit the model to its data. "
                "A model restored from a dict offers method='wald'."
            )
        return method

    def _region(self) -> Any:
        """The likelihood-ratio region over the parameters: ``theta`` on
        ``[0, inf)`` and ``alpha`` free (from 0 where ``theta`` is
        estimated at 0, which leaves it undetermined), an aliased
        coefficient held at 0, as the fit holds it."""
        from surpyval.univariate.regression._likelihood_ratio import (
            LikelihoodRegion,
        )

        region: Any = getattr(self, "_lr_region", None)
        if region is None:
            first = 6 + self._more
            aliased = np.flatnonzero(np.isnan(self.params[first:]))
            cov, _ = self._covariance_matrix()
            region = LikelihoodRegion(
                _FloatLikelihood(self._lik),
                self._p(),
                list(self.parameter_names),
                self._parameter_bounds(),
                set((first + aliased).tolist()),
                cov,
                # (a fit that is no verified maximum is searched by
                # differences: on one, far out along a valley, the solves
                # by the gradient stopped short of each profile's minimum,
                # and a lower end of 1.49 came out as 0, with a warning)
                neg_ll_grad=(
                    _LikelihoodGradient(self._lik)
                    if self.maximum in PASSED_CHECKS
                    else None
                ),
            )
            # (where the frailty integral could not be resolved, a crossing
            # is not kept: ``_GUARD_HITS``)
            region.guard_count = guard_hits
            region.on_logs = [
                j
                for j, (low, _) in enumerate(self._parameter_bounds())
                if low == 0 and j != 4 + self._more
            ]
            self._lr_region = region
        return region

    def _resampling(self) -> Any:
        """The case bootstrap of the units: each drawn with replacement
        with its whole history, each copy a unit with a frailty of its
        own, and the model refitted to each resample as it was fitted."""
        from surpyval._bootstrap import Resampling
        from surpyval.recurrent import JointFrailty

        fitter: Any = JointFrailty

        units = self._lik.units
        m = units.n_units
        events_of = [np.flatnonzero(units.event_unit == k) for k in range(m)]
        p, family, names = self.n_covariates, self.family, self.feature_names
        spline = self.baseline

        from surpyval.recurrent.regression._bounds import checked

        def refit(resample: Any) -> Any:
            drawn = np.asarray(resample.drawn, dtype=int)
            rows = np.concatenate([events_of[k] for k in drawn])
            unit = np.concatenate(
                [np.full(events_of[k].size, j) for j, k in enumerate(drawn)]
            )
            again = _Units(
                np.arange(drawn.size),
                units.entry[drawn],
                units.end[drawn],
                units.delta[drawn],
                units.Z[drawn],
                units.event_times[rows],
                unit,
                units.time_scale,
            )
            # (a spline's refusals in one text, which the bootstrap counts)
            how = (
                contextlib.nullcontext() if spline is None else run_offs_kept()
            )
            with how:
                fit = fitter._fit_units(again, p, family, None, names, spline)
            return checked(self, fit, units.Z[drawn], _coefficients)

        return Resampling(np.ones(m, dtype=int), refit, units=np.arange(m))

    def _at_point(
        self, name: str, Zr: npt.NDArray, u: npt.NDArray | None, j: int
    ) -> Any:
        """``name`` as a function of the time and the parameters, at the
        ``j``-th row of ``Zr`` (and frailty ``u``)."""
        z = Zr[j : j + 1]
        uj = None if u is None else u[j : j + 1]

        def f(t: npt.NDArray, theta: npt.NDArray) -> npt.NDArray:
            return _at_trial(lambda at: self._f(name, at, t, z, uj), theta)

        return f

    def _other_cb(
        self,
        name: str,
        x: Any,
        Z: Any,
        alpha_ci: float,
        bound: str,
        frailty: Any,
        method: str,
        n_boot: Any,
        random_state: Any,
    ) -> npt.NDArray:
        """The ``"lr"``, ``"bootstrap"`` or ``"bca"`` bound(s) on the
        function ``name`` at each time with its own row of ``Z`` (and
        frailty). The likelihood ratio on ``sf`` is that on the
        cumulative hazard ``-log sf``, mapped back (the set is the same:
        each is a monotone function of the other)."""
        from surpyval.recurrent.parametric._bounds import (
            interval,
            lr_function_cb,
        )

        check_alpha_ci(alpha_ci)
        check_option("bound", bound, BOUNDS)
        xs, Zr = self._paired(x, Z)
        u = self._frailty(frailty, xs.size)
        if method != "lr":
            from surpyval.recurrent.regression._bounds import defined

            return interval(
                self._resampling(),
                lambda fit: defined(
                    self,
                    fit,
                    fit._f(name, fit._p(), xs, Zr, u),
                    Zr,
                    _coefficients,
                ),
                self,
                alpha_ci,
                bound,
                n_boot,
                random_state,
                method == "bca",
            )
        f = "Hf" if name == "sf" else name
        side = {"lower": "upper", "upper": "lower"}.get(bound, bound)
        region = self._region()
        from surpyval._likelihood_ratio.check import bound_as_asked

        # (a warning names the side asked for on sf)
        with (
            bound_as_asked(bound, instead=_LR_CHECK),
            _said_of_the_region(region, alpha_ci, bound),
        ):
            out = np.concatenate(
                [
                    lr_function_cb(
                        self,
                        self._at_point(f, Zr, u, j),
                        xs[j : j + 1],
                        alpha_ci,
                        side if name == "sf" else bound,
                        zero=(
                            (lambda at: at <= 0)
                            if f != "iif"
                            else (lambda at: False)
                        ),
                        region=region,
                    )
                    for j in range(xs.size)
                ]
            )
        if name != "sf":
            return out
        return (
            np.exp(-out[..., ::-1]) if bound == "two-sided" else np.exp(-out)
        )

    def _delta_cb(
        self,
        name: str,
        x: Any,
        Z: Any,
        alpha_ci: float,
        bound: str,
        frailty: Any,
    ) -> npt.NDArray:
        """Delta-method bounds, on the log scale of the function (of the
        cumulative hazard, for ``sf``), the gradient by central
        differences over the estimated parameters."""
        from scipy.stats import norm

        check_alpha_ci(alpha_ci)
        check_option("bound", bound, BOUNDS)
        self._check_inference()
        on = "Hf" if name == "sf" else name
        xs, Zr = self._paired(x, Z)
        u = self._frailty(frailty, xs.size)
        base = self._p()
        value = self._f(on, base, xs, Zr, u)
        cov, _ = self._covariance_matrix()
        free = np.flatnonzero(self._estimated())
        grad = np.zeros((xs.size, free.size))
        with np.errstate(all="ignore"):
            log_value = np.log(value)
            for k, j in enumerate(free):
                h = 1e-5 * max(abs(base[j]), 1e-3)
                up, down = base.copy(), base.copy()
                up[j] += h
                down[j] -= h
                grad[:, k] = (
                    np.log(self._f(on, up, xs, Zr, u))
                    - np.log(self._f(on, down, xs, Zr, u))
                ) / (2 * h)
            var = np.einsum("ij,jk,ik->i", grad, cov[np.ix_(free, free)], grad)
            se = np.sqrt(np.where(var >= 0, var, np.nan))
            if bound == "two-sided":
                q = norm.ppf(1 - alpha_ci / 2)
                lo = np.exp(log_value - q * se)
                hi = np.exp(log_value + q * se)
                out = np.stack([lo, hi], axis=-1)
            else:
                q = norm.ppf(1 - alpha_ci)
                sign = -1.0 if bound == "lower" else 1.0
                if name == "sf":
                    sign = -sign
                out = np.exp(log_value + sign * q * se)
            # where the function is 0 (age 0) or infinite (an infinite
            # age) it is known exactly
            for known in (0.0, np.inf):
                exact = value == known
                if bound == "two-sided":
                    out[exact] = known
                else:
                    out = np.where(exact, known, out)
            if name == "sf":
                out = np.exp(-out)
                if bound == "two-sided":
                    out = out[:, ::-1]
        return out

    @keeps_query_shape
    @_summarising_not_found
    @wald_needs_a_maximum
    def cif_cb(
        self,
        x: ArrayLike,
        Z: Any = None,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        frailty: Any = None,
        method: str = "wald",
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> Any:
        """
        Confidence bounds on :meth:`cif` by the delta method on its log,
        from the parameters' covariance.

        Parameters
        ----------
        x : array_like
            Ages.
        Z : array_like, optional
            Covariates, as for :meth:`cif`.
        alpha_ci : float, optional
            The total tail probability. Default 0.05.
        bound : {'two-sided', 'lower', 'upper'}, optional
            Two-sided bounds add a last ``[lower, upper]`` axis.
        frailty : float, optional
            As for :meth:`cif`.
        method : {'wald', 'lr', 'bootstrap', 'bca'}, optional
            The kind of bound. ``'wald'`` (the default) is the delta-method
            (normal-approximation) interval described above. ``'lr'``: the
            extreme of the function over the likelihood-ratio region of the
            parameters, ``theta`` on ``[0, inf)`` and ``alpha`` free (Cox
            and Hinkley 1974, section 9.3), one search per time.
            ``'bootstrap'`` and ``'bca'``: the percentile and BCa intervals
            of the function of the model refitted to resamples of the
            units, each copy a unit with a frailty of its own (Davison and
            Hinkley 1997, section 3.8). The three last need the data, which
            a model restored from a dict does not keep.
        n_boot : int, optional
            The bootstrap's refits (``'bootstrap'`` and ``'bca'`` only).
            Default 1000.
        random_state : optional
            The bootstrap's seed (see the conventions on seeds).

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval.recurrent import JointFrailty
        >>> truth = JointFrailty.from_params(
        ...     (10.0, 1.2), (20.0, 1.5), 0.5, 1.0
        ... )
        >>> rows = truth.random(150, end=15.0, random_state=3)
        >>> model = JointFrailty.fit(**rows)
        >>> lo, hi = model.cif_cb(10.0)
        >>> bool(lo < model.cif(10.0) < hi)
        True
        """
        self._check_inference()
        method = self._bound_kind("cif_cb", method)
        check_option("bound", bound, BOUNDS)
        warn_past_tested(alpha_ci, method)
        check_alpha_ci(alpha_ci)
        if method == "wald":
            return self._delta_cb("cif", x, Z, alpha_ci, bound, frailty)
        return self._other_cb(
            "cif",
            x,
            Z,
            alpha_ci,
            bound,
            frailty,
            method,
            n_boot,
            random_state,
        )

    @keeps_query_shape
    @_summarising_not_found
    @wald_needs_a_maximum
    def iif_cb(
        self,
        x: ArrayLike,
        Z: Any = None,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        frailty: Any = None,
        method: str = "wald",
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> Any:
        """Confidence bounds on :meth:`iif`, as :meth:`cif_cb`.

        ``method``, ``n_boot`` and ``random_state`` are as for
        :meth:`cif_cb`.

        Examples
        --------
        >>> from surpyval.recurrent import JointFrailty
        >>> truth = JointFrailty.from_params(
        ...     (10.0, 1.2), (20.0, 1.5), 0.5, 1.0
        ... )
        >>> rows = truth.random(150, end=15.0, random_state=3)
        >>> model = JointFrailty.fit(**rows)
        >>> model.iif_cb([5.0, 10.0]).shape
        (2, 2)
        """
        self._check_inference()
        method = self._bound_kind("iif_cb", method)
        check_option("bound", bound, BOUNDS)
        warn_past_tested(alpha_ci, method)
        check_alpha_ci(alpha_ci)
        if method == "wald":
            return self._delta_cb("iif", x, Z, alpha_ci, bound, frailty)
        return self._other_cb(
            "iif",
            x,
            Z,
            alpha_ci,
            bound,
            frailty,
            method,
            n_boot,
            random_state,
        )

    @keeps_query_shape
    @_summarising_not_found
    @wald_needs_a_maximum
    def mcf_cb(
        self,
        x: ArrayLike,
        Z: Any = None,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        frailty: Any = None,
        method: str = "wald",
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> Any:
        """Confidence bounds on :meth:`mcf`, as :meth:`cif_cb`.

        ``method``, ``n_boot`` and ``random_state`` are as for
        :meth:`cif_cb`.

        Examples
        --------
        >>> from surpyval.recurrent import JointFrailty
        >>> truth = JointFrailty.from_params(
        ...     (10.0, 1.2), (20.0, 1.5), 0.5, 1.0
        ... )
        >>> rows = truth.random(150, end=15.0, random_state=3)
        >>> model = JointFrailty.fit(**rows)
        >>> model.mcf_cb(10.0, bound="upper") > model.mcf(10.0)
        np.True_
        """
        self._check_inference()
        method = self._bound_kind("mcf_cb", method)
        check_option("bound", bound, BOUNDS)
        warn_past_tested(alpha_ci, method)
        check_alpha_ci(alpha_ci)
        if method == "wald":
            return self._delta_cb("mcf", x, Z, alpha_ci, bound, frailty)
        return self._other_cb(
            "mcf",
            x,
            Z,
            alpha_ci,
            bound,
            frailty,
            method,
            n_boot,
            random_state,
        )

    @keeps_query_shape
    @_summarising_not_found
    @wald_needs_a_maximum
    def sf_cb(
        self,
        x: ArrayLike,
        Z: Any = None,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        frailty: Any = None,
        method: str = "wald",
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> Any:
        """Confidence bounds on the terminal event's :meth:`sf`, by the
        delta method on the log of its cumulative hazard, so that they
        stay in [0, 1].

        ``method``, ``n_boot`` and ``random_state`` are as for
        :meth:`cif_cb`.

        Examples
        --------
        >>> from surpyval.recurrent import JointFrailty
        >>> truth = JointFrailty.from_params(
        ...     (10.0, 1.2), (20.0, 1.5), 0.5, 1.0
        ... )
        >>> rows = truth.random(150, end=15.0, random_state=3)
        >>> model = JointFrailty.fit(**rows)
        >>> lo, hi = model.sf_cb(10.0)
        >>> bool(lo < model.sf(10.0) < hi)
        True
        """
        self._check_inference()
        method = self._bound_kind("sf_cb", method)
        check_option("bound", bound, BOUNDS)
        warn_past_tested(alpha_ci, method)
        check_alpha_ci(alpha_ci)
        if method == "wald":
            return self._delta_cb("sf", x, Z, alpha_ci, bound, frailty)
        return self._other_cb(
            "sf",
            x,
            Z,
            alpha_ci,
            bound,
            frailty,
            method,
            n_boot,
            random_state,
        )

    # -- parameters ----------------------------------------------------------
    def _covariance_matrix(self) -> tuple[npt.NDArray, bool]:
        """The inverse of autograd's Hessian of the negative marginal
        log-likelihood at the estimate, over the estimated parameters."""
        self._check_inference()
        lik = getattr(self, "_lik", None)
        if lik is None:
            return super()._covariance_matrix()
        cached = getattr(self, "_cov_cache", None)
        if cached is not None:
            return cached
        full = self._p()
        free = self._estimated()
        n = full.size

        def neg_ll_free(values: Any) -> Any:
            parts = []
            k = 0
            for j in range(n):
                if free[j]:
                    parts.append(values[k])
                    k += 1
                else:
                    parts.append(full[j] + 0.0 * values[0])
            return lik(anp.array(parts))

        out = np.full((n, n), np.nan)
        with np.errstate(all="ignore"):
            H = np.asarray(_ag_hessian(neg_ll_free)(full[free]), dtype=float)
        found = bool(np.all(np.isfinite(H)))
        if found:
            try:
                out[np.ix_(free, free)] = np.linalg.inv(0.5 * (H + H.T))
            except np.linalg.LinAlgError:
                found = False
        self._cov_cache = (out, found)
        return out, found

    def _check_param_cb(
        self, method: str, n_boot: Any, random_state: Any
    ) -> None:
        """Refuse what ``method`` refuses of a coefficient's bound, with
        nothing refitted: :meth:`param_cb` answers an aliased coefficient
        with ``nan`` after it."""
        from surpyval._bootstrap import check_refits

        if method == "wald":
            self._check_inference()
        elif method != "lr":
            check_refits(n_boot, random_state)

    @_summarising_not_found
    @wald_needs_a_maximum
    def param_cb(
        self,
        name: str,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str | None = "wald",
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> npt.NDArray:
        """
        Confidence bound(s) on a named parameter.

        - ``"wald"`` (the default) -- from the covariance, on the log
          scale for the positive parameters (the baselines' and
          ``theta``) and the natural scale for ``alpha`` and the
          coefficients.
        - ``"lr"`` -- the profile-likelihood interval: the values whose
          deviance, every other parameter re-fitted, stays below the
          :math:`\\chi^2_1` critical value. Where it stays below it down
          to ``theta = 0`` the lower bound on ``theta`` is 0; where it
          stays below it however far ``alpha`` or a coefficient goes (the
          profile levels off below the critical value), that end is
          ``-inf`` or ``inf`` (the edge of the space, as for every model).
          The region holds ``theta`` on ``[0, inf)`` and
          ``alpha`` free, ``theta`` estimated at 0 or not. The interval
          inverts the likelihood-ratio test: a ``theta`` inside the space
          against :math:`\\chi^2_1`, ``theta = 0`` against the even
          mixture of a point mass at 0 and :math:`\\chi^2_1` (Self and
          Liang 1987); the deviance being continuous at 0, the lower end
          is 0 where the deviance at 0 is at most
          :math:`\\chi^2_1(1 - \\alpha)`, and 0 itself is in the set
          where it is at most :math:`\\chi^2_1(1 - 2\\alpha)`. Where
          ``theta`` is estimated at 0, the likelihood at ``theta = 0``
          does not involve ``alpha``, so every ``alpha`` attains the
          maximum and its interval is the whole line. It needs the
          data, which a model restored from a dict does not keep.
        - ``"bootstrap"`` and ``"bca"`` -- the percentile and BCa
          intervals of the parameter refitted to resamples of the units,
          each with its whole history and each copy a unit with a frailty
          of its own (Davison and Hinkley 1997, section 3.8); BCa's
          acceleration from the jackknife over the units. A refit in
          which the parameter is not determined (``alpha`` where
          ``theta`` is estimated at 0, a coefficient aliased in the
          resample) is left out and counted.

        Parameters
        ----------
        name : str
            One of :attr:`parameter_names`.
        alpha_ci : float, optional
            Total tail probability. Default 0.05.
        bound : {'two-sided', 'lower', 'upper'}, optional
            Two-sided bounds are ``[lower, upper]``.
        method : {'wald', 'lr', 'bootstrap', 'bca'}, optional
            As above.
        n_boot : int, optional
            The bootstrap's refits (``'bootstrap'`` and ``'bca'`` only).
            Default 1000.
        random_state : optional
            The bootstrap's seed (see the conventions on seeds).

        Examples
        --------
        >>> from surpyval.recurrent import JointFrailty
        >>> truth = JointFrailty.from_params(
        ...     (10.0, 1.2), (20.0, 1.5), 0.5, 1.0
        ... )
        >>> rows = truth.random(150, end=15.0, random_state=3)
        >>> model = JointFrailty.fit(**rows)
        >>> model.param_cb("alpha").round(2)
        array([-0.15,  1.82])
        >>> model.param_cb("alpha", method="lr").round(2)
        array([0.06, 2.57])
        """
        from surpyval.recurrent.parametric._bounds import interval
        from surpyval.univariate.regression._likelihood_ratio import (
            profile_bounds,
        )

        check_alpha_ci(alpha_ci)
        check_option("bound", bound, BOUNDS)
        names = self.parameter_names
        if name not in names:
            raise ValueError(
                "Unknown parameter {!r}; expected one of {}".format(
                    name, names
                )
            )
        idx = names.index(name)
        method = self._bound_kind("param_cb", method)
        warn_past_tested(alpha_ci, method)
        aliased = aliased_bound(
            self,
            name,
            bound,
            lambda: self._check_param_cb(method, n_boot, random_state),
        )
        if aliased is not None:
            return aliased
        if method == "wald":
            self._check_inference()
            if self.params[idx] == 0 and not self._estimated()[idx]:
                # (theta at the end of its range, which alpha has no value
                # beside)
                return no_wald_at_an_end(name, bound)
            if not self._estimated()[idx]:
                return np.full(2 if bound == "two-sided" else 1, np.nan)
            return super().param_cb(name, alpha_ci, bound)
        if method == "lr":
            from surpyval._likelihood_ratio.check import bound_as_asked

            region = self._region()
            with (
                bound_as_asked(instead=_LR_CHECK),
                _said_of_the_region(region, alpha_ci, bound),
            ):
                return profile_bounds(region, name, alpha_ci, bound)
        if np.isnan(self.params[idx]):
            # not determined by the fit itself, as by every method
            return np.full(2 if bound == "two-sided" else 1, np.nan)

        def of_fit(fit: Any) -> npt.NDArray:
            # (nan in a refit that does not determine it)
            return np.asarray(fit.params, dtype=float)[idx : idx + 1]

        return interval(
            self._resampling(),
            of_fit,
            self,
            alpha_ci,
            bound,
            n_boot,
            random_state,
            method == "bca",
        ).reshape(-1)

    @_summarising_not_found
    def frailty_tests(self) -> Any:
        """
        Two likelihood-ratio tests of the dependence between the
        recurrent and the terminal events.

        - ``theta = 0``: no frailty, so the units differ only through
          their covariates and the two parts are independent. The model
          without frailty is the two parts fitted separately. Near the
          null the frailty acts through two variances on the edge of their
          space, ``theta`` in the recurrent part and ``alpha^2 theta`` in
          the terminal part (``alpha`` is not identified under the null),
          so the p-value is that of a 50:50 mixture of
          :math:`\\chi^2_1` and :math:`\\chi^2_2` (Self and Liang 1987;
          Stram and Lee 1994), an approximation whose size is checked in
          the calibration study. (The single-variance reference, half a
          :math:`\\chi^2_1`, rejected a true null 18% of the time at 5%;
          this mixture held 5.0% in that study and 4.6% in a second one.)
        - ``alpha = 0``: the frailty acts on the recurrent events only, so
          the terminal event does not depend on how often a unit has
          recurrences. The model is refitted with ``alpha`` held at 0
          (``theta`` free); the statistic is compared with
          :math:`\\chi^2_1`.

        Returns
        -------
        pandas.DataFrame
            One row per test: ``statistic`` (twice the difference of the
            log-likelihoods), ``df``, ``p`` and ``reference`` (the null
            distribution).

        Examples
        --------
        >>> from surpyval.recurrent import JointFrailty
        >>> truth = JointFrailty.from_params(
        ...     (10.0, 1.2), (20.0, 1.5), 0.5, 1.0
        ... )
        >>> rows = truth.random(150, end=15.0, random_state=3)
        >>> model = JointFrailty.fit(**rows)
        >>> model.frailty_tests()["p"].round(5).tolist()
        [0.00012, 0.03289]
        """
        import pandas as pd

        lik = getattr(self, "_lik", None)
        if lik is None:
            raise ValueError(
                "The tests need the data the model was fitted to, which a "
                "model restored from a dict (or built from parameters) does "
                "not keep; refit it."
            )
        ll = -float(lik(self._p()))
        t_theta = max(0.0, 2.0 * (ll - self._ll_null))
        if np.isnan(self.alpha):
            t_alpha = float("nan")
        else:
            t_alpha = max(0.0, 2.0 * (ll - self._ll_alpha_zero()))
        return pd.DataFrame(
            {
                "statistic": [t_theta, t_alpha],
                "df": [2, 1],
                "p": [
                    _boundary_p(t_theta),
                    (
                        float(chi2.sf(t_alpha, 1))
                        if np.isfinite(t_alpha)
                        else np.nan
                    ),
                ],
                "reference": [
                    "50:50 mixture of chi2(1) and chi2(2)",
                    "chi2(1)",
                ],
            },
            index=["theta = 0", "alpha = 0"],
        )

    def _ll_alpha_zero(self) -> float:
        """The maximised log-likelihood with ``alpha`` held at 0."""
        lik = self._lik
        full = self._p()
        free = self._estimated()
        fixed = {j: float(full[j]) for j in range(full.size) if not free[j]}
        fixed[5 + lik.more] = 0.0
        search = _Search(lik, self.n_covariates, fixed)
        best = np.inf
        for theta0 in (max(self.theta, 1e-3), 0.5):
            start = full.copy()
            start[5 + lik.more] = 0.0
            start[4 + lik.more] = theta0
            res = minimise(search, search.search(start))
            if np.isfinite(res.fun):
                best = min(best, float(res.fun))
        return -best

    @_summarising_not_found
    def summary(self, alpha_ci: float = 0.05) -> Any:
        """
        The parameters with their standard errors and Wald intervals, one
        row per entry of :attr:`parameter_names` (``nan`` where not
        estimated).

        Examples
        --------
        >>> from surpyval.recurrent import JointFrailty
        >>> truth = JointFrailty.from_params(
        ...     (10.0, 1.2), (20.0, 1.5), 0.5, 1.0
        ... )
        >>> rows = truth.random(150, end=15.0, random_state=3)
        >>> model = JointFrailty.fit(**rows)
        >>> list(model.summary().columns)
        ['estimate', 'se', 'lower 95%', 'upper 95%']
        """
        check_alpha_ci(alpha_ci)
        out = super().summary(alpha_ci)
        out["estimate"] = np.asarray(self.params, dtype=float)
        return out

    # -- simulation --------------------------------------------------------
    def random(
        self,
        size: int,
        Z: Any = None,
        *,
        end: Any,
        random_state: Any = None,
    ) -> dict:
        """
        Simulate ``size`` units from the model, each followed from age 0
        until its terminal event or the end of its observation ``end``,
        whichever comes first.

        Each unit draws its frailty ``u``; its terminal age from the
        Weibull hazard ``u^alpha lambda_0(t) e^{gamma' Z}``; and its
        recurrent events from the intensity ``u r_0 e^{beta' Z}`` (on its
        age, or renewed at each event with ``time_scale='gap'``) until the
        earlier of the two.

        Parameters
        ----------
        size : int
            The number of units.
        Z : array_like, optional
            The units' covariates: one row for all, or one per unit.
        end : float or array_like
            The age at which each unit's observation ends (one value, or
            one per unit); keyword only.
        random_state : optional
            A seed or ``numpy.random.Generator``; ``None`` draws from
            numpy's global generator.

        Returns
        -------
        dict
            ``x``, ``i``, ``c``, ``terminal`` (and ``Z`` with covariates),
            ready for :meth:`JointFrailty.fit` (``JointFrailty.fit(**rows)``).

        Examples
        --------
        >>> from surpyval.recurrent import JointFrailty
        >>> model = JointFrailty.from_params(
        ...     (10.0, 1.2), (20.0, 1.5), 0.5, 1.0
        ... )
        >>> rows = model.random(3, end=15.0, random_state=0)
        >>> sorted(rows)
        ['c', 'i', 'terminal', 'x']
        """
        if not (isinstance(size, (int, np.integer)) and size >= 1):
            raise ValueError("'size' must be a whole number of units, >= 1.")
        ends = np.asarray(end, dtype=float).reshape(-1)
        if ends.size == 1:
            ends = np.repeat(ends, size)
        if (
            ends.size != size
            or not np.all(np.isfinite(ends))
            or np.any(ends <= 0)
        ):
            raise ValueError(
                "'end' must be one positive, finite age, or one per unit."
            )
        rng = as_generator(random_state)
        par = self._p()
        p = self.n_covariates
        Zr = self._rows(Z, size)
        after = 2 + self._more
        first = after + 4
        ts, tk, theta, alpha = (float(v) for v in par[after:first])
        er = np.exp(Zr @ par[first : first + p]) if p else np.ones(size)
        et = np.exp(Zr @ par[first + p :]) if p else np.ones(size)

        def age(cumulative: npt.NDArray) -> npt.NDArray:
            if self.baseline is not None:
                return np.asarray(
                    self.baseline.inv_cif(cumulative, *par[:after])
                )
            rs, rk = float(par[0]), float(par[1])
            return rs * cumulative ** (1.0 / rk)

        if theta <= 0:
            u = np.ones(size)
        elif self.family == "gamma":
            u = rng.gamma(1.0 / theta, theta, size)
        else:
            u = np.exp(rng.normal(0.0, np.sqrt(theta), size))
        e = rng.exponential(1.0, size)
        with np.errstate(divide="ignore", over="ignore"):
            T = ts * (e / (u**alpha * et)) ** (1.0 / tk)
        stop = np.minimum(T, ends)
        delta = (T <= ends).astype(int)
        rate = u * er
        xs, ids = [], []
        t = np.zeros(size)
        cum = np.zeros(size)
        active = np.flatnonzero(rate > 0)
        limit = 100000
        count = 0
        while active.size:
            draws = rng.exponential(1.0, active.size) / rate[active]
            if self.time_scale == "calendar":
                cum[active] += draws
                t[active] = age(cum[active])
            else:
                t[active] = t[active] + age(draws)
            keep = t[active] < stop[active]
            xs.append(t[active][keep])
            ids.append(active[keep])
            active = active[keep]
            count += 1
            if count > limit:
                raise ValueError(
                    "A simulated unit had more than 100000 recurrent "
                    "events: the model's intensity is too high for its "
                    "'end'; give a shorter 'end'."
                )
        ev_x = np.concatenate(xs) if xs else np.zeros(0)
        ev_i = np.concatenate(ids) if ids else np.zeros(0, int)
        x = np.r_[ev_x, stop]
        i = np.r_[ev_i, np.arange(size)]
        c = np.r_[np.zeros(ev_x.size, int), np.ones(size, int)]
        term = np.r_[np.zeros(ev_x.size, int), delta]
        order = np.lexsort((c, x, i))
        out = {
            "x": x[order],
            "i": i[order],
            "c": c[order],
            "terminal": term[order],
        }
        if p:
            out["Z"] = Zr[i[order]]
        return out

    # -- serialisation -------------------------------------------------------
    def to_dict(self) -> dict:
        """
        A plain, JSON-safe dict of the model: its family, time scale,
        parameters and their names, the covariance (so that the Wald
        bounds survive), and each fitted unit's predicted frailty. The data
        are not stored: the likelihood, the likelihood-ratio bounds and
        the tests need a refit.

        Examples
        --------
        >>> from surpyval.recurrent import JointFrailty, JointFrailtyModel
        >>> model = JointFrailty.from_params(
        ...     (10.0, 1.2), (20.0, 1.5), 0.5, 1.0
        ... )
        >>> again = JointFrailtyModel.from_dict(model.to_dict())
        >>> float(again.sf(10.0)) == float(model.sf(10.0))
        True
        """
        from surpyval.serialisation import to_native

        frail = self.frailties
        out = {
            "model": "JointFrailtyModel",
            "family": self.family,
            "time_scale": self.time_scale,
            **(
                {}
                if self.baseline is None
                else {"baseline": self.baseline.to_spec()}
            ),
            "params": np.asarray(self.params, dtype=float).tolist(),
            "n_covariates": int(self.n_covariates),
            "feature_names": (
                None
                if self.feature_names is None
                else [str(n) for n in self.feature_names]
            ),
            "held": (
                None
                if getattr(self, "_held", None) is None
                else [bool(v) for v in self._held]
            ),
            "covariance": self._covariance_entry(),
            "frailty_ids": (
                None if frail is None else [to_native(k) for k in frail]
            ),
            "frailty_values": (
                None if frail is None else [float(v) for v in frail.values()]
            ),
            **maximum_entry(self.maximum),
        }
        return stamp_schema(out)

    @classmethod
    def from_dict(cls, model_dict: dict) -> JointFrailtyModel:
        """
        Rebuild a model from :meth:`to_dict`'s dict.

        Examples
        --------
        >>> from surpyval.recurrent import JointFrailty, JointFrailtyModel
        >>> model = JointFrailty.from_params(
        ...     (10.0, 1.2), (20.0, 1.5), 0.5, 1.0
        ... )
        >>> JointFrailtyModel.from_dict(model.to_dict()).theta
        0.5
        """
        require_model_tag(
            model_dict, "JointFrailtyModel", "a joint frailty model"
        )
        out = cls()
        check_option("family", model_dict["family"], FAMILIES)
        check_option("time_scale", model_dict["time_scale"], TIME_SCALES)
        out.family = str(model_dict["family"])
        out.time_scale = str(model_dict["time_scale"])
        spec = model_dict.get("baseline")
        if spec is not None:
            out.baseline = intensity_dist_by_name(spec)
        out.params = np.asarray(dict_numbers(model_dict, "params"), float)
        out.n_covariates = int(model_dict["n_covariates"])
        first = 6 + out._more
        if out.params.size != first + 2 * out.n_covariates:
            raise ValueError(
                f"The serialised 'params' must have {first} + 2 * "
                f"n_covariates values; got {out.params.size}."
            )
        names = model_dict.get("feature_names")
        out.feature_names = None if names is None else list(names)
        held = model_dict.get("held")
        if held is not None:
            out._held = np.asarray(held, dtype=bool)
        out.maximum = restored_maximum(model_dict)
        ids = model_dict.get("frailty_ids")
        values = model_dict.get("frailty_values")
        out.frailties = (
            None
            if ids is None or values is None
            else dict(zip(ids, [float(v) for v in values]))
        )
        out.data = None
        out._restore_covariance(model_dict, np.nan_to_num(out.params, nan=0.0))
        if out._saved_covariance is not None:
            out._mle = out.params.copy()
        return out

    def __repr__(self) -> str:
        lines = [
            "Joint Frailty Model (recurrent and terminal events)",
            "=" * 51,
            f"Frailty             : {self.family}",
            f"Time scale          : {self.time_scale}",
            (
                "Baselines           : Weibull (recurrent), Weibull (terminal)"
                if self.baseline is None
                else "Baselines           : spline (recurrent), "
                "Weibull (terminal)" + self.baseline._printed_note
            ),
            "Parameters          :",
        ]
        for name, value in zip(self.parameter_names, self.params):
            lines.append(f"    {name:<22}: {value:.6g}")
        return "\n".join(lines) + notes_text(self) + "\n"
