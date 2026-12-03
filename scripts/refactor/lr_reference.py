"""The frozen reference for judging changes to the likelihood-ratio searches.

``DECISIONS.md`` (the step-2 tolerance, rule (b)) holds a changed
likelihood-ratio bound to a reference that shares no minimiser with the
searches being changed. This module is that reference. It reads only a
searches object's likelihood (``_lr_problem().full_neg_ll``), its fit
(``params``), its held parameters (``_user_fixed_idx``) and its
parameters' limits (``_lr_problem().limits``), and minimises with its own
coordinates and scipy's optimisers at fixed, tight settings:

``profile_deviance(searches, idx, value)``
    The profile deviance of parameter ``idx`` at ``value``: the least
    negative log-likelihood over the other free parameters, by L-BFGS-B
    (central differences) from the fit and from any ``starts`` given,
    each polished by Nelder-Mead, the least taken; twice its rise above
    the fit's (``reference_nll``).
``psi_deviance(searches, psi, value)``
    The profile deviance of a function ``psi(theta)`` of the parameters at
    ``value``: the least negative log-likelihood with ``psi`` held there
    (SLSQP with the equality constraint, restarted from its answer until
    it stops improving), from the fit and any ``starts``.
``first_crossing(deviance, start, stop, crit)``
    Walks ``deviance`` from ``start`` towards ``stop`` on a grid, with
    each point's answer passed on as the next one's start (continuation),
    and solves the first crossing of ``crit`` by bisection.

Do not change this module during a step that it judges: a reference that
moves with the code it checks proves nothing. Its settings are recorded
here and in the pull requests that quote it.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

#: L-BFGS-B, then Nelder-Mead, at these settings, fixed for step 2.
LBFGS = {"ftol": 1e-15, "gtol": 1e-12, "maxiter": 10_000}
NELDER_MEAD = {"xatol": 1e-12, "fatol": 1e-14, "maxiter": 20_000}
SLSQP = {"ftol": 1e-15, "maxiter": 2_000}
#: How far ``psi`` may be from the value it is held at (relative).
PSI_HELD = 1e-10
#: The negative log-likelihood the minimisers see where it is not finite.
_HUGE = 1e300


class _Coords:
    """Each free parameter's unbounded coordinate, from its limits: the
    logit of its place between two finite limits, the log of its distance
    from one, the parameter itself without any."""

    def __init__(self, limits: Sequence[tuple[float, float]]) -> None:
        self.limits = [(float(lo), float(hi)) for lo, hi in limits]

    def to_u(self, theta: np.ndarray) -> np.ndarray:
        out = np.empty(len(theta))
        for k, (x, (lo, hi)) in enumerate(zip(theta, self.limits)):
            if np.isfinite(lo) and np.isfinite(hi):
                out[k] = logit((x - lo) / (hi - lo))
            elif np.isfinite(lo):
                out[k] = np.log(x - lo)
            elif np.isfinite(hi):
                out[k] = np.log(hi - x)
            else:
                out[k] = x
        return out

    def from_u(self, u: np.ndarray) -> np.ndarray:
        out = np.empty(len(u))
        for k, (v, (lo, hi)) in enumerate(zip(u, self.limits)):
            if np.isfinite(lo) and np.isfinite(hi):
                out[k] = lo + (hi - lo) * expit(v)
            elif np.isfinite(lo):
                out[k] = lo + np.exp(v)
            elif np.isfinite(hi):
                out[k] = hi - np.exp(v)
            else:
                out[k] = v
        return out

    def inside(self, theta: np.ndarray) -> np.ndarray:
        """``theta`` moved just inside its limits."""
        out = np.array(theta, dtype=float)
        for k, (lo, hi) in enumerate(self.limits):
            span = 1e-9 * max(1.0, abs(out[k]))
            if np.isfinite(lo):
                out[k] = max(out[k], lo + span)
            if np.isfinite(hi):
                out[k] = min(out[k], hi - span)
        return out


def _setup(searches: Any) -> tuple[Callable, np.ndarray, list, _Coords]:
    """The likelihood as the region is defined over it, the fit, the free
    parameters and their coordinates. The region is the set of
    parameters whose deviance from the fit is within the critical value;
    a likelihood above the fit's by more than the fit's precision (the
    searches' rule: ``max(1e-6, 2e-8 |nll_hat|)`` in deviance) is a
    likelihood failing at extreme parameters (an offset run onto the
    first observation), not a better fit, and counts as outside."""
    problem = searches._lr_problem()
    params = np.array(searches.params, dtype=float)
    held = set(searches._user_fixed_idx())
    free = [j for j in range(params.size) if j not in held]
    limits = problem.limits()
    full = _safe(problem.full_neg_ll)
    floor = full(params)
    slack = max(1e-6, 2e-8 * abs(floor))

    def nll(theta: np.ndarray) -> float:
        v = full(theta)
        return _HUGE if 2.0 * (v - floor) < -slack else v

    return nll, params, free, _Coords(limits)


def _safe(f: Callable[[np.ndarray], float]) -> Callable[[np.ndarray], float]:
    def g(theta: np.ndarray) -> float:
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                v = float(f(theta))
            except (ValueError, FloatingPointError, ZeroDivisionError):
                return _HUGE
        return v if np.isfinite(v) else _HUGE

    return g


def _least(
    nll: Callable[[np.ndarray], float],
    theta: np.ndarray,
    move: list[int],
    coords: _Coords,
    starts: Sequence[np.ndarray],
) -> tuple[float, np.ndarray]:
    """The least ``nll`` over the parameters ``move`` of ``theta`` (the
    rest held), from each start: L-BFGS-B then Nelder-Mead."""
    if not move:
        return nll(theta), theta.copy()
    sub = _Coords([coords.limits[j] for j in move])

    def f(u: np.ndarray) -> float:
        th = theta.copy()
        th[move] = sub.from_u(u)
        return nll(th)

    best, best_u = np.inf, None
    for start in starts:
        u0 = sub.to_u(sub.inside(np.asarray(start, dtype=float)[move]))
        if not np.all(np.isfinite(u0)):
            continue
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = minimize(
                f, u0, method="L-BFGS-B", jac="3-point", options=LBFGS
            )
            res = minimize(f, res.x, method="Nelder-Mead", options=NELDER_MEAD)
            res = minimize(
                f, res.x, method="L-BFGS-B", jac="3-point", options=LBFGS
            )
        if res.fun < best:
            best, best_u = float(res.fun), res.x
    th = theta.copy()
    if best_u is not None:
        th[move] = sub.from_u(best_u)
    return best, th


def reference_nll(searches: Any) -> tuple[float, float]:
    """The negative log-likelihood at the fit, and the least the reference
    finds from it over every free parameter (lower by more than the fit's
    precision means the fit is not the maximum)."""
    nll, params, free, coords = _setup(searches)
    at_fit = nll(params)
    least, _ = _least(nll, params, free, coords, [params])
    return at_fit, min(least, at_fit)


def profile_deviance(
    searches: Any,
    idx: int,
    value: float,
    starts: Sequence[np.ndarray] = (),
    nll_hat: float | None = None,
) -> tuple[float, np.ndarray]:
    """The profile deviance of parameter ``idx`` at ``value``, and where
    the other free parameters are at its minimum."""
    nll, params, free, coords = _setup(searches)
    if nll_hat is None:
        nll_hat = reference_nll(searches)[1]
    theta = params.copy()
    theta[idx] = value
    move = [j for j in free if j != idx]
    least, at = _least(nll, theta, move, coords, [params, *starts])
    return 2.0 * (least - nll_hat), at


def psi_deviance(
    searches: Any,
    psi: Callable[[np.ndarray], float],
    value: float,
    starts: Sequence[np.ndarray] = (),
    nll_hat: float | None = None,
) -> tuple[float, np.ndarray]:
    """The profile deviance of ``psi`` at ``value`` (``nan`` where no
    start reaches ``psi = value``), and the parameters there."""
    nll, params, free, coords = _setup(searches)
    if nll_hat is None:
        nll_hat = reference_nll(searches)[1]
    sub = _Coords([coords.limits[j] for j in free])

    def theta_of(u: np.ndarray) -> np.ndarray:
        th = params.copy()
        th[free] = sub.from_u(u)
        return th

    def held(u: np.ndarray) -> float:
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            v = float(psi(theta_of(u)))
        return (v - value) if np.isfinite(v) else _HUGE

    tol = PSI_HELD * max(1.0, abs(value))
    best, best_th = np.nan, params.copy()
    for start in [params, *starts]:
        u = sub.to_u(sub.inside(np.asarray(start, dtype=float)[free]))
        if not np.all(np.isfinite(u)):
            continue
        last = np.inf
        for _ in range(20):
            with np.errstate(all="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = minimize(
                    lambda v: nll(theta_of(v)),
                    u,
                    method="SLSQP",
                    constraints=[{"type": "eq", "fun": held}],
                    options=SLSQP,
                )
            u = res.x
            if res.fun >= last - 1e-15 * max(1.0, abs(last)):
                break
            last = res.fun
        if abs(held(u)) <= tol and (np.isnan(best) or res.fun < best):
            best, best_th = float(res.fun), theta_of(u)
    return 2.0 * (best - nll_hat), best_th


def first_crossing(
    deviance: Callable[
        [float, Sequence[np.ndarray]], tuple[float, np.ndarray]
    ],
    start: float,
    stop: float,
    crit: float,
    points: int = 200,
) -> tuple[float, list[tuple[float, float]]]:
    """The first value from ``start`` towards ``stop`` where
    ``deviance(v, starts)`` reaches ``crit`` (bisected to 1e-12
    relative), walking a grid of ``points`` with continuation; ``nan`` if
    it does not reach ``crit`` by ``stop``. Also returns the grid's
    ``(value, deviance)``."""
    grid = np.linspace(start, stop, points + 1)[1:]
    seen: list[tuple[float, float]] = []
    prev_v, prev_at = start, None
    for v in grid:
        d, at = deviance(float(v), [] if prev_at is None else [prev_at])
        seen.append((float(v), d))
        if np.isfinite(d) and d >= crit:
            lo, hi, at_lo = prev_v, float(v), prev_at
            for _ in range(80):
                mid = 0.5 * (lo + hi)
                dm, at_m = deviance(mid, [] if at_lo is None else [at_lo])
                if np.isfinite(dm) and dm >= crit:
                    hi = mid
                else:
                    lo, at_lo = mid, at_m
                if abs(hi - lo) <= 1e-12 * max(1.0, abs(hi)):
                    break
            return 0.5 * (lo + hi), seen
        prev_v, prev_at = float(v), at
    return np.nan, seen


def psi_extreme(
    searches: Any,
    psi: Callable[[np.ndarray], float],
    crit: float,
    direction: float,
    starts: Sequence[np.ndarray] = (),
    nll_hat: float | None = None,
) -> tuple[float, np.ndarray, float]:
    """The extreme of ``psi`` (its largest for ``direction`` +1, its least
    for -1) over the likelihood region ``{2 (nll - nll_hat) <= crit}``:
    SLSQP with the region as an inequality constraint, restarted from its
    answer until it stops moving, from the fit and each start; the
    value, the parameters there and their deviance."""
    nll, params, free, coords = _setup(searches)
    if nll_hat is None:
        nll_hat = reference_nll(searches)[1]
    sub = _Coords([coords.limits[j] for j in free])

    def theta_of(u: np.ndarray) -> np.ndarray:
        th = params.copy()
        th[free] = sub.from_u(u)
        return th

    def value(u: np.ndarray) -> float:
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            v = float(psi(theta_of(u)))
        return v if np.isfinite(v) else -direction * _HUGE

    def inside(u: np.ndarray) -> float:
        return crit - 2.0 * (nll(theta_of(u)) - nll_hat)

    best, best_th, best_d = np.nan, params.copy(), np.nan
    for start in [params, *starts]:
        u = sub.to_u(sub.inside(np.asarray(start, dtype=float)[free]))
        if not np.all(np.isfinite(u)):
            continue
        last = np.inf
        for _ in range(20):
            with np.errstate(all="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = minimize(
                    lambda v: -direction * value(v),
                    u,
                    method="SLSQP",
                    constraints=[{"type": "ineq", "fun": inside}],
                    options=SLSQP,
                )
            u = res.x
            if res.fun >= last - 1e-15 * max(1.0, abs(last)):
                break
            last = res.fun
        d = crit - inside(u)
        v = value(u)
        if d <= crit + 1e-9 and (np.isnan(best) or direction * (v - best) > 0):
            best, best_th, best_d = v, theta_of(u), d
    return best, best_th, best_d
