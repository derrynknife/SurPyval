"""The check of a likelihood-ratio bound on a function after its search.

A side's search (``_PsiBoundSearch.solve_side``) returns the most extreme
point of the likelihood region it found. The check asks whether that is
the region's extreme near the point: probes step from the point along the
directions the constraints active there (the deviance at the critical
value, the model's support, the faces of the parameters' box) leave
open, take each step back into the region, and chain the steps that move
the function further out. A probe that ends at a point of the region
where the function is beyond the bound by more than the searches' own
tolerance (``_lr_hair``, the hair ``checks_out`` tests) is a witness that
the bound falls short: the side is unsettled, and its bound warns
(``warn_unsettled``). Nothing the check finds changes the bound it
returns (the maintainer, 19 Dec 2026: no change to what the search
returns; a bound not confirmed warns).

Only a point of the region counts: a probe that cannot take its step back
into the region finds nothing. The function's gradient alone is not
evidence: at an interior stationary point found to an optimiser's
tolerance (an Exponential[offset]'s ``df(13)`` upper bound) it is not 0,
but no point of the region beyond the hair exists. So a bound warns only
where a point that beats it is shown.

The check runs on a copy of the search's state (``_side_state``), so that
the points it evaluates are not taken up by the other side's search, and
the bounds are as they were without it, bit for bit.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as onp
import numpy.typing as npt
from scipy.optimize import nnls

from surpyval._likelihood_ratio.search import (
    _LR_FD_FINE,
    _LR_FD_STEP,
    _LR_SHORT,
    _lr_hair,
    central_gradient,
    central_jacobian,
)
from surpyval.utils.warnings import caller_stacklevel, ignoring_warnings

# How much further out (relative to psi, beyond 1e-6) one probe's step
# must move the function for the probes to chain on from it.
_PROBE_GAIN = 1e-8
# A constraint of the model's support is active where it is within this
# distance of 0 in the search coordinates over their Wald standard errors
# (to first order: its value over the length of its gradient).
_ACTIVE = 1e-4
# The most probe steps chained from the bound's point.
_PROBE_CHAIN = 32
# The relative step lengths a probe tries along each direction.
_PROBE_STEPS = (1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7)


def warn_unsettled(
    where: str,
    alpha_ci: float | None = None,
    bound: str | None = None,
    sides: Any = (),
) -> None:
    """Warn, once at the caller, that a likelihood-ratio bound is the
    most extreme point of the likelihood region its search found, but is
    not confirmed as the region's extreme (#601): its search did not
    converge there, or the check after it (``check.check_side``) found a
    point of the region further out. Names the level and the side where
    the caller gives them, and what to use instead."""
    side = {(-1.0,): "lower", (1.0,): "upper", (-1.0, 1.0): "lower and upper"}
    named = side.get(tuple(sorted({float(s) for s in sides})), bound)
    at = "" if alpha_ci is None else f" at alpha_ci={alpha_ci:g}"
    if named == "two-sided":
        named = "a side of the two-sided bound"
    elif named is not None:
        named = f"{named} side"
    at += "" if named is None else f" ({named})"
    warnings.warn(
        f"The likelihood-ratio bound {where}{at} is the most extreme point "
        "of the likelihood region its search found, but it is not "
        "confirmed as the region's extreme: the search did not converge "
        "there, or a point of the region further out was found beside it, "
        "so it may fall short of the region's extreme. Use "
        "method='bootstrap', or check the method's coverage on this fit "
        "with coverage_check, where the model offers them.",
        RuntimeWarning,
        stacklevel=caller_stacklevel(),
    )


def check_side(
    search: Any,
    direction: float,
    bound: float,
    x: npt.NDArray | None = None,
) -> npt.NDArray | None:
    """A point of the region beyond ``bound`` on ``direction`` (-1 lower,
    1 upper) by more than the searches' hair, found by the probes from
    ``x``, the point the bound was found at; ``None`` where they find
    none (the bound is confirmed to the probes' reach), or where the bound
    is not finite or has no point to start from.

    ``search`` is the side's ``_PsiBoundSearch``. Without ``x`` the point
    is the one the search last settled at, or else a point it knows with
    psi equal to the bound. Any answer can be supplied, with its point,
    to test whether the check sees it fall short."""
    if not onp.isfinite(bound):
        return None
    state = search._side_state()
    try:
        with onp.errstate(all="ignore"), ignoring_warnings():
            x = _point_of(search, bound, x)
            if x is None:
                return None
            return _beyond(search, direction, bound, x)
    except (ArithmeticError, ValueError, onp.linalg.LinAlgError):
        # (a likelihood or function that fails at a probe's point: the
        # probes find nothing there)
        return None
    finally:
        search._restore_side_state(state)


def _point_of(
    search: Any, bound: float, x: npt.NDArray | None
) -> npt.NDArray | None:
    """``x``, or the point the search found ``bound`` at."""
    if x is not None:
        return onp.asarray(x, dtype=float)
    at = search.settled_at
    if at is not None and search.psi_u(at) == bound:
        return onp.asarray(at, dtype=float)
    for psi, u in reversed(search.known):
        if psi == bound:
            return onp.asarray(u, dtype=float)
    return None


def _beyond(
    search: Any, direction: float, bound: float, x: npt.NDArray
) -> npt.NDArray | None:
    """The probes' steps chained from ``x`` while each moves psi further
    out, until one is beyond ``bound`` by more than the hair."""
    hair = _lr_hair(bound)
    at = x
    for _ in range(_PROBE_CHAIN):
        y = _probe(search, direction, at)
        if y is None:
            return None
        if direction * (search.psi_u(y) - bound) > hair:
            return y
        at = y
    return None


def _cone(A: npt.NDArray, g: npt.NDArray) -> npt.NDArray | None:
    """The non-negative weights of the columns of ``A`` that come nearest
    ``g``, or ``None`` where the least squares stops at its cap."""
    try:
        return nnls(A, g)[0]
    except RuntimeError:
        return None


def _dev_gradient(search: Any, u: npt.NDArray) -> npt.NDArray:
    """The gradient of the deviance at ``u``: the model's exact one where
    it gives one; else, on a model with a support, by differences in
    steps that resolve the bend of the likelihood near the support's edge
    (``_resolved_gradient``), else central differences."""
    g = search.nll_grad_u(u)
    if g is not None:
        return 2.0 * onp.asarray(g, dtype=float)
    if search.support is not None:
        return _resolved_gradient(search.dev_u, u, _LR_FD_FINE)
    g = central_gradient(search.dev_u, u, _LR_FD_FINE)
    if not onp.all(onp.isfinite(g)):
        return _resolved_gradient(search.dev_u, u, _LR_FD_FINE)
    return onp.asarray(g, dtype=float)


def _resolved_gradient(f: Any, u: npt.NDArray, rel_step: float) -> npt.NDArray:
    """The gradient of ``f`` at ``u`` by differences in steps of
    ``rel_step``, then a hundredth of the step before, until two agree to
    1e-4, with one-sided differences where the central one is not finite.
    Near the edge of a model's support the likelihood bends so sharply
    that differences in steps of 1e-8 cross the edge or are off by their
    own size (a WeibullAH whose hazard at a failure is 4e-8 from 0)."""
    f0 = None
    previous: npt.NDArray | None = None
    h_rel = rel_step
    grad = onp.full(len(u), onp.nan)
    for _ in range(4):
        grad = onp.asarray(central_gradient(f, u, h_rel), dtype=float)
        for j in onp.flatnonzero(~onp.isfinite(grad)):
            h = h_rel * max(1.0, abs(u[j]))
            if f0 is None:
                f0 = f(onp.asarray(u, dtype=float))
            for sign in (1.0, -1.0):
                moved = onp.array(u, dtype=float)
                moved[j] += sign * h
                slope = (f(moved) - f0) / (sign * h)
                if onp.isfinite(slope):
                    grad[j] = slope
                    break
        if previous is not None and onp.all(onp.isfinite(grad)):
            size = float(onp.linalg.norm(grad))
            if float(onp.linalg.norm(grad - previous)) <= 1e-4 * size:
                return grad
        previous = grad
        h_rel = h_rel / 100.0
    return grad


def _support_rows(
    search: Any, x: npt.NDArray
) -> tuple[npt.NDArray, npt.NDArray, npt.NDArray]:
    """The model's support constraints at ``x``, their Jacobian in the
    search coordinates, and each one's distance from 0 to first order in
    the coordinates over their Wald standard errors."""
    support = search.support

    def edge(u: npt.NDArray) -> npt.NDArray:
        return onp.asarray(support(search.theta_of(u)), dtype=float)

    at = edge(x)
    rows = central_jacobian(edge, x, _LR_FD_FINE)
    scaled = rows
    if search.scale is not None:
        scaled = rows * onp.asarray(search.scale, dtype=float)
    reach = at / onp.sqrt(onp.sum(scaled * scaled, axis=1))
    return at, rows, reach


def _active_normals(search: Any, x: npt.NDArray) -> list | None:
    """The outward normals of the constraints active at ``x``, or
    ``None`` where one is not finite."""
    normals = []
    if search.dev_u(x) >= search.crit - _LR_SHORT:
        normals.append(onp.asarray(_dev_gradient(search, x), dtype=float))
    if search.support is not None:
        _, rows, reach = _support_rows(search, x)
        for i in onp.flatnonzero(~(reach > _ACTIVE)):
            normals.append(-onp.asarray(rows[i], dtype=float))
    for k, (lo, hi) in enumerate(search.box):
        if k >= len(x):
            break
        if lo is not None and x[k] <= lo + 1e-9 * max(1.0, abs(lo)):
            normals.append(-onp.eye(len(x))[k])
        if hi is not None and x[k] >= hi - 1e-9 * max(1.0, abs(hi)):
            normals.append(onp.eye(len(x))[k])
    if normals and not onp.all(onp.isfinite(onp.column_stack(normals))):
        return None
    return normals


def _in_region(search: Any, y: npt.NDArray) -> bool:
    """Whether ``y`` is a point of the region: its deviance at most the
    critical value and, where the model has one, on its support."""
    if not search.dev_u(y) <= search.crit:
        return False
    if search.support is not None:
        edge = onp.asarray(search.support(search.theta_of(y)), dtype=float)
        if not onp.all(edge >= 0):
            return False
    return True


def _restore(search: Any, y: npt.NDArray) -> npt.NDArray | None:
    """``y`` taken back into the region by Gauss-Newton steps on the
    constraints it breaks (the deviance above the critical value, each
    support constraint below 0) together; ``None`` where eight steps do
    not."""
    model, box, support = search.model, search.box, search.support
    y = model._lr_start(onp.asarray(y, dtype=float), box)
    for _ in range(8):
        if _in_region(search, y):
            return y
        rows, values = [], []
        if support is not None:

            def edge(u: npt.NDArray) -> npt.NDArray:
                return onp.asarray(support(search.theta_of(u)), dtype=float)

            at = edge(y)
            broken = onp.flatnonzero(~(at >= 0))
            if broken.size:
                jac = central_jacobian(edge, y, _LR_FD_FINE)
                for k in broken:
                    rows.append(-jac[k])
                    values.append(-at[k] + 1e-12)
        excess = search.dev_u(y) - search.crit
        if not onp.isfinite(excess):
            return None
        if excess > 0:
            rows.append(onp.asarray(_dev_gradient(search, y), dtype=float))
            values.append(excess + 1e-13)
        if not rows:
            return None
        J = onp.vstack(rows)
        if not onp.all(onp.isfinite(J)):
            return None
        move = onp.linalg.lstsq(J, onp.asarray(values), rcond=None)[0]
        y = model._lr_start(y - 1.000001 * move, box)
    return y if _in_region(search, y) else None


def _directions(
    search: Any, direction: float, x: npt.NDArray, normals: list
) -> list[tuple[npt.NDArray, float]]:
    """The probes' steps from ``x``: along the part of psi's gradient the
    active constraints leave open, both ways along each direction they
    leave free, and onto each support constraint near its edge."""
    g = onp.asarray(
        direction * central_gradient(search.psi_u, x, _LR_FD_STEP), float
    )
    if not onp.all(onp.isfinite(g)):
        return []
    found = []
    t = g
    if normals:
        A = onp.column_stack(normals)
        weights = _cone(A, g)
        if weights is not None:
            t = g - A @ weights
        else:
            weights = onp.ones(A.shape[1])
        binding = A[:, weights > 1e-12 * max(float(weights.max()), 1e-300)]
        if binding.shape[1] == 0:
            binding = A
        _, sv, vt = onp.linalg.svd(binding.T)
        rank = int(onp.sum(sv > 1e-10 * max(1.0, float(sv[0]))))
        for v in vt[rank:]:
            lean = 1.0 if float(v @ g) >= 0 else -1.0
            found += [lean * v, -lean * v]
    size = float(onp.sqrt(t @ t))
    if onp.isfinite(size) and size > 0:
        found.insert(0, t / size)
    scale = max(1.0, float(onp.max(onp.abs(x))))
    steps = [(d, s * scale) for d in found for s in _PROBE_STEPS]
    if search.support is not None:
        at, rows, reach = _support_rows(search, x)
        on = search.dev_u(x) >= search.crit - _LR_SHORT
        gd = onp.asarray(_dev_gradient(search, x), dtype=float) if on else None
        lengths = onp.sqrt(onp.sum(rows * rows, axis=1))
        for k in onp.flatnonzero((reach > 0) & (reach <= _ACTIVE)):
            if not (onp.all(onp.isfinite(rows[k])) and lengths[k] > 0):
                continue
            # (the least move that takes constraint k to 0 and keeps the
            # deviance as it is, to first order)
            M = onp.vstack([rows[k]] + ([gd] if gd is not None else []))
            rhs = onp.array([-at[k]] + ([0.0] if gd is not None else []))
            if not onp.all(onp.isfinite(M)):
                continue
            move = onp.linalg.lstsq(M, rhs, rcond=None)[0]
            size = float(onp.sqrt(move @ move))
            if onp.isfinite(size) and size > 0:
                steps += [(move / size, f * size) for f in (1.0, 0.5)]
    return steps


def _probe(
    search: Any, direction: float, x: npt.NDArray
) -> npt.NDArray | None:
    """A point of the region near ``x`` where ``direction * psi`` is
    further out than at ``x`` by more than ``_PROBE_GAIN`` of psi, or
    ``None``."""
    psi0 = search.psi_u(x)
    normals = _active_normals(search, x)
    if normals is None or not onp.isfinite(psi0):
        return None
    gain = _PROBE_GAIN * max(abs(psi0), 1e-6)
    on = search.dev_u(x) >= search.crit - _LR_SHORT
    gd, slope = None, 0.0
    if search.support is None and on:
        gd = onp.asarray(_dev_gradient(search, x), dtype=float)
        slope = float(onp.sqrt(gd @ gd))
        if not (onp.isfinite(slope) and slope > 0):
            return None
    for d, length in _directions(search, direction, x, normals):
        y: npt.NDArray | None
        if gd is not None:
            # (onto the boundary along its normal at x)
            y = search._onto_boundary_along(x + length * d, gd / slope, slope)
        else:
            y = _restore(search, x + length * d)
        if (
            y is not None
            and _in_region(search, y)
            and direction * (search.psi_u(y) - psi0) > gain
        ):
            return y
    return None
