"""The likelihood-ratio bounds of a fitted parametric model.

``LikelihoodRatioMixin`` holds them for
:class:`~surpyval.univariate.parametric.parametric.Parametric`, which
inherits it: the profile likelihood and the parameters' intervals
(``param_cb(method="lr")``), and the bands and summary bounds of the
functions (``cb``, ``quantile_cb`` and ``mean_cb`` with ``method="lr"``).
The searches move each parameter in an unbounded coordinate
(``_LRCoord``), continue along the solved points (``_LRPath``) and walk
out to the critical value (``_lr_walk``); see #421, #519, #535 and #587.
"""

from __future__ import annotations

import functools
import warnings
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import autograd.numpy as np
import numpy as onp
import numpy.typing as npt
from autograd import grad
from scipy.optimize import (
    brentq,
    minimize,
    minimize_scalar,
)
from scipy.special import expit
from scipy.special import ndtri as z

from surpyval.utils.validation import BOUNDS, CB_ON, check_option
from surpyval.utils.warnings import caller_stacklevel, ignoring_warnings

if TYPE_CHECKING:
    from surpyval.utils.surpyval_data import SurpyvalData

# The likelihood-ratio searches (#421) move each parameter in a coordinate
# that is unbounded over its space (see ``_LRCoord``). These are the
# coordinates' ends: past them a parameter is no longer a double distinct
# from the edge of its space.
_LN_MAX = float(np.log(np.finfo(float).max))  # 709.78: exp overflows
_LN_TINY = float(np.log(np.finfo(float).tiny))  # -708.40: exp underflows
_FLOAT_MAX = float(np.finfo(float).max)
# The profile deviance is solved to about 1e-8 (the searches' tolerances);
# this is the slack the likelihood-ratio walk allows it (``_lr_walk``).
_LR_NOISE = 1e-6
# The largest factor by which the profile deviance's rise from one step of
# the likelihood-ratio walk to the next may shrink for a walk that has run
# into noise to read it as having converged to a limit (``_lr_walk``).
_LR_CONVERGING = 0.5
# The relative distance either side of a likelihood-ratio walk's root at
# which its deviance is solved again, and how far from the critical value
# (beyond its slope) it may be there for the root to count as resolved
# (``_lr_walk``).
_LR_HAIR = 1e-6
_LR_RESOLVED = 1e-3
# The scale of the deviance constraint in the scaled search for a
# function's extreme (``_PsiBoundSearch.extreme``): SLSQP holds it to its
# ftol of 1e-10, which is 1e-8 of deviance.
_LR_DEV_SCALE = 1e-2
# A deviance that is not finite, or no search reaching the target at all,
# is a failure; a target beyond a data-derived edge (the Uniform's) is not
# reachable, and reads as this deviance, above any critical value.
_LR_UNREACHABLE = 1e6
# The most likelihoods a model keeps for its likelihood-ratio searches
# (``_lr_raw_neg_ll``; a 50-point Weibull band asks for 16,000).
_LR_MEMO_SIZE = 100_000
# How many times a search that stops short of converging is continued
# (``_PsiBoundSearch.extreme_far``), and the relative steps of its
# central differences: ``_LR_FD_FINE`` where a continued search stalls.
_LR_CONTINUE = 10
_LR_FD_STEP = 1e-6
_LR_FD_FINE = 1e-8
# A continued search that moves psi out by less than this (relative to
# psi beyond 1) has stalled: a tenth of the hair ``checks_out`` tests.
_LR_GAIN = 1e-7


def _lr_hair(psi: float) -> float:
    """How far beyond an answer ``psi`` the extremality check looks
    (``_PsiBoundSearch.checks_out``): 1e-6 of it, beyond 1."""
    return 1e-6 * max(1.0, abs(psi))


def warn_unsettled(where: str) -> None:
    """Warn, once at the caller, that a likelihood-ratio bound is the
    most extreme point of the likelihood region its search found, but
    the search did not converge there (#601)."""
    warnings.warn(
        f"The likelihood-ratio bound {where} is the most extreme point of "
        "the likelihood region its search found, but the search did not "
        "converge there (the region runs out along a long, flat valley), "
        "so it may fall a little short of the region's extreme.",
        RuntimeWarning,
        stacklevel=caller_stacklevel(),
    )


class _LRCoord:
    """The coordinate a likelihood-ratio search moves one parameter in.

    Unbounded over the parameter's declared space ``(lo, hi)``: the log of
    its distance from a one-sided bound, the logit of its position within
    a finite interval, or the parameter itself when it has no bound -- as
    the fitter searches it, but a plain log throughout, which is the same
    at every scale. ``ends`` are the coordinate's values beyond which the
    parameter is no longer a double distinct from the edge of its space.
    """

    def __init__(self, lo: Any, hi: Any) -> None:
        self.lo = -np.inf if lo is None else float(lo)
        self.hi = np.inf if hi is None else float(hi)
        eps = np.finfo(float).eps

        def floor(edge: float) -> float:
            # The log of the smallest distance from ``edge`` that is still
            # a distinct double.
            return float(np.log(max(np.finfo(float).tiny, eps * abs(edge))))

        if np.isfinite(self.lo) and np.isfinite(self.hi):
            self.kind = "logit"
            log_width = float(np.log(self.hi - self.lo))
            # expit rounds to 1 above -log(eps): 36.04 at most.
            self.ends = (
                floor(self.lo) - log_width,
                min(-float(np.log(eps)), log_width - floor(self.hi)),
            )
        elif np.isfinite(self.lo):
            self.kind = "log"
            self.ends = (floor(self.lo), _LN_MAX)
        elif np.isfinite(self.hi):
            self.kind = "neglog"
            self.ends = (-_LN_MAX, -floor(self.hi))
        else:
            self.kind = "identity"
            self.ends = (-_FLOAT_MAX, _FLOAT_MAX)

    def to_u(self, theta: float) -> float:
        with np.errstate(all="ignore"):
            if self.kind == "log":
                return float(np.log(theta - self.lo))
            if self.kind == "neglog":
                return float(-np.log(self.hi - theta))
            if self.kind == "logit":
                return float(np.log(theta - self.lo) - np.log(self.hi - theta))
        return float(theta)

    def from_u(self, u: float) -> float:
        # Plain numpy where the exponential cannot overflow: the searches
        # map every point they evaluate, and autograd's wrapper and the
        # error state took longer than the exponential (#519).
        if self.kind == "log" and u < _LN_MAX:
            return float(self.lo + onp.exp(u))
        if self.kind == "neglog" and -u < _LN_MAX:
            return float(self.hi - onp.exp(-u))
        with np.errstate(all="ignore"):
            if self.kind == "log":
                return float(self.lo + np.exp(u))
            if self.kind == "neglog":
                return float(self.hi - np.exp(-u))
            if self.kind == "logit":
                return float(self.lo + (self.hi - self.lo) * expit(u))
        return float(u)

    def slope(self, theta: float) -> float:
        """d theta / d u at ``theta``."""
        if self.kind == "log":
            return float(theta - self.lo)
        if self.kind == "neglog":
            return float(self.hi - theta)
        if self.kind == "logit":
            return float(
                (theta - self.lo) * (self.hi - theta) / (self.hi - self.lo)
            )
        return 1.0

    def edge(self, direction: float) -> float:
        """The edge of the space the parameter goes to in ``direction``."""
        return self.hi if direction > 0 else self.lo


class _LRPath:
    """The points a profile search has solved, for continuation.

    A profile point is started from the solved point nearest to it and
    from the straight line through the two nearest, as well as from the
    estimate: the minimising nuisance parameters move along a curved
    valley (a NegativeBinomial ``p`` of ``1 - lambda / r`` as ``r`` grows;
    an ExpoWeibull ``alpha`` of 1e-28 at a ``beta`` of 0.05), which a
    search started from the estimate each time does not follow.
    """

    def __init__(self) -> None:
        self.w: list[float] = []
        self.u: list[npt.NDArray] = []
        # The minimum at each point (a negative log-likelihood).
        self.f: list[float] = []

    def add(self, w: float, u: npt.NDArray, f: float = np.nan) -> None:
        if np.isfinite(w) and np.all(np.isfinite(u)):
            self.w.append(float(w))
            self.u.append(np.array(u, dtype=float))
            self.f.append(float(f))

    def starts(self, w: float) -> list[npt.NDArray]:
        if not self.w:
            return []
        order = np.argsort(np.abs(np.asarray(self.w) - w))
        near = self.u[order[0]]
        out = [near]
        if len(order) > 1:
            w0, w1 = self.w[order[0]], self.w[order[1]]
            if w0 != w1:
                slope = (near - self.u[order[1]]) / (w0 - w1)
                out.append(near + slope * (w - w0))
        return out


def _lr_converged(ws: list[float], ds: list[float], crit: float) -> bool:
    """Whether four successive points of a likelihood-ratio walk (before
    the noise it ran into) rise by less and less, each step's rise at
    most ``_LR_CONVERGING`` of the one before as the steps grow by 1.6,
    with the rest of the rise (at most the geometric series of the steps
    to come) short of ``crit``: a profile converging to a limit below it
    (``_lr_walk``'s *Resolution*)."""
    for i in range(3, len(ds)):
        with np.errstate(all="ignore"):
            h = np.abs(np.diff(ws[i - 3 : i + 1]))
            rise = np.diff(ds[i - 3 : i + 1])
            if not (rise > 0).all():
                continue
            rate = rise / h
            q = 1.6 * float(np.max(rate[1:] / rate[:-1]))
        if q <= _LR_CONVERGING and (
            ds[i] + rise[-1] * q / (1.0 - q) + _LR_NOISE < crit
        ):
            return True
    return False


def _lr_in_noise(
    ws: list[float], ds: list[float], crit: float, end: float, back: float
) -> tuple[str, float]:
    """A walk that has run into noise: ``("edge", end)`` where its points
    before it show the profile converging below ``crit``
    (``_lr_converged``), else ``("unresolved", back)``."""
    if _lr_converged(ws, ds, crit):
        return "edge", float(end)
    return "unresolved", float(back)


def _lr_steady(
    g: Callable[[float], float], v: float, at: float, slope: float
) -> bool:
    """Whether ``g`` a hair either side of ``v`` (``_LR_HAIR``) is within
    ``_LR_RESOLVED`` of its value ``at`` there, beyond what ``slope``
    moves it, as a profile deviance the searches can solve is. Where they
    cannot (a flat profile far out, where the likelihood's valley is too
    narrow for them) the deviance at neighbouring points differs by far
    more (``_lr_walk``'s *Resolution*)."""
    hair = _LR_HAIR * max(1.0, abs(v))
    tol = _LR_RESOLVED + 10.0 * slope * hair
    return all(abs(g(v + s * hair) - at) <= tol for s in (-1.0, 1.0))


def _lr_levels_off(
    ws: list[float], ds: list[float], end: float, crit: float
) -> bool:
    """``_lr_walk``'s *levelling off*: over the last three steps the
    deviance ``ds`` (at ``ws``) has risen ever more slowly per unit of the
    coordinate, and a straight line at the latest of those rates stays
    below ``crit`` all the way to ``end``."""
    if len(ds) < 4:
        return False
    with np.errstate(all="ignore"):
        h = np.abs(np.diff(ws[-4:]))
        rate = np.maximum(np.diff(ds[-4:]), 0.0) / h
        slowing = np.all(rate[1:] <= rate[:-1] + _LR_NOISE / h[1:])
        reach = ds[-1] + rate[-1] * abs(end - ws[-1]) + _LR_NOISE
    return bool(slowing and reach < crit)


def _lr_plateau(
    ws: list[float], ds: list[float], step: float, end: float, crit: float
) -> bool:
    """Whether a walk's deviance ``ds`` (at ``ws``) is on a plateau below
    ``crit``: risen by at most ``_LR_NOISE`` in each of its last three
    steps, and rising by as much in each step still left to ``end`` (each
    1.6 times the one before, ``step`` the next one's length) would leave
    it below ``crit`` (``_lr_walk``'s ``per_step``)."""
    with np.errstate(all="ignore"):
        rise = np.diff(ds[-4:])
        left = np.ceil(np.log1p(0.6 * abs(end - ws[-1]) / step) / np.log(1.6))
        reach = ds[-1] + max(rise[-1], 0.0) * left + _LR_NOISE
    return bool(np.all(rise <= _LR_NOISE) and reach < crit)


def _lr_walk(
    deviance: Callable[[float], float],
    w_hat: float,
    step: float,
    direction: float,
    crit: float,
    end: float,
    stop: float | None = None,
    d_hat: float = 0.0,
    per_step: bool = False,
    max_steps: int = 80,
    bracket: bool = False,
) -> tuple[str, float]:
    """Walk out from ``w_hat`` to where ``deviance`` first reaches ``crit``.

    Steps of ``step``, growing by 1.6 each time, bracket the crossing; the
    bracket is walked again in eight equal steps (a long step can lose the
    valley the profile's minimum follows, and overstate the deviance: an
    ExpoWeibull ``mu`` bound of 1e-3 where the deviance falls to 0.3 at
    1e-4), and ``brentq`` solves the first of them to reach ``crit``.
    Returns ``("root", w)``; ``("stop", stop)`` when the walk reaches
    ``stop`` (a data-derived limit, beyond which the likelihood is 0)
    below ``crit``; ``("edge", end)`` when the deviance stays below
    ``crit`` to ``end`` (the end of the coordinate) or levels off below
    it; and ``("fail", nan)`` where the deviance is not finite, or the
    walk runs out of steps. ``d_hat`` is the deviance at ``w_hat``: 0 at
    the estimate. ``("unresolved", w)`` is a crossing or a levelling off
    in noise (see *Resolution*), ``w`` the farthest point walked before
    it.

    *Levelling off.* The deviance of a parameter that tends to a limiting
    model at the edge of its space (a NegativeBinomial ``r`` to infinity,
    the shifted Poisson) converges to that model's deviance. Where that is
    below ``crit`` no value of the parameter out to the edge is excluded,
    and the bound is the edge. The walk says so once, over its last three
    steps, the deviance has risen ever more slowly -- each rise per unit
    of ``w`` (a fall counting as no rise) no more than the one before, to
    within ``_LR_NOISE`` -- and a straight line from the latest point, at
    the latest of those slopes, stays below ``crit`` all the way to
    ``end``. A deviance rising ever more slowly lies below that line, so
    it cannot reach ``crit`` before the end of the representable range.
    A deviance rising at a steady or growing rate (a quadratic one, the
    usual case) fails the first test, and one rising at a slowing rate
    that would still reach ``crit`` before ``end`` fails the second: an
    ExpoWeibull ``alpha`` whose deviance rises by 0.024 per unit of
    ``log(alpha)`` at ``alpha`` = 7e-11 goes on to cross 3.84 at 5e-28,
    and the walk finds it there. The one profile the test misreads is one
    that falls for three steps and later climbs back above ``crit`` (a
    second, lower mode of the likelihood further out); the bound is then
    the edge, wider than it need be, never narrower.

    With ``per_step`` the deviance also levels off on a plateau: where it
    has risen by at most ``_LR_NOISE`` in each of the last three steps
    (each 1.6 times the one before), and rising by that much in each of
    the steps still left to ``end`` would leave it below ``crit``. A
    profile whose likelihood tends to that of a limiting model (a joint
    frailty model's ``alpha``, its deviance level at 2.96 to 1e-10 from
    ``alpha`` = 20 out to 1e10 either way) passes; one that is still
    rising, however slowly, is walked on (that model's terminal shape,
    whose deviance rises by 0.01 to 0.05 a step to 5.10 at 15, then
    turns up through 6.63 at 21.2). The walk stops after ``max_steps``
    steps (``"fail"``). With ``bracket`` it returns ``("bracket", w)`` at
    the first step ``w`` whose deviance reaches ``crit``, without solving
    for the crossing.

    *Resolution.* A root is checked: the deviance a hair either side of
    it (``_LR_HAIR``) must be within ``_LR_RESOLVED`` of ``crit``, beyond
    what its slope over the bracket moves it; and the last points of a
    walk read as levelling off must be as steady. Far out along a flat
    profile the searches can no longer solve the deviance (the
    likelihood's valley grows too narrow for them: a Gamma with an offset,
    whose deviance tends to the Normal's as ``alpha`` grows, at an
    ``alpha`` of 1e11 and an offset of -1e6), and returned values a few
    tenths apart at points 1e-9 apart; the crossing found there was noise,
    wherever the platform's last bits put it (an 80% bound of 2e11, 7e11,
    1.6e12 or infinity). Such a walk is read once more from the points
    before the noise: where four successive points rise by less and less,
    each step's rise at most ``_LR_CONVERGING`` (0.5) of the one before
    (the steps growing by 1.6), and the rise still to come (at most the
    geometric series of the steps to come) leaves the deviance below
    ``crit``, the profile has converged to a limit below it, and the bound
    is the edge. A deviance converging as a power of the parameter passes;
    one rising as ``log(w)``, without a limit, has rises that shrink by a
    factor near 1 and does not. Otherwise the walk returns
    ``"unresolved"``, and the bound is reported as not found.
    """
    ws, ds = [w_hat], [d_hat]
    # brentq starts from the bracket's ends, which the walk has solved.
    solved: dict[float, float] = {float(w_hat): float(d_hat)}

    def dev_at(v: float) -> float:
        v = float(v)
        if v not in solved:
            solved[v] = deviance(v)
        return solved[v]

    def f(v: float) -> float:
        d = dev_at(v)
        return (_LR_UNREACHABLE if d == np.inf else d) - crit

    def levels_off() -> bool:
        return _lr_levels_off(ws, ds, end, crit) or (
            per_step and len(ds) >= 4 and _lr_plateau(ws, ds, step, end, crit)
        )

    def edge_or_unresolved() -> tuple[str, float]:
        # Levelling off is read from the last points: they must be ones
        # the searches solved, not noise that happens to level off.
        slope = abs(ds[-1] - ds[-2]) / abs(ws[-1] - ws[-2])
        if _lr_steady(dev_at, ws[-1], ds[-1], slope):
            return "edge", float(end)
        return _lr_in_noise(ws, ds, crit, end, ws[-2])

    for _ in range(max_steps):
        w = ws[-1] + direction * step
        step *= 1.6
        at_stop = stop is not None and direction * (w - stop) >= 0
        at_end = direction * (w - end) >= 0
        if stop is not None and at_stop and direction * (stop - end) <= 0:
            # The data's limit comes before the end of the coordinate.
            w, at_end = float(stop), False
        elif at_end:
            w, at_stop = float(end), False
        dev = dev_at(w)
        if dev >= crit and bracket:
            return "bracket", float(w)
        if dev >= crit:
            # Walk the bracket again, in eight steps from its near end.
            for v in np.linspace(ws[-1], w, 9)[1:]:
                dev = dev_at(v)
                if dev >= crit:
                    if f(ws[-1]) >= 0:
                        # A start on the boundary (``d_hat`` at crit).
                        return "root", float(ws[-1])
                    a, b = sorted((ws[-1], v))
                    try:
                        root = brentq(f, a, b, xtol=1e-9, rtol=1e-9)
                    except ValueError:
                        return "fail", np.nan
                    # (f is the deviance less crit: 0 at the root)
                    slope = abs(f(b) - f(a)) / (b - a)
                    if not _lr_steady(f, float(root), 0.0, slope):
                        return _lr_in_noise(ws, ds, crit, end, ws[-1])
                    return "root", float(root)
                if not np.isfinite(dev):
                    return "fail", np.nan
                if v != w:
                    ws.append(float(v))
                    ds.append(dev)
                    if levels_off():
                        return edge_or_unresolved()
            # The far end, solved again from the steps before it, is
            # below crit after all: the walk goes on from it.
        if not np.isfinite(dev):
            return "fail", np.nan
        if at_stop:
            return "stop", float(w)
        if at_end:
            return "edge", float(end)
        ws.append(w)
        ds.append(dev)
        if levels_off():
            return edge_or_unresolved()
    return "fail", np.nan


# The profile walk and its path, as the regression models'
# ``LikelihoodRegion`` uses them (``param_sides``).
LRPath = _LRPath
lr_walk = _lr_walk


def central_gradient(
    f: Callable[..., Any], u: npt.NDArray, rel_step: float = 1e-6
) -> npt.NDArray:
    """Central-difference gradient of ``f`` at ``u``, in steps of
    ``rel_step`` (relative to each coordinate beyond 1)."""
    grad = np.empty(len(u))
    for j in range(len(u)):
        h = rel_step * max(1.0, abs(u[j]))
        up, down = np.array(u, dtype=float), np.array(u, dtype=float)
        up[j] += h
        down[j] -= h
        grad[j] = (f(up) - f(down)) / (2 * h)
    return grad


def central_jacobian(
    f: Callable[..., Any], u: npt.NDArray, rel_step: float = 1e-6
) -> npt.NDArray:
    """Central-difference Jacobian of the vector function ``f`` at ``u``
    (one row per entry of ``f``), in steps as ``central_gradient``'s."""
    cols = []
    for j in range(len(u)):
        h = rel_step * max(1.0, abs(u[j]))
        up, down = np.array(u, dtype=float), np.array(u, dtype=float)
        up[j] += h
        down[j] -= h
        cols.append((np.asarray(f(up)) - np.asarray(f(down))) / (2 * h))
    return np.column_stack(cols)


def _lr_gradient_in(
    model: Any,
    theta: npt.NDArray,
    free: list[int],
    coords: list[_LRCoord],
) -> npt.NDArray | None:
    """The model's exact gradient of the negative log-likelihood at
    ``theta`` (``_lr_neg_ll_gradient``) in the search coordinates
    ``coords`` of the parameters ``free``; ``None`` where it gives none,
    or where it is not finite."""
    g = model._lr_neg_ll_gradient(theta)
    if g is None:
        return None
    slopes = np.array([c.slope(theta[j]) for c, j in zip(coords, free)])
    out = np.asarray(g, dtype=float)[free] * slopes
    return out if np.all(np.isfinite(out)) else None


def _wald_sd(model: Any, coords: list[_LRCoord], free: list[int]) -> Any:
    """The Wald standard errors of the core parameters ``free`` in their
    search coordinates, or ``None`` without a usable covariance.

    The searches run in the coordinates divided by these: SLSQP and
    L-BFGS-B start from the identity as the likelihood's curvature, which
    is near its curvature there, where in the raw coordinates it can be
    out by the sample size (a Weibull's ``log alpha`` on 1000 units: 4,000
    against 1). A constrained search that took 40 to 90 evaluations from
    a point beside its answer takes 5.
    """
    hess_inv = getattr(model, "hess_inv", None)
    if hess_inv is None or np.ndim(hess_inv) != 2:
        return None
    theta = np.asarray(model.params, dtype=float)
    slopes = np.array([coords[j].slope(theta[j]) for j in free], dtype=float)
    with np.errstate(all="ignore"):
        sd = np.sqrt(np.diag(np.asarray(hess_inv, dtype=float))[free])
        sd = sd / np.abs(slopes)
    adjust = getattr(model.dist, "_lr_search_sd", None)
    if adjust is not None:
        # A family whose Wald standard error is no scale for a search at
        # the estimate (the GeneralizedF's log P at its generalised gamma
        # edge, where it is in the thousands) says what to use instead.
        sd = adjust(theta, free, sd)
    if not (np.all(np.isfinite(sd)) and np.all(sd > 0)):
        return None
    return sd


# The most times ``_lr_follow_valley`` takes the likelihood's curvature
# again and searches in its whitened coordinates, and the least fall in
# the negative log-likelihood (1e-10, 2e-10 of deviance) it counts as
# having moved further down the valley.
_LR_VALLEY_ROUNDS = 12
_LR_VALLEY_GAIN = 1e-10


def _lr_follow_valley(
    obj: Callable[[npt.NDArray], float],
    best: float,
    best_u: npt.NDArray,
    box: list[tuple[Any, Any]] | None,
) -> tuple[float, npt.NDArray, bool]:
    """Follow a profile minimum down a narrow, slanting valley.

    The searches of ``_profile_neg_ll`` move the nuisance parameters in
    their coordinates scaled by the Wald standard errors at the fit. Far
    out along a profile whose model tends to a limiting one (a Gamma with
    an offset as the offset goes to minus infinity, which tends to the
    Normal), the nuisance parameters' minimum lies along a valley that
    slants across those coordinates and is only about ``1 / (x - offset)``
    wide: L-BFGS-B stops on its wall, and the deviance it reports is far
    too high (93 at an offset of -1e6 where it is 0.85), which made a
    flat profile look as though it crossed the critical value.

    So, from the search's best point ``best_u`` (its minimum ``best``),
    the curvature of ``obj`` is taken there (``numdifftools``) and the
    search is run again in the coordinates it whitens (along its
    eigenvectors, each divided by the square root of its eigenvalue's
    size), in which the valley is round; and again from where that ends,
    until a search falls by less than ``_LR_VALLEY_GAIN``. Returns the
    minimum, its point, and whether it is settled: a whitened search from
    it falls no further. A point the first whitened search cannot move
    (or whose curvature cannot be taken: near an offset's corner, where
    the likelihood above the fit's maximum is refused) is the search's
    own, as before; one that moved and goes on moving after
    ``_LR_VALLEY_ROUNDS`` rounds, or whose curvature is lost on the way,
    is not settled. A point on a box limit is returned as it is: the
    whitened search has no box.
    """
    from numdifftools import Hessian  # type: ignore

    u = onp.asarray(best_u, dtype=float)
    if box is not None:
        for k, (lo, hi) in enumerate(box):
            if (lo is not None and u[k] <= lo) or (
                hi is not None and u[k] >= hi
            ):
                return best, u, True

    def inside(v: npt.NDArray) -> float:
        if box is not None:
            for k, (lo, hi) in enumerate(box):
                if (lo is not None and v[k] < lo) or (
                    hi is not None and v[k] > hi
                ):
                    return np.inf
        return obj(v)

    # (numdifftools warns of the all-nan slices of a refused likelihood)
    with np.errstate(all="ignore"), ignoring_warnings():
        for k in range(_LR_VALLEY_ROUNDS):
            try:
                hess = onp.asarray(Hessian(inside)(u), dtype=float)
                lam, vec = onp.linalg.eigh(hess)
            except (onp.linalg.LinAlgError, ValueError, ArithmeticError):
                return best, u, k == 0
            if not (onp.all(onp.isfinite(lam)) and onp.all(lam != 0)):
                return best, u, k == 0
            rot = vec / onp.sqrt(onp.abs(lam))
            origin = u
            res = minimize(
                lambda zz: inside(origin + rot @ zz),
                onp.zeros(len(u)),
                method="L-BFGS-B",
                jac="3-point",
                options={"ftol": 1e-15, "gtol": 1e-10, "maxiter": 1000},
            )
            if not (
                onp.isfinite(res.fun) and res.fun < best - _LR_VALLEY_GAIN
            ):
                return best, u, True
            best, u = float(res.fun), origin + rot @ res.x
    return best, u, False


def _scaled_bounds(
    bounds: list[tuple[Any, Any]] | None,
    origin: npt.NDArray,
    scale: npt.NDArray,
) -> list[tuple[Any, Any]] | None:
    """``bounds`` on ``u`` as bounds on ``z``, ``u = origin + scale z``."""
    if bounds is None:
        return None
    return [
        (
            None if lo is None else (lo - origin[k]) / scale[k],
            None if hi is None else (hi - origin[k]) / scale[k],
        )
        for k, (lo, hi) in enumerate(bounds)
    ]


def _unguarded(dist: Any, name: str) -> Callable[..., Any]:
    """The distribution's function ``name`` without the wrappers of
    ``parametric_fitter`` (``_array_inputs`` and ``_support_guarded``),
    unbound: called as ``f(dist, x, *params)``."""
    fn = getattr(type(dist), name)
    while hasattr(fn, "__wrapped__"):
        fn = fn.__wrapped__
    return fn


def _lean_neg_ll(dist: Any, lean: tuple, theta: npt.NDArray) -> float:
    """The negative log-likelihood of ``Parametric._lr_lean_data``'s data
    ``lean`` at core parameters ``theta``: the terms of
    ``ParametricFitter._log_likelihood`` for a distribution without an
    offset, zero inflation or a limited failure population, as they
    compute them (a term with no data is exactly 0 there and is left
    out), but without the guards, which these data pass."""
    return float(-_lean_log_likelihood(dist, lean, theta))


def _lean_log_likelihood(dist: Any, lean: tuple, theta: Any) -> Any:
    """The log-likelihood of ``_lean_neg_ll``, in a form autograd can
    follow (``_lean_ll_gradient``)."""
    observed, right, left, interval, truncated, extra = lean
    params = tuple(theta)
    ll: Any = 0
    if observed is not None:
        x, n = observed
        ll = (n * _unguarded(dist, "log_df")(dist, x, *params)).sum()
    if right is not None:
        x, n = right
        ll = ll + np.sum(n * _unguarded(dist, "log_sf")(dist, x, *params))
    if left is not None:
        x, n = left
        ll = ll + np.sum(n * _unguarded(dist, "log_ff")(dist, x, *params))
    if interval is not None or truncated is not None:
        fns = tuple(
            functools.partial(_unguarded(dist, name), dist)
            for name in ("ff", "log_sf", "log_ff")
        )
    if interval is not None:
        windows, n = interval
        ll = ll + dist._window_log_likelihood(windows, n, params, extra, fns)
    if truncated is not None:
        windows, n = truncated
        ll = ll - dist._window_log_likelihood(windows, n, params, extra, fns)
    return ll


#: The gradient of ``_lean_log_likelihood`` in ``theta`` (autograd's).
_lean_ll_gradient = grad(_lean_log_likelihood, 2)


class _PsiBoundSearch:
    """The search for the likelihood-ratio bounds on one function of the
    free core parameters, ``psi_of(theta)``, for
    ``LikelihoodRatioMixin._cb_lr_psi_bounds``.

    A bound is the extreme of psi over the likelihood region
    ``{deviance <= crit}``, searched in ``box`` in the search coordinates
    ``u`` of the free parameters (see ``_LRCoord``). Each side is tried
    in turn, cheapest first, until an answer checks out:

    1. ``from_trace``: from the traced point of a two-parameter region
       where psi is most extreme (``_lr_trace``), or from where the
       neighbouring time's bound was found (``hints``);
    2. ``ladder`` then ``direct`` from the estimate and the walks' tips:
       the extreme sought directly (SLSQP), checked against every point
       of the region known;
    3. ``direct`` again from the known points beyond the answer;
    4. ``walk_profile``: the profile of psi walked out to ``crit``.

    The points of the region found on the way are shared by the steps:
    ``known`` (with their psi), ``reached`` (where each direct search
    ended, inside the region or not) and ``walks`` (the parameters' walks'
    points inside the region).
    """

    def __init__(
        self,
        model: Any,
        psi_of: Callable[[npt.NDArray], float],
        free: list[int],
        crit: float,
        ends: tuple[float, float],
        box: list[tuple[Any, Any]],
    ) -> None:
        self.model = model
        self.psi_of = psi_of
        self.free = free
        self.crit = crit
        self.ends = ends
        self.box = box
        self.theta_hat = np.array(model.params, dtype=float)
        self.nll_hat = model._lr_reference_nll()
        self.coords, _ = model._lr_coords()
        self.free_coords = [self.coords[j] for j in free]
        self.bounds = box if any(b != (None, None) for b in box) else None
        self.u_hat = np.array(
            [self.coords[j].to_u(self.theta_hat[j]) for j in free]
        )
        self.psi_hat = np.nan
        self.u_start: npt.NDArray | None = None
        self.step = np.nan
        # The Cholesky factor of the Wald covariance in the search
        # coordinates: the level ladder also searches in the coordinates
        # it whitens (``ladder``).
        self.chol: npt.NDArray | None = None
        self.known: list[tuple[float, npt.NDArray]] = []
        self.reached: list[tuple[float, npt.NDArray]] = []
        self.walks: list[list[tuple[float, npt.NDArray]]] = []
        # The parameters' walks' points, one list per parameter and side.
        self.seeds: list[list[npt.NDArray]] = []
        self.traced: list[tuple[float, npt.NDArray]] | None = None
        # The points the level ladders found (``ladder``).
        self.ladder_ids: set[int] = set()
        # psi at each point asked for (``psi_u``).
        self.psi_kept: dict[bytes, float] = {}
        # The searches' scale (``_wald_sd``): ``solve`` and the search
        # from the trace run in z, u = u_hat + scale z.
        self.scale = _wald_sd(model, self.coords, free)
        # Where each side's bound was found at the neighbouring time of a
        # band (``from_trace``), and where it is found here.
        self.hints: dict[float, npt.NDArray] = {}
        self.answers: dict[float, npt.NDArray] = {}
        self.last_status = 0
        # A point of the region beyond the answer ``checks_out`` found.
        self.beyond: npt.NDArray | None = None
        # Whether the last ``extreme_far`` converged; the answers whose
        # search did not; and the sides whose bound is such an answer.
        self.converged = True
        self.fd_step = _LR_FD_STEP
        self.unsettled: set[float] = set()
        self.unsettled_sides: set[float] = set()
        # The most extreme answer that has checked out on each side
        # (``checks_out``)
        self.checked: dict[float, float] = {}
        # Where the likelihood itself has a limit inside the parameters'
        # box -- an additive hazards model's support (#828) -- a vector
        # function of theta that is >= 0 there; the region is cut off
        # where it is not (#837).
        support = getattr(model, "_lr_support", None)
        self.support: Callable[[npt.NDArray], npt.NDArray] | None = (
            support() if support is not None else None
        )

    def support_constraints(
        self, to_u: Callable[[npt.NDArray], npt.NDArray]
    ) -> list[dict]:
        """``support`` as SLSQP's inequality constraints in the
        coordinates ``z`` of a search (``u = to_u(z)``), or none.

        Without them a search stepped from inside the support to where the
        likelihood is not defined (an infinite deviance) and stopped where
        it happened to, so a 99% bound came out inside a 95% one (#837);
        held to them, it ends on the edge of the support where the region
        reaches it."""
        support = self.support
        if support is None:
            return []

        def fun(z: npt.NDArray) -> npt.NDArray:
            with np.errstate(all="ignore"):
                v = np.asarray(support(self.theta_of(to_u(z))), dtype=float)
            return np.where(np.isfinite(v), v, -1.0)

        return [
            {
                "type": "ineq",
                "fun": fun,
                "jac": lambda z: central_jacobian(fun, z, self.fd_step),
            }
        ]

    # -- the functions of the search coordinates --------------------------
    def theta_of(self, u: npt.NDArray) -> npt.NDArray:
        theta = self.theta_hat.copy()
        theta[self.free] = [c.from_u(v) for c, v in zip(self.free_coords, u)]
        return theta

    def nll_of(self, u: npt.NDArray) -> float:
        nll = self.model._lr_neg_ll(self.theta_of(u))
        return nll if np.isfinite(nll) else np.inf

    def psi_u(self, u: npt.NDArray) -> float:
        if not onp.isfinite(u).all():
            return np.nan
        # Kept by the point's bytes, as the likelihood is: SLSQP asks
        # for the constraint again where it has just evaluated it.
        key = np.asarray(u, dtype=float).tobytes()
        if key not in self.psi_kept:
            # Held to the ends of its scale where the function reaches
            # the edge of its range (a density that underflows to 0), so
            # that a search can still step there.
            # (``min`` and ``max``, as ``np.clip``, keep a nan)
            low, high = self.ends
            psi = float(self.psi_of(self.theta_of(u)))
            self.psi_kept[key] = min(max(psi, low), high)
        return self.psi_kept[key]

    def dev_u(self, u: npt.NDArray) -> float:
        return 2.0 * (self.nll_of(u) - self.nll_hat)

    def nll_grad_u(self, u: npt.NDArray) -> npt.NDArray | None:
        """The gradient of ``nll_of`` at ``u`` from the model's exact
        gradient (``_lr_neg_ll_gradient``); ``None`` where the model gives
        none, or where the likelihood or its gradient is not finite
        there."""
        if not self.model._lr_gives_gradient():
            return None
        if not np.isfinite(self.nll_of(u)):
            return None
        return _lr_gradient_in(
            self.model, self.theta_of(u), self.free, self.free_coords
        )

    def dev_gradient(
        self, u: npt.NDArray, h: float = _LR_FD_FINE
    ) -> npt.NDArray:
        """The gradient of ``dev_u`` at ``u``: the model's exact one
        (``nll_grad_u``) where it gives one, else central differences in
        steps of ``h``."""
        g = self.nll_grad_u(u)
        if g is None:
            return central_gradient(self.dev_u, u, h)
        return 2.0 * g

    def dev_grad_u(self, u: npt.NDArray) -> npt.NDArray | None:
        """The gradient of ``dev_u`` at ``u``, autograd's through the
        lean likelihood (``_lean_ll_gradient``); ``None`` without one, or
        where it is not finite."""
        lean = self.model._lr_lean_data()
        if lean is None:
            return None
        theta = self.theta_of(u)
        try:
            with np.errstate(all="ignore"):
                g = np.asarray(
                    _lean_ll_gradient(self.model.dist, lean, theta),
                    dtype=float,
                )
        except (ValueError, TypeError, ArithmeticError):
            return None
        slopes = np.array(
            [c.slope(theta[j]) for c, j in zip(self.free_coords, self.free)]
        )
        out = -2.0 * g[self.free] * slopes
        return out if np.all(np.isfinite(out)) else None

    # -- the whole search ---------------------------------------------------
    def run(
        self,
        want_lower: bool,
        want_upper: bool,
        seeds: list[list[npt.NDArray]],
        trace: list[npt.NDArray] | None,
    ) -> tuple[float, float]:
        """``(lower, upper)``; see ``_cb_lr_psi_bounds``."""
        psi_hat = self.psi_of(self.theta_of(self.u_hat))
        if not np.isfinite(psi_hat):
            # The function is at the edge of its range at the estimate (a
            # rate of 0 below the support): the bounds are that value.
            return psi_hat, psi_hat
        self.psi_hat = psi_hat

        # The search is checked where its answer is known, at the
        # estimate: if it fails there, it cannot be trusted anywhere.
        _, u_start = self.solve(psi_hat, [self.u_hat])
        if u_start is None and 0.0 < self.dev_u(self.u_hat) <= self.crit:
            # The fit is not the maximum (``_lr_reference_nll``): the
            # search at psi_hat runs off from it along the valley to the
            # family's limit, which it only approaches. The fit is itself
            # a point of the region with psi at psi_hat.
            u_start = np.array(self.u_hat, dtype=float)
        if u_start is None:
            return np.nan, np.nan
        self.u_start = u_start

        self._wald_scale()
        self.known = [(psi_hat, u_start)]
        self.seeds = seeds
        self._take_walks(seeds)
        if trace is not None:
            traced = [(self.psi_u(u), u) for u in trace]
            if all(np.isfinite(k[0]) for k in traced):
                self.traced = traced

        lower = self.solve_side(-1.0) if want_lower else np.nan
        upper = self.solve_side(1.0) if want_upper else np.nan
        return lower, upper

    def _wald_scale(self) -> None:
        """The first step (the Wald standard error on the psi scale) and
        the Cholesky factor of the Wald covariance."""
        hess_inv = getattr(self.model, "hess_inv", None)
        step = np.nan
        if hess_inv is not None and np.ndim(hess_inv) == 2:
            slopes = np.array(
                [self.coords[j].slope(self.theta_hat[j]) for j in self.free],
                dtype=float,
            )
            cov_u = np.asarray(hess_inv, dtype=float)[
                np.ix_(self.free, self.free)
            ]
            cov_u = cov_u / np.outer(slopes, slopes)
            grad = central_gradient(self.psi_u, self.u_hat)
            step = float(np.sqrt(grad @ cov_u @ grad))
            try:
                chol = np.linalg.cholesky(cov_u)
            except np.linalg.LinAlgError:
                chol = None
            if chol is not None and not np.all(np.isfinite(chol)):
                chol = None
            self.chol = chol
        if not (np.isfinite(step) and step > 0):
            step = 1.0
        self.step = step

    def _take_walks(self, seeds: list[list[npt.NDArray]]) -> None:
        """The points of the parameters' walks inside the region."""
        for group in seeds:
            walk = []
            for seed in group:
                seed = self.model._lr_start(seed, self.box)
                psi_seed = self.psi_u(seed)
                if np.isfinite(psi_seed) and self.dev_u(seed) <= self.crit:
                    walk.append((psi_seed, seed))
            self.known.extend(walk)
            if walk:
                self.walks.append(walk)

    # -- the searches ---------------------------------------------------
    def solve(
        self,
        target: float,
        starts: list[npt.NDArray],
        below: float | None = None,
    ) -> tuple[float, npt.NDArray | None]:
        """The least negative log-likelihood with psi at ``target``.

        Searched in the coordinates scaled by the Wald standard errors
        (``_wald_sd``), where SLSQP's first guess at the curvature is
        near right, and in the search coordinates without a covariance.
        With ``below``, the starts after one that finds a deviance below
        it are not searched from (``checks_out``).
        """
        best, best_u = np.inf, None
        if self.scale is None:
            origin, scale = np.zeros(len(self.u_hat)), np.ones(len(self.u_hat))
        else:
            origin, scale = self.u_hat, self.scale

        def psi_z(z: npt.NDArray) -> float:
            return self.psi_u(origin + scale * z)

        def nll_z(z: npt.NDArray) -> float:
            return self.nll_of(origin + scale * z)

        def nll_z_grad(z: npt.NDArray) -> npt.NDArray:
            g = self.nll_grad_u(origin + scale * z)
            if g is None:
                return central_gradient(nll_z, z)
            return g * scale

        constraint = {
            "type": "eq",
            "fun": lambda z: psi_z(z) - target,
            "jac": lambda z: central_gradient(psi_z, z),
        }
        tol = 1e-7 * max(1.0, abs(target))
        for x0 in starts:
            z0 = (self.model._lr_start(x0, self.box) - origin) / scale
            # Continued from where SLSQP stops short of converging just
            # outside the region (within 0.05 of deviance), for as long
            # as the likelihood rises there: whether a point is in the
            # region turns on it (#601).
            for _ in range(_LR_CONTINUE):
                try:
                    res = minimize(
                        nll_z,
                        z0,
                        method="SLSQP",
                        jac=nll_z_grad,
                        bounds=_scaled_bounds(self.bounds, origin, scale),
                        constraints=[
                            constraint,
                            *self.support_constraints(
                                lambda z: origin + scale * z
                            ),
                        ],
                        options={"ftol": 1e-10, "maxiter": 60},
                    )
                except (ValueError, np.linalg.LinAlgError):
                    break
                if not np.all(np.isfinite(res.x)):
                    break
                u = origin + scale * np.asarray(res.x)
                gap = abs(self.psi_u(u) - target)
                nll = self.nll_of(u)
                if not (gap <= tol and nll < best):
                    break
                best, best_u = nll, u
                excess = 2.0 * (nll - self.nll_hat) - self.crit
                if res.status == 0 or not 0.0 <= excess < 0.05:
                    break
                z0 = np.asarray(res.x)
            if below is not None and 2.0 * (best - self.nll_hat) < below:
                break
        return best, best_u

    def extreme(
        self,
        direction: float,
        start: npt.NDArray,
        level: float,
        whiten: bool = False,
        scaled: bool = False,
        face: tuple[int, float] | None = None,
    ) -> npt.NDArray | None:
        """Where SLSQP stops in its search for the extreme of psi over
        the region {deviance <= level}; ``None`` where it fails. Its
        status is kept in ``last_status``.

        ``whiten``: searched in z, u = u_hat + chol z (held in the box),
        where the region is near a ball about the estimate. ``scaled``:
        searched in z, u = u_hat + scale z (``_wald_sd``), where the
        box is a box. ``face``, ``(k, end)``: over the face of the box
        ``u[k] = end`` only (``_face_coords``).
        """
        u_hat, box = self.u_hat, self.box
        if face is not None:
            to_u, z0, z_bounds = self._face_coords(face, start)
        elif whiten:
            if self.chol is None:
                return None
            L = self.chol

            def to_u(z: npt.NDArray) -> npt.NDArray:
                return self.model._lr_start(u_hat + L @ z, box)

            z0 = np.linalg.solve(L, np.asarray(start) - u_hat)
            z_bounds = None
        elif scaled and self.scale is not None:
            scale = self.scale

            def to_u(z: npt.NDArray) -> npt.NDArray:
                return u_hat + scale * z

            z0 = (np.asarray(start) - u_hat) / scale
            z_bounds = _scaled_bounds(self.bounds, u_hat, scale)
        else:

            def to_u(z: npt.NDArray) -> npt.NDArray:
                return z

            z0, z_bounds = start, self.bounds

        def f(z: npt.NDArray) -> float:
            return self.psi_u(to_u(z))

        def g(z: npt.NDArray) -> float:
            return self.dev_u(to_u(z))

        # SLSQP holds a constraint to its ftol. Held so to the deviance's
        # last digits, the scaled search cycled up to 90 times at a point
        # outside the region by 5e-10, trading that against psi (a
        # Weibull band on 1000 units); scaled, the deviance is held to
        # 1e-8, as the walks solve it, and ``from_trace`` takes a point
        # outside back onto the boundary.
        c = _LR_DEV_SCALE if scaled or face is not None else 1.0
        h = self.fd_step
        # Where a continued search has stalled (``extreme_far``), the
        # deviance's gradient is autograd's, where it can be had: the
        # region narrows down its valleys faster than differences resolve
        # (to_u is linear here: u = to_u(0) + J z)
        exact = h == _LR_FD_FINE and not whiten
        n_z = len(z0)
        zero = to_u(np.zeros(n_z))
        J = np.column_stack([to_u(e) - zero for e in np.eye(n_z)])

        def g_jac(z: npt.NDArray) -> npt.NDArray:
            u = to_u(z)
            grad_u = self.dev_grad_u(u) if exact else None
            if grad_u is not None:
                return J.T @ grad_u
            # The model's exact gradient, where it gives one: in the
            # whitened coordinates, u = u_hat + L z where the box does not
            # hold the point
            nll_grad = self.nll_grad_u(u)
            if nll_grad is not None and not whiten:
                return J.T @ (2.0 * nll_grad)
            if nll_grad is not None and np.array_equal(u, u_hat + L @ z):
                return L.T @ (2.0 * nll_grad)
            return central_gradient(g, z, h)

        try:
            res = minimize(
                lambda z: -direction * f(z),
                z0,
                method="SLSQP",
                jac=lambda z: -direction * central_gradient(f, z, h),
                bounds=z_bounds,
                constraints=[
                    {
                        "type": "ineq",
                        "fun": lambda z: c * (level - g(z)),
                        "jac": lambda z: -c * g_jac(z),
                    },
                    *self.support_constraints(to_u),
                ],
                options={"ftol": 1e-10, "maxiter": 100},
            )
        except (ValueError, np.linalg.LinAlgError):
            return None
        if not np.all(np.isfinite(res.x)):
            return None
        self.last_status = int(res.status)
        return to_u(np.asarray(res.x))

    def _face_coords(
        self, face: tuple[int, float], start: npt.NDArray
    ) -> tuple[
        Callable[[npt.NDArray], npt.NDArray],
        npt.NDArray,
        list[tuple[Any, Any]] | None,
    ]:
        """The coordinates of a search over the face ``u[k] = end`` of
        the box, from ``start`` moved onto it: ``(to_u, z0, z_bounds)``,
        the other coordinates scaled by the Wald standard errors
        (``_wald_sd``) about ``start``."""
        k, end = face
        others = [j for j in range(len(self.u_hat)) if j != k]
        scale = (
            np.ones(len(others))
            if self.scale is None
            else np.asarray(self.scale)[others]
        )
        origin = self.model._lr_start(np.asarray(start, dtype=float), self.box)
        origin[k] = end

        def to_u(z: npt.NDArray) -> npt.NDArray:
            u = origin.copy()
            u[others] = origin[others] + scale * z
            return u

        z_bounds = _scaled_bounds(
            [self.box[j] for j in others], origin[others], scale
        )
        return to_u, np.zeros(len(others)), z_bounds

    def extreme_far(
        self,
        direction: float,
        start: npt.NDArray,
        level: float,
        whiten: bool = False,
        scaled: bool = False,
        face: tuple[int, float] | None = None,
    ) -> npt.NDArray | None:
        """``extreme`` from ``start``, a point of the region, continued
        where SLSQP stops short of converging (its iteration limit, a
        failed line search): from where it stopped, or from where the
        line to there from its start meets the boundary if that is
        outside the region, for as long as psi moves out. ``None`` where
        it fails.

        On a long, flat valley of the region (an ExpoWeibull's as beta
        -> inf, #601) SLSQP spent its 100 iterations creeping along it;
        stopped there, outside the region by 7e-5 of deviance, its point
        was dropped, and a bound 2.7% short of the extreme taken. Where
        a continued search stalls, it goes on with gradients in steps of
        ``_LR_FD_FINE``: the valley narrows as it goes (the ExpoWeibull's
        ``alpha`` closes on the largest observation to within 1 /
        ``beta``), and steps of 1e-6 stop resolving it at ``beta`` ~ 1e6,
        where the deviance is still 1e-4 above its limit (a bound 1e-6
        to 1e-5 short); steps of 1e-8 follow it to 1e-8.
        """
        self.converged = True
        x = self.extreme(direction, start, level, whiten, scaled, face)
        if x is None or self.last_status == 0:
            return x
        # The most extreme point of the region the search has reached
        u_from = np.asarray(start, dtype=float)

        def inside(x: npt.NDArray | None) -> npt.NDArray:
            # x, or the nearest point to it on the boundary (or where the
            # line to it from u_from meets the boundary), if that is
            # further out than u_from; otherwise u_from.
            if x is not None and not self.dev_u(x) <= level + _LR_NOISE:
                back = self.back_onto_boundary(x, level)
                if back is None:
                    back = self.onto_boundary(u_from, x, level)
                x = back
            if (
                x is None
                or direction * (self.psi_u(x) - self.psi_u(u_from)) < 0
            ):
                return u_from
            return x

        try:
            for _ in range(_LR_CONTINUE):
                # (SLSQP failed, rather than ran out of iterations)
                failed = self.last_status != 9
                x = inside(x)
                gain = direction * (self.psi_u(x) - self.psi_u(u_from))
                stalled = not gain > _LR_GAIN * max(1.0, abs(self.psi_u(x)))
                if (failed or stalled) and self.fd_step != _LR_FD_FINE:
                    # At a vertex of the box (a Uniform's support edge),
                    # or where the differences no longer resolve the
                    # valley: on in the finer gradients.
                    self.fd_step = _LR_FD_FINE
                elif stalled:
                    return self.out_to_boundary(direction, x, level)
                u_from = x
                x = self.extreme(direction, x, level, whiten, scaled, face)
                if x is None or self.last_status == 0:
                    return self.out_to_boundary(direction, inside(x), level)
            # Still moving out after every continuation: not settled.
            self.converged = False
            return self.out_to_boundary(direction, inside(x), level)
        finally:
            self.fd_step = _LR_FD_STEP

    def direct(
        self,
        direction: float,
        start: npt.NDArray,
        scaled: bool = False,
        persist: bool = True,
    ) -> float | None:
        """The extreme of psi over the region, sought directly (SLSQP;
        ``scaled`` as ``extreme``), when it checks out (``checks_out``);
        otherwise ``None``.

        ``persist``: continued where it stops short (``extreme_far``),
        and from a point further out that the check finds. Otherwise one
        search, whose end, if it stops outside the region, is kept
        (taken onto the boundary) as a point the bound must reach
        (``keep``)."""
        if not persist:
            x = self.extreme(direction, start, self.crit, scaled=scaled)
            if x is None:
                return None
            if not self.dev_u(x) <= self.crit + _LR_NOISE:
                self.keep(start, x)
                return None
            return self.checks_out(direction, x)
        x = self.extreme_far(direction, start, self.crit, scaled=scaled)
        for _ in range(3):
            if x is None:
                return None
            quick = self.checks_out(direction, x)
            if quick is not None or self.beyond is None:
                return quick
            # The check found a point of the region further out: the
            # search stopped short of the extreme, and goes on from there.
            u_from = self.beyond
            x = self.extreme_far(direction, u_from, self.crit, scaled=scaled)
            if (
                x is None
                or not direction * (self.psi_u(x) - self.psi_u(u_from)) >= 0
            ):
                x = u_from
        return None

    def checks_out(self, direction: float, x: npt.NDArray) -> float | None:
        """psi at ``x``, where a search for its extreme ended, if that is
        the extreme; otherwise ``None``.

        It checks out when its deviance is at crit or below, and none
        with psi a hair further out (1e-6 of it) is at crit or below.
        That is where the profile of psi crosses crit, which the walk
        would find at many times the cost. The check searches from the
        estimate, and from beside the answer: the answer moved along the
        gradient of psi to the target, where the least likelihood with
        psi there is a step away. (From the answer itself SLSQP spent 40
        to 90 evaluations crawling to the target, its line search
        trading the gap against the likelihood.) The search from the
        estimate goes first, and the one from beside the answer runs only
        where it finds no point of the region: one is enough to show the
        answer is not the extreme. Beside a slice's extreme far down a
        NegativeBinomial's valley (``r`` of 1e8 to 1e11, ``1 - p`` of
        1e-8 to 1e-11) SLSQP took 0.3 to 0.9 s to get nowhere, where the
        search from the estimate found the region beyond in 0.02 s; that
        was a third of the band's time.

        An answer within that hair of one already checked out on the same
        side (``checked``) is the same extreme, found again from another
        start: it is taken without a check, as the more extreme of the
        two. Each side's searches from the estimate, the walks' tips and
        the edge valleys mostly end on one extreme, and the checks were
        two thirds of a NegativeBinomial band's likelihood evaluations
        (#609).
        """
        crit, psi_hat = self.crit, self.psi_hat
        self.beyond = None
        psi_star = self.psi_u(x)
        if np.isfinite(psi_star):
            self.reached.append((psi_star, x))
        if not (
            np.isfinite(psi_star)
            and self.dev_u(x) <= crit + _LR_NOISE
            and direction * (psi_star - psi_hat) >= 0
        ):
            return None
        self.known.append((psi_star, x))
        done = self.checked.get(direction)
        if done is not None and abs(psi_star - done) <= _lr_hair(done):
            if direction * (psi_star - done) <= 0:
                return done
        else:
            beyond = psi_star + direction * _lr_hair(psi_star)
            nll, u = self.solve(
                beyond, [self.u_hat, self._towards(x, beyond)], below=crit
            )
            if u is not None and 2.0 * (nll - self.nll_hat) < crit:
                # (kept, for the search to go on from: ``direct``)
                self.beyond = u
                self.known.append((self.psi_u(u), u))
                return None
        if not self.converged:
            self.unsettled.add(psi_star)
        if done is None or direction * (psi_star - done) > 0:
            self.checked[direction] = psi_star
        return psi_star

    def _towards(self, x: npt.NDArray, target: float) -> npt.NDArray:
        """``x`` moved along the gradient of psi to where its linear
        approximation is ``target``; ``x`` where that cannot be found."""
        grad = central_gradient(self.psi_u, x)
        size = float(grad @ grad)
        if not (np.isfinite(size) and size > 0):
            return x
        moved = x + (target - self.psi_u(x)) * grad / size
        return moved if np.all(np.isfinite(moved)) else x

    def from_trace(self, direction: float) -> float | None:
        """The search from the traced point of the region where psi is
        most extreme, taken when it is at least as far out as every
        traced point and every point known (see ``_lr_trace``).

        In a band, it starts instead from where the bound was found at
        the neighbouring time (``hints``) when psi is at least as far out
        there: the extreme moves little from one time to the next, and
        the search from it takes fewer steps. The answer is the same
        extreme, and is taken on the same terms.
        """
        if self.traced is None:
            return None
        u_hat, crit = self.u_hat, self.crit
        top_psi, top_u = max(self.traced, key=lambda k: direction * k[0])
        start = top_u
        hint = self.hints.get(direction)
        if hint is not None:
            psi_hint = self.psi_u(hint)
            if np.isfinite(psi_hint) and direction * (psi_hint - top_psi) >= 0:
                start = hint
        quick = self.direct(
            direction, self.model._lr_start(start, self.box), scaled=True
        )
        if quick is None:
            return None
        # SLSQP may stop outside the region by its tolerance (a
        # deviance up to _LR_NOISE over crit, which ``direct`` allows):
        # psi is then taken where the ray to that point meets the
        # boundary. Where psi is steep that is the difference between
        # 2e-8 and 1e-6 of the bound (a LogNormal hf(0.5) lower bound
        # against its boundary's minimum, found by brute force).
        end = self.reached[-1][1]
        if self.dev_u(end) > crit:
            if self.support is None:
                ray = end - u_hat
                r = brentq(
                    lambda r: self.dev_u(u_hat + r * ray) - crit,
                    0.0,
                    1.0,
                    xtol=1e-14,
                    rtol=1e-14,
                )
                point: npt.NDArray | None = u_hat + r * ray
            else:
                # The support is not convex in the search coordinates:
                # the line back to the estimate can leave it, where the
                # deviance jumps to inf, and brentq took that edge for the
                # region's -- a 99% bound inside the 95% one (#837). The
                # nearest point of the region instead, or the answer as
                # ``direct`` allowed it.
                point = self.back_onto_boundary(end, crit)
            if point is not None:
                quick = self.psi_u(point)
                self.known[-1] = (quick, point)
        far = max(direction * k[0] for k in self.known)
        slack = 1e-9 * max(1.0, abs(top_psi))
        if direction * quick >= max(far, direction * top_psi - slack):
            self.answers[direction] = self.known[-1][1]
            return quick
        return None

    def ladder(self, direction: float) -> float:
        """The extreme of psi over the narrower regions {deviance <= f
        crit}, f in _LR_LADDER, and then over this one, each sought from
        the one before (continuation in the level): points of this region
        that the bound must reach, as far as the farthest of them
        (``-inf`` if none).

        A region grows with its level, and the extreme moves out with
        it; followed so, the search stays in its valley, where one from
        the estimate or from a walk's tip can stop on a nearer local
        extreme of a long, curved region (an ExpoWeibull hf(13) lower
        bound of 0.1046 at 99%, though 0.1017 is in the 95% region,
        #535). Each rung is searched in the search coordinates and in
        those the Wald covariance whitens (SLSQP is sensitive to the
        scaling, and in a narrow valley neither alone is reliable: the
        99% qf(0.95) upper bound stops at 25.3 in one and at 35.3 in the
        other, and at 82.3 taking the better of the two at each rung, of
        the 87.0 that tracing the region slice by slice finds), and the
        more extreme answer taken, or the rung's start where neither is
        further out. An answer
        outside its region (SLSQP's tolerance, or its iteration limit) is
        taken back onto the boundary along the line from the rung's
        start.
        """
        assert self.u_start is not None
        u_step, psi_step = self.u_start, self.psi_hat
        far = -np.inf
        for frac in (*self.model._LR_LADDER, 1.0):
            level = frac * self.crit
            best_x, best_psi = None, psi_step
            for whiten in (False, True):
                x = self.extreme(direction, u_step, level, whiten)
                if x is None:
                    continue
                if not self.dev_u(x) <= level:
                    x = self.onto_boundary(u_step, x, level)
                    if x is None:
                        continue
                psi_x = self.psi_u(x)
                if np.isfinite(psi_x) and (direction * (psi_x - best_psi) > 0):
                    best_x, best_psi = x, psi_x
            if best_x is None:
                continue
            self.known.append((best_psi, best_x))
            self.ladder_ids.add(id(best_x))
            far = max(far, direction * best_psi)
            u_step, psi_step = best_x, best_psi
        return far

    def onto_boundary(
        self, inside: npt.NDArray, outside: npt.NDArray, level: float
    ) -> npt.NDArray | None:
        """Where the line from ``inside`` (deviance <= level) to
        ``outside`` meets {deviance = level}; ``None`` if it cannot be
        found."""
        if not self.dev_u(inside) <= level:
            return None
        ray = outside - inside

        def excess(r: float) -> float:
            return min(self.dev_u(inside + r * ray), _LR_UNREACHABLE) - level

        try:
            r = brentq(excess, 0.0, 1.0, xtol=1e-14, rtol=1e-14)
        except ValueError:
            return None
        # On the boundary from inside: brentq's root can be either side
        # of it by its tolerance, and a point outside cannot be started
        # from (#601).
        for _ in range(5):
            if excess(r) <= 0.0:
                return inside + r * ray
            r *= 1.0 - 1e-12
        return None

    def keep(self, start: npt.NDArray, x: npt.NDArray) -> None:
        """``x``, where a search from ``start`` (a point of the region)
        ended, added to the points known, taken onto the boundary if it
        is outside the region: the bound must reach at least as far,
        and where that is further out than the answer the other
        searches give, the search goes on from it (``_retry_beyond``)."""
        if not self.dev_u(x) <= self.crit:
            back = self.back_onto_boundary(x, self.crit)
            if back is None:
                back = self.onto_boundary(start, x, self.crit)
            if back is None:
                return
            x = back
        psi_x = self.psi_u(x)
        if np.isfinite(psi_x):
            self.known.append((psi_x, x))

    def out_to_boundary(
        self, direction: float, x: npt.NDArray, level: float
    ) -> npt.NDArray:
        """``x``, a point inside {deviance <= level}, moved along the
        gradient of psi out to the boundary (or to the box): a ray
        search, for a search that stopped short of the boundary (SLSQP
        stops once psi changes by less than its tolerance, which far
        down a flat valley it can do inside the region: an ExpoWeibull
        sf(8) upper bound 1.5e-5 of deviance inside, #601). ``x`` where
        that is no further out."""
        if not self.dev_u(x) < level - _LR_NOISE:
            return x
        grad_psi = central_gradient(self.psi_u, x, _LR_FD_FINE)
        grad_dev = self.dev_grad_u(x)
        if grad_dev is None:
            grad_dev = self.dev_gradient(x)
        d = direction * grad_psi
        rise = float(grad_dev @ d)
        if not (np.all(np.isfinite(d)) and np.isfinite(rise) and rise > 0):
            return x
        # Newton's step to the boundary on the deviance's tangent, doubled
        # until it is outside
        t = (level - self.dev_u(x)) / rise
        y: npt.NDArray | None = x
        for _ in range(40):
            y = self.model._lr_start(x + t * d, self.box)
            if not self.dev_u(y) <= level:
                y = self.onto_boundary(x, y, level)
                break
            if np.array_equal(
                y, self.model._lr_start(x + 2 * t * d, self.box)
            ):
                break  # held at the box
            t *= 2.0
        if y is None or not direction * (self.psi_u(y) - self.psi_u(x)) > 0:
            return x
        return y

    def back_onto_boundary(
        self, outside: npt.NDArray, level: float
    ) -> npt.NDArray | None:
        """The point of {deviance <= level} nearest ``outside``, a point
        just outside it, by Newton's steps along the gradient of the
        deviance (in steps of ``_LR_FD_FINE``); ``None`` where they do
        not reach it in five.

        Where a search ends just outside the region, far down a valley,
        the line back to its start can cross the boundary far from it:
        an ExpoWeibull's sf(8) upper bound lost 3e-6 that way (#601).
        """
        x = np.asarray(outside, dtype=float)
        for _ in range(5):
            excess = self.dev_u(x) - level
            if excess <= 0.0:
                return x
            grad = self.dev_gradient(x)
            size = float(grad @ grad)
            if not (np.isfinite(size) and size > 0):
                return None
            # (overshooting a hair, so as to land inside)
            x = x - 1.000001 * excess * grad / size
            if not np.all(np.isfinite(x)):
                return None
        return x if self.dev_u(x) <= level else None

    def faces(self) -> list[tuple[int, float]]:
        """The faces of the box at the end of a parameter's coordinate:
        where the parameter's interval reaches the edge of its space."""
        out = []
        for k, (coord, (b_lo, b_hi)) in enumerate(
            zip(self.free_coords, self.box)
        ):
            if coord.kind == "identity":
                continue
            if b_lo is not None and b_lo == coord.ends[0]:
                out.append((k, float(b_lo)))
            if b_hi is not None and b_hi == coord.ends[1]:
                out.append((k, float(b_hi)))
        return out

    def probe_edges(self, direction: float) -> float | None:
        """The extreme of psi down the valleys to the edges of the
        parameters' spaces: the most extreme that checks out, or
        ``None``; the points found on the way are added to the points
        known, which the bound must reach.

        Where a parameter's interval reaches the edge of its space, its
        profile has been solved further out (``_lr_walk_on``), to where
        it levels off or to the end of its coordinate. The extreme is
        sought over the slice of the region through each of the two
        deepest of those points (the deepest only where the profile has
        levelled off between them), the parameter held there
        (``extreme`` over a ``face``): a search over the whole region from
        them runs out of the valley, where the function takes values far
        outside the region (an ExpoWeibull quantile of 0 as ``mu -> 0``),
        and back to a nearer extreme. From the slice's extreme the check
        (``checks_out``) looks further out over the whole region, and the
        search goes on from what it finds. The extremes so found lie far
        down the valley, which the searches from the estimate and the
        walks' tips missed: the ExpoWeibull's 95% ``qf(0.2)`` band was
        [2.72, 7.63] for [2.22, 7.94], found as ``beta -> inf``, and
        where the profile is still changing at the end of the coordinate,
        on the face of the box there (its 99% ``qf(0.95)`` upper bound,
        87.02 at ``alpha`` = 2.2e-308; #601).
        """
        best = None
        for k, end in self.faces():
            side = int(end == self.free_coords[k].ends[1])
            walk = self.seeds[2 * k + side] if self.seeds else []
            deepest = walk[-2:]
            if (
                len(deepest) == 2
                and abs(self.dev_u(deepest[1]) - self.dev_u(deepest[0]))
                < _LR_NOISE
            ):
                # The valley's profile has reached its limit (to the
                # walk's noise) by the deepest point, a NegativeBinomial's
                # Poisson as r -> inf: the slice through the point before
                # it found the same extreme, to 1e-14, and was a fifth of
                # the registry's bounds' time (#609). An ExpoWeibull's,
                # still changing there, are both searched.
                deepest = deepest[1:]
            for point in deepest:
                if not self.dev_u(point) <= self.crit:
                    continue
                face = (k, float(point[k]))
                x = self.extreme_far(direction, point, self.crit, face=face)
                if x is None:
                    continue
                quick = self.checks_out(direction, x)
                if quick is None and self.beyond is not None:
                    quick = self.direct(direction, self.beyond)
                if quick is not None and (
                    best is None or direction * quick > direction * best
                ):
                    best = quick
        return best

    # -- one side -----------------------------------------------------------
    def solve_side(self, direction: float) -> float:
        """The bound on one side: ``direction`` -1 lower, 1 upper. A side
        whose answer's search did not converge is kept in
        ``unsettled_sides``."""
        answer = self._solve_side(direction)
        if answer in self.unsettled:
            self.unsettled_sides.add(direction)
        return self.settle(direction, answer)

    def settle(self, direction: float, answer: float) -> float:
        """``answer``, found at a point of the region the searches know,
        taken exactly onto the region's boundary from there and to the
        extreme along it: back onto the boundary where the point is
        outside by the deviance the searches allow (``_LR_NOISE``), out
        to it along the gradient of psi where the point is inside, then
        along the boundary to where psi is most extreme
        (``_along_boundary``). The answer as it is where it has no such
        point (a root of the profile walk), or where none of these moves
        it. Every point taken is a point of the region, so the settled
        answer is never past the extreme.

        The searches take a point up to ``_LR_NOISE`` (1e-6) of deviance
        outside the region as on its boundary, and a point that far inside
        as at the extreme; and on the boundary they stop where psi changes
        by less than their tolerance, which on a boundary that curves
        little left a NegativeBinomial's ``sf(2)`` upper bound 2e-12 short
        of its extreme (a point 1e-6 along the boundary from it), or 1e-12
        closer, as the arithmetic of the platform fell. A Uniform's bands
        stopped up to 3e-9 inside its region (a triangle, whose corners
        give the extremes exactly), and a NegativeBinomial's agreed with
        the extremes found slice by slice to 1e-10 to 1e-12, its
        ``sf(8)`` lower bound 3e-8 beyond the extreme of its Poisson
        limit. Settled, the Uniform's are its extremes to rounding, and
        the NegativeBinomial's to 3e-14 (1e-11 at the Poisson limit of its
        ``df(5)`` upper bound); that ``sf(8)`` lower bound is a point of
        the region 3e-9 short of the limit, which is approached only as
        ``r -> inf`` and ``p -> 1``. Where the search ends there, ``1 - p``
        (1e-8) moves in steps of 1e-8 of itself, a step of 1.2e-7 in
        ``sf(8)``: the step back onto the boundary is taken along each
        coordinate as well as along the gradient
        (``_back_by_coordinate``), and the one that loses least is kept.
        (Along the gradient alone, the step crossed one of those steps or
        not as the platform's rounding fell: the bound was 6e-8 short on
        x86-64 Linux and 1.2e-7 on arm64.) Where the step back onto the
        boundary moves psi by more than the checks' hair (``_lr_hair``),
        the differences have lost the valley (an ExpoWeibull's as
        ``beta -> inf``, whose width in ``log(alpha)`` shrinks as
        ``1 / beta``), and the answer is kept as the searches found it."""
        at = [u for psi, u in self.known if psi == answer]
        if not at or not np.isfinite(answer):
            return answer
        crit = self.crit
        x = at[-1]
        if not self.dev_u(x) <= crit:
            back = self.back_onto_boundary(x, crit)
            if back is None:
                # (at a face of the box, where the deviance has no
                # gradient: along the line from the estimate)
                back = self.onto_boundary(self.u_hat, x, crit)
            # A polish within the checks' hair, not a search: a step back
            # that moves psi further has lost the valley the answer is in
            # (the differences no longer resolve it), and the answer is
            # kept as the searches found it.
            candidates = [
                y
                for y in [back, *self._back_by_coordinate(x, crit)]
                if y is not None
                and abs(self.psi_u(y) - answer) <= _lr_hair(answer)
            ]
            if not candidates:
                return answer
            x = max(candidates, key=lambda y: direction * self.psi_u(y))
        # Out to the boundary, then along it: points of the region, so
        # never past the extreme, and each kept only where it is further
        # out.
        for move in (self._out_along_psi, self._along_boundary):
            y = move(direction, x)
            if y is not None and (
                direction * (self.psi_u(y) - self.psi_u(x)) > 0
            ):
                x = y
        settled = self.psi_u(x)
        return settled if np.isfinite(settled) else answer

    def _back_by_coordinate(
        self, outside: npt.NDArray, level: float
    ) -> list[npt.NDArray]:
        """For each coordinate, the point of {deviance <= level} that
        Newton's steps along it alone reach from ``outside``, a point just
        outside (none where five do not).

        Where a parameter is near the edge of its space its double moves
        in steps that are large in the deviance (a NegativeBinomial's
        ``p`` of ``1 - 1e-8``, whose ulp is 1e-8 of ``1 - p``): a step
        back along the gradient that moves it at all moves it a whole
        step, where a step in another coordinate (``r``) can move the
        deviance as little as it needs to."""
        out = []
        grad = self.dev_gradient(outside)
        for k, slope in enumerate(grad):
            if not (np.isfinite(slope) and slope != 0.0):
                continue
            x = np.array(outside, dtype=float)
            for _ in range(5):
                excess = self.dev_u(x) - level
                if excess <= 0.0:
                    break
                # (overshooting a hair, so as to land inside)
                x[k] -= 1.000001 * excess / slope
                x = self.model._lr_start(x, self.box)
            if self.dev_u(x) <= level:
                out.append(x)
        return out

    def _along_boundary(
        self, direction: float, x: npt.NDArray
    ) -> npt.NDArray | None:
        """The point of the boundary near ``x``, a point of it, where psi
        is most extreme: psi along the boundary, taken onto it along the
        deviance's normal at ``x`` from points along the tangent that
        psi's gradient leans to, maximised by Newton's steps on a parabola
        through three of them (the spacing grown tenfold until the bend
        shows above rounding, to a hundredth of the coordinates). The
        most extreme point of the region found, or ``None``.

        The searches stop on the boundary where psi changes by less than
        their tolerance: on a boundary that curves little that is up to
        1e-6 along it from the extreme, which is 1e-12 of psi, and where
        within that it stopped depended on the platform's rounding."""
        grad_dev = self.dev_gradient(x)
        grad_psi = direction * central_gradient(self.psi_u, x, _LR_FD_FINE)
        size = float(np.sqrt(grad_dev @ grad_dev))
        if not (
            np.all(np.isfinite(grad_psi)) and np.isfinite(size) and size > 0
        ):
            return None
        normal = grad_dev / size
        tangent = grad_psi - (grad_psi @ normal) * normal
        lean = float(np.sqrt(tangent @ tangent))
        if not (np.isfinite(lean) and lean > 0):
            return None
        tangent = tangent / lean
        scale = max(1.0, float(np.max(np.abs(x))))

        def along(s: float) -> tuple[float, npt.NDArray | None]:
            y = self._onto_boundary_along(x + s * tangent, normal, size)
            if y is None:
                return -np.inf, None
            return direction * self.psi_u(y), y

        q0, y0 = along(0.0)
        if y0 is None:
            return None
        best_q, best = q0, y0
        rounding = 1e-14 * max(1.0, abs(q0))
        s0, h = 0.0, 1e-6 * scale
        for _ in range(8):
            (q_lo, y_lo), (q_hi, y_hi) = along(s0 - h), along(s0 + h)
            for q, y in ((q_lo, y_lo), (q_hi, y_hi)):
                if y is not None and q > best_q:
                    best_q, best = q, y
            if y_lo is None or y_hi is None:
                break
            bend = q_hi - 2.0 * q0 + q_lo
            if not bend < -rounding:
                if h >= 1e-2 * scale:
                    break
                h *= 10.0
                continue
            # (the parabola's rise to its top, from its middle: below
            # rounding, there is nothing left to gain)
            if (q_hi - q_lo) ** 2 / (-8.0 * bend) <= rounding:
                break
            step = -(q_hi - q_lo) / (2.0 * bend) * h
            step = float(np.clip(step, -10 * h, 10 * h))
            q0, y = along(s0 + step)
            if y is None:
                break
            if q0 > best_q:
                best_q, best = q0, y
            s0, h = s0 + step, max(abs(step), 1e-9 * scale)
        return best

    def _onto_boundary_along(
        self, y: npt.NDArray, normal: npt.NDArray, slope: float
    ) -> npt.NDArray | None:
        """``y``, a point a little off the boundary, taken onto it from
        inside by Newton's steps along ``normal``, the deviance's normal
        near it, on which the deviance rises at ``slope``; ``None`` where
        three steps do not reach it."""
        crit = self.crit
        tau = 0.0
        for _ in range(3):
            z = self.model._lr_start(y + tau * normal, self.box)
            excess = self.dev_u(z) - crit
            if not np.isfinite(excess):
                return None
            if -1e-12 * crit <= excess <= 0.0:
                return z
            # (overshooting a hair, so as to land inside)
            tau -= excess / slope + 1e-13 * crit / slope
        z = self.model._lr_start(y + tau * normal, self.box)
        return z if self.dev_u(z) <= crit else None

    def _out_along_psi(
        self, direction: float, x: npt.NDArray
    ) -> npt.NDArray | None:
        """Where the line from ``x``, a point of the region, along the
        gradient of psi (in steps of ``_LR_FD_FINE``; none out of the
        box where ``x`` is held at it) leaves the region; ``None`` where
        it cannot be found."""
        d = direction * central_gradient(self.psi_u, x, _LR_FD_FINE)
        for k, (b_lo, b_hi) in enumerate(self.box):
            if b_lo is not None and x[k] <= b_lo and d[k] < 0:
                d[k] = 0.0
            if b_hi is not None and x[k] >= b_hi and d[k] > 0:
                d[k] = 0.0
        size = float(np.sqrt(d @ d))
        if not (np.isfinite(size) and size > 0):
            return None
        # From a step of the size of the searches' tolerance, growing
        # fourfold until it is outside
        t = _LR_FD_FINE * max(1.0, float(np.max(np.abs(x)))) / size
        for _ in range(40):
            y = self.model._lr_start(x + t * d, self.box)
            if not self.dev_u(y) <= self.crit:
                return self.onto_boundary(x, y, self.crit)
            t *= 4.0
        return None

    def _solve_side(self, direction: float) -> float:
        quick = self.from_trace(direction)
        if quick is not None:
            return quick
        far_ladder = self.ladder(direction)
        on_face = self.probe_edges(direction)
        # The search starts from the estimate and from the farthest
        # points of the two walks that reach farthest (the region can
        # have more than one local extreme), and the most extreme
        # result that checks out is taken.
        tips = sorted(
            (max(walk, key=lambda k: direction * k[0]) for walk in self.walks),
            key=lambda k: -direction * k[0],
        )

        def far_enough(best: float | None) -> bool:
            # As far out as every point known, and as the ladder's to
            # within its tolerance (a ladder that ends on the same
            # extreme by another path leaves the answer as it was).
            far = max(
                direction * k[0]
                for k in self.known
                if id(k[1]) not in self.ladder_ids
            )
            return (
                best is not None
                and direction * best >= far
                and direction * best >= far_ladder - 1e-6 * max(1.0, abs(best))
            )

        if on_face is not None and far_enough(on_face):
            # The probes' answer checked out, as far out as every point
            # known: the direct searches from the estimate and the tips
            # found the same extreme (to 1e-11, before it is settled).
            return on_face
        best = self._best_direct(direction, tips)
        if on_face is not None and (
            best is None or direction * on_face > direction * best
        ):
            best = on_face
        if far_enough(best):
            assert best is not None
            return best
        quick = self._retry_beyond(direction, tips)
        if quick is not None:
            return quick
        return self.walk_profile(direction)

    def _best_direct(self, direction: float, tips: list) -> float | None:
        """The most extreme direct search from the estimate and the two
        farthest walks' tips that checks out, or ``None``. (Each is one
        search: one that stops short leaves its end among the points
        known, and ``_retry_beyond`` goes on from there.)"""
        assert self.u_start is not None
        best = None
        for start in [self.u_start] + [k[1] for k in tips[:2]]:
            quick = self.direct(direction, start, persist=False)
            if quick is not None and (
                best is None or direction * quick > direction * best
            ):
                best = quick
        return best

    def _retry_beyond(self, direction: float, tips: list) -> float | None:
        """The bound is at least as far out as every point of the region
        known: a search that stops short of one has stopped at a local
        extreme, and is tried again from the points beyond it, farthest
        first. ``None`` if none checks out."""
        tried: list[int] = [id(k[1]) for k in tips[:2]]
        for _ in range(3):
            beyond = [
                k
                for k in sorted(self.known, key=lambda k: -direction * k[0])
                if id(k[1]) not in tried and k[1] is not self.u_start
            ]
            if not beyond:
                break
            start = beyond[0][1]
            tried.append(id(start))
            quick = self.direct(direction, start)
            far = max(direction * k[0] for k in self.known)
            if quick is not None and direction * quick >= far:
                return quick
        return None

    def walk_profile(self, direction: float) -> float:
        """The profile of psi walked out from the farthest point known."""
        far_psi, far_u = max(self.known, key=lambda k: direction * k[0])
        path = _LRPath()
        path.add(far_psi, far_u)

        def deviance(target: float) -> float:
            nll, u = self.solve(target, path.starts(target))
            if u is None and self.reached:
                # From where a direct search ended nearest the target:
                # it can have run down a valley the walk's own points
                # do not reach, and stopped just outside the region
                # because the extreme there is only approached (an
                # ExpoWeibull sf(13) as beta -> inf with alpha at the
                # largest observation, #472).
                near = min(self.reached, key=lambda k: abs(k[0] - target))
                nll, u = self.solve(target, [near[1]])
            if u is None:
                nll, u = self.solve(target, [self.u_hat])
            if u is None:
                # No start reaches the target: the function does not
                # take that value near where the walk has come from
                # (a NegativeBinomial df(5) above 0.195, its value
                # in the Poisson limit; a Uniform hazard above
                # 1 / (max(x) - x), which b >= max(x) caps). It reads
                # as beyond any critical value.
                return np.inf
            path.add(target, u)
            return 2.0 * (nll - self.nll_hat)

        status, w = _lr_walk(
            deviance,
            far_psi,
            self.step,
            direction,
            self.crit,
            end=self.ends[1] if direction > 0 else self.ends[0],
            d_hat=self.dev_u(far_u),
        )
        if status == "root":
            return w
        if status == "edge":
            return np.inf if direction > 0 else -np.inf
        if direction * (far_psi - self.psi_hat) > 0:
            # The walk failed: the most extreme point of the region found,
            # flagged (principle: warn, don't refuse).
            self.unsettled.add(far_psi)
            return far_psi
        return np.nan


class LikelihoodRatioMixin:
    """The likelihood-ratio bounds of a :class:`Parametric` model.

    Separated from ``Parametric``, which inherits it, to keep the search
    machinery in one place; every method here reads the fitted model
    through the attributes and helpers ``Parametric`` defines.
    """

    if TYPE_CHECKING:
        # Supplied by Parametric, the one class that inherits this mixin.
        # Declared rather than defined so the methods below type check
        # without the mixin pretending to own them.
        dist: Any
        method: str
        params: npt.NDArray
        gamma: float
        lfp_p: float
        f0: float
        offset: bool
        lfp: bool
        zi: bool
        param_map: dict[str, int]
        surv_data: SurpyvalData

        def _resolve_param_name(self, name: str) -> tuple[bool, int]: ...
        def _ensure_surv_data(self) -> None: ...
        def _no_bounds_error(self) -> ValueError: ...
        def _is_fixed_param(self, name: str) -> bool: ...
        def _user_fixed_idx(self) -> set: ...
        def _summary_scale(self, zero_floor: bool = False) -> tuple: ...

    #: Whether ``_profile_neg_ll`` follows each profile minimum down a
    #: narrow valley (``_lr_follow_valley``) and reports a minimum it
    #: cannot verify as not found: an offset model's searches
    #: (``ExtendedLikelihoodRatio``), whose profiles tend to a limiting
    #: model along such valleys.
    _follows_valleys: bool = False

    def __getstate__(self) -> dict:
        """What pickles: everything but the likelihood-ratio searches'
        caches (the ``_lr_`` attributes: the likelihoods, walks, regions
        and bounds they have found), which are rebuilt where a bound is
        asked for again (#617). A Weibull's band at 50 times kept 16,000
        likelihoods."""
        return {
            k: v for k, v in self.__dict__.items() if not k.startswith("_lr_")
        }

    def _lr_support(self) -> Callable[[npt.NDArray], npt.NDArray] | None:
        """A vector function of the core parameters that is ``>= 0`` where
        the likelihood is defined, for a likelihood with a limit inside
        the parameters' box (``_PsiBoundSearch.support``); ``None`` for
        none, as for every univariate model."""
        return None

    def _lr_extended(self) -> Any:
        """The searches over every fitted parameter of an offset,
        limited-failure or zero-inflated model
        (``ExtendedLikelihoodRatio``), kept; ``None`` for a model with
        none of the three, whose searches are its own. A model with a
        hazard ratio ``hr`` other than 1 (held fixed) takes them too: they
        evaluate the model's own functions at each point, which carry
        ``hr``, where the plain searches evaluate the distribution's."""
        if not (self.offset or self.lfp or self.zi or self._lr_hr() != 1):
            return None
        from ._likelihood_ratio_extended import ExtendedLikelihoodRatio

        key = (
            np.asarray(self.params, dtype=float).tobytes(),
            float(self.gamma),
            float(self.lfp_p),
            float(self.f0),
            self._lr_hr(),
            id(self.surv_data),
        )
        kept = self.__dict__.get("_lr_extended_search")
        if kept is None or kept[0] != key:
            kept = (key, ExtendedLikelihoodRatio(self))
            self.__dict__["_lr_extended_search"] = kept
        return kept[1]

    def _lr_hr(self) -> float:
        """The model's known hazard ratio (1 where it has none)."""
        return float(getattr(self, "hr", 1.0))

    def _lr_neg_ll(self, theta: npt.NDArray) -> float:
        """The negative log-likelihood at core parameters ``theta``, as
        the likelihood-ratio searches see it.

        ``nan`` where it cannot be right: at parameters that are not
        finite (a search that has stepped off to nan; some likelihoods
        iterate to their limit on nan, a NegativeBinomial's incomplete
        beta for 2 s a call), and below the fit's own minimum by more
        than the fit's precision (``_LR_NOISE`` in deviance, or 1e-8 of
        the log-likelihood; the registry's fits are within 2e-11 of
        their profiles' minima). The fit is the maximum, so a likelihood
        above it is the likelihood failing at extreme parameters, which a
        search would take for the best point there. It guards every
        family: an inaccurate density at ``beta`` = 1e14 and ``mu`` =
        1e-14 gave an ExpoWeibull a deviance of -1e21 before #472 made it
        accurate.
        """
        if not onp.isfinite(theta).all():
            return np.nan
        nll = self._lr_raw_neg_ll(theta)
        params = np.asarray(self.params, dtype=float)
        kept = self.__dict__.get("_lr_nll_hat")
        if kept is None or kept[0] != params.tobytes():
            kept = (params.tobytes(), self._lr_raw_neg_ll(params))
            self.__dict__["_lr_nll_hat"] = kept
        floor = kept[1]
        supremum = self._lr_supremum_nll()
        if supremum is not None and supremum < floor:
            floor = supremum
        slack = max(_LR_NOISE, 2e-8 * abs(floor))
        if 2.0 * (nll - floor) < -slack:
            return np.nan
        return nll

    def _lr_supremum_nll(self) -> float | None:
        """The negative log-likelihood of a model the family only tends
        to, where it fits the data better than the fit: the fit is then
        not the maximum, and the likelihood's supremum is there. ``None``
        for a family without such a limit; a distribution with one gives
        it as ``_lr_limit_nlls`` (the GeneralizedF's, as P runs to
        infinity). See ``ExtendedLikelihoodRatio._lr_supremum_nll``."""
        limits = self._lr_family_limits()
        if not limits:
            return None
        return float(min(limits.values()))

    def _lr_family_limits(self) -> dict:
        """The distribution's limits at the edges of its parameters'
        space (``dist._lr_limit_nlls``), by the side of a parameter's
        interval that runs to each, ``{(idx, direction): nll}``, kept;
        empty for a family without them or with a parameter held fixed
        at fit time (which the limit cannot follow)."""
        find = getattr(self.dist, "_lr_limit_nlls", None)
        if find is None:
            return {}
        key = (
            np.asarray(self.params, dtype=float).tobytes(),
            id(self.surv_data),
        )
        kept = self.__dict__.get("_lr_limits_kept")
        if kept is None or kept[0] != key:
            limits: dict = {}
            if not self._user_fixed_idx():
                with np.errstate(all="ignore"):
                    limits = dict(find(self._lr_raw_neg_ll, self.params))
            kept = (key, limits)
            self.__dict__["_lr_limits_kept"] = kept
        return kept[1]

    def _lr_reference_nll(self) -> float:
        """The negative log-likelihood every deviance is measured from:
        the fit's, or the supremum's where the fit is not the maximum
        (``_lr_supremum_nll``). A likelihood-ratio region is the set of
        parameters whose likelihood is within ``crit / 2`` of the best the
        family can do; measured from a point below that best, it is too
        wide."""
        nll_hat = self._lr_neg_ll(np.asarray(self.params, dtype=float))
        supremum = self._lr_supremum_nll()
        if supremum is not None and supremum < nll_hat:
            return supremum
        return nll_hat

    def _lr_reference_deviance(self) -> float:
        """The deviance of the fit itself from the reference
        (``_lr_reference_nll``): 0 where the fit is the maximum."""
        nll_hat = self._lr_neg_ll(np.asarray(self.params, dtype=float))
        return float(max(2.0 * (nll_hat - self._lr_reference_nll()), 0.0))

    def _lr_raw_neg_ll(self, theta: npt.NDArray) -> float:
        # Kept by the parameters' bytes: the searches ask for the same
        # point again (SLSQP's function and gradient calls, a result
        # checked after the search), a quarter of a band's evaluations,
        # each O(n).
        key = np.asarray(theta, dtype=float).tobytes()
        memo = self.__dict__.get("_lr_nll_memo")
        if memo is None or memo[0] is not self.surv_data:
            memo = (self.surv_data, {})
            self.__dict__["_lr_nll_memo"] = memo
        kept: dict[bytes, float] = memo[1]
        if key in kept:
            return kept[key]
        with np.errstate(all="ignore"):
            lean = self._lr_lean_data()
            if lean is not None:
                nll = _lean_neg_ll(self.dist, lean, theta)
            else:
                nll = self._lr_full_neg_ll(theta)
        if len(kept) >= _LR_MEMO_SIZE:
            kept.clear()
        kept[key] = nll
        return nll

    def _lr_full_neg_ll(self, theta: npt.NDArray) -> float:
        """The negative log-likelihood at ``theta`` where there is no lean
        one (``_lr_lean_data``): the distribution's own. (A regression
        model's searches supply theirs, ``RegressionLikelihoodRatio``.)"""
        return float(
            self.dist._neg_ll_func(
                self.surv_data,
                *theta,
                self.gamma,
                self.f0,
                self.lfp_p,
                hr=getattr(self, "hr", 1.0),
            )
        )

    def _lr_neg_ll_gradient(self, theta: npt.NDArray) -> npt.NDArray | None:
        """The exact gradient of the negative log-likelihood at core
        parameters ``theta``, for the searches to take in place of
        differences; ``None`` where the model gives none, as no univariate
        model does (a ``LikelihoodRegion`` given ``neg_ll_grad`` does:
        the joint frailty model's)."""
        return None

    def _lr_gives_gradient(self) -> bool:
        """Whether ``_lr_neg_ll_gradient`` gives the gradient."""
        return False

    def _lr_declared_bounds(self) -> list[tuple[Any, Any]]:
        """The declared ``(lower, upper)`` of each parameter the searches
        move (``None`` for no bound): the distribution's."""
        return list(self.dist.bounds)

    def _lr_plain(self) -> bool:
        """Whether the likelihood-ratio searches may evaluate the
        distribution's formulas without their guards where the data or
        query are inside its support and not missing (see
        ``_lr_lean_data``): a continuous distribution of
        ``ParametricFitter``'s, with a support that does not depend on its
        parameters, and no offset, zero inflation or limited failure
        population."""
        from .parametric_fitter import ParametricFitter

        dist = self.dist
        if not isinstance(dist, ParametricFitter) or dist.discrete:
            return False
        if getattr(self, "hr", 1.0) != 1:
            # The lean terms are the likelihood's without a hazard ratio
            return False
        lo, hi = (float(v) for v in dist.support)
        return (
            not (np.isnan(lo) or np.isnan(hi))
            and self.gamma == 0
            and self.f0 == 0
            and self.lfp_p == 1
        )

    def _lr_function(self, name: str) -> Callable[..., Any]:
        """The distribution's function ``name`` as the likelihood-ratio
        band evaluates it, ``f(x, *theta)``: without its guards where
        every ``x`` is inside the support (which they leave unchanged
        there; see ``_lr_lean_data``), and as it is otherwise."""
        full = getattr(self.dist, name)
        if not self._lr_plain():
            return full
        dist = self.dist
        raw = _unguarded(dist, name)
        lo, hi = (float(v) for v in dist.support)

        def f(x: npt.NDArray, *theta: Any) -> Any:
            # (False for a missing x, which takes the full path.)
            if (x >= lo).all() and (x <= hi).all():
                return raw(dist, x, *theta)
            return full(x, *theta)

        return f

    def _lr_lean_data(self) -> tuple | None:
        """The data of the lean likelihood the likelihood-ratio searches
        evaluate (``_lean_neg_ll``), or ``None`` where they use the
        distribution's own ``_neg_ll_func``.

        The searches take thousands of evaluations, and most of each one's
        time went on checks that cannot change its value on these data:
        every observation inside the support, none missing (the guards of
        ``_support_guarded`` and ``_array_inputs``), and no offset, zero
        inflation or limited failure population (the terms they add are
        exactly 0). The lean likelihood calls the distribution's own
        formulas without them, on the same arrays, in the same order, so
        its value is the same to the last bit, about 2.5 times as fast
        (#519). Interval-censored and truncated windows are evaluated as
        ``ll_interval_or_truncated`` evaluates them, with its tail forms
        (``_window_log_likelihood``), from the data's part of it kept once
        (``_window_inputs``) and with the functions unwrapped: a Weibull's
        likelihood on six interval-censored units took 243 us, against 43
        us on 1000 exact ones (#602). A discrete distribution, a support
        that depends on the parameters (the Uniform's), or data outside
        the support or missing take the full path.
        """
        data = self.surv_data
        kept = self.__dict__.get("_lr_lean")
        if kept is not None and kept[0] is data:
            return kept[1]
        lean = None
        plain = self._lr_plain()
        if plain:
            lo, hi = (float(v) for v in self.dist.support)
            terms = []
            for x, n in (
                (data.x_o, data.n_o),
                (data.x_r, data.n_r),
                (data.x_l, data.n_l),
            ):
                x = np.atleast_1d(np.array(x))
                inside = not np.any(np.isnan(x)) and not (
                    np.any(x < lo) or np.any(x > hi)
                )
                plain = plain and inside
                terms.append(
                    None if x.size == 0 else (x - self.gamma, np.asarray(n))
                )
            windows: list[tuple | None] = []
            for xl, xr, n in (
                (data.x_il, data.x_ir, data.n_i),
                (data.tl_unique, data.tr_unique, data.n_t_unique),
            ):
                if np.size(xl) == 0:
                    windows.append(None)
                    continue
                # As ``ll_interval_or_truncated`` takes them (its
                # ``_check_x_not_empty``), and its data part kept
                xl = np.atleast_1d(np.array(xl))
                inputs = self.dist._window_inputs(
                    xl, xr, self.gamma, self.params
                )
                safe = np.concatenate(inputs[-2:])
                plain = plain and not (
                    np.any(np.isnan(safe))
                    or np.any(safe < lo)
                    or np.any(safe > hi)
                )
                windows.append((inputs, n))
            if plain:
                lean = (*terms, *windows, (self.gamma, self.f0, self.lfp_p))
        self.__dict__["_lr_lean"] = (data, lean)
        return lean

    def _lr_coords(self) -> tuple[list[_LRCoord], list[tuple[Any, Any]]]:
        """Each core parameter's likelihood-ratio search coordinate
        (``_LRCoord``), and its box in that coordinate: the data-derived
        limits of ``_lr_limits``, ``None`` where the limit is the declared
        bound (which the coordinate maps to infinity)."""
        coords, boxes = [], []
        for (lo, hi), (l_lo, l_hi) in zip(
            self._lr_declared_bounds(), self._lr_limits(), strict=True
        ):
            coord = _LRCoord(lo, hi)
            coords.append(coord)
            boxes.append(
                (
                    None if l_lo == coord.lo else coord.to_u(l_lo),
                    None if l_hi == coord.hi else coord.to_u(l_hi),
                )
            )
        return coords, boxes

    @staticmethod
    def _lr_box(coords: list, limits: list) -> list[tuple[Any, Any]]:
        """The box a likelihood-ratio search runs in: the data-derived
        limits, and elsewhere the ends of each coordinate, so that a
        search cannot step off to where the parameter overflows (the
        identity coordinate's ends are the doubles' own)."""
        box = []
        for coord, (b_lo, b_hi) in zip(coords, limits, strict=True):
            if coord.kind != "identity":
                b_lo = coord.ends[0] if b_lo is None else b_lo
                b_hi = coord.ends[1] if b_hi is None else b_hi
            box.append((b_lo, b_hi))
        return box

    @staticmethod
    def _lr_start(x0: npt.NDArray, box: list) -> npt.NDArray:
        """``x0`` inside ``box``."""
        x0 = np.array(x0, dtype=float)
        for k, (b_lo, b_hi) in enumerate(box):
            if b_lo is not None:
                x0[k] = max(x0[k], b_lo)
            if b_hi is not None:
                x0[k] = min(x0[k], b_hi)
        return x0

    def _profile_neg_ll(
        self, idx: int, value: Any, path: _LRPath | None = None
    ) -> float:
        """Profile negative log-likelihood with core parameter ``idx`` fixed.

        Holds the ``idx``-th distribution parameter at ``value`` and
        minimises the negative log-likelihood over the remaining core
        parameters, each in its unbounded search coordinate
        (``_LRCoord``). The search starts from the fit and, given the
        ``path`` of the points already solved, from the nearest of them
        and the line through the two nearest (continuation); the lowest
        minimum is kept, and added to ``path``. The raw parameters within
        box limits, started from the fit every time, did not follow the
        minimum out along its valley: a NegativeBinomial profile deviance
        of 3.05 at ``p`` = 0.999999 where it is 2.35, and ExpoWeibull ones
        of 49 and 42 where they are 3.9 and 0.29 (#421).

        ``nan`` if every search fails; ``inf`` where the likelihood is 0
        from every start. ``theta`` is the vector the searches move: the
        core parameters of a plain model, and every fitted parameter of an
        offset, limited-failure or zero-inflated one
        (``ExtendedLikelihoodRatio``).
        """
        theta = np.array(self.params, dtype=float)
        theta[idx] = value
        # Parameters the user fixed at fit time stay fixed during the
        # profile — re-freeing them makes the profile drop below the fitted
        # nll and silently inflates the interval (#255).
        user_fixed = self._user_fixed_idx()
        free = [
            j for j in range(len(theta)) if j != idx and j not in user_fixed
        ]
        if not free:
            # Single-parameter distribution: nothing left to profile over.
            return self._lr_neg_ll(theta)

        coords, limits = self._lr_coords()
        free_coords = [coords[j] for j in free]
        box = [limits[j] for j in free]
        bounds = box if any(b != (None, None) for b in box) else None
        # Starts are held inside the coordinates' ends as well.
        start_box = self._lr_box(free_coords, box)

        def obj(u: npt.NDArray) -> float:
            th = theta.copy()
            th[free] = [c.from_u(v) for c, v in zip(free_coords, u)]
            nll = self._lr_neg_ll(th)
            return nll if np.isfinite(nll) else np.inf

        u_hat = np.array([coords[j].to_u(self.params[j]) for j in free])
        w = coords[idx].to_u(value)
        starts = [] if path is None else path.starts(w)
        # A family can add starts of its own: the GeneralizedF's from P of
        # 1 where the fit is at its generalised gamma edge, P near 0, where
        # the likelihood is flat in log P and a search started there does
        # not leave it.
        extra = getattr(self.dist, "_lr_profile_starts", None)
        if extra is not None:
            for th in extra(self, theta, idx):
                starts.append(
                    np.array(
                        [coords[j].to_u(th[j]) for j in free], dtype=float
                    )
                )
        best, best_u, zero = np.inf, None, False
        # Searched in the coordinates divided by the Wald standard errors
        # (``_wald_sd``), where L-BFGS-B's first steps are to scale.
        scale = _wald_sd(self, coords, free)
        if scale is None:
            scale = np.ones(len(free))
        z_bounds = _scaled_bounds(bounds, np.zeros(len(free)), scale)

        def obj_z(z: npt.NDArray) -> float:
            return obj(scale * z)

        # The model's exact gradient where it gives one (one pass in place
        # of 2p + 1 likelihoods), else three-point differences.
        def exact_jac(z: npt.NDArray) -> npt.NDArray:
            u = scale * z
            th = theta.copy()
            th[free] = [c.from_u(v) for c, v in zip(free_coords, u)]
            g = _lr_gradient_in(self, th, free, free_coords)
            if g is None or not np.isfinite(obj(u)):
                return central_gradient(obj_z, z)
            return g * scale

        jac: Any = exact_jac if self._lr_gives_gradient() else "3-point"

        with np.errstate(all="ignore"):
            for x0 in starts + [u_hat]:
                res = minimize(
                    obj_z,
                    self._lr_start(x0, start_box) / scale,
                    method="L-BFGS-B",
                    jac=jac,
                    bounds=z_bounds,
                    options={"ftol": 1e-13, "gtol": 1e-9, "maxiter": 1000},
                )
                zero = zero or res.fun == np.inf
                if np.isfinite(res.fun) and res.fun < best:
                    best, best_u = float(res.fun), scale * res.x
            if best_u is None:
                # Every gradient search failed: derivative free from the
                # fit, as a last resort.
                res = minimize(
                    obj,
                    self._lr_start(u_hat, start_box),
                    method="Nelder-Mead",
                    bounds=bounds,
                )
                zero = zero or res.fun == np.inf
                if np.isfinite(res.fun):
                    best, best_u = float(res.fun), np.asarray(res.x)
        if best_u is None:
            return np.inf if zero else np.nan
        if self._follows_valleys:
            best, best_u, settled = _lr_follow_valley(
                obj, best, best_u, bounds
            )
            if not settled:
                # Not shown to be the profile's minimum: the deviance
                # here is an upper bound only, which the walk must not
                # read as a crossing (``_lr_walk``'s *Resolution*).
                return np.nan
        if path is not None:
            path.add(w, best_u, best)
        return best

    def _lr_limits(self) -> list[tuple[float, float]]:
        """``(lower, upper)`` of each core parameter for the
        likelihood-ratio searches: its declared bounds, and for a
        parameter that is an edge of the support (the Uniform's and the
        4-parameter Beta's ``a`` and ``b``) the data's extremes, beyond
        which the likelihood is 0. The searches could not follow that
        cliff: a Uniform band stalled at the estimate (#421)."""
        limits = [
            (-np.inf if lo is None else lo, np.inf if hi is None else hi)
            for lo, hi in self._lr_declared_bounds()
        ]
        support = np.asarray(
            getattr(self.dist, "support", (0.0, 0.0)), dtype=float
        )
        if np.any(np.isnan(support)):
            x = np.asarray(self.surv_data.x, dtype=float)
            x = x[np.isfinite(x)]
            i_lo, i_hi = self.dist.support_param_index
            if np.isnan(support[0]):
                lo, hi = limits[i_lo]
                limits[i_lo] = (lo, min(hi, float(x.min())))
            if np.isnan(support[1]):
                lo, hi = limits[i_hi]
                limits[i_hi] = (max(lo, float(x.max())), hi)
        return limits

    def _param_cb_lr(
        self, name: str, alpha_ci: float, bound: str
    ) -> npt.NDArray:
        """Profile-likelihood (likelihood-ratio) bound on a parameter.

        The bound(s) solve ``2[nll_p(v) - nll_hat] = c`` where ``nll_p`` is the
        profile negative log-likelihood, ``nll_hat`` the fitted value, and
        ``c`` the chi-squared critical value (``z**2``) at the requested level.
        The deviance is zero at the estimate, so each side walks out from it
        in the parameter's search coordinate (``_LRCoord``: its log, or
        logit, ...), in steps that start at the Wald standard error there,
        and the first crossing is solved by ``brentq`` (``_lr_walk``). The
        interval is thus the piece of the likelihood-ratio confidence set
        that contains the estimate. Where the deviance stays below ``c`` to
        the edge of the parameter's space, or levels off below it on the
        way, the bound is that edge (0, 1 or ``inf``): no value up to it is
        excluded. A data-derived limit (a Uniform's ``a`` at the smallest
        observation) reached first is the bound.
        """
        if self.method != "MLE":
            raise self._no_bounds_error()
        self._ensure_surv_data()
        extended = self._lr_extended()
        if extended is not None and name in self.param_map:
            # Every parameter of an offset, limited-failure or
            # zero-inflated model, the extra ones among them, by its
            # position in ``param_map``
            idx = self.param_map[name]
        else:
            # (a name the model does not have raises here, naming those
            # it has)
            _, idx = self._resolve_param_name(name)
        searches = self if extended is None else extended

        check_option("bound", bound, BOUNDS)
        if self._is_fixed_param(name):
            # A parameter fixed at fit time is known, not estimated: the
            # degenerate interval at its value, as the Wald method gives
            # (its variance is zero).
            value = float(searches.params[idx])
            if bound == "two-sided":
                return np.array([value, value])
            return np.array([value])
        if bound == "two-sided":
            crit = z(1.0 - alpha_ci / 2.0) ** 2
        else:
            crit = z(1.0 - alpha_ci) ** 2

        def solve_side(direction: Any) -> Any:
            value = searches._lr_param_side(idx, crit, direction)
            if np.isnan(value):
                # Never fall back on the last candidate or the estimate:
                # an unfound bound is reported as such.
                side = "upper" if direction > 0 else "lower"
                key = searches._lr_key(idx, crit, direction)
                beyond = searches.__dict__.get("_lr_unresolved", {}).get(key)
                if key in searches.__dict__.get("_lr_outside", set()):
                    warnings.warn(
                        f"The likelihood-ratio {side} bound on '{name}' "
                        "could not be found: the fit is not the maximum of "
                        "the likelihood, and is outside the region at this "
                        "level (its deviance from the best fit, "
                        f"{searches._lr_reference_deviance():.4g}, is above "
                        f"the critical value {crit:.4g}). A simpler model "
                        "the family tends to fits the data better (see the "
                        "fit's warning); fit it instead. nan is returned.",
                        RuntimeWarning,
                        stacklevel=caller_stacklevel(),
                    )
                    return value
                if beyond is not None:
                    warnings.warn(
                        f"The likelihood-ratio {side} bound on '{name}' "
                        "could not be found: the profile likelihood is so "
                        "flat that its deviance could not be solved "
                        f"precisely beyond {name} = {beyond:.6g}, where it "
                        "is still below the critical value. The bound is "
                        "beyond that value (it may be the edge of the "
                        "parameter's space); nan is returned for it. "
                        "method='wald' gives a bound in its place.",
                        RuntimeWarning,
                        stacklevel=caller_stacklevel(),
                    )
                    return value
                warnings.warn(
                    f"The likelihood-ratio {side} bound on '{name}' could "
                    "not be found (the profile deviance never crossed the "
                    "critical value, or was not finite); nan is returned "
                    "for it. method='wald' gives a bound in its place.",
                    RuntimeWarning,
                    stacklevel=caller_stacklevel(),
                )
            return value

        if bound == "two-sided":
            return np.array([solve_side(-1), solve_side(1)])
        elif bound == "lower":
            return np.array([solve_side(-1)])
        else:
            return np.array([solve_side(1)])

    def _lr_key(self, idx: int, crit: float, direction: Any) -> tuple:
        """The key a parameter's likelihood-ratio side is kept under."""
        return (
            idx,
            float(crit),
            float(np.sign(direction)),
            np.asarray(self.params, dtype=float).tobytes(),
            id(self.surv_data),
        )

    def _lr_param_side(self, idx: int, crit: float, direction: Any) -> float:
        """One side of the likelihood-ratio interval on core parameter
        ``idx`` at the critical value ``crit``: the bound, the edge of the
        parameter's space, or ``nan`` where it cannot be found. See
        ``_param_cb_lr``.

        Each side has a path of its own, so a bound does not depend on
        whether the other side was asked for. A side is solved once per
        critical value and kept (a one-sided bound at ``alpha`` is the end
        of the two-sided one at ``2 alpha``, and ``cb`` reads the interval
        of every parameter).
        """
        theta_hat = float(self.params[idx])
        key = self._lr_key(idx, crit, direction)
        cache = self.__dict__.setdefault("_lr_sides", {})
        if key in cache:
            return cache[key]
        nll_hat = self._lr_reference_nll()

        hess_inv = getattr(self, "hess_inv", None)
        if (
            hess_inv is not None
            and np.ndim(hess_inv) == 2
            and np.isfinite(hess_inv[idx, idx])
            and hess_inv[idx, idx] > 0
        ):
            se = float(np.sqrt(hess_inv[idx, idx]))
        else:
            se = 0.5 * abs(theta_hat) if theta_hat != 0 else 1.0

        coords, limits = self._lr_coords()
        coord = coords[idx]
        w_hat = float(np.clip(coord.to_u(theta_hat), *coord.ends))
        # The first step: the standard error in the search coordinate.
        slope = coord.slope(theta_hat)
        # (0 for an estimate on the edge of its space: an offset fit run
        # onto the first failure)
        step = se / slope if slope != 0 else np.nan
        if not (np.isfinite(step) and step > 0):
            step = 1.0

        path = _LRPath()
        # The profile points solved by this side's walks at every level.
        # A walk's steps do not depend on the level, so the walks at two
        # levels solve the same points, in the same order from the same
        # path, until the lower one brackets its crossing: those are
        # taken from here, as they were solved. (A point is kept under
        # the path it was solved from, so one solved from another is
        # solved again: the bounds are those of each level alone, to the
        # bit.)
        solved = self.__dict__.setdefault("_lr_profiles", {})
        side = (idx, *key[2:])

        def deviance(w: float) -> float:
            at = (side, float(w), tuple(path.w))
            if at in solved:
                nll, kept = solved[at]
                if kept is not None:
                    path.add(*kept)
            else:
                n_path = len(path.w)
                nll = self._profile_neg_ll(idx, coord.from_u(w), path=path)
                kept = None
                if len(path.w) > n_path:
                    kept = (path.w[-1], path.u[-1], path.f[-1])
                solved[at] = (nll, kept)
            return 2.0 * (nll - nll_hat)

        # The fit's own deviance: 0, but where the fit is not the maximum
        # the deviance there from the supremum (``_lr_reference_nll``)
        d_hat = self._lr_reference_deviance()
        if d_hat >= crit:
            # The fit is outside the region: the walk out from it finds no
            # piece of the region around it (``_param_cb_lr`` warns)
            self.__dict__.setdefault("_lr_outside", set()).add(key)
            cache[key] = np.nan
            self.__dict__.setdefault("_lr_points", {})[key] = []
            return np.nan
        if self._lr_limit_inside(idx, _LR_RESOLVED, direction, nll_hat):
            # The likelihood's supremum is a limit of the family at the
            # edge this side runs to (the fit has stopped short of it):
            # the side is that edge, and the walk is not run, as far out
            # along the valley to it the searches read noise as a crossing
            # (a GeneralizedF P upper bound of 1.1e15 for infinity).
            status, w = "edge", np.nan
        else:
            status, w = _lr_walk(
                deviance,
                w_hat,
                step,
                direction,
                crit,
                end=coord.ends[1] if direction > 0 else coord.ends[0],
                stop=limits[idx][1] if direction > 0 else limits[idx][0],
                d_hat=d_hat,
            )
        if status in ("root", "stop"):
            value = coord.from_u(w)
        elif status == "edge":
            value = float(coord.edge(direction))
        elif self._lr_limit_inside(idx, crit, direction, nll_hat):
            # The walk lost the profile along the valley to a limit of the
            # family at the edge of this parameter's space, and that limit
            # is inside the region: no value out to the edge is excluded.
            value = float(coord.edge(direction))
        else:
            value = np.nan
            if status == "unresolved":
                # Where the walk got to, for the warning (``_param_cb_lr``)
                self.__dict__.setdefault("_lr_unresolved", {})[key] = float(
                    coord.from_u(w)
                )
        cache[key] = value
        self._lr_keep_points(idx, key, coord, path, crit, nll_hat)
        return value

    def _lr_limit_inside(
        self, idx: int, crit: float, direction: Any, nll_hat: float
    ) -> bool:
        """Whether a limit of the family that side ``direction`` of
        parameter ``idx``'s interval runs to (``_lr_family_limits``) has
        a deviance from ``nll_hat`` below ``crit``: the family's members
        near it are then inside the region, so the side is the edge.

        Where the parameter's walk settles its profile, it finds that
        itself; this is for the walks that lose it in the narrow valley
        the members follow out to the limit (the GeneralizedF's sigma to
        0 as P runs to infinity), which reported the bound as not found.
        """
        nll = self._lr_family_limits().get((idx, float(np.sign(direction))))
        return nll is not None and bool(2.0 * (nll - nll_hat) < crit)

    def _lr_keep_points(
        self,
        idx: int,
        key: tuple,
        coord: _LRCoord,
        path: _LRPath,
        crit: float,
        nll_hat: float,
    ) -> None:
        """Keep the points the walk on parameter ``idx`` solved inside the
        region (``path``, under the side's ``key``), for the band's
        searches to start from (see ``_cb_lr``)."""
        coords, _ = self._lr_coords()
        user_fixed = self._user_fixed_idx()
        free = [
            j
            for j in range(len(self.params))
            if j != idx and j not in user_fixed
        ]
        points = []
        for w_i, u_i, f_i in zip(path.w, path.u, path.f):
            if 2.0 * (f_i - nll_hat) <= crit:
                theta = np.array(self.params, dtype=float)
                theta[idx] = coord.from_u(w_i)
                theta[free] = [coords[j].from_u(v) for j, v in zip(free, u_i)]
                points.append(theta)
        self.__dict__.setdefault("_lr_points", {})[key] = points

    def _summary_cb_lr(
        self,
        fns: list,
        alpha_ci: float,
        bound: str,
        what: str,
        scale: tuple | None = None,
    ) -> npt.NDArray:
        """Likelihood-ratio bounds on the functions ``fns`` of the core
        parameters (a quantile, the mean): the extreme of each over the
        parameters' likelihood region, searched as ``_cb_lr`` searches for
        a function of time, on the scale of ``_summary_scale`` (or the
        ``scale`` given, in its form: the log for the mean residual
        life)."""
        self._ensure_surv_data()
        extended = self._lr_extended()
        if extended is not None:
            return extended._summary_cb_lr(fns, alpha_ci, bound, what, scale)
        if bound == "two-sided":
            crit = z(1.0 - alpha_ci / 2.0) ** 2
        else:
            crit = z(1.0 - alpha_ci) ** 2
        want_lower = bound in ("two-sided", "lower")
        want_upper = bound in ("two-sided", "upper")
        theta_hat = np.array(self.params, dtype=float)
        user_fixed = self._user_fixed_idx()
        free = [j for j in range(len(theta_hat)) if j not in user_fixed]
        n = len(fns)

        def shape(lower: npt.NDArray, upper: npt.NDArray) -> npt.NDArray:
            if bound == "two-sided":
                return np.column_stack([lower, upper])
            return lower if bound == "lower" else upper

        if not free:
            at = np.array([f(theta_hat) for f in fns], dtype=float)
            return shape(at, at)
        if len(free) == 1:
            band = self._cb_lr_one_param(
                np.arange(n, dtype=float),
                lambda i, theta: fns[int(i)](theta),
                free[0],
                alpha_ci,
                bound,
            )
            if band is not None:
                return band

        to_psi_, to_value, _, ends = (
            self._summary_scale() if scale is None else scale
        )

        def to_psi(v: Any) -> float:
            return float(to_psi_(v))

        lower = np.full(n, np.nan)
        upper = np.full(n, np.nan)
        failed = []
        unsettled = 0
        with np.errstate(all="ignore"):
            region = self._lr_region(free, crit)
            for i, f in enumerate(fns):

                def psi(theta: npt.NDArray, f: Callable = f) -> float:
                    return to_psi(f(theta))

                sides: set[float] = set()
                lo, hi = self._cb_lr_psi_bounds(
                    psi,
                    free,
                    crit,
                    want_lower,
                    want_upper,
                    ends,
                    *region,
                    unsettled=sides,
                )
                if (want_lower and np.isnan(lo)) or (
                    want_upper and np.isnan(hi)
                ):
                    failed.append(i)
                unsettled += bool(sides)
                lower[i], upper[i] = to_value(lo), to_value(hi)
        if unsettled:
            warn_unsettled(f"on {what} for {unsettled} of {n} value(s)")
        if failed:
            warnings.warn(
                f"The likelihood-ratio bound on {what} could not be found "
                f"for {len(failed)} of {n} value(s) (the constrained "
                "optimiser failed from every start); nan is returned there. "
                "method='wald' gives a bound in its place.",
                RuntimeWarning,
                stacklevel=caller_stacklevel(),
            )
        return shape(lower, upper)

    def _cb_lr_on_func(self, on: str) -> Any:
        """Return ``g(t, theta)`` for the requested ``on`` function.

        Evaluates the chosen distribution function at a single time for a
        candidate core-parameter vector, so the profile optimiser can push it
        to the edge of the likelihood region.
        """
        check_option("on", on, CB_ON)
        name = {"R": "sf", "F": "ff"}.get(on, on)
        f = self._lr_function(name)

        def g(t: Any, theta: npt.NDArray) -> Any:
            xt = np.atleast_1d(t) - self.gamma
            return f(xt, *theta)[0]

        return g

    def _cb_lr(self, t: Any, on: str, alpha_ci: float, bound: str) -> Any:
        """Profile-likelihood (likelihood-ratio) band on a model function.

        At each time ``x`` the bound is the extreme value of the ``on``
        function over the parameter confidence region ``{theta :
        deviance(theta) <= crit}`` -- the piece of it that contains the
        estimate. It is found as ``param_cb`` finds a parameter's bound,
        with the function's value ``psi`` in the parameter's place: the
        bound is where the function's own profile deviance, ``2[min{
        nll(theta) : g(x, theta) = psi} - nll_hat]``, first reaches
        ``crit``. ``psi`` is on the scale the Wald band uses -- the logit
        of ``sf`` (from which the ``sf``, ``ff`` and ``Hf`` bands all
        come, so they agree exactly), the log of a continuous hazard or
        density, the logit of a discrete one.

        Each side is sought first directly (the extreme of ``psi`` over
        the region, by SLSQP, from the estimate and then from the points
        of the region farther out that the parameters' own walks found),
        and a result is taken only if it checks out as that crossing and
        is at least as far out as every point of the region known. The
        points known include the extremes over the narrower regions at
        1/4, 1/2 and 3/4 of the critical value and at the value itself,
        each searched from the one before (continuation in the level,
        ``_LR_LADDER``), so the search follows the extreme out as the
        region grows rather than stopping on a nearer local extreme of a
        long, curved region. Without it an ExpoWeibull 99% ``hf(13)`` lower
        bound comes out at 0.1046, above the 95% one of 0.1017, and a
        ``qf(0.95)`` upper bound at 36.4, below the 95% one of 40.4; with it
        they are 0.0714 and 80.6, near the 0.0708 and 87.0 that the region
        approaches at the end of ``alpha``'s coordinate (#535). Failing
        that, the profile of ``psi`` is walked out from the farthest point
        known (``_lr_walk``); where it stays below ``crit``, or levels off
        below it, to the end of the scale, the band reaches the edge of
        the function's range. Each end is solved once per level and kept.
        With two free parameters the region's boundary is traced once
        (``_lr_trace``), and each side is first sought from its most
        extreme traced point alone, taken when the answer is at least as
        far out as every traced point (and moved onto the boundary where
        SLSQP stopped just outside it), which makes a Weibull band at 20
        times on 1000 units 2.4 s rather than 9.4 s (#519). The region is
        found once per level, for every band and summary bound at that
        level; a band's times are searched in order, each side's search
        starting from where the neighbouring time's bound was found when
        that is as far out as the trace; and the searches run in the
        coordinates scaled by the Wald standard errors (``_wald_sd``),
        the check beyond each answer starting beside it. That takes a
        two-parameter band from about 250 likelihood evaluations a time
        to about 100 (#587).

        A search for the extreme from a warm start alone would stop
        wherever it first meets the region's boundary: ExpoWeibull and
        NegativeBinomial bands would be ``nan`` where a search fails, or
        short of the region's far corners (a NegativeBinomial ``sf(8)``
        lower bound of 0.00918 for 0.00587), and 95% and 80% bands would
        not be nested (#421).
        """
        self._ensure_surv_data()
        extended = self._lr_extended()
        if extended is not None:
            return extended._cb_lr(t, on, alpha_ci, bound)
        check_option("bound", bound, BOUNDS)
        check_option("on", on, CB_ON)

        if bound == "two-sided":
            crit = z(1.0 - alpha_ci / 2.0) ** 2
        else:
            crit = z(1.0 - alpha_ci) ** 2

        t = np.atleast_1d(t).astype(float)
        theta_hat = np.array(self.params, dtype=float)
        user_fixed = self._user_fixed_idx()
        free = [j for j in range(len(theta_hat)) if j not in user_fixed]
        if not free:
            # Every parameter was fixed at fit time: the region is the
            # estimate, and so is the band.
            g = self._cb_lr_on_func(on)
            at = np.array([g(time, theta_hat) for time in t], dtype=float)
            if bound == "two-sided":
                return np.column_stack([at, at])
            return at
        if len(free) == 1:
            band = self._cb_lr_one_param(
                t, self._cb_lr_on_func(on), free[0], alpha_ci, bound
            )
            if band is not None:
                return band

        survival = on in ("sf", "R", "ff", "F", "Hf")
        # ff and Hf fall as sf rises: their lower bound is sf's upper.
        falling = on in ("ff", "F", "Hf")
        want_lower = bound in ("two-sided", "lower")
        want_upper = bound in ("two-sided", "upper")
        if falling:
            want_lower, want_upper = want_upper, want_lower

        if survival:
            sf, ff = self._lr_function("sf"), self._lr_function("ff")

            def psi_of(time: Any, theta: npt.NDArray) -> float:
                x = np.atleast_1d(time) - self.gamma
                return float(
                    np.log(sf(x, *theta)[0]) - np.log(ff(x, *theta)[0])
                )

            ends = (_LN_TINY, -_LN_TINY)
            if on in ("sf", "R"):
                value: Callable[[Any], Any] = expit
            elif on in ("ff", "F"):
                value = lambda v: expit(-v)  # noqa: E731
            else:
                value = lambda v: np.logaddexp(0.0, -v)  # noqa: E731
        else:
            rate = self._lr_function("hf" if on == "hf" else "df")
            discrete = bool(self.dist.discrete)

            def psi_of(time: Any, theta: npt.NDArray) -> float:
                g = rate(np.atleast_1d(time) - self.gamma, *theta)[0]
                if discrete:
                    # A discrete hazard and mass are probabilities: the
                    # logit scale, as the Wald band's.
                    return float(np.log(g) - np.log1p(-g))
                return float(np.log(g))

            if discrete:
                ends = (_LN_TINY, -_LN_TINY)
                value = expit
            else:
                ends = (_LN_TINY, _LN_MAX)
                value = np.exp

        lower, upper, failed, unsettled_at = self._lr_band(
            t,
            np.argsort(t, kind="stable"),
            psi_of,
            lambda time: (float(time),),
            "survival" if survival else on,
            free,
            crit,
            ends,
            value,
            (want_lower, want_upper),
        )
        if on == "Hf":
            lower, upper, failed, unsettled_at = self._cb_lr_Hf_tail(
                t, lower, upper, failed, unsettled_at, free, crit
            )
        if unsettled_at:
            at = sorted({float(t[i]) for i in unsettled_at})
            warn_unsettled(f"at t = {at}")
        if failed:
            at = sorted({float(t[i]) for i in failed})
            warnings.warn(
                "The likelihood-ratio bound could not be found at "
                f"t = {at} (the constrained optimiser "
                "failed from every start); nan is returned there. "
                "method='wald' gives a bound in its place.",
                RuntimeWarning,
                # _cb_lr -> cb -> the query-shape wrapper -> the caller
                stacklevel=caller_stacklevel(),
            )

        if falling:
            lower, upper = upper, lower
        if bound == "two-sided":
            return np.column_stack([lower, upper])
        elif bound == "lower":
            return lower
        else:
            return upper

    def _cb_lr_Hf_tail(
        self,
        t: npt.NDArray,
        lower: npt.NDArray,
        upper: npt.NDArray,
        failed: list[int],
        unsettled_at: list[int],
        free: list[int],
        crit: float,
    ) -> tuple[npt.NDArray, npt.NDArray, list[int], list[int]]:
        """The ``Hf`` band where the survival's scale has no room for it.

        The ``sf``, ``ff`` and ``Hf`` bands are one band, on the logit of
        ``sf`` (``lower`` and ``upper`` here are the survival band's ends
        on the scale of ``Hf``, before the swap that makes them ``Hf``'s).
        Far in the upper tail ``sf`` underflows, or the band reaches the
        end of that scale (``sf`` = 1e-308, ``Hf`` = 708), and the ``Hf``
        band was ``[inf, inf]`` around a finite estimate (#652). At those
        times it is found on the scale of ``log Hf`` instead: the same
        extreme over the same region (the band is invariant to the scale),
        where it can be represented."""
        Hf = self._lr_function("Hf")
        H_hat = onp.asarray(Hf(t - self.gamma, *self.params), dtype=float)
        edge = -_LN_TINY * (1 - 1e-6)
        reached = onp.zeros(t.shape, dtype=bool)
        for end in (lower, upper):
            asked = ~onp.isnan(end)
            reached |= asked & ~(onp.abs(end) < edge)
        redo = reached & onp.isfinite(H_hat) & (H_hat > 0)
        if not redo.any():
            return lower, upper, failed, unsettled_at
        idx = onp.flatnonzero(redo)
        # lower and upper are still the survival band's: their swap gives
        # Hf's lower and upper ends.
        want_hi = bool(onp.any(~onp.isnan(lower[idx])))
        want_lo = bool(onp.any(~onp.isnan(upper[idx])))

        def psi_of(time: Any, theta: npt.NDArray) -> float:
            return float(
                np.log(Hf(np.atleast_1d(time) - self.gamma, *theta)[0])
            )

        lo_H, hi_H, failed_H, unsettled_H = self._lr_band(
            t[idx],
            onp.argsort(t[idx], kind="stable"),
            psi_of,
            lambda time: (float(time),),
            "Hf",
            free,
            crit,
            (_LN_TINY, _LN_MAX),
            np.exp,
            (want_lo, want_hi),
        )
        lower, upper = onp.array(lower), onp.array(upper)
        lower[idx], upper[idx] = hi_H, lo_H
        failed = [i for i in failed if not redo[i]]
        failed += [int(idx[j]) for j in failed_H]
        unsettled_at = [i for i in unsettled_at if not redo[i]]
        unsettled_at += [int(idx[j]) for j in unsettled_H]
        return lower, upper, failed, unsettled_at

    def _lr_band(
        self,
        queries: Any,
        order: Any,
        psi_of: Callable[[Any, npt.NDArray], float],
        key_of: Callable[[Any], tuple],
        kind: str,
        free: list[int],
        crit: float,
        ends: tuple[float, float],
        value: Callable[[Any], Any],
        want: tuple[bool, bool],
    ) -> tuple[npt.NDArray, npt.NDArray, list[int], list[int]]:
        """The likelihood-ratio bounds on ``psi_of(query, theta)`` at
        each of ``queries`` (a band's times; a regression model's pairs of
        time and covariates), searched in ``order``: ``(lower, upper)``,
        each carried from the psi scale by ``value``, and the positions
        of the queries where a side asked for (``want``) was not found,
        and where a side's search did not converge (for the caller's
        warnings).

        A bound is solved once per function (``kind``), query (by
        ``key_of``), level and side, and kept: the sf, ff and Hf bands
        are one band, and a one-sided bound at alpha is an end of the
        two-sided one at 2 alpha. Each side's search starts from where
        the query before it found its bound (``hints``; see
        ``_cb_lr``)."""
        want_lower, want_upper = want
        cache = self.__dict__.setdefault("_lr_bands", {})
        # The keys of the bounds whose search did not converge
        unsure = self.__dict__.setdefault("_lr_unsettled", set())
        n = len(queries)
        lower = np.full(n, np.nan)
        upper = np.full(n, np.nan)
        failed: list[int] = []
        unsettled_at: list[int] = []
        hints: dict[float, npt.NDArray] = {}
        with np.errstate(all="ignore"):
            for i in order:
                q = queries[i]
                key_lo = (kind, *key_of(q), *self._lr_key(-1, crit, -1))
                key_hi = (kind, *key_of(q), *self._lr_key(-1, crit, 1))
                need_lo = want_lower and key_lo not in cache
                need_hi = want_upper and key_hi not in cache
                if need_lo or need_hi:
                    self._cb_lr_time(
                        lambda theta: psi_of(q, theta),
                        free,
                        crit,
                        ends,
                        (key_lo, key_hi),
                        (need_lo, need_hi),
                        hints,
                    )
                lo = cache[key_lo] if want_lower else np.nan
                hi = cache[key_hi] if want_upper else np.nan
                if (want_lower and np.isnan(lo)) or (
                    want_upper and np.isnan(hi)
                ):
                    failed.append(int(i))
                if (want_lower and key_lo in unsure) or (
                    want_upper and key_hi in unsure
                ):
                    unsettled_at.append(int(i))
                lower[i], upper[i] = value(lo), value(hi)
        return lower, upper, failed, unsettled_at

    def _cb_lr_time(
        self,
        psi: Callable[[npt.NDArray], float],
        free: list[int],
        crit: float,
        ends: tuple[float, float],
        keys: tuple[tuple, tuple],
        needs: tuple[bool, bool],
        hints: dict[float, npt.NDArray],
    ) -> None:
        """The sides ``needs`` (lower, upper) of one time of ``_cb_lr``'s
        band, kept under ``keys`` in the model's band cache, and in
        ``_lr_unsettled`` where the search did not converge."""
        cache = self.__dict__.setdefault("_lr_bands", {})
        unsure = self.__dict__.setdefault("_lr_unsettled", set())
        box, seeds, trace = self._lr_region(free, crit)
        sides: set[float] = set()
        found = self._cb_lr_psi_bounds(
            psi,
            free,
            crit,
            needs[0],
            needs[1],
            ends,
            box,
            seeds,
            trace,
            hints=hints,
            unsettled=sides,
        )
        for key, need, value, side in zip(keys, needs, found, (-1.0, 1.0)):
            if need:
                cache[key] = value
                if side in sides:
                    unsure.add(key)

    def _lr_region(self, free: list[int], crit: float) -> tuple[
        list[tuple[Any, Any]],
        list[list[npt.NDArray]],
        list[npt.NDArray] | None,
    ]:
        """The box a likelihood-ratio band's searches run in, the points
        they may start from (one list per walk), and the region's boundary
        traced where it can be (``_lr_trace``), at the critical value
        ``crit``.

        The box is the one the parameters' own intervals at this level
        make: the region's extent in each parameter is that parameter's
        likelihood-ratio interval, so the box holds every point the band
        can come from, and it keeps a search for a value the function
        never takes from wandering off to where the likelihood is slow or
        not defined (a NegativeBinomial ``r`` of 1e-308, whose incomplete
        beta takes 4.5 s a call). The points are those of the region that
        the intervals' walks passed through: they reach its far corners
        (an ExpoWeibull ``beta`` running off to infinity with ``alpha`` at
        the largest observation), which a search from the estimate does
        not find.

        The region is found once per level and kept: every band, quantile
        and mean bound at that level searches the same one.
        """
        key = (tuple(free), *self._lr_key(-1, crit, 0))
        cache = self.__dict__.setdefault("_lr_regions", {})
        if key not in cache:
            cache[key] = self._lr_find_region(free, crit)
        return cache[key]

    def _lr_find_region(self, free: list[int], crit: float) -> tuple[
        list[tuple[Any, Any]],
        list[list[npt.NDArray]],
        list[npt.NDArray] | None,
    ]:
        """The region of ``_lr_region``, found."""
        coords, limits = self._lr_coords()
        free_coords = [coords[j] for j in free]
        box = self._lr_box(free_coords, [limits[j] for j in free])
        with np.errstate(all="ignore"):
            for k, j in enumerate(free):
                b_lo, b_hi = box[k]
                lo_j = coords[j].to_u(self._lr_param_side(j, crit, -1))
                hi_j = coords[j].to_u(self._lr_param_side(j, crit, 1))
                if np.isfinite(lo_j):
                    b_lo = lo_j if b_lo is None else max(b_lo, lo_j)
                if np.isfinite(hi_j):
                    b_hi = hi_j if b_hi is None else min(b_hi, hi_j)
                box[k] = (b_lo, b_hi)
            # One list per walk.
            seeds = [
                [
                    np.array([coords[i].to_u(theta[i]) for i in free])
                    for theta in self.__dict__.get("_lr_points", {}).get(
                        self._lr_key(j, crit, d), []
                    )
                ]
                for j in free
                for d in (-1.0, 1.0)
            ]
            for k, j in enumerate(free):
                for s, d in enumerate((-1.0, 1.0)):
                    edge = coords[j].to_u(self._lr_param_side(j, crit, d))
                    if not np.isfinite(edge):
                        seeds[2 * k + s] += self._lr_walk_on(
                            free, k, d, crit, seeds[2 * k + s]
                        )
            trace = self._lr_trace(free, crit, seeds)
        return box, seeds, trace

    def _lr_walk_on(
        self,
        free: list[int],
        k: int,
        direction: float,
        crit: float,
        walk: list[npt.NDArray],
    ) -> list[npt.NDArray]:
        """More points of the region along the valley the profile of the
        free parameter ``free[k]`` follows to the edge of its space, where
        its likelihood-ratio interval ends: the profile solved further
        out than its walk went, in steps doubling to the end of the
        coordinate (continued from the points before), for as long as it
        is inside the region and still changing (by more than ``_LR_NOISE``).

        The walk stops once the profile levels off below the critical
        value (``_lr_walk``), and a band's extreme can lie far beyond
        that, down the same valley: an ExpoWeibull's ``qf(0.05)`` lower
        bound is 0.5517 there, as ``beta -> inf``, and 0.8487 on the
        nearer side, which a search from the walk's points found (#601).
        """
        j = free[k]
        coords, _ = self._lr_coords()
        coord = coords[j]
        others = [i for i in range(len(free)) if i != k]
        end = coord.ends[1] if direction > 0 else coord.ends[0]
        path = _LRPath()
        for u in walk:
            path.add(u[k], u[others])
        nll_hat = self._lr_reference_nll()
        w = coord.to_u(float(self.params[j]))
        dev = 0.0
        if path.w:
            i = int(np.argmax(direction * np.asarray(path.w)))
            w, dev = path.w[i], 2.0 * (path.f[i] - nll_hat)
        out = []
        step = 1.0
        for _ in range(12):
            if not direction * (end - w) > 0:
                break
            w_next = w + direction * step
            if direction * (w_next - end) >= 0:
                w_next = end
            step *= 2.0
            dev_next = 2.0 * (
                self._profile_neg_ll(j, coord.from_u(w_next), path=path)
                - nll_hat
            )
            if not dev_next <= crit or len(path.w) == 0:
                break
            u = np.empty(len(free))
            u[k], u[others] = w_next, path.u[-1]
            out.append(u)
            if abs(dev_next - dev) < _LR_NOISE:
                break
            w, dev = w_next, dev_next
        return out

    #: The search for a function's bounds (``_cb_lr_psi_bounds``).
    _psi_search_class: Any = _PsiBoundSearch

    #: Rays along which ``_lr_trace`` finds a two-parameter region's
    #: boundary, at angles evenly spaced in the Wald metric.
    _LR_TRACE_RAYS = 64

    #: The fractions of the critical value at which ``_cb_lr_psi_bounds``
    #: finds a function's extreme over the narrower regions first, each
    #: search started from the one before (continuation in the level).
    _LR_LADDER = (0.25, 0.5, 0.75)

    def _lr_trace(
        self, free: list[int], crit: float, seeds: list[list[npt.NDArray]]
    ) -> list[npt.NDArray] | None:
        """Points on the boundary of a two-parameter likelihood-ratio
        region, ``{u : deviance(u) = crit}`` in the search coordinates, or
        ``None`` where it is not traced.

        The boundary is found by bracketing and ``brentq`` along rays from
        the estimate, at angles evenly spaced in the Wald metric (in which
        the region is near a circle), and along the ray through each point
        of the region that the parameters' walks found (``seeds``) inside
        it, whose tips reach its far corners. ``_cb_lr_psi_bounds`` starts
        its search for a function's extreme over the region from the
        traced point where the function is most extreme, and takes the
        answer without the searches from the walks' tips when it is at
        least as far out as every traced point (#519; Meeker and Escobar,
        *Statistical Methods for Reliability Data*, trace the region so to
        draw it).

        ``None`` with more or fewer than two free parameters (see
        ``_lr_traces``), without a positive definite covariance, where a
        ray does not meet the boundary or the deviance cannot be computed
        on it, or where a walk's point lies beyond the boundary on its
        ray: the region is not star-shaped about the estimate, and the
        rays can miss part of it.
        """
        if not self._lr_traces(free):
            return None
        hess_inv = getattr(self, "hess_inv", None)
        if hess_inv is None or np.ndim(hess_inv) != 2:
            return None
        L = self._lr_wald_factor(free)
        excess, u_hat, nll_hat = self._lr_ray_excess(free, crit)
        if L is None or not np.isfinite(nll_hat):
            return None

        def crossing(d: npt.NDArray) -> float | None:
            return self._lr_crossing(excess, u_hat, d, crit)

        trace = []
        with np.errstate(all="ignore"):
            for d in self._lr_trace_rays(L):
                r = crossing(d)
                if r is None:
                    return None
                trace.append(u_hat + r * d)
            for group in seeds:
                for seed in group:
                    if not excess(np.asarray(seed, dtype=float)) <= 0.0:
                        continue
                    offset = np.asarray(seed, dtype=float) - u_hat
                    size = float(np.linalg.norm(np.linalg.solve(L, offset)))
                    if not (np.isfinite(size) and size > 0.0):
                        continue
                    r = crossing(offset / size)
                    if r is None or r < size * (1.0 - 1e-6):
                        return None
                    trace.append(u_hat + r * offset / size)
        return trace

    def _lr_traces(self, free: list[int]) -> bool:
        """Whether ``_lr_trace`` traces the region of the parameters
        ``free``: with two of them, where 64 rays cover its boundary. (A
        regression model's searches trace more, ``_lr_trace_rays``.)"""
        return len(free) == 2

    def _lr_trace_rays(self, L: npt.NDArray) -> list[npt.NDArray]:
        """The directions of ``_lr_trace``'s rays, in the search
        coordinates: ``_LR_TRACE_RAYS`` angles evenly spaced in the Wald
        metric, whose Cholesky factor is ``L``."""
        rays = self._LR_TRACE_RAYS
        out = []
        for k in range(rays):
            angle = 2.0 * np.pi * k / rays
            out.append(L @ np.array([np.cos(angle), np.sin(angle)]))
        return out

    def _lr_wald_factor(self, free: list[int]) -> npt.NDArray | None:
        """The Cholesky factor of the Wald covariance of the parameters
        ``free`` in their search coordinates, or ``None`` where it is not
        positive definite."""
        theta_hat = np.array(self.params, dtype=float)
        coords, _ = self._lr_coords()
        slopes = np.array(
            [coords[j].slope(theta_hat[j]) for j in free], dtype=float
        )
        hess_inv = getattr(self, "hess_inv", None)
        if hess_inv is None:
            return None
        cov_u = np.asarray(hess_inv, dtype=float)[np.ix_(free, free)]
        cov_u = cov_u / np.outer(slopes, slopes)
        try:
            L = np.linalg.cholesky(cov_u)
        except np.linalg.LinAlgError:
            return None
        return L if np.all(np.isfinite(L)) else None

    def _lr_ray_excess(
        self, free: list[int], crit: float
    ) -> tuple[Callable[[npt.NDArray], float], npt.NDArray, float]:
        """``(excess, u_hat, nll_hat)``: the deviance less ``crit`` at a
        point ``u`` of the search coordinates of the parameters ``free``
        (``inf`` where the likelihood is 0, ``nan`` where it cannot be
        right, see ``_lr_neg_ll``), the estimate in those coordinates and
        the negative log-likelihood there."""
        theta_hat = np.array(self.params, dtype=float)
        nll_hat = self._lr_reference_nll()
        coords, _ = self._lr_coords()
        free_coords = [coords[j] for j in free]
        u_hat = np.array([coords[j].to_u(theta_hat[j]) for j in free])

        def excess(u: npt.NDArray) -> float:
            theta = theta_hat.copy()
            theta[free] = [c.from_u(v) for c, v in zip(free_coords, u)]
            nll = self._lr_neg_ll(theta)
            if nll == np.inf:
                return np.inf
            return 2.0 * (nll - nll_hat) - crit

        return excess, u_hat, nll_hat

    @staticmethod
    def _lr_crossing(
        excess: Callable[[npt.NDArray], float],
        u_hat: npt.NDArray,
        d: npt.NDArray,
        crit: float,
    ) -> float | None:
        """The radius along ``u_hat + r d`` at which ``excess`` (see
        ``_lr_ray_excess``) is 0, a hair inside; ``None`` where the ray
        does not meet the boundary, or the deviance is not finite on
        the way."""
        r_lo, r_hi = 0.0, float(np.sqrt(crit))
        f_hi = excess(u_hat + r_hi * d)
        for _ in range(60):
            if not np.isfinite(f_hi):
                return None
            if f_hi > 0.0:
                break
            r_lo, r_hi = r_hi, 2.0 * r_hi
            f_hi = excess(u_hat + r_hi * d)
        else:
            return None
        r = brentq(
            lambda r: excess(u_hat + r * d),
            r_lo,
            r_hi,
            xtol=1e-12 * r_hi,
            rtol=1e-12,
        )
        # Just inside: a point of the region.
        return float(r) * (1.0 - 1e-10)

    def _cb_lr_psi_bounds(
        self,
        psi_of: Callable[[npt.NDArray], float],
        free: list[int],
        crit: float,
        want_lower: bool,
        want_upper: bool,
        ends: tuple[float, float],
        box: list[tuple[Any, Any]],
        seeds: list[list[npt.NDArray]],
        trace: list[npt.NDArray] | None = None,
        hints: dict[float, npt.NDArray] | None = None,
        unsettled: set[float] | None = None,
    ) -> tuple[float, float]:
        """The likelihood-ratio bounds on a function ``psi_of(theta)`` of
        the free core parameters, searched in ``box``: ``(lower,
        upper)``, ``nan`` for a side not asked for or not found, ``-inf``
        / ``inf`` for one at the edge of the scale. See ``_cb_lr``, and
        ``_PsiBoundSearch`` for the search. The sides (-1 lower, 1
        upper) whose search did not converge are added to
        ``unsettled``."""
        search = self._psi_search_class(self, psi_of, free, crit, ends, box)
        if hints is not None:
            search.hints = dict(hints)
        out = search.run(want_lower, want_upper, seeds, trace)
        if hints is not None:
            hints.update(search.answers)
        if unsettled is not None:
            unsettled.update(search.unsettled_sides)
        return out

    def _cb_lr_one_param(
        self, t: Any, g: Any, j: int, alpha_ci: float, bound: str
    ) -> Any:
        """The likelihood-ratio band of a model with one free parameter.

        Its likelihood region is an interval, the profile bound on the
        parameter, so the band at each time is the extreme of ``g`` over
        that interval: at an end, or at an interior stationary point of
        ``g`` (a density at ``x`` peaks in the scale). A constrained
        search from a warm start found one end or the other, not always
        the more extreme: a Geometric df(5) lower bound of 0.0740 in a
        sweep but 0.0652 queried alone (#421). ``None`` (the general
        search is used instead) where the interval cannot be found.
        """
        # A one-sided bound at alpha is an end of the two-sided region at
        # 2 alpha: the same chi-squared critical value.
        level = alpha_ci if bound == "two-sided" else 2.0 * alpha_ci
        if not 0 < level < 1:
            return None
        crit = z(1.0 - level / 2.0) ** 2
        with ignoring_warnings():
            ends = np.array(
                [self._lr_param_side(j, crit, d) for d in (-1.0, 1.0)]
            )
        if not np.all(np.isfinite(ends)):
            return None
        lo, hi = (float(e) for e in ends)
        # The likelihood at a support edge (p = 0 or 1) is typically nan,
        # so g is evaluated just inside it, as the search is.
        lo_b, hi_b = self._lr_declared_bounds()[j]
        lo = 1e-10 if lo_b == 0 and lo == 0 else lo
        hi = hi - 1e-10 if hi_b == 1 and hi == 1 else hi
        theta = np.array(self.params, dtype=float)

        def at(time: Any, v: Any) -> Any:
            th = theta.copy()
            th[j] = v
            return g(time, th)

        lower = np.empty(t.shape)
        upper = np.empty(t.shape)
        with np.errstate(all="ignore"):
            for i, time in enumerate(t):
                values = [at(time, lo), at(time, hi), at(time, theta[j])]
                for sign in (1.0, -1.0):
                    res = minimize_scalar(
                        lambda v: sign * at(time, v),
                        bounds=(lo, hi),
                        method="bounded",
                    )
                    if np.isfinite(res.fun):
                        values.append(sign * res.fun)
                values = np.asarray(values, dtype=float)
                if not np.all(np.isfinite(values[:3])):
                    return None
                values = values[np.isfinite(values)]
                lower[i], upper[i] = values.min(), values.max()
        if bound == "two-sided":
            return np.column_stack([lower, upper])
        return lower if bound == "lower" else upper
