"""The likelihood-ratio search engine: the machinery every family's
searches share.

The searches move each parameter in a coordinate that is unbounded over
its space (``_LRCoord``), continue along the points they have solved
(``_LRPath``), walk a profile out to the critical value (``_lr_walk``),
and find the extreme of a function over the likelihood region
(``_PsiBoundSearch``); see #421, #519, #535 and #587. They read the
likelihood they search through the ``_lr_*`` hooks of the object they are
given: ``LikelihoodRatioSearches`` (``engine``) and its subclasses
``ParametricSearches``, ``ExtendedLikelihoodRatio`` and ``LikelihoodRegion``
(``DECISIONS.md``, "One likelihood-ratio search engine").
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import autograd.numpy as np
import numpy as onp
import numpy.typing as npt
from scipy.optimize import brentq, minimize, nnls
from scipy.special import expit, ndtr
from scipy.special import ndtri as z

from surpyval.utils.warnings import caller_stacklevel, ignoring_warnings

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
# The points along the line from the estimate to a point of the region
# at which ``_PsiBoundSearch.joined`` checks the line stays in it.
_LR_JOIN_POINTS = 32
# The most points of the region beyond a band's answer whose lines from
# the estimate ``_PsiBoundSearch.inside_extreme`` tries, the most extreme
# first.
_LR_JOIN_TRIES = 64
# How far inside the region a band's bound settled from a point inside
# may end (in deviance) before its side is said to be unsettled.
_LR_SHORT = 1e-3
# The most a parameter's deviance changes as its distance from a bound of
# its space is halved, the others held, for its estimate to be on that
# edge (``LikelihoodRatioSearches._lr_edges``).
_LR_EDGE_FLAT = 1e-9
# The relative distance either side of a likelihood-ratio walk's root at
# which its deviance is solved again, and how far from the critical value
# (beyond its slope) it may be there for the root to count as resolved
# (``_lr_walk``).
_LR_HAIR = 1e-6
_LR_RESOLVED = 1e-3
# The most points a walk carried from which a crossing's profile is solved
# again (``_lr_confirm_root``), and how many times a walk goes on from a
# lower branch it found there.
_LR_CONFIRM_STARTS = 8
# A walk gone on from a lower branch drops its points within this many of
# its first steps of the crossing, and past it (``_lr_param_side``); and a
# crossing's check takes no start closer than this many Wald standard
# errors (over the other parameters) to one it took (``_lr_confirm_root``).
_LR_CONFIRM_GAP = 1e-3
_LR_CONFIRM_SPREAD = 1e-3
_LR_BRANCH_RESTARTS = 4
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
# How far the gradient of a function may be from the cone of the normals
# of the constraints active where a side's search ended (relative to its
# length), for that point to be a constrained stationary point of the
# function (``_PsiBoundSearch.stationary``): far above the differences'
# error (1e-7 at the answers of the registry's bands) and far below the
# 0.09 of a GoelOkumoto bound left on its boundary short of the extreme
# (#1864).
_LR_KKT = 1e-3
# How many times a side's search goes on from where it ended at a point
# that is not stationary (``_PsiBoundSearch.stationary_side``).
_LR_RESUME = 3
# The most steps of the probes beside an answer that is not checked
# (``_PsiBoundSearch._crawl``), and the coarser step of the differences
# against which their noise is measured (``stationary``).
_LR_CRAWL = 200
_LR_FD_COARSE = 1e-5
# How much further out (relative to psi) a probe's point must be to be a
# witness that an answer is not the extreme (``_witness``): far below the
# 7e-5 a WeibullAH's 95% one-sided lower bound on ``hf(2)`` was short,
# far above rounding. (The checks' hair, 1e-6 of psi beyond 1, is 1.6e-4
# of that hazard.)
_LR_WITNESS = 1e-8
# A constraint of the model's support is active where it is within this
# distance of 0 in the coordinates the searches run in, the search
# coordinates over their Wald standard errors (to first order: its value
# over the length of its gradient there, ``_PsiBoundSearch._reach``), as
# the searches hold it to SLSQP's tolerance (a WeibullAH's quantile
# bounds end 1e-6 to 1e-4 of the support's value inside it, #1864).
_LR_ACTIVE = 1e-4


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
        "converge there (the region runs out along a long, flat valley, or "
        "the function was still rising along the region's boundary where "
        "the search ended), so it may fall short of the region's extreme. "
        "method='wald' gives a bound in its place.",
        RuntimeWarning,
        stacklevel=caller_stacklevel(),
    )


def warn_likelihood_changed(before: float, after: float) -> None:
    """Warn, once at the caller, that a likelihood-ratio bound is refused
    because the model's likelihood at the fit changed during its search
    (``before`` to ``after``): a likelihood that keeps state between
    evaluations (warm starts of an inner optimisation) was left broken by
    the points the search evaluated."""
    warnings.warn(
        "The likelihood-ratio bound is not returned (nan): the model's "
        f"negative log-likelihood at the fit read {before:.10g} before the "
        f"search and {after:.10g} after it, so the search did not move "
        "over one likelihood (the likelihood keeps state between "
        "evaluations, and points far outside the region left it changed). "
        "method='wald' gives a bound in its place; please report this "
        "with the model and data.",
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

    A parameter estimated on the edge of its space (a frailty variance of
    1e-17 or 0) is given an edge coordinate instead, ``edges`` the scale
    ``s`` at its lower and upper bound (``None`` for none): the same
    coordinate with that bound moved out by ``s`` (the log of the
    distance from ``lo - s``), so that the edge itself is at a finite
    end of the coordinate (``log s``), where the parameter moves by ``s``
    a unit, not by 1e-17. In the log of the distance from the edge the
    likelihood is flat there to within the parameter's 1e-17, and the
    searches' steps and differences could not move it off the edge (a
    WeibullFrailty's interval on a coefficient short of its first
    crossing, as the frailty variance at the profile's minimum is 0.05).
    The parameter is held to its space: a coordinate below that end is
    the edge (``from_u``). ``s`` is the distance from the edge at which
    the deviance has risen by 1 (``_lr_edge_scale``), so a unit of the
    coordinate is the likelihood's own scale there, whatever the
    parameter's units.
    """

    def __init__(
        self,
        lo: Any,
        hi: Any,
        edges: tuple[float | None, float | None] = (None, None),
    ) -> None:
        self.lo = -np.inf if lo is None else float(lo)
        self.hi = np.inf if hi is None else float(hi)
        self.edges = edges
        # The bounds the coordinate is taken from: the space's, or, at an
        # edge, moved out by its scale
        s_lo, s_hi = edges
        self._lo = self.lo if s_lo is None else self.lo - s_lo
        self._hi = self.hi if s_hi is None else self.hi + s_hi
        self.held = s_lo is not None or s_hi is not None
        eps = np.finfo(float).eps

        def floor(edge: float) -> float:
            # The log of the smallest distance from ``edge`` that is still
            # a distinct double.
            return float(np.log(max(np.finfo(float).tiny, eps * abs(edge))))

        if np.isfinite(self.lo) and np.isfinite(self.hi):
            self.kind = "logit"
            log_width = float(np.log(self._hi - self._lo))
            # expit rounds to 1 above -log(eps): 36.04 at most.
            self.ends = (
                floor(self._lo) - log_width,
                min(-float(np.log(eps)), log_width - floor(self._hi)),
            )
        elif np.isfinite(self.lo):
            self.kind = "log"
            self.ends = (floor(self._lo), _LN_MAX)
        elif np.isfinite(self.hi):
            self.kind = "neglog"
            self.ends = (-_LN_MAX, -floor(self._hi))
        else:
            self.kind = "identity"
            self.ends = (-_FLOAT_MAX, _FLOAT_MAX)
        if self.held:
            self.ends = (
                self.ends[0] if s_lo is None else self.to_u(self.lo),
                self.ends[1] if s_hi is None else self.to_u(self.hi),
            )

    def to_u(self, theta: float) -> float:
        with np.errstate(all="ignore"):
            if self.kind == "log":
                return float(np.log(theta - self._lo))
            if self.kind == "neglog":
                return float(-np.log(self._hi - theta))
            if self.kind == "logit":
                return float(
                    np.log(theta - self._lo) - np.log(self._hi - theta)
                )
        return float(theta)

    def from_u(self, u: float) -> float:
        if self.held:
            # Held to the space: at or beyond the edge's end of the
            # coordinate the parameter is the edge exactly (the
            # exponential there is ``s`` less its rounding, not 0)
            s_lo, s_hi = self.edges
            if s_lo is not None and u <= self.ends[0]:
                return self.lo
            if s_hi is not None and u >= self.ends[1]:
                return self.hi
            return float(min(max(self._from_u(u), self.lo), self.hi))
        return self._from_u(u)

    def _from_u(self, u: float) -> float:
        # Plain numpy where the exponential cannot overflow: the searches
        # map every point they evaluate, and autograd's wrapper and the
        # error state took longer than the exponential (#519).
        if self.kind == "log" and u < _LN_MAX:
            return float(self._lo + onp.exp(u))
        if self.kind == "neglog" and -u < _LN_MAX:
            return float(self._hi - onp.exp(-u))
        with np.errstate(all="ignore"):
            if self.kind == "log":
                return float(self._lo + np.exp(u))
            if self.kind == "neglog":
                return float(self._hi - np.exp(-u))
            if self.kind == "logit":
                return float(self._lo + (self._hi - self._lo) * expit(u))
        return float(u)

    def slope(self, theta: float) -> float:
        """d theta / d u at ``theta``."""
        if self.kind == "log":
            return float(theta - self._lo)
        if self.kind == "neglog":
            return float(self._hi - theta)
        if self.kind == "logit":
            return float(
                (theta - self._lo) * (self._hi - theta) / (self._hi - self._lo)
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
        # Where the walk read the profile as level (``_lr_levels_off``),
        # and the side it walks: beyond, a point is solved from the walk's
        # own points alone (``level_from``)
        self.level_at: float | None = None
        self.level_side = 0.0
        # The last solve's lowest minimum where the likelihood's guard
        # binds, where lower than the minimum it took (else None)
        self.guarded_low: float | None = None

    def mark_level(self, w: float | None, direction: float) -> None:
        """Where a walk read the profile as level, on its side; ``None``
        clears it (the walk's last point, at the data's limit or the end
        of the coordinate, is solved from the estimate too)."""
        if w is None:
            self.level_at = None
        elif self.level_at is None:
            self.level_at, self.level_side = float(w), float(direction)

    def beyond_level(self, w: float) -> bool:
        """Whether ``w`` is beyond where the walk read the profile as
        level, on its side."""
        return self.level_at is not None and bool(
            self.level_side * (w - self.level_at) > 0
        )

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
                # (out of reach of a double far out: no start)
                with np.errstate(over="ignore", invalid="ignore"):
                    slope = (near - self.u[order[1]]) / (w0 - w1)
                    line = near + slope * (w - w0)
                if np.all(np.isfinite(line)):
                    out.append(line)
        return out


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
    """Whether, over the last three steps of a walk, the deviance ``ds``
    (at ``ws``) has risen ever more slowly per unit of the coordinate, and
    a straight line at the latest of those rates stays below ``crit`` all
    the way to ``end``: where dev's walk stopped, reading the side as the
    edge (the levelling off #1687 withdrew, which extrapolated a level
    profile). It now stops nothing: beyond it a walk's points are solved
    from its own points alone (``_lr_walk``'s ``level``)."""
    if len(ds) < 4:
        return False
    with np.errstate(all="ignore"):
        h = np.abs(np.diff(ws[-4:]))
        rate = np.maximum(np.diff(ds[-4:]), 0.0) / h
        slowing = np.all(rate[1:] <= rate[:-1] + _LR_NOISE / h[1:])
        reach = ds[-1] + rate[-1] * abs(end - ws[-1]) + _LR_NOISE
    return bool(slowing and reach < crit)


def _lr_walk(
    deviance: Callable[[float], float],
    w_hat: float,
    step: float,
    direction: float,
    crit: float,
    end: float,
    stop: float | None = None,
    d_hat: float = 0.0,
    max_steps: int = 80,
    limit: float | None = None,
    far: Callable[[float], bool] | None = None,
    level: Callable[[float | None], None] | None = None,
) -> tuple[str, float]:
    """Walk out from ``w_hat`` to where ``deviance`` first reaches ``crit``.

    Steps of ``step``, growing by 1.6 each time, bracket the crossing; the
    bracket is walked again in eight equal steps (a long step can lose the
    valley the profile's minimum follows, and overstate the deviance: an
    ExpoWeibull ``mu`` bound of 1e-3 where the deviance falls to 0.3 at
    1e-4), and ``brentq`` solves the first of them to reach ``crit``.
    Returns ``("root", w)``; ``("stop", stop)`` when the walk reaches
    ``stop`` (a data-derived limit, beyond which the likelihood is 0)
    below ``crit``; ``("edge", end)`` when it reaches ``end``, the end of
    the coordinate, with the deviance below ``crit`` there; and
    ``("steps", w)`` otherwise, ``w`` the last point walked below
    ``crit``: still below it after ``max_steps`` steps, or the deviance
    not solved beyond ``w`` (not finite, or a crossing in noise; see
    *Resolution*); ``("limit", end)`` when it has reached the side's
    limit (below); and ``("above", w)`` at the first point ``w`` where the
    profile rises above the fitted maximum (below); ``("fail", nan)``
    where the deviance is not finite at the first step, with no point
    solved past the estimate. ``d_hat`` is the deviance at ``w_hat``: 0
    at the estimate. ``far``, where given, says whether a point walked is
    beyond where a crossing could be shown (a model with no likelihood at
    50 digits to check one, ``_lr_far_test``): the walk stops there, as
    ``"steps"``. ``level``, where given, is told the first point walked
    past where dev's walk stopped on a profile levelling off
    (``_lr_levels_off``): the side's points beyond it are solved from the
    walk's own points alone, not also from the estimate, whose search
    there was 93% of a flat profile's time and never lower (a joint
    frailty model's ``alpha``, level at 2.96 out to 1e8). Its last point,
    at ``stop`` or ``end``, is solved from the estimate too (``level``
    told ``None``): there the search from the estimate is the one that
    finds a profile rising above the fitted maximum (an offset
    LogNormal's ``gamma`` at its first failure, 7.411).

    *Above the maximum.* The searches refuse a likelihood above the fit's
    maximum by more than the noise (``_lr_neg_ll``), and a profile that
    rises above it reads as the deviance at that wall, ``-_LR_NOISE``,
    out to wherever the arithmetic gives way. There the side is the edge
    of the space: the profile is below the fit's own deviance, so it has
    not crossed, and no value beyond is excluded (an offset Gamma's
    ``beta``, whose profile leaves for the corner at the first failure,
    where the likelihood is unbounded, Smith 1985: dev read noise there
    as a crossing at 0.0898, or found none).

    *Limit.* Where the side runs to a limit of the family (the model it
    tends to at the edge: ``limit``, its deviance), a walk whose last point
    is within ``_LR_RESOLVED`` of that deviance, as is the profile a tenth
    of the last step beyond it, has reached it, and with it below
    ``crit`` the side is the edge: the walk stops there,
    before the arithmetic loses the profile further out and reads noise
    as a crossing (a NegativeBinomial ``r``, whose deviance tends to the
    shifted Poisson's 2.3451, crossed 3.84 at 5.7e15, where ``p`` is 1
    less 5.6e-16, which no double holds; a Littlewood-Verrall ``alpha``
    read 2.75 a step beyond a point on its limit, and noise from there).
    A crossing before it, where the profile rises above ``crit`` and comes
    back down to the limit, is the first crossing, and is the bound: on
    the way up the profile passes the limit's deviance steeply, and the
    point beyond does not confirm it.

    The bound is the first crossing (Cox and Hinkley 1974 §9.3), and a
    side is the edge of the space only where the deviance is shown below
    ``crit`` up to it. The walk does not extrapolate a profile that looks
    level to the edge: three level readings say nothing about the profile
    beyond (a restoration factor ``q`` of 3e-16, walked up from the finite
    end of its log coordinate, is level to 1e-14 for steps out to 1e-13,
    and crosses 3.84 at 0.1406, #1687). Where the walk does not reach the
    end, the side search (``_lr_param_side``) decides at it, by the
    deviance there or the family's limit (``_lr_edge_limit``): below
    ``crit``, the edge; at or above it, the crossing between; otherwise an
    open side, with a warning.

    *Resolution.* A root is checked: the deviance a hair either side of
    it (``_LR_HAIR``) must be within ``_LR_RESOLVED`` of ``crit``, beyond
    what its slope over the bracket moves it. Far out along a flat
    profile the searches can no longer solve the deviance (the
    likelihood's valley grows too narrow for them: a Gamma with an offset,
    whose deviance tends to the Normal's as ``alpha`` grows, at an
    ``alpha`` of 1e11 and an offset of -1e6), and returned values a few
    tenths apart at points 1e-9 apart; a crossing found there was noise,
    wherever the platform's last bits put it (an 80% bound of 2e11, 7e11,
    1.6e12 or infinity). Such a walk returns ``("steps", w)`` from the
    points before the noise.
    """
    walk = _LRWalkState(deviance, w_hat, d_hat, crit, end, limit)
    ws, ds = walk.ws, walk.ds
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
        if (at_stop or at_end) and level is not None:
            level(None)
        dev = walk.dev_at(w)
        if dev >= crit or walk.above(dev):
            out, dev = walk.rebracket(w)
            if out is not None:
                return out
            # The far end, solved again from the steps before it, is
            # below crit after all: the walk goes on from it.
        if not np.isfinite(dev):
            return walk.unsolved()
        if at_stop:
            return "stop", float(w)
        if at_end:
            return "edge", float(end)
        ws.append(w)
        ds.append(dev)
        if walk.at_limit():
            return "limit", float(end)
        if far is not None and far(w):
            return "steps", float(w)
        if level is not None and _lr_levels_off(ws, ds, end, crit):
            level(w)
    return "steps", float(ws[-1])


class _LRWalkState:
    """A likelihood-ratio walk's points and its tests on them
    (``_lr_walk``): the points walked (``ws``, ``ds``) and every deviance
    solved (brentq starts from the bracket's ends, which the walk has
    solved)."""

    def __init__(
        self,
        deviance: Callable[[float], float],
        w_hat: float,
        d_hat: float,
        crit: float,
        end: float,
        limit: float | None,
    ) -> None:
        self.deviance = deviance
        self.crit, self.end, self.limit = crit, end, limit
        self.ws, self.ds = [w_hat], [d_hat]
        self.solved: dict[float, float] = {float(w_hat): float(d_hat)}

    def dev_at(self, v: float) -> float:
        v = float(v)
        if v not in self.solved:
            self.solved[v] = self.deviance(v)
        return self.solved[v]

    def f(self, v: float) -> float:
        d = self.dev_at(v)
        return (_LR_UNREACHABLE if d == np.inf else d) - self.crit

    @staticmethod
    def above(d: float) -> bool:
        # Below the fit's own deviance by more than half the noise: at the
        # searches' wall (see ``_lr_walk``'s *Above the maximum*)
        return bool(d < -0.5 * _LR_NOISE)

    def unsolved(self) -> tuple[str, float]:
        # The deviance not finite: beyond the points solved, an open side
        # (``"steps"``); with none solved past the estimate, a failure
        if len(self.ws) > 1:
            return "steps", float(self.ws[-1])
        return "fail", np.nan

    def at_limit(self) -> bool:
        # The last point walked within ``_LR_RESOLVED`` of the side's limit,
        # below crit, and the profile there too a tenth of the last step on
        # (see ``_lr_walk``'s *Limit*)
        limit, ws, ds = self.limit, self.ws, self.ds
        if limit is None or not limit < self.crit:
            return False
        if not abs(ds[-1] - limit) <= _LR_RESOLVED:
            return False
        on = ws[-1] + 0.1 * (ws[-1] - ws[-2])
        return bool(abs(self.dev_at(on) - limit) <= _LR_RESOLVED)

    def rebracket(self, w: float) -> tuple[tuple[str, float] | None, float]:
        """Walk the bracket from the last point to ``w`` again, in eight
        steps from its near end: a crossing before the far end, or before
        the wall, is the first. Returns the walk's outcome, where the
        bracket decides it, and the deviance at ``w`` (as solved again)."""
        ws, ds, f = self.ws, self.ds, self.f
        dev = np.nan
        for v in np.linspace(ws[-1], w, 9)[1:]:
            dev = self.dev_at(v)
            if self.above(dev):
                return ("above", float(v)), dev
            if dev >= self.crit:
                if f(ws[-1]) >= 0:
                    # A start on the boundary (``d_hat`` at crit).
                    return ("root", float(ws[-1])), dev
                a, b = sorted((ws[-1], v))
                try:
                    root = brentq(f, a, b, xtol=1e-9, rtol=1e-9)
                except ValueError:
                    return ("fail", np.nan), dev
                # (f is the deviance less crit: 0 at the root)
                slope = abs(f(b) - f(a)) / (b - a)
                if not _lr_steady(f, float(root), 0.0, slope):
                    return ("steps", float(ws[-1])), dev
                return ("root", float(root)), dev
            if not np.isfinite(dev):
                return self.unsolved(), dev
            if v != w:
                ws.append(float(v))
                ds.append(dev)
                if self.at_limit():
                    return ("limit", float(self.end)), dev
        return None, dev


# The profile path, as the extended searches and the contour use it.
LRPath = _LRPath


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


def finite_gradient(
    f: Callable[..., Any], u: npt.NDArray, rel_step: float = 1e-6
) -> npt.NDArray:
    """The gradient of ``f`` at ``u`` by differences, in steps of
    ``rel_step`` and then a hundredth of the step before, until two
    agree to 1e-4 (down to 1e-6 of ``rel_step``), with one-sided
    differences (forward, else backward) in a coordinate where the
    central one is not finite. Near the edge of a model's support the
    likelihood bends so sharply that differences in steps of 1e-8 cross
    the edge or are off by their own size (a WeibullAH whose hazard at a
    failure is 4e-8 from 0): steps that resolve the bend agree."""
    f0 = None
    previous: npt.NDArray | None = None
    h_rel = rel_step
    grad = onp.full(len(u), onp.nan)
    for _ in range(4):
        grad = central_gradient(f, u, h_rel)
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


def _cone_weights(
    A: npt.NDArray, g: npt.NDArray
) -> tuple[npt.NDArray, float] | None:
    """The non-negative least squares of ``g`` on the columns of ``A``
    (``scipy.optimize.nnls``): the weights and the residual, or ``None``
    where it stops at its iteration cap without them (it raises
    ``RuntimeError`` there), so that a caller never takes an unfinished
    fit as a stationary point."""
    try:
        weights, residual = nnls(A, g)
    except RuntimeError:
        return None
    return weights, float(residual)


def guarded_support(
    support: Callable[[npt.NDArray], npt.NDArray], theta_hat: npt.NDArray
) -> Callable[[npt.NDArray], npt.NDArray]:
    """``support`` with nan in every entry where it raises an
    ``ArithmeticError`` (a constraint computed in Python floats that
    overflows far out), so that every check of a point against it reads
    such a point as off the support, as it reads a nan, and never
    raises. (The entries are as many as at the estimate,
    ``theta_hat``.)"""
    size = len(onp.atleast_1d(onp.asarray(support(theta_hat), dtype=float)))

    def guarded(theta: npt.NDArray) -> npt.NDArray:
        try:
            return support(theta)
        except ArithmeticError:
            return onp.full(size, onp.nan)

    return guarded


def lr_gradient_in(
    model: Any,
    theta: npt.NDArray,
    free: list[int],
    coords: list[_LRCoord],
) -> npt.NDArray | None:
    """The model's exact gradient of the negative log-likelihood at
    ``theta`` (``_lr_neg_ll_gradient``) in the search coordinates
    ``coords`` of the parameters ``free``; ``None`` where it gives none,
    or where it is not finite."""
    try:
        g = model._lr_neg_ll_gradient(theta)
    except ArithmeticError:
        # (computed in Python floats, overflowing far out: none there)
        return None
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
    theta = np.asarray(model.params, dtype=float)
    sd = model._lr_wald_sd_u(coords, free, theta)
    if sd is None:
        return None
    adjust = model._lr_problem().search_sd()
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


class _PsiBoundSearch:
    """The search for the likelihood-ratio bounds on one function of the
    free core parameters, ``psi_of(theta)``, for
    ``LikelihoodRatioSearches._cb_lr_psi_bounds``.

    A bound is the extreme of psi over the likelihood region
    ``{deviance <= crit}``, searched in ``box`` in the search coordinates
    ``u`` of the free parameters (see ``_LRCoord``). Each side is tried
    in turn, cheapest first, until an answer checks out:

    1. ``from_trace``: from the traced point of a two-parameter region
       where psi is most extreme (``_lr_trace``);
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
        # The negative log-likelihood at each point asked for
        # (``nll_of``), with the point: with ``psi_kept``, every point the
        # searches evaluated both at (``inside_extreme``).
        self.nll_seen: dict[bytes, tuple[npt.NDArray, float]] = {}
        # The searches' scale (``_wald_sd``): ``solve`` and the search
        # from the trace run in z, u = u_hat + scale z.
        self.scale = _wald_sd(model, self.coords, free)
        self.last_status = 0
        # A point of the region beyond the answer ``checks_out`` found.
        self.beyond: npt.NDArray | None = None
        # Whether the last ``extreme_far`` converged; the answers whose
        # search did not; and the sides whose bound is such an answer.
        self.converged = True
        self.fd_step = _LR_FD_STEP
        self.unsettled: set[float] = set()
        self.unsettled_sides: set[float] = set()
        # The point ``settle`` last ended at (``None`` where it kept the
        # answer as it was)
        self.settled_at: npt.NDArray | None = None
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
        nll = nll if np.isfinite(nll) else np.inf
        point = np.array(u, dtype=float)
        self.nll_seen[point.tobytes()] = (point, float(nll))
        return nll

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
            try:
                psi = float(self.psi_of(self.theta_of(u)))
            except ArithmeticError:
                # (a function computed in Python floats that overflows
                # far out, a Wiener process's sigma**2: no value there)
                psi = np.nan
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
        return lr_gradient_in(
            self.model, self.theta_of(u), self.free, self.free_coords
        )

    def dev_gradient(
        self, u: npt.NDArray, h: float = _LR_FD_FINE, resolved: bool = True
    ) -> npt.NDArray:
        """The gradient of ``dev_u`` at ``u``: the model's exact one
        (``nll_grad_u``) where it gives one, else central differences in
        steps of ``h``; on a model with a support (``resolved``), or where
        those are not finite, in steps that resolve the bend of the
        likelihood near the edge of the support (``finite_gradient``).
        (Settled so, a WeibullAH's 1e-6 one-sided lower bound on
        ``hf(2)`` reached 7.36025e-5, the region's extreme; in steps of
        1e-8 it stopped at 7.36062e-5, a corner of the support beside
        it.)"""
        g = self.nll_grad_u(u)
        if g is None:
            if resolved and self.support is not None:
                return finite_gradient(self.dev_u, u, h)
            g = central_gradient(self.dev_u, u, h)
            if not onp.all(onp.isfinite(g)):
                return finite_gradient(self.dev_u, u, h)
            return g
        return 2.0 * g

    def dev_grad_u(self, u: npt.NDArray) -> npt.NDArray | None:
        """The gradient of ``dev_u`` at ``u``, autograd's through the
        lean likelihood (the model's ``_lr_lean_ll_gradient``); ``None``
        without one, or where it is not finite."""
        if self.model._lr_lean_data() is None:
            return None
        theta = self.theta_of(u)
        try:
            with np.errstate(all="ignore"):
                g = self.model._lr_lean_ll_gradient(theta)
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
        at_fit = self._fresh_nll_at_fit()
        lower, upper = self._run(want_lower, want_upper, seeds, trace)
        if np.isfinite(at_fit) and not self._same_at_fit(at_fit):
            # The likelihood the search moved over is not the one it
            # started from: it keeps state between evaluations, and the
            # search left it broken. Its answers mean nothing; refused.
            warn_likelihood_changed(at_fit, self._fresh_nll_at_fit())
            return np.nan, np.nan
        return lower, upper

    def _fresh_nll_at_fit(self) -> float:
        """The negative log-likelihood at the fit, evaluated afresh (not
        the searches' memo, ``_lr_raw_neg_ll``); ``nan`` where it cannot
        be."""
        try:
            with np.errstate(all="ignore"):
                value = float(self.model._lr_full_neg_ll(self.theta_hat))
        except (
            ArithmeticError,
            ValueError,
            NotImplementedError,
            onp.linalg.LinAlgError,
        ):
            return np.nan
        return value if np.isfinite(value) else np.nan

    def _same_at_fit(self, before: float) -> bool:
        """Whether the likelihood at the fit, evaluated afresh, is still
        ``before``: to 1e-4 (a deviance of 2e-4, which moves no bound by
        more than the searches' own tolerances), or 1e-8 of it. A
        likelihood with an inner optimisation started from where the last
        one ended (a joint model's modes) moves by its own tolerance; one
        left broken moves by far more, or is not finite."""
        after = self._fresh_nll_at_fit()
        return bool(
            np.isfinite(after)
            and abs(after - before) <= max(1e-4, 1e-8 * abs(before))
        )

    def _run(
        self,
        want_lower: bool,
        want_upper: bool,
        seeds: list[list[npt.NDArray]],
        trace: list[npt.NDArray] | None,
    ) -> tuple[float, float]:
        """``run``, without its check of the likelihood at the fit."""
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

        # Each side is searched from the state the setup leaves, never from
        # what the other side's search found, so that a side's bound is the
        # same whether the other side was asked for or not. (The upper side
        # took a point of the region the lower side's search had evaluated,
        # beyond the upper side's own first crossing, as its bound: a
        # LogNormalAH's 1e-10 upper bound on hf(13.81) was 2.1602 two-sided
        # and 1.2109, the crossing, one-sided.)
        setup = self._side_state()
        lower = upper = np.nan
        if want_lower:
            lower = self.solve_side(-1.0)
        if want_upper:
            if want_lower:
                self._restore_side_state(setup)
            upper = self.solve_side(1.0)
        return lower, upper

    def _side_state(self) -> dict[str, Any]:
        """What one side's search changes: the points known and
        evaluated, the answers checked, and the state of the last
        search. (``unsettled_sides`` is not: it reports each side.)"""
        return {
            "known": list(self.known),
            "reached": list(self.reached),
            "walks": [list(walk) for walk in self.walks],
            "ladder_ids": set(self.ladder_ids),
            "psi_kept": dict(self.psi_kept),
            "nll_seen": dict(self.nll_seen),
            "unsettled": set(self.unsettled),
            "checked": dict(self.checked),
            "beyond": self.beyond,
            "converged": self.converged,
            "fd_step": self.fd_step,
            "last_status": self.last_status,
            "settled_at": self.settled_at,
        }

    def _restore_side_state(self, state: dict[str, Any]) -> None:
        """``state`` (``_side_state``) as the search's, copied again."""
        fresh = dict(state)
        fresh["known"] = list(state["known"])
        fresh["reached"] = list(state["reached"])
        fresh["walks"] = [list(walk) for walk in state["walks"]]
        fresh["ladder_ids"] = set(state["ladder_ids"])
        fresh["psi_kept"] = dict(state["psi_kept"])
        fresh["nll_seen"] = dict(state["nll_seen"])
        fresh["unsettled"] = set(state["unsettled"])
        fresh["checked"] = dict(state["checked"])
        for name, value in fresh.items():
            setattr(self, name, value)

    def _wald_scale(self) -> None:
        """The first step (the Wald standard error on the psi scale) and
        the Cholesky factor of the Wald covariance."""
        cov_u = self.model._lr_wald_cov_u(
            self.coords, self.free, self.theta_hat
        )
        step = np.nan
        if cov_u is not None:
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

        The search starts from the level's own points alone, never from
        another query's answer, so a bound depends only on its function,
        query, level and side, not on what was asked before it.
        """
        if self.traced is None:
            return None
        u_hat, crit = self.u_hat, self.crit
        top_psi, top_u = max(self.traced, key=lambda k: direction * k[0])
        quick = self.direct(
            direction, self.model._lr_start(top_u, self.box), scaled=True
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
            # The walk's points held in the box, as ``_take_walks`` holds
            # them: beyond the other parameters' intervals a profile's
            # minimum can be in another piece of the region (an offset
            # Gamma's rate walked down to 0 found it with the offset on
            # the first failure, where the likelihood is unbounded, and
            # its qf(0.5) upper bound was 29.43 where the piece that holds
            # the estimate reaches 14.57)
            walk = [
                self.model._lr_start(point, self.box)
                for point in (self.seeds[2 * k + side] if self.seeds else [])
            ]
            deepest = walk[-2:]
            # A side whose walk stopped on reaching its limit (``_lr_walk``'s
            # *Limit*) has reached it, by the walk's own finding, whatever
            # its last two points differ by
            reached = self.model._lr_key(
                self.free[k], self.crit, 1.0 if side else -1.0
            ) in self.model.__dict__.get("_lr_on_limit", {})
            if len(deepest) == 2 and (
                reached
                or abs(self.dev_u(deepest[1]) - self.dev_u(deepest[0]))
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
        ``unsettled_sides``. Never short of a point the searches
        evaluated inside the region (``inside_extreme``): such a point is
        settled from as well as the answer, and the further of the two
        kept. (Settled from the answer alone, a WeibullZeroInflated's
        1e-10 one-sided lower bound on the mean went along the boundary to
        1.9365; from the point inside alone, it stayed at 1.9406.) Where
        the point inside's bound wins but settling left it inside the
        region by more than ``_LR_SHORT`` of deviance, the side is
        unsettled: the searches did not reach the boundary there."""
        answer = self._solve_side(direction)
        if answer in self.unsettled:
            self.unsettled_sides.add(direction)
        return self.stationary_side(
            direction, self._settle_side(direction, answer)
        )

    def _settle_side(self, direction: float, answer: float) -> float:
        """``answer`` settled (``settle``), or the point the searches
        evaluated inside the region beyond it settled, the further (see
        ``solve_side``)."""
        inside = self.inside_extreme(direction, answer)
        settled = self.settle(direction, answer)
        if inside is None:
            return settled
        psi, u = inside
        self.known.append((psi, u))
        at_settled = self.settled_at
        from_inside = self.settle(direction, psi)
        if not direction * (from_inside - settled) > 0:
            self.settled_at = at_settled
            return settled
        # The searches stopped short of the region's extreme there; where
        # settling did not take the point out to the boundary either, the
        # bound is short of it, and the side is said to be unsettled
        # (``warn_unsettled``). (Settling evaluates points as well, and
        # can pass points of the region beyond where it ends, along a
        # valley it creeps out of: a WeibullAH's 1e-10 80% quantile bound,
        # settled at log 5.11569, passed one at 5.11576, and settling from
        # that one passed another further out. Those are not taken.)
        at = u if self.settled_at is None else self.settled_at
        if not self.dev_u(at) >= self.crit - _LR_SHORT:
            self.unsettled_sides.add(direction)
            # (said already: not checked again as a stationary point)
            self.settled_at = None
        return from_inside

    def stationary_side(self, direction: float, bound: float) -> float:
        """``bound``, a side's settled answer, held to the rule every
        answer is (the extreme of psi over the region's piece that holds
        the estimate, #1739): it is checked (``stationary``: on the
        boundary, a constrained stationary point of psi, and no point of
        the region found further out by the probes beside it), or the
        search goes on from it (``direct``, ``extreme_far`` and the
        probes' own steps, ``_crawl``), settled again, and where it still
        is not checked the side is unsettled (``warn_unsettled``), never
        returned as if it were the extreme. (A GoelOkumoto's 9e-11 upper
        bound on ``iif(50)`` was a point of the boundary at ``b`` = 0.0084
        where the intensity was still rising along it, 0.29468 for the
        region's 0.32766, #1864; a WeibullAH's lower bounds on ``hf(2)``
        ended where the model's support and the boundary meet, with the
        hazard still falling along both, 0.0043501 for 0.0041835.)
        """
        x = self.settled_at
        if not np.isfinite(bound):
            return bound
        if self.__dict__.get("_narrower_of") is not None:
            # (the narrower region's answer is a point of the wider one,
            # which is settled and checked there, ``_narrower``)
            return bound
        if x is None:
            # (the point it was found at, where settling kept it as it
            # was, taken into the region where the searches' tolerance
            # left it a hair outside)
            at = next(
                (u for psi, u in reversed(self.known) if psi == bound), None
            )
            x = None if at is None else self._restore(at)
        # A bound with no point of its own (a root of the profile walk
        # whose point was not solved) is not checked: the search goes on
        # from the most extreme point of the region known, and the bound
        # is checked only where that ends beyond it.
        unchecked = x is None
        if x is None:
            inside = [
                (psi, u)
                for psi, u in self.known
                if np.isfinite(psi) and self._in_region(u)
            ]
            if not inside:
                self.unsettled_sides.add(direction)
                return bound
            x = max(inside, key=lambda k: direction * k[0])[1]
        narrowed = False
        for _ in range(_LR_RESUME):
            # (at the end of psi's range, the bound however it was
            # reached: the first answer, or one the search went on to)
            if self._at_range_end(direction, bound, x):
                return self._range_end(direction)
            if self.stationary(direction, x):
                if unchecked:
                    # (the most extreme point known checks out: the bound
                    # is its value where the two agree to the probes'
                    # resolution, else it is not checked)
                    there = float(self.psi_u(x))
                    if abs(there - bound) <= _LR_WITNESS * max(
                        abs(bound), 1e-6
                    ):
                        return there
                    self.unsettled_sides.add(direction)
                return bound
            found = []
            if not narrowed:
                # (once: the narrower region's answer, a point of this
                # one; at the end of psi's range it is the bound)
                narrowed = True
                narrow = self._narrower(direction, bound)
                if narrow is not None:
                    value, at = narrow
                    if self._at_range_end(direction, value, at):
                        return self._range_end(direction)
                    self.known.append((value, at))
                    found.append(value)
            more = self.direct(direction, x)
            if more is not None:
                found.append(more)
            y = self.extreme_far(direction, x, self.crit)
            if y is not None and not self.dev_u(y) <= self.crit:
                back = self.back_onto_boundary(y, self.crit)
                y = (
                    back
                    if back is not None
                    else self.onto_boundary(x, y, self.crit)
                )
            for w in (y, self._crawl(direction, x)):
                if w is not None and self._in_region(w):
                    self.known.append((self.psi_u(w), w))
                    found.append(self.psi_u(w))
            found = [
                v
                for v in found
                if np.isfinite(v)
                and direction * (v - bound)
                > _LR_WITNESS * max(abs(bound), 1e-6)
            ]
            if not found:
                break
            unchecked = False
            further = max(found, key=lambda v: direction * v)
            settled = self.settle(direction, further)
            bound = settled if direction * (settled - further) > 0 else further
            x = self.settled_at
            if x is None:
                # (the point it was found at; none for an answer a check
                # took as one already checked out, ``checks_out``)
                x = next(
                    (u for psi, u in reversed(self.known) if psi == further),
                    None,
                )
                if x is None:
                    self.unsettled_sides.add(direction)
                    return bound
        if self._at_range_end(direction, bound, x):
            return self._range_end(direction)
        if unchecked or not self.stationary(direction, x):
            self.unsettled_sides.add(direction)
        return bound

    def _narrower(
        self, direction: float, bound: float
    ) -> tuple[float, npt.NDArray] | None:
        """The side searched again over the narrower region at the
        critical value with twice the tail (a two-sided bound's at the
        one-sided level; a one-sided bound's at twice its ``alpha_ci``),
        which this region holds: its answer and the point it is at, a
        point of this region, where it is further out than ``bound``;
        else ``None``. Not done for a search that is itself the narrower
        one. (A WeibullAH's two-sided 99% lower bound on ``ff(2)`` at ``Z
        = [0, 1.8]`` stopped at 6.92e-5 and warned, where the one-sided
        bound, over the narrower region, reached 0: the cumulative hazard
        is below 0 at points of both regions, #1879.)"""
        if self.__dict__.get("_narrower_of") is not None:
            return None
        tail = 2.0 * float(ndtr(-onp.sqrt(self.crit)))
        if not 0.0 < tail < 0.5:
            return None
        crit = float(z(1.0 - tail) ** 2)
        narrow = type(self)(
            self.model, self.psi_of, self.free, crit, self.ends, self.box
        )
        narrow.__dict__["_narrower_of"] = self
        # (its warnings are off, and whether it converged is not passed
        # up, because its answer decides nothing here: it is a point of
        # this region, which ``stationary_side`` goes on from, settles
        # and checks itself, or warns; or, at the end of psi's range, a
        # point of the region there, which nothing is beyond.
        # ``test_an_unsettled_narrower_answer_is_checked_by_the_outer_
        # search``)
        with ignoring_warnings(), np.errstate(all="ignore"):
            lower, upper = narrow.run(
                direction < 0, direction > 0, self.seeds, None
            )
        value = lower if direction < 0 else upper
        if not (
            np.isfinite(value)
            and direction * (value - bound)
            > _LR_WITNESS * max(abs(bound), 1e-6)
        ):
            return None
        at = narrow.settled_at
        if at is None:
            at = next(
                (u for psi, u in reversed(narrow.known) if psi == value),
                None,
            )
        if at is None or not self._in_region(at):
            return None
        return value, at

    def _range_end(self, direction: float) -> float:
        """The end of psi's range on the side ``direction``: the bound
        where ``_at_range_end`` holds (within the probes' resolution of
        it, the end itself, which the region reaches as far as they can
        tell)."""
        return float(self.ends[1] if direction > 0 else self.ends[0])

    def _at_range_end(
        self, direction: float, bound: float, x: npt.NDArray
    ) -> bool:
        """Whether ``bound`` is the end of psi's range on its side
        (``ends``: a survival function of 1 where the cumulative hazard at
        the time reaches 0) at ``x``, a point of the region (taken into
        it where the searches' tolerance left it a hair outside): an
        honest edge, which nothing is beyond. To the probes' resolution
        (``_LR_WITNESS`` of the end, where the end is finite), as a
        witness is: no point of the region can be further out than the
        end by more. (A degradation model's ``induced_cb`` on ``ff``,
        searched on ``arctan(z)``, ended 3.7e-11 short of pi/2, where
        ``ff`` is 1.0 exactly, and was said not to have converged; the
        test that its ends of 0 and 1 give no warning failed, #1879's CI
        run.)"""
        end = self.ends[1] if direction > 0 else self.ends[0]
        slack = _LR_WITNESS * max(abs(end), 1e-6) if np.isfinite(end) else 0.0
        if not direction * (bound - end) >= -slack:
            return False
        y = x if self._in_region(x) else self._restore(x)
        return y is not None and direction * (self.psi_u(y) - end) >= -slack

    def settles(self, direction: float, answer: float) -> bool:
        """Whether ``answer`` settles (``settle``) at a point that checks
        out (``stationary``); where it does not, the settled point is kept
        among the points known, so that the bound must reach it. (A root
        of the profile walk, with no point, does not settle.)"""
        settled = self.settle(direction, answer)
        x = self.settled_at
        if x is not None and self.stationary(direction, x):
            return True
        if x is not None and np.isfinite(settled):
            self.known.append((settled, x))
        return False

    def stationary(
        self, direction: float, x: npt.NDArray, confirm: bool = True
    ) -> bool:
        """Whether ``x``, a point of the region where a side's search
        ended, checks out as the extreme of ``direction * psi`` near it:
        the gradient of psi is a combination, with weights of at least 0,
        of the outward normals of the constraints active at ``x`` (the
        deviance at ``crit``; each constraint of the model's support at 0,
        with a weight of its own; a face of the box), to within ``_LR_KKT``
        of its length or the differences' own noise (the Karush-Kuhn-
        Tucker conditions, by non-negative least squares); and, with
        ``confirm``, a probe a step along the directions the active
        constraints leave open (``_witness``) finds no point of the region
        further out. ``False`` where an active constraint's normal or
        psi's gradient is not finite: the point cannot be checked.

        A point where psi still rises along the boundary is not the
        extreme: the searches' checks (``checks_out``) look for a point a
        hair further out from the estimate and from beside the answer,
        and miss one along a boundary that curves away (#1864)."""
        key = (direction, confirm, onp.asarray(x, dtype=float).tobytes())
        kept = self.__dict__.setdefault("_checked_points", {})
        if key not in kept:
            kept[key] = self._stationary(direction, x, confirm)
        return kept[key]

    def _stationary(
        self, direction: float, x: npt.NDArray, confirm: bool
    ) -> bool:
        """``stationary``, not kept."""
        normals = self._active_normals(x)
        if normals is None:
            return False

        # A residual whose move across the region (each coordinate over
        # its width in the box of the parameters' intervals) changes psi
        # by less than the probes' resolution (``_LR_WITNESS`` of psi) is
        # no residual: psi is flat there to that resolution, as it is at
        # an interior stationary point found to an optimiser's tolerance
        # (an Exponential[offset]'s df(13) upper bound, the offset on its
        # edge and lambda at 1/(13 - x_min), residual 1.1e-8 over a width
        # of 0.92, psi -2.72).
        widths = onp.array(
            [
                (
                    hi - lo
                    if lo is not None
                    and hi is not None
                    and np.isfinite(hi - lo)
                    else np.inf
                )
                for lo, hi in self.box
            ]
            if len(self.box) == len(x)
            else onp.full(len(x), np.inf)
        )
        # (and no wider than the region's Wald extent, 2 sqrt(crit)
        # standard errors, where the fit has a covariance; else a unit
        # of the search coordinates, logs where a parameter is positive:
        # a release time's floor at the end of the test, flat to 2e-9 of
        # psi = log 40 over an unbounded box, warned at 0.2)
        if self.chol is not None:
            sd = onp.sqrt(onp.sum(onp.asarray(self.chol, float) ** 2, axis=1))
            if len(sd) == len(x) and onp.all(onp.isfinite(sd)):
                widths = onp.minimum(widths, 2.0 * onp.sqrt(self.crit) * sd)
        widths = onp.where(onp.isfinite(widths), widths, 1.0)
        flat = _LR_WITNESS * max(abs(float(self.psi_u(x))), 1e-6)

        def kkt_holds(g: npt.NDArray, slack: float) -> bool:
            g = onp.asarray(g, dtype=float)
            size = float(onp.sqrt(g @ g))
            if size == 0.0:
                return True
            if self._kkt_residual(normals, g) <= _LR_KKT * size + slack:
                return True
            fitted = (
                _cone_weights(onp.column_stack(normals), g)
                if normals
                else (onp.zeros(0), float(size))
            )
            if fitted is None:
                return False
            r = g - (onp.column_stack(normals) @ fitted[0] if normals else 0.0)
            with np.errstate(all="ignore"):
                across = float(onp.sum(onp.abs(r) * widths))
            return bool(across <= flat)

        g = direction * central_gradient(self.psi_u, x, _LR_FD_STEP)
        if not onp.all(onp.isfinite(g)):
            return False
        kkt = kkt_holds(g, 0.0)
        if not kkt:
            # (the differences' noise, how far the gradient moves with its
            # step, as slack: a Wiener process's survival function is
            # computed to so few digits that it moves by 3% of its length;
            # and the finer steps)
            coarse = direction * central_gradient(self.psi_u, x, _LR_FD_COARSE)
            fine = direction * central_gradient(self.psi_u, x, _LR_FD_FINE)
            if onp.all(onp.isfinite(coarse)) and onp.all(onp.isfinite(fine)):
                noise = float(onp.linalg.norm(g - coarse))
                kkt = kkt_holds(g, noise) or kkt_holds(fine, 0.0)
        if not kkt:
            return False
        return not confirm or self._witness(direction, x) is None

    @staticmethod
    def _kkt_residual(normals: list, g: npt.NDArray) -> float:
        """How far ``g`` is from the cone of ``normals`` (non-negative
        least squares); ``|g|`` without normals."""
        if not normals:
            return float(onp.sqrt(g @ g))
        fitted = _cone_weights(onp.column_stack(normals), g)
        if fitted is None:
            # (the least squares stopped at its iteration cap: the point
            # is not shown to be stationary, so it is not checked)
            return np.inf
        return float(fitted[1])

    def _witness(self, direction: float, x: npt.NDArray) -> npt.NDArray | None:
        """A point of the region near ``x`` where ``direction * psi`` is
        further out than at ``x`` by more than ``_LR_WITNESS`` of psi, or
        ``None``: steps of 1e-2 down to 1e-7 (of the coordinates beyond 1)
        along the part of psi's gradient the active constraints leave open
        (its residual from their cone of normals), and both ways along
        each direction they leave free (the null space of their normals:
        along the boundary and the support's edge where both are active,
        where the function can fall away to second order from a point the
        first-order conditions hold at), each taken back into the region
        (``_restore``)."""
        psi0 = self.psi_u(x)
        normals = self._active_normals(x)
        if normals is None or not np.isfinite(psi0):
            return None
        g = onp.asarray(
            direction * central_gradient(self.psi_u, x, _LR_FD_STEP), float
        )
        if not onp.all(onp.isfinite(g)):
            return None
        directions = []
        if normals:
            A = onp.column_stack(normals)
            fitted = _cone_weights(A, g)
            # (where the least squares stopped at its iteration cap, every
            # constraint is taken as binding and the whole gradient is
            # probed along: more probes, never fewer)
            weights = fitted[0] if fitted is not None else onp.ones(A.shape[1])
            t = g - A @ weights if fitted is not None else g
            # (the directions the constraints that bind, those with a
            # weight, leave free: one near its edge with none is not in
            # the way)
            binding = A[:, weights > 1e-12 * max(float(weights.max()), 1e-300)]
            if binding.shape[1] == 0:
                binding = A
            _, sv, vt = onp.linalg.svd(binding.T)
            rank = int(onp.sum(sv > 1e-10 * max(1.0, float(sv[0]))))
            for v in vt[rank:]:
                # (the way psi's gradient leans first)
                lean = 1.0 if float(v @ g) >= 0 else -1.0
                directions += [lean * v, -lean * v]
        else:
            t = g
        size = float(onp.sqrt(t @ t))
        if onp.isfinite(size) and size > 0:
            directions.insert(0, t / size)
        scale = max(1.0, float(onp.max(onp.abs(x))))
        gain = _LR_WITNESS * max(abs(psi0), 1e-6)
        steps = [
            (d, step * scale)
            for d in directions
            for step in (1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7)
        ]
        # Onto the edge of each support constraint taken as active, the
        # distance it is from it: a point 4e-8 from the edge where the
        # extreme is on it (a WeibullAH's 95% one-sided lower bound on
        # hf(2), 8e-6 short).
        if self.support is not None:
            support = self.support

            def edge(u: npt.NDArray) -> npt.NDArray:
                with np.errstate(all="ignore"):
                    return onp.asarray(support(self.theta_of(u)), dtype=float)

            at = edge(x)
            rows = central_jacobian(edge, x, _LR_FD_FINE)
            with np.errstate(all="ignore"):
                lengths = onp.sqrt(onp.sum(rows * rows, axis=1))
            reach = self._reach(at, rows)
            on = self.dev_u(x) >= self.crit - _LR_SHORT
            gd = (
                onp.asarray(self.dev_gradient(x, resolved=True), dtype=float)
                if on
                else None
            )
            for k in onp.flatnonzero((reach > 0) & (reach <= _LR_ACTIVE)):
                if not (onp.all(onp.isfinite(rows[k])) and lengths[k] > 0):
                    continue
                # (the least move that takes constraint k to 0 and keeps
                # the deviance as it is, to first order)
                M = onp.vstack([rows[k]] + ([gd] if gd is not None else []))
                rhs = onp.array([-at[k]] + ([0.0] if gd is not None else []))
                if not onp.all(onp.isfinite(M)):
                    continue
                move = onp.linalg.lstsq(M, rhs, rcond=None)[0]
                size = float(onp.sqrt(move @ move))
                if onp.isfinite(size) and size > 0:
                    steps += [(move / size, f * size) for f in (1.0, 0.5)]
        supported = self.support is not None
        on = self.dev_u(x) >= self.crit - _LR_SHORT
        gd, slope = onp.zeros(len(x)), 0.0
        if not supported and on:
            gd = onp.asarray(self.dev_gradient(x), dtype=float)
            slope = float(onp.sqrt(gd @ gd))
            if not (onp.isfinite(slope) and slope > 0):
                return None
        for d, length in steps:
            if supported:
                y = self._restore(x + length * d)
            elif on:
                # (onto the boundary along its normal at x: Newton's
                # steps on the deviance alone)
                y = self._onto_boundary_along(
                    x + length * d, gd / slope, slope
                )
            else:
                y = self.model._lr_start(x + length * d, self.box)
                y = y if self._in_region(y) else None
            if y is not None and direction * (self.psi_u(y) - psi0) > gain:
                return y
        return None

    def _crawl(self, direction: float, x: npt.NDArray) -> npt.NDArray | None:
        """The probes' steps (``_witness``) taken one after another from
        ``x`` for as long as each finds a point further out, at most
        ``_LR_CRAWL`` of them: where the searches stall at the corner of
        the boundary and the model's support, the way out along both. The
        last point, or ``None`` where the first step finds none."""
        y = None
        at = x
        for _ in range(_LR_CRAWL):
            step = self._witness(direction, at)
            if step is None:
                break
            y = at = step
        return y

    def _in_region(self, y: npt.NDArray) -> bool:
        """Whether ``y`` is a point of the region: its deviance at most
        ``crit`` and, where the model has one, on its support."""
        if not self.dev_u(y) <= self.crit:
            return False
        if self.support is not None:
            with np.errstate(all="ignore"):
                edge = onp.asarray(self.support(self.theta_of(y)), float)
            if not onp.all(edge >= 0):
                return False
        return True

    def _restore(self, y: npt.NDArray) -> npt.NDArray | None:
        """``y`` taken back into the region by Gauss-Newton steps on the
        constraints it breaks (the deviance above ``crit``, each
        constraint of the model's support below 0) together, the least
        move that meets them all to first order, so that a step along
        their edges comes back onto them rather than off along one alone;
        ``None`` where eight steps do not."""
        y = self.model._lr_start(onp.asarray(y, dtype=float), self.box)
        support = self.support

        def edge(u: npt.NDArray) -> npt.NDArray:
            assert support is not None
            with np.errstate(all="ignore"):
                return onp.asarray(support(self.theta_of(u)), dtype=float)

        for _ in range(8):
            if self._in_region(y):
                return y
            rows, values = [], []
            if support is not None:
                at = edge(y)
                broken = onp.flatnonzero(~(at >= 0))
                if broken.size:
                    jac = central_jacobian(edge, y, _LR_FD_FINE)
                    for k in broken:
                        rows.append(-jac[k])
                        values.append(-at[k] + 1e-12)
            excess = self.dev_u(y) - self.crit
            if not rows or (onp.isfinite(excess) and excess > 0):
                if not onp.isfinite(excess):
                    return None
                if excess > 0:
                    rows.append(
                        onp.asarray(self.dev_gradient(y, resolved=True), float)
                    )
                    values.append(excess + 1e-13)
            if not rows:
                return None
            J = onp.vstack(rows)
            if not onp.all(onp.isfinite(J)):
                return None
            move = onp.linalg.lstsq(J, onp.asarray(values), rcond=None)[0]
            y = self.model._lr_start(y - 1.000001 * move, self.box)
        return y if self._in_region(y) else None

    def _reach(self, at: npt.NDArray, rows: npt.NDArray) -> npt.NDArray:
        """Each constraint of the model's support's distance from 0, to
        first order (its value ``at`` over the length of its gradient
        ``rows``), in the coordinates the searches run in (``scale``, the
        Wald standard errors in the search coordinates), where SLSQP holds
        it to its tolerance. (Measured in the search coordinates
        themselves, a WeibullAH's constraints at 0.73 and 0.82 of a
        cumulative hazard, whose gradients a coefficient of 6e-6 makes
        1e5 long, counted as active at its 1e-6 two-sided lower bound on
        ``hf(2)``; with the deviance and the one at 0 they left no
        direction free, and the hazard still fell along the corner of
        the two, 1.6e-6 of itself further out, #1879.)"""
        scale = self.scale
        if scale is not None:
            rows = rows * onp.asarray(scale, dtype=float)
        with np.errstate(all="ignore"):
            return at / onp.sqrt(onp.sum(rows * rows, axis=1))

    def _active_normals(self, x: npt.NDArray) -> list | None:
        """The outward normals of the constraints active at ``x`` (see
        ``stationary``), or ``None`` where one is not finite."""
        normals = []
        if self.dev_u(x) >= self.crit - _LR_SHORT:
            normals.append(
                onp.asarray(self.dev_gradient(x, resolved=True), dtype=float)
            )
        if self.support is not None:
            support = self.support

            def edge(u: npt.NDArray) -> npt.NDArray:
                with np.errstate(all="ignore"):
                    return onp.asarray(support(self.theta_of(u)), dtype=float)

            at = edge(x)
            rows = central_jacobian(edge, x, _LR_FD_FINE)
            reach = self._reach(at, rows)
            for i in onp.flatnonzero(~(reach > _LR_ACTIVE)):
                normals.append(-onp.asarray(rows[i], dtype=float))
        for k, (b_lo, b_hi) in enumerate(self.box):
            # (a face the point is on to the searches' rounding: a
            # Uniform's region is a triangle whose extremes are its
            # corners, on two faces of the box)
            if b_lo is not None and x[k] <= b_lo + 1e-9 * max(1.0, abs(b_lo)):
                normals.append(-onp.eye(len(x))[k])
            if b_hi is not None and x[k] >= b_hi - 1e-9 * max(1.0, abs(b_hi)):
                normals.append(onp.eye(len(x))[k])
        if normals and not onp.all(onp.isfinite(onp.column_stack(normals))):
            return None
        return normals

    def inside_extreme(
        self, direction: float, answer: float
    ) -> tuple[float, npt.NDArray] | None:
        """The point the searches evaluated (psi and the likelihood both,
        ``psi_kept`` and ``nll_seen``) furthest out on ``direction``,
        beyond a finite ``answer`` by more than the checks' hair
        (``_lr_hair``: within it the searches take two answers as the same
        extreme, and settling from such a point only moves the answer by
        rounding), that is in the region: its deviance at most ``crit``
        (not the searches' ``crit + _LR_NOISE``: a point that far out is
        past the boundary, and ``settle`` takes it back only within the
        hair, so four zero-inflated 80% bounds ended 4e-7 to 1e-6 of
        deviance outside the region), on the model's support, and inside
        the box of the parameters' intervals, so in the piece of the
        region that holds the estimate (``_lr_region``). A point is taken
        only where the straight line to it from the estimate stays in the
        region (``joined``), tried on the ``_LR_JOIN_TRIES`` most extreme
        points at most (a point within the hair of one refused is not
        tried: an ExponentialFrailty's 1e-10 upper bound on its rate had
        eight such points, of one piece, before one of the estimate's):
        the box can hold more than one piece,
        and a WeibullAH's 1e-10 lower bound on ``coef_1`` would otherwise
        have been taken from a piece cut off from the estimate's by the
        model's support (-0.071, where the profile's first crossing is
        near -0.01). ``None`` where there is none, and for an answer that
        is not finite: ``nan`` is a side whose searches failed, which
        keeps its failure and its warning.

        A search can end short of a point it passed through inside the
        region: a WeibullAH 80% quantile's 1e-10 upper bound was 178.255
        where a point of the region evaluated on the way has 178.268, and
        with another path to the same region 105.31 where one has 187.19.
        """
        if not np.isfinite(answer):
            # (``nan``, a side the searches failed, keeps its failure and
            # its warning; nothing is beyond an infinite answer)
            return None
        limit = self.crit
        candidates = []
        for key, (u, nll) in self.nll_seen.items():
            psi = self.psi_kept.get(key)
            if psi is None or not np.isfinite(psi):
                continue
            if not 2.0 * (nll - self.nll_hat) <= limit:
                continue
            if not direction * (psi - answer) > _lr_hair(answer):
                continue
            candidates.append((psi, u))
        candidates.sort(key=lambda c: -direction * c[0])
        tries = 0
        refused = None
        for psi, u in candidates:
            if not np.array_equal(self.model._lr_start(u, self.box), u):
                continue
            if self.support is not None:
                with np.errstate(all="ignore"):
                    edge = np.asarray(self.support(self.theta_of(u)), float)
                if not np.all(edge >= 0):
                    continue
            if refused is not None and abs(psi - refused) <= _lr_hair(psi):
                # (the same extreme as a point the line test refused: a
                # search's steps along the boundary give many)
                continue
            if tries == _LR_JOIN_TRIES:
                return None
            tries += 1
            if not self.joined(u, limit):
                refused = psi
                continue
            return psi, u
        return None

    def joined(self, u: npt.NDArray, limit: float) -> bool:
        """Whether the straight line from the estimate to ``u`` stays in
        the region (deviance at most ``limit``, on the model's support)
        at ``_LR_JOIN_POINTS`` points evenly along it, so that ``u`` is
        in the estimate's piece of it as far as the engine can tell. A
        line that leaves the region does not show that ``u`` is in
        another piece (the region need not be convex), so a point it
        refuses may be one the searches should have reached."""
        for f in np.linspace(0.0, 1.0, _LR_JOIN_POINTS + 2)[1:-1]:
            v = self.u_hat + f * (np.asarray(u, float) - self.u_hat)
            theta = self.theta_of(v)
            with np.errstate(all="ignore"):
                nll = float(self.model._lr_neg_ll(theta))
                if not 2.0 * (nll - self.nll_hat) <= limit:
                    return False
                if self.support is not None and not np.all(
                    np.asarray(self.support(theta), float) >= 0
                ):
                    return False
        return True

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
        self.settled_at = None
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
        if not np.isfinite(settled):
            return answer
        self.settled_at = x
        return settled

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
        if quick is not None and self.settles(direction, quick):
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
            # The point of the region at the root (its profile's least
            # likelihood with psi there), so that the root is settled and
            # checked as every answer is (``stationary_side``); a root
            # with no such point is not checked, and says so.
            nll, u = self.solve(w, path.starts(w))
            if u is not None and self.dev_u(u) <= self.crit + _LR_NOISE:
                at = self.psi_u(u)
                if np.isfinite(at):
                    self.known.append((at, u))
                    return at
            self.unsettled.add(w)
            return w
        if status in ("edge", "above"):
            # (above the fitted maximum: the region runs on to the edge,
            # as a parameter's side does, ``_lr_walk``'s *Above*)
            return np.inf if direction > 0 else -np.inf
        if direction * (far_psi - self.psi_hat) > 0:
            # The walk failed: the most extreme point of the region found,
            # flagged (principle: warn, don't refuse).
            self.unsettled.add(far_psi)
            return far_psi
        return np.nan


def signed_side(alpha_ci: float, bound: str) -> tuple[float, str]:
    """The level and side a likelihood-ratio bound is searched at: as
    asked, but for a one-sided bound at ``alpha_ci`` above one half,
    which is on the far side of the estimate, the other side's bound at
    ``1 - alpha_ci`` (exact there). That is where the signed root of the
    deviance, ``sign(theta_hat - theta) * sqrt(D)``, reaches
    ``z(1 - alpha_ci)``, which is negative; and where the Wald bounds
    put it (a lower bound at 0.6 is the upper at 0.4). Squaring
    ``z(1 - alpha_ci)`` alone lost the sign: the lower bound at 0.6 came
    out as the lower at 0.4, below the estimate."""
    if bound in ("lower", "upper") and alpha_ci > 0.5:
        return 1.0 - alpha_ci, "upper" if bound == "lower" else "lower"
    return alpha_ci, bound


def critical_value(alpha_ci: float, bound: str) -> float:
    """The chi-squared (one degree of freedom) critical value of a
    likelihood-ratio bound at ``alpha_ci``: ``z(1 - tail) ** 2``, where
    one side of a two-sided bound takes ``tail = alpha_ci / 2``."""
    tail = alpha_ci / 2.0 if bound == "two-sided" else alpha_ci
    return float(z(1.0 - tail) ** 2)


@dataclass(frozen=True)
class LimitFit:
    """A model the family tends to at an edge of its parameters' space,
    fitted to the same data: the Normal an offset LogNormal or Gamma tends
    to as its offset runs to minus infinity, the power law an ExpoWeibull
    tends to as ``beta`` runs to infinity with ``mu`` falling to 0.

    No member of the family is the limit, but members come as near it as
    any, with likelihoods as near its own, so where its deviance is below
    the critical value, members as near it as any are in the region: its
    own region (measured from the same reference) is part of the
    region's closure, and a function's extreme over the region is the
    more extreme of the members' and the limit's. The searches reach the
    limit only along a valley whose likelihood loses its digits on the
    way (a LogNormal's ``sigma`` at 1e-9 with ``gamma`` at -3e9), and
    stopped wherever they stalled on it, so the limit is taken as a
    candidate of its own (``LikelihoodRatioSearches._lr_widen``).

    ``model`` is the limit's own fit (a plain :class:`Parametric`);
    ``path`` the side ``(idx, direction)`` of a parameter's interval
    whose profile leads to it (the offset's lower side), whose edge at a
    level says the limit is in the piece of the region that holds the
    estimate there; ``sides`` the other sides that run to it (an offset
    LogNormal's ``mu`` upward and ``sigma`` downward), which are then
    their edges too."""

    model: Any
    path: tuple[int, float]
    sides: tuple[tuple[int, float], ...] = ()


class LikelihoodProblem:
    """What a likelihood-ratio search moves over: the negative
    log-likelihood of a fitted model as a function of its parameters,
    with each parameter's declared bounds and the limits the data set.

    A family's searches give one of these in place of answering the
    ``_lr_*`` hooks on themselves (``DECISIONS.md``, "One likelihood-ratio
    search engine"): ``ParametricProblem`` is a plain parametric model's,
    ``RegionProblem`` a ``LikelihoodRegion``'s (a likelihood given as a
    function: the regression, frailty, Cox, proportional odds and
    recurrent frailty models'), ``ExtendedProblem`` an offset,
    limited-failure, zero-inflated or hazard-ratio model's.
    The engine's own code (the memo of likelihoods, the guard against a
    likelihood above the fit's, the coordinates, the walks and the region
    searches) stays with the searches.
    """

    @property
    def family(self) -> Any:
        """The distribution whose search hooks apply (``limit_nlls``,
        ``profile_starts``, ``search_sd``), or ``None`` for none."""
        return None

    def full_neg_ll(self, theta: npt.NDArray) -> float:
        """The negative log-likelihood at the parameters ``theta``."""
        raise NotImplementedError

    def lean_neg_ll(self, lean: tuple, theta: npt.NDArray) -> float:
        """The same negative log-likelihood from the lean data ``lean``
        (``lean_data``)."""
        raise NotImplementedError

    def support(self) -> Callable[[npt.NDArray], npt.NDArray] | None:
        """A vector function of the parameters that is ``>= 0`` where the
        likelihood is defined, for a likelihood with a limit inside the
        parameters' box (``_PsiBoundSearch.support``); ``None`` for
        none."""
        return None

    def limit_nlls(self) -> Callable[..., dict] | None:
        """The family's likelihoods at the limits of its parameters'
        space, ``f(neg_ll, params) -> {(idx, direction): nll}``
        (``family._lr_limit_nlls``), or ``None``."""
        return getattr(self.family, "_lr_limit_nlls", None)

    def limit_fits(self) -> list[LimitFit]:
        """The models the family tends to at the edges of its parameters'
        space, fitted to the data (``LimitFit``); none by default."""
        return []

    def profile_starts(self) -> Callable[..., list] | None:
        """The family's own starts for a profile,
        ``f(searches, theta, idx) -> [theta, ...]``
        (``family._lr_profile_starts``), or ``None``."""
        return getattr(self.family, "_lr_profile_starts", None)

    def search_sd(self) -> Callable[..., Any] | None:
        """The family's adjustment of the searches' scale,
        ``f(theta, free, sd) -> sd`` (``family._lr_search_sd``), or
        ``None``."""
        return getattr(self.family, "_lr_search_sd", None)

    def mp_neg_ll(self) -> Callable[[list], Any] | None:
        """The negative log-likelihood at 50 digits, a function of every
        parameter as mpmath numbers, for the check of a far root
        (``precision.check_root``), or ``None`` for none (a far root is
        then not kept: the side is open, with a warning)."""
        return None

    def gives_gradient(self) -> bool:
        """Whether ``neg_ll_gradient`` gives the exact gradient."""
        return False

    def guard_count(self) -> int | None:
        """How many times the likelihood's own guard has bound so far
        (where it could not be computed in double precision, and returned
        something else: a JointFrailty's frailty integral wanting more
        nodes than it takes), or ``None`` for a likelihood with no such
        guard. A crossing whose check met it is not kept
        (``_lr_confirm_root``)."""
        return None

    def neg_ll_gradient(self, theta: npt.NDArray) -> npt.NDArray | None:
        """The exact gradient of the negative log-likelihood at ``theta``,
        or ``None`` for none (the searches take differences)."""
        return None

    def lean_data(self) -> tuple | None:
        """The data of a faster form of the same likelihood, to the bit,
        or ``None`` for none."""
        return None

    def lean_ll_gradient(self, theta: npt.NDArray) -> npt.NDArray:
        """The gradient of the log-likelihood at ``theta`` through the
        lean form (only where ``lean_data`` gives one)."""
        raise NotImplementedError

    def declared_bounds(self) -> list[tuple[Any, Any]]:
        """Each parameter's declared ``(lower, upper)``, ``None`` for no
        bound."""
        raise NotImplementedError

    def limits(self) -> list[tuple[float, float]]:
        """Each parameter's ``(lower, upper)`` for the searches: its
        declared bounds, narrowed where the data bound it."""
        raise NotImplementedError

    def plain(self) -> bool:
        """Whether a function of the model may be evaluated without its
        guards inside its support (``function``)."""
        return False

    def function(self, name: str) -> Callable[..., Any]:
        """The model's function ``name`` as a band evaluates it,
        ``f(x, *theta)``."""
        raise NotImplementedError


# The names the parametric searches outside this package read, public
# here so that a module elsewhere imports no private name (the engine's
# own code keeps the private spellings).
LN_MAX = _LN_MAX
LN_TINY = _LN_TINY
LR_RESOLVED = _LR_RESOLVED
LR_UNREACHABLE = _LR_UNREACHABLE
LR_WITNESS = _LR_WITNESS
LRCoord = _LRCoord
PsiBoundSearch = _PsiBoundSearch
