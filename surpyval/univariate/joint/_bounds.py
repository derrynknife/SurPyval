"""The joint model's likelihood-ratio and bootstrap bounds.

**Likelihood ratio.** The profile-likelihood interval (Cox and Hinkley
1974, section 9.3; Meeker and Escobar 1998, section 8.3) of the joint
likelihood, through the one front door,
:func:`~surpyval._likelihood_ratio.profile.profile_bounds`. Each item's
likelihood is an integral over its varying path parameters, by adaptive
Gauss-Hermite quadrature (or Laplace's approximation) with its nodes
placed at the parameters asked for, at every evaluation (#1746, #1772):
the textbook integrated likelihood, on and off an edge. The
pseudo-adaptive rule (Rizopoulos 2012, *Computational Statistics and Data
Analysis* 56, 491-501), the nodes placed once at the estimate and held,
is accurate near the estimate only: a spread's profile walking to 0 left
it (its deviance at 1e-5 was 387 where the integral's is 3.2). The
region is searched over the reported parameters (``parameter_names``,
within ``parameter_bounds``; correlations whose matrix is not positive
semi-definite are outside it); on a fit held on an edge (a spread of 0, a
correlation of +-1) every one is free in its range, so the edge parameter
moves off it. At a point on an edge the integral is the model's on that
edge (the spread's dimension dropped, or one parameter a multiple of the
other: ``JointModel._model_at``), which is the whole model's there. The
edge parameter's interval inverts the test of Self and Liang (1987;
Stram and Lee 1994), whose null law at the edge is the chi-bar-squared
mixture: the deviance being continuous, its end is the edge where the
deviance there is at most ``chi2_1(1 - alpha)``, and the edge itself is
in the set where it is at most ``chi2_1(1 - 2 alpha)``.

**Bootstrap.** The case bootstrap of the items (Efron and Tibshirani
1993, ch. 13-14; Davison and Hinkley 1997, sections 3.8 and 5.3): each
item drawn with all of its readings, its lifetime, its failure mode and
its truncation; an item drawn twice is two items, each with path
parameters of its own (an item of count ``n`` is ``n`` items). Each
resample is fitted as the model was (the same fitter, path as placed,
covariates' parts, failure modes, ``how`` and ``integration``, and the
marker reference as reported, so each refit's parameters are the same
quantities), from the fit's own start, not the estimate.
"""

from __future__ import annotations

import copy
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from threading import get_ident
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from surpyval._bootstrap import Resample, Resampling
from surpyval._likelihood_ratio.check import bound_as_asked
from surpyval._likelihood_ratio.profile import profile_bounds
from surpyval._likelihood_ratio.search import critical_value, signed_side
from surpyval.univariate._lr_one_half import EstimateAtOneHalf
from surpyval.univariate._refit_bounds import RefitBounds
from surpyval.utils.validation import BOUNDS, check_option
from surpyval.utils.warnings import caller_stacklevel

if TYPE_CHECKING:
    from .joint_model import JointModel


#: What to use in place of a refused likelihood-ratio bound.
LR_USE = "method='bootstrap'"
#: What a warning of a likelihood-ratio bound that is not confirmed says to
#: do about it.
_LR_CHECK = "Check it with method='bootstrap'"

#: Why a two-stage fit has no likelihood-ratio bound.
TWO_STAGE_WHY = (
    "a two-stage fit (how='two-stage') maximises no likelihood of the "
    "whole model: its paths are fitted to the readings alone and then "
    "taken as known in the survival part, which biases it (Tsiatis and "
    "Davidian 2004; Rizopoulos 2012, Joint Models for Longitudinal and "
    "Time-to-Event Data), so there is no likelihood to profile"
)
TWO_STAGE_USE = "method='bootstrap' (it refits both stages)"


@dataclass
class FitData:
    """What a joint fit was computed from, for its likelihood-ratio and
    bootstrap bounds (kept on the model as ``_fit_data``, not saved by
    ``to_dict``): the fit's arguments, with the fitter's path as placed
    and the marker reference as reported, and the items' arrays."""

    fitter: Any
    records: list
    counts: npt.NDArray
    names: list
    reference: Any
    parts: tuple
    integration: Any
    how: str
    causes: tuple | None
    shared: tuple
    readings: list | None
    arrays: Any


def held_on_edge(model: JointModel) -> list[str]:
    """The parameters the fit holds on the edge of their range (a spread
    at 0, its correlations, a correlation at +-1): not estimated, and not
    ``nan`` (an aliased coefficient)."""
    params = np.asarray(model.params, dtype=float)
    est = model._estimated
    return [
        name
        for k, name in enumerate(model.parameter_names)
        if not est[k] and not np.isnan(params[k])
    ]


# -- likelihood ratio -----------------------------------------------------

#: How much better than the fit's a log-likelihood can be and still be read
#: as the fit's. The fit holds each item's nodes while it searches, and the
#: region places them at each point it asks for, so a point beside the fit
#: can come out a little better than the fit: by up to 9e-5 on 221 verified
#: fits simulated from 12 to 60 items, and by more than the shared search
#: allows for (``_lr_neg_ll``) on 7 of them. It takes such a point for a
#: likelihood that has failed, and a bound that asked for one raised.
_BESIDE_THE_FIT = 1e-3


#: How many likelihoods the search for one side of a bound on a function may
#: take. In 60 calls on simulated fits to 12 to 60 items a side took 798 at
#: the median, and at most 15,446 where it was confirmed. A 99% bound of a
#: fit to 12 items had taken 76,000 in 15 minutes, most of them far outside
#: the region (at deviances of 1e2 to 1e19), with no end in reach.
_MOST_LIKELIHOODS = 20_000


#: How far below the fit's a log-likelihood is outside every region, so that
#: how far does not matter: its integrals are not split for it. (Splitting
#: them as finely as there is took ten times as long, for most of a search.)
_BEYOND = 1e4


#: How close a point has to be to one whose nodes stand all around it for its
#: own to be found from there, of each parameter's size and of its distance to
#: an end of its range.
_NEAR = 0.01


#: How many likelihoods a region keeps, by their points, before the older half
#: is let go: twice this at most, some 5 MB.
_KEPT = 10_000


class _Kept:
    """The likelihood given at each point asked of one region, so that a
    point asked again has the same number, to the last bit, whatever was asked
    in between.

    A point next to the last one has its items' modes searched for from that
    one's (:func:`_placer`), which leaves its likelihood the same to 1e-12 and
    not to the last bit. What this does not give is one number for a point in
    two regions, or before and after it was let go: the first time that a
    point is asked for its last digits still come from its neighbours. The
    points asked for are as they were."""

    def __init__(self, likelihood: Callable[[npt.NDArray], float]) -> None:
        self.likelihood = likelihood
        # (each replaced whole: a region can be asked in several threads)
        self.halves: tuple[dict[bytes, float], dict[bytes, float]] = ({}, {})

    def __call__(self, theta: npt.NDArray) -> float:
        from ._likelihood import unsettled_searches

        theta = np.asarray(theta, dtype=float)
        key = theta.tobytes()
        value = self.get(key)
        if value is None:
            before = unsettled_searches()
            value = self.likelihood(theta)
            if unsettled_searches() == before:
                # (one whose modes were not all found is to be counted as
                # such each time that it is asked for)
                self.put(key, value)
        return value

    def get(self, key: bytes) -> float | None:
        new, old = self.halves
        value = new.get(key)
        return old.get(key) if value is None else value

    def put(self, key: bytes, value: float) -> None:
        new, _ = self.halves
        if len(new) >= _KEPT:
            self.halves = ({}, new)
            new = self.halves[0]
        new[key] = value


class _Enough(BaseException):
    """A side's search has taken ``_MOST_LIKELIHOODS`` likelihoods. (Not an
    ``Exception``: the searches take one of those for a likelihood that
    cannot be computed, and go on.)"""


#: The univariate models' search for a bound on a function.
_Search: Any = EstimateAtOneHalf._psi_search_class


#: How far from a point, in standard errors, a function's value is read from
#: its value and its exact slope there: the points of a difference, whose steps
#: are of 1e-6 of one. (What that leaves out is of the order of the square.)
_STEP = 1e-5


class _LimitedSearch(_Search):
    """The search for a bound on a function, each side stopped at
    ``_MOST_LIKELIHOODS`` likelihoods. The bound is then the furthest point
    of the region that the search has evaluated, and the side is unsettled:
    the call warns that it is not confirmed as the region's extreme
    (``warn_unsettled``).

    The search takes the function's slopes by differences, two values a
    parameter. Where the function gives its slope exactly (``gradient``, an
    attribute of it: :func:`lr_cb`), the values beside a point come from it."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.stopped: set[float] = set()
        #: The last point whose value was worked out, and its slope once asked
        self._beside: tuple | None = None

    def psi_u(self, u: npt.NDArray) -> float:
        slope_of = getattr(self.psi_of, "gradient", None)
        if slope_of is None or self.scale is None:
            return super().psi_u(u)
        u = np.array(u, dtype=float)
        if u.tobytes() in self.psi_kept or not np.all(np.isfinite(u)):
            value = super().psi_u(u)
            if u.tobytes() in self.psi_kept:
                self._at(u, value)
            return value
        if self._beside is not None:
            at, value, slope = self._beside
            step = u - at
            if np.all(np.abs(step) <= _STEP * self.scale):
                if slope is None:
                    slope = self._slope(slope_of, at)
                    self._beside = at, value, slope
                if slope is not False:
                    return value + float(slope @ step)
                return super().psi_u(u)
        value = super().psi_u(u)
        self._at(u, value)
        return value

    def _at(self, u: npt.NDArray, value: float) -> None:
        """``u`` as the point whose neighbours are read from it."""
        low, high = self.ends
        if self._beside is not None and np.array_equal(self._beside[0], u):
            return
        inside = low < value < high
        self._beside = (u, value, None) if inside else None

    def _slope(self, slope_of: Callable, u: npt.NDArray) -> Any:
        """The function's slope at ``u`` in the search's coordinates, or
        ``False`` where it gives none."""
        theta = self.theta_of(u)
        slope = np.asarray(slope_of(theta), dtype=float)
        ways = [c.slope(theta[j]) for c, j in zip(self.free_coords, self.free)]
        out = slope[self.free] * np.array(ways)
        return out if np.all(np.isfinite(out)) else False

    def solve_side(self, direction: float) -> float:
        # (kept by thread: a call on the same fit in another has no limit
        # of this one's)
        left, thread = self.model.likelihoods_left, get_ident()
        left[thread] = _MOST_LIKELIHOODS
        try:
            return super().solve_side(direction)
        except _Enough:
            self.stopped.add(direction)
            self.unsettled_sides.add(direction)
            return self._furthest_met(direction)
        finally:
            left.pop(thread, None)

    def _furthest_met(self, direction: float) -> float:
        """psi at the furthest point of the region that the search has
        evaluated, the estimate if none is further. (Not
        ``inside_extreme``'s, which gives up after 64 points that no
        straight line within the region joins to the estimate: it then
        gave the estimate itself, with further points at hand.)"""
        met = [self.psi_hat]
        for key, (u, nll) in self.nll_seen.items():
            psi = self.psi_kept.get(key)
            if (
                psi is not None
                and np.isfinite(psi)
                and 2.0 * (nll - self.nll_hat) <= self.crit
                and np.array_equal(self.model._lr_start(u, self.box), u)
            ):
                met.append(float(psi))
        return max(met) if direction > 0 else min(met)

    def _checked(self, direction: float, bound: float) -> float:
        if direction in self.stopped:
            # (the check would search on from where the side was stopped)
            return bound
        return super()._checked(direction, bound)


def _sizes(model: JointModel, estimate: npt.NDArray) -> tuple:
    """The fit's covariance (``None`` where it has none), each parameter's
    size, for the steps of a difference, and how far each may be from a
    point's for another point to be next to it."""
    try:
        cov = model.covariance()
    except ValueError:
        cov = None
    size = np.abs(estimate)
    if cov is not None:
        with np.errstate(invalid="ignore"):
            se = np.sqrt(np.diag(cov))
        size = np.maximum(size, np.where(np.isfinite(se), se, 0.0))
    size[size == 0] = 1e-3

    lows, highs = (
        np.array([np.nan if v is None else float(v) for v in ends])
        for ends in zip(*model.parameter_bounds)
    )
    # (a spread may come as close to 0 as it likes)
    spreads = [f"sd_{name}" for name in model.varying]
    lows[np.isin(model.parameter_names, spreads)] = np.nan

    def room(theta: npt.NDArray) -> npt.NDArray:
        """A hundredth of each parameter's size, and of its distance to an
        end of its range."""
        ends = np.stack([size, theta - lows, highs - theta])
        return _NEAR * np.fmin.reduce(ends, axis=0)

    return cov, size, room


def _placer(
    arrays: Any,
    internal: Callable,
    placement: Callable,
    start_of: Callable,
    room: Callable,
) -> Callable:
    """The function that places each item's nodes at a point: by
    ``placement``, searched from ``start_of`` its model, or from the last
    sure point where that is next to it (within its ``room``)."""
    from ._likelihood import near_nodes, whitened_modes

    # The last point whose nodes were held against others and stand all around
    # it (``Placed.sure``), of each of the edges' models: where, how far
    # around, and its split; and the modes of the last point next to it
    beside: dict[bytes, tuple] = {}

    def placed_at(lik: Any, mask: npt.NDArray, theta: npt.NDArray) -> tuple:
        """:func:`placement` at ``theta``, from the last sure point if that is
        next to it."""
        key = mask.tobytes()
        own = internal(lik, theta[mask])
        kept = beside.get(key)
        if kept is not None:
            where, around, finer, modes = kept
            if np.all(np.abs(theta - where) <= around):
                near = near_nodes(own, lik, arrays, modes, finer)
                if near is not None:
                    _, found, placed = near
                    modes = whitened_modes(own, lik, arrays, found)
                    beside[key] = where, around, finer, modes
                    return placed, found
        placed, found = placement(lik, own, start_of(lik))
        if placed.sure:
            modes = whitened_modes(own, lik, arrays, found)
            beside[key] = theta.copy(), room(theta), placed.finer, modes
        return placed, found

    return placed_at


def region(model: JointModel) -> Any:
    """The likelihood-ratio region of the fit (kept while its parameters
    are as they are): the joint likelihood over ``parameter_names``,
    every one free in its range but an aliased coefficient, each item's
    integral by adaptive Gauss-Hermite quadrature with its nodes placed
    at the parameters asked for (#1746)."""
    from surpyval.univariate.regression._likelihood_ratio import (
        LikelihoodRegion,
    )

    from ._gradient import NoGradient, bounded_differences, neg_ll_gradient
    from ._likelihood import settled_nodes, unsettled_searches
    from .joint_model import internal_theta

    if model.maximum == "no finite maximum":
        raise ValueError(
            "This fit has no likelihood-ratio bounds: they are of the "
            "parameters whose log-likelihood is close to its maximum, and it "
            "has none on these data (maximum='no finite maximum': it rises "
            "as beta goes to 0). Use method='bootstrap', or fit "
            "WeibullJointPH, in which the marker multiplies the hazard."
        )
    params = np.asarray(model.params, dtype=float)
    point = np.nan_to_num(params, nan=0.0).tobytes()
    kept = model.__dict__.get("_lr_region")
    if kept is not None and kept.point == point:
        return kept
    arrays = model._fit_data.arrays
    refs = model._refs
    beyond = float(model.neg_ll()) + _BEYOND

    def internal(lik: Any, own: npt.NDArray) -> dict:
        """The internal parameters at the reported ``own`` of the
        likelihood's model ``lik``."""
        th = internal_theta(own, lik.layout, refs)
        u = lik.layout.pack(
            {k: np.asarray(v, dtype=float) for k, v in th.items()}
        )
        return lik.layout.unpack(u)

    def placement(lik: Any, own: dict, start: tuple) -> tuple:
        """Each item's nodes at the parameters ``own`` of the likelihood's
        model ``lik``, with the likelihood by them, and its mode and root
        (searched from ``start``, or from the prior's mean where that is
        better for the item)."""
        _, found, placed = settled_nodes(
            own, lik, arrays, start, far=True, beyond=beyond
        )
        return placed, found

    # Where each item's mode is searched from: its mode at the fit, on the
    # model the fit is on, or the prior's mean where that is the better
    # start (far out, from the mode at the fit alone, the search ran out of
    # steps and said nothing: a log-likelihood of -336 read as -2e56, and a
    # search for a bound among such values had no end in reach), and the
    # prior's mean on a model with other edges.
    # Never the mode at the last point evaluated: the likelihood is then a
    # function of the parameters alone. (From the modes of a point far out
    # no step was an improvement, and the likelihood read as 0 at every
    # point asked for next: the only point of the region known was the
    # estimate, which was returned as the bound, with no warning: #1964.)
    # But most points a search asks for are next to one another, a difference's
    # step away, and within a hundredth (``_NEAR``) of one placed so the modes
    # are found from its own, to the same 1e-10, and what its nodes were held
    # against is not worked out again: half the time of each likelihood.
    estimate = np.where(np.isnan(params), 0.0, params)
    fitted, mask = model._model_at(estimate)
    at_prior = (None, None)
    at_fit = at_prior
    with np.errstate(all="ignore"):
        try:
            at_estimate = internal(fitted, estimate[mask])
            own, entry = placement(fitted, at_estimate, at_prior)[-1]
            at_fit = (own[0], None if entry is None else entry[0])
        except (ValueError, np.linalg.LinAlgError, ArithmeticError):
            # (no likelihood there: every search fails, and warns)
            pass

    bounds = list(model.parameter_bounds)
    cov, size, room = _sizes(model, estimate)
    free = ~np.isnan(params)

    placed_at = _placer(
        arrays,
        internal,
        placement,
        lambda lik: at_fit if lik is fitted else at_prior,
        room,
    )

    # The last point's modes, for its gradient, which a search asks for
    # next (one tuple, replaced whole: another thread's is another point's)
    last: list[tuple] = [(b"", None, 0)]

    def worked_out(theta: npt.NDArray) -> float:
        if not model._valid_spread(theta):
            # outside the valid spreads (a correlation matrix that is not
            # positive semi-definite)
            return np.inf
        lik, mask = model._model_at(theta)
        with np.errstate(all="ignore"):
            try:
                placed, found = placed_at(lik, mask, theta)
                value = placed.value
                last[0] = (theta.tobytes(), found, placed.finer)
            except (ValueError, np.linalg.LinAlgError, ArithmeticError):
                # (an overflow or a division by 0 too: a noise sd whose
                # square is no double, an alpha that underflows to 0)
                return np.inf
        return value if np.isfinite(value) else np.inf

    at = _Kept(worked_out)
    best = at(estimate)

    left: dict[int, int] = {}

    def spend(likelihoods: int) -> None:
        thread = get_ident()
        if thread in left:
            left[thread] -= likelihoods
            if left[thread] < 0:
                raise _Enough

    def neg_ll(theta: npt.NDArray) -> float:
        spend(1)
        value = at(theta)
        return best if best - _BESIDE_THE_FIT < value < best else value

    def gradient(theta: npt.NDArray) -> npt.NDArray:
        """The gradient of the region's likelihood (#1775), 0 in an
        aliased coefficient. On an edge the model there is without the
        parameters it holds (a spread of 0, a correlation of +-1), and
        those are by differences into their range, as is every one where
        the exact gradient is not found."""
        # (it stands for the differences it replaces)
        spend(2 * int(free.sum()))
        theta = np.asarray(theta, dtype=float)
        slopes = np.zeros(theta.size)
        differenced = free.copy()
        if model._valid_spread(theta):
            lik, mask = model._model_at(theta)
            key, found, finer = last[0]
            try:
                with np.errstate(all="ignore"):
                    if key != theta.tobytes():
                        placed, found = placed_at(lik, mask, theta)
                        finer = placed.finer
                    slopes[mask] = neg_ll_gradient(
                        theta[mask],
                        lambda own: internal_theta(own, lik.layout, refs),
                        lik.split(finer),
                        arrays,
                        found,
                        size[mask],
                        [b for b, own in zip(bounds, mask) if own],
                    )
                differenced &= ~mask
            except (
                NoGradient,
                ValueError,
                np.linalg.LinAlgError,
                ArithmeticError,
            ):
                pass
        which = np.flatnonzero(differenced)
        if which.size:
            slopes[which] = bounded_differences(at, theta, which, size, bounds)
        return slopes

    out: Any = LikelihoodRegion(
        neg_ll,
        estimate,
        list(model.parameter_names),
        bounds,
        {k for k in range(params.size) if np.isnan(params[k])},
        cov,
        point,
        gradient,
    )
    rises_by_1 = out._lr_edge_scale

    def edge_scale(
        idx: int, edge: float, inward: float, width: float, nll_hat: float
    ) -> float | None:
        """The searches' scale of a parameter estimated on its edge
        (``_lr_edge_scale``): the distance at which the deviance has risen
        by 1, or, for a correlation, whose deviance may not rise by 1
        anywhere in its range, the range. With no scale the search moved a
        correlation of -1 by 1e-16 at most, and a bound on a spread was
        taken along that edge alone: 0.0513 for 0.070 (#2043)."""
        scale = rises_by_1(idx, edge, inward, width, nll_hat)
        return width if scale is None and np.isfinite(width) else scale

    out._lr_edge_scale = edge_scale
    # (where an item's mode was not found, a crossing is not kept)
    out.guard_count = unsettled_searches
    # Two kinds of fit whose searches keep taking differences. Laplace's
    # stencil has its own approximate gradient. And where a spread is
    # estimated at 0 or a correlation at +-1 (held there, or as near as the
    # searches tell apart) they run along that edge, where the likelihood
    # has a corner: on one such fit a bound stopped 0.1% short with the
    # gradient, with a warning, and was right without it.
    if (
        fitted.laplace
        or held_on_edge(model)
        or any(scale is not None for ends in out._lr_edges() for scale in ends)
    ):
        out.neg_ll_grad = None
    out.likelihoods_left = left
    out._psi_search_class = _LimitedSearch
    model.__dict__["_lr_region"] = out
    return out


def lr_param_cb(
    model: JointModel, name: str, alpha_ci: float, bound: str
) -> npt.NDArray:
    """``param_cb(name, method='lr')``: the parameter's profile interval,
    ``nan`` for an aliased coefficient."""
    found = _by_newton(model, name, alpha_ci, bound)
    if found is not None:
        return found
    with bound_as_asked(instead=_LR_CHECK):
        return profile_bounds(region(model), name, alpha_ci, bound)


def _by_newton(
    model: JointModel, of: Any, alpha_ci: float, bound: str
) -> npt.NDArray | None:
    """The likelihood-ratio bounds on the parameter named ``of``, or a
    function of the parameters, by :mod:`._newton`; ``None`` where they are
    left to the region's search."""
    from . import _newton

    check_option("bound", bound, BOUNDS)
    alpha, side = signed_side(alpha_ci, bound)
    ways = {"two-sided": (-1.0, 1.0), "lower": (-1.0,), "upper": (1.0,)}[side]
    try:
        best = float(model.neg_ll())
        return np.array(
            _newton.bounds(model, of, critical_value(alpha, side), ways, best)
        )
    except _newton.NotFound:
        return None


def lr_cb(
    model: JointModel,
    f: Any,
    j: int,
    on: str,
    alpha_ci: float,
    bound: str,
    slope: Any = None,
) -> npt.NDArray:
    """``cb(method='lr')`` at the ``j``-th age after ``given``: the
    extremes over the region of ``psi(theta)``, the log cumulative
    hazard of what ``on`` asks for (``f(theta)``, of all the reported
    parameters, is its log survival, or its log cumulative incidence for
    ``on="cif"``), mapped back. ``slope(theta, j)`` is the exact slope of
    ``f(theta)[j]``, with its value, ``None`` where it has none."""
    if on == "cif":

        def of(value: float) -> float:
            return float(np.log(-np.log1p(-np.exp(value))))

        def rise(value: float) -> float:
            return float(
                np.exp(value) / (-np.log1p(-np.exp(value)) * -np.expm1(value))
            )

    else:

        def of(value: float) -> float:
            return float(np.log(-value))

        def rise(value: float) -> float:
            return 1.0 / value

    def psi(theta: Any) -> float:
        return of(f(theta)[j])

    def gradient(theta: Any) -> npt.NDArray:
        found = None if slope is None else slope(theta, j)
        if found is None:
            return np.full(np.size(theta), np.nan)
        return rise(found[0]) * found[1]

    vars(psi)["gradient"] = gradient

    # psi rises with ff and the cif, and falls with sf
    side = bound
    if on in ("sf", "R") and bound != "two-sided":
        side = {"lower": "upper", "upper": "lower"}[bound]
    ends = _by_newton(model, psi, alpha_ci, side)
    if ends is None:
        with bound_as_asked(bound, instead=_LR_CHECK):
            ends = profile_bounds(region(model), psi, alpha_ci, side)
    H = np.exp(ends)
    if on == "cif" or on in ("ff", "F"):
        return -np.expm1(-H)
    S = np.exp(-H)
    return S[::-1] if bound == "two-sided" else S


# -- bootstrap ------------------------------------------------------------


def _refit(data: FitData, keep: npt.NDArray, counts: npt.NDArray) -> Any:
    """The joint model fitted, as ``data``'s fit was, to the records
    ``keep`` with the counts ``counts``."""
    from .joint_ph import _fit

    fitter = copy.copy(data.fitter)
    # another link's fit of the original data is no start for a resample
    fitter._path_start = None
    causes = None
    if data.causes is not None:
        causes = (data.causes[0], np.asarray(data.causes[1])[keep])
    return _fit(
        fitter,
        [r for r, k in zip(data.records, keep) if k],
        counts,
        data.names,
        data.reference,
        data.parts,
        data.integration,
        data.how,
        causes,
        data.shared,
        (
            None
            if data.readings is None
            else [r for r, k in zip(data.readings, keep) if k]
        ),
        # (minutes for a resample that runs off, and it is kept as it is)
        steep_end=False,
    )


def refit_bounds(model: JointModel) -> RefitBounds:
    """The case bootstrap of the items (kept while the parameters are as
    they are). A resample in which a covariate column is all 0 (no item
    at the level it marks) has that coefficient absent from its
    likelihood: the refit is kept for the other parameters. One in which
    it is constant but not 0, or which cannot be fitted, is left out and
    counted."""
    params = np.asarray(model.params, dtype=float)
    point = np.nan_to_num(params, nan=0.0).tobytes()
    kept = model.__dict__.get("_refit_bounds")
    if kept is not None and kept.point == point:
        return kept
    data = model._fit_data
    aliased = {int(k) for k in np.asarray(model.aliased, int)}
    # the covariates as given, kept columns (the arrays' are centred)
    raw = np.asarray(data.arrays.Z, float) + np.asarray(model._zbar, float)
    columns = [int(k) for k in model._kept]

    def refit(resample: Resample) -> Any:
        keep = resample.counts > 0
        fit = _refit(data, keep, resample.counts[keep].astype(float))
        new = {int(k) for k in np.asarray(fit.aliased, int)} - aliased
        zero = {
            columns[j]
            for j in range(raw.shape[1])
            if np.all(raw[keep, j] == 0.0)
        }
        if not new <= zero:
            # constant but not 0: taken by the baseline (and alpha, at
            # covariates 0, would be another quantity)
            raise ValueError(
                "the resample cannot estimate the fit's parameters"
            )
        return fit

    def resampling() -> Resampling:
        return Resampling(np.asarray(data.counts, float), refit)

    out = RefitBounds(
        resampling,
        np.nan_to_num(params, nan=0.0),
        # (a two-stage fit has no likelihood-ratio bound)
        alternative=(
            "method='wald'"
            if model.how == "two-stage"
            else "method='lr' or method='wald'"
        ),
    )
    model.__dict__["_refit_bounds"] = out
    return out


def refit_params(fit: JointModel) -> npt.NDArray:
    """A refit's parameters, with each correlation of a varying parameter
    whose spread it holds at 0 ``nan``: undefined there, not 0."""
    out = np.array(fit.params, dtype=float)
    held = set(fit.spreads_at_zero)
    if held:
        for k, name in enumerate(fit.parameter_names):
            if name.startswith("corr_") and any(
                v in held for v in _corr_pair(name, list(fit.varying))
            ):
                out[k] = np.nan
    return out


def _corr_pair(name: str, varying: list) -> tuple:
    from .joint_model import _pair

    return _pair(name, varying)


def boot_param_cb(
    model: JointModel,
    name: str,
    kind: str,
    alpha_ci: float,
    bound: str,
    n_boot: Any,
    random_state: Any,
) -> npt.NDArray:
    """``param_cb(method=kind)``: the ``kind`` interval of the refits'
    parameter ``name``, each refit that does not define it left out of
    it (counted in a warning)."""
    rb = refit_bounds(model)
    idx = list(model.parameter_names).index(name)
    fits = rb.refits(n_boot, random_state)
    fits.warn(
        advice="treat the bounds as rough, and compare them with "
        "method='wald'"
    )
    if not np.isnan(refit_params(model)[idx]):
        undefined = sum(
            bool(np.isnan(refit_params(f)[idx])) for f in fits.fits
        )
        if name.startswith("corr_"):
            why = (
                "a varying parameter of the correlation has a spread of 0 "
                "in them, so the correlation is not defined there"
            )
        else:
            why = (
                "the resample had no item at the level of its covariate "
                "(the column all 0), so the coefficient is absent from "
                "their likelihood"
            )
        warn_undefined(model, repr(name), undefined, len(fits.fits), why)

    def value(m: Any) -> Any:
        return [refit_params(m)[idx]]

    cb = rb.interval(
        kind,
        value,
        value(model),
        alpha_ci,
        bound,
        n_boot,
        random_state,
        fits,
    )
    return np.atleast_1d(cb[0])


def boot_cb(
    model: JointModel,
    value: Any,
    kind: str,
    alpha_ci: float,
    bound: str,
    n_boot: Any,
    random_state: Any,
) -> npt.NDArray:
    """``cb(method=kind)``: the ``kind`` interval of ``value(refit)``,
    the refit's prediction for the item, over the refits."""
    rb = refit_bounds(model)
    fits = rb.refits(n_boot, random_state)
    fits.warn(
        advice="treat the bounds as rough, and compare them with "
        "method='wald'"
    )
    estimate = np.asarray(value(model), dtype=float)
    undefined = 0
    for f in fits.fits:
        mine = np.asarray(value(f), dtype=float)
        undefined += bool(np.any(np.isnan(mine) & ~np.isnan(estimate)))
    warn_undefined(
        model,
        "the item's prediction",
        undefined,
        len(fits.fits),
        "the resample had no item at the level of one of the item's "
        "covariates (its column all 0), so its coefficient is absent from "
        "the refit, which cannot predict for the item",
    )
    return rb.interval(
        kind,
        value,
        value(model),
        alpha_ci,
        bound,
        n_boot,
        random_state,
        fits,
    )


def warn_undefined(
    model: JointModel, what: str, count: int, n_refits: int, why: str
) -> None:
    """One warning that ``count`` of the ``n_refits`` kept refits do not
    define ``what`` (``why``), so its bounds are from the others,
    conditional on its being defined, naming a bound that needs no
    refits where the model offers one."""
    if not count:
        return
    lr = model.how != "two-stage"
    use = "method='lr'" if lr else "method='wald'"
    warnings.warn(
        f"In {count} of the {n_refits} bootstrap refits {why}: those "
        f"refits are kept for everything else, and the bootstrap bounds "
        f"on {what} are from the other {n_refits - count}, conditional on "
        f"its being defined. Compare them with {use}, which needs no "
        "refits.",
        UserWarning,
        stacklevel=caller_stacklevel(),
    )
