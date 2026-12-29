"""The likelihood-ratio bounds of a fitted parametric regression model.

``RegressionLikelihoodRatio`` gives the searches of the univariate
models' likelihood-ratio bounds
(``surpyval._likelihood_ratio.engine.LikelihoodRatioSearches``,
#421, #519, #535, #601) a regression model's likelihood and parameters:
the bounds are the same searches, over all the model's free parameters
(the distribution's and the covariate coefficients, or the life model's),
of a function evaluated at the covariates asked for (#583). ``cb_lr`` and
``param_cb_lr`` are ``cb(method="lr")`` and ``param_cb(method="lr")`` of
:class:`~surpyval.univariate.regression.parametric_regression_model.ParametricRegressionModel`.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Generator
from functools import partial, wraps
from itertools import product
from typing import TYPE_CHECKING, Any, cast

import numpy as onp
import numpy.typing as npt
from scipy.optimize import brentq
from scipy.special import expit

import surpyval.utils.boxed_numpy as np
from surpyval._likelihood_ratio.check import (
    found_so_far,
    note,
    reports,
    warn_read_from,
    warn_unsettled,
)
from surpyval._likelihood_ratio.precision import FAR
from surpyval._likelihood_ratio.profile import profile_bounds
from surpyval._likelihood_ratio.search import (
    LikelihoodProblem,
    central_gradient,
    critical_value,
    signed_side,
)
from surpyval.univariate._direct_lr import Direct, filled, for_regression
from surpyval.univariate._lr_one_half import EstimateAtOneHalf
from surpyval.univariate._lr_outline import (
    SHORT,
    RegionOutline,
    RegionValleys,
    subtraction_lost,
)
from surpyval.utils.linalg import finite_lstsq
from surpyval.utils.shapes import check_paired_rows, covariate_rows
from surpyval.utils.validation import (
    BOUNDS,
    CB_ON,
    check_bound_method,
    check_option,
)
from surpyval.utils.warnings import caller_stacklevel, ignoring_warnings

from ._aliasing import constant_columns
from ._closed_form_qf import (
    baseline_inverse,
    closed_form_times,
    has_closed_form,
)
from ._far_end import WALK, FarEnd
from ._linear_region import End, LinearRegion
from ._prediction import _baseline_kind
from ._second_peak import HIGHER
from ._untraced_fitter import untraced

if TYPE_CHECKING:
    from ._linear_region import _Held
    from .additive_hazards._linear_region import LinearRegion as AdditiveRegion
    from .parametric_regression_model import ParametricRegressionModel

# The ends of the scales the searches move a function on (as the
# univariate band's): past them it is no longer a double distinct from the
# edge of its range.
_LN_MAX = float(np.log(np.finfo(float).max))
_LN_TINY = float(np.log(np.finfo(float).tiny))
# How far from the middle of the data, on the log of time, a quantile's
# bound is looked for in the band on ff (``_quantile_from_band``)
_FARTHEST_LOG = 600.0
# ... and how near ``p`` the band is at a bound it meets (it is found to a
# relative 1e-8 in time, where a jump in the band leaves it 1e-3 off)
_MEETS = 1e-6
# ... and how far out on that log an infinite bound is held to check it
_HELD_FAR = 100.0
_FLOAT_MAX = float(np.finfo(float).max)
# How many times the largest value in the data an upper bound on a time is
# said to be so far out that it may have no end (``_may_have_no_end``)
_HUGE = 1e6

#: A side of a bound: its value, whether it is not confirmed, and what was
#: found (``found_so_far``).
_Side = tuple[float, bool, list[str]]

#: The size below which a function searched on its own scale is searched
#: as a multiple of its size instead: the searches' tolerance, 1e-6 below
#: 1, is no longer small beside it (``_own_size_side``).
_SMALL = 1 / 64

#: The names ``method`` takes for the likelihood-ratio bounds (as the
#: univariate models'; case does not matter).
LR_NAMES = ("lr", "likelihood", "likelihood-ratio", "profile")


#: What a call's searches keep (``check.note``) where one stopped at
#: parameters with no likelihood (``_stopped_on_nan``).
_STOPPED = "stopped"
#: And where a look at the region came to a likelihood that is higher than at
#: the estimate (``_warn_higher``).
_ELSEWHERE = "higher elsewhere"
#: How many of the points are tried for one that a fit can start from.
_TRIED = 200


def _stopped_on_nan(err: ValueError) -> bool:
    """Whether ``err`` is scipy's root finder's, asked for a function that
    is ``nan`` at a point."""
    return "is NaN; solver cannot continue" in str(err)


def _why_not_found() -> str:
    """Why the current call's bound was not found, in its warning's
    words."""
    if _STOPPED in found_so_far():
        return (
            "a search stopped at parameters where the likelihood or the "
            "function bounded is not defined, as it can on a fit at the "
            "boundary of the model's support, or the constrained optimiser "
            "failed from every start"
        )
    return "the constrained optimiser failed from every start"


def is_lr(owner: Any, name: str, method: str | None) -> bool:
    """Whether ``method`` asks ``owner``'s bound method ``name`` for the
    likelihood-ratio bounds: ``"lr"`` or one of its aliases; ``"wald"`` is
    the other option (and ``None``, the default, means it, #655), and
    anything else is refused by
    :func:`~surpyval.utils.validation.check_bound_method`."""
    from ._inference import offered_without_data

    offered, reasons = offered_without_data(owner, name, ("wald", "lr"))
    return check_bound_method(owner, name, method, offered, **reasons) == "lr"


class RegionProblem(LikelihoodProblem):
    """The likelihood a ``LikelihoodRegion``'s searches move over: its
    ``neg_ll`` (and ``neg_ll_grad``, where given) at the full parameter
    vector, within the parameters' declared ``bounds``, read from
    ``region`` as they are when asked."""

    def __init__(self, region: LikelihoodRegion) -> None:
        self.region = region
        # The gradients asked for, by the parameters' bytes
        self._grad_memo: dict[bytes, npt.NDArray] = {}

    @property
    def family(self) -> Any:
        return self.region.dist

    def full_neg_ll(self, theta: npt.NDArray) -> float:
        return float(self.region.neg_ll(theta))

    def mp_neg_ll(self) -> Callable[[list], Any] | None:
        """The region's likelihood at 50 digits, where its model gives one
        (``LikelihoodRegion.mp_neg_ll``, a function of every parameter as
        mpmath numbers), for the check of a far root."""
        return getattr(self.region, "mp_neg_ll", None)

    def gives_gradient(self) -> bool:
        """Whether ``neg_ll_gradient`` gives the gradient."""
        return self.region.neg_ll_grad is not None

    def guard_count(self) -> int | None:
        """The region's likelihood's own count of its guard binding
        (``LikelihoodRegion.guard_count``, where its model gives one)."""
        count = getattr(self.region, "guard_count", None)
        return None if count is None else int(count())

    def neg_ll_gradient(self, theta: npt.NDArray) -> npt.NDArray | None:
        """The exact gradient of ``neg_ll`` at ``theta``, from
        ``neg_ll_grad``; ``None`` without one."""
        neg_ll_grad = self.region.neg_ll_grad
        if neg_ll_grad is None:
            return None
        # Kept by the parameters' bytes, as the likelihood is
        # (``_lr_raw_neg_ll``): a search asks for the same point again.
        key = np.asarray(theta, dtype=float).tobytes()
        kept = self._grad_memo
        if key not in kept:
            if len(kept) >= 4096:
                kept.clear()
            with np.errstate(all="ignore"):
                kept[key] = np.asarray(
                    neg_ll_grad(np.asarray(theta, dtype=float)),
                    dtype=float,
                )
        return kept[key]

    def declared_bounds(self) -> list[tuple[Any, Any]]:
        return self.region._bounds

    def limits(self) -> list[tuple[float, float]]:
        # No data-derived limits: with covariates, the data do not bound a
        # baseline's support parameter as they do a univariate one's.
        return [
            (-np.inf if lo is None else lo, np.inf if hi is None else hi)
            for lo, hi in self.region._bounds
        ]


class LikelihoodRegion(EstimateAtOneHalf):
    """The likelihood-ratio searches over the free parameters of a fitted
    model's likelihood: ``neg_ll(theta)``, the negative log-likelihood at
    the full parameter vector ``theta`` (in the order of ``names``),
    whose maximum is at ``params``.

    The searches are the univariate models' (``LikelihoodRatioSearches``):
    the parameters' profiles walked out to the critical value, and a
    function's extreme over the region they bound found by
    ``_PsiBoundSearch``. This class gives them the likelihood, the
    parameters' declared bounds ``bounds`` (``(lower, upper)``, ``None``
    for no bound), the parameters ``held`` (by position: held fixed in
    the fit, or not determined by the data), and the covariance ``cov``
    as the Wald scale the searches start from (none where it is not
    finite over the free parameters: they go on without it).
    ``neg_ll_grad``, where given, is the exact gradient of ``neg_ll`` at
    ``theta``, which the searches take in place of differences (one
    pass in place of one or two likelihoods a parameter: the joint
    frailty model's). ``RegressionLikelihoodRatio`` is that of a
    parametric regression model; the shared-frailty and semi-parametric
    proportional odds models' ``param_cb(method="lr")`` search theirs
    (#617), through the one front door, ``profile_bounds``
    (``surpyval._likelihood_ratio.profile``).
    """

    #: The likelihood's own count of its guard binding, where its model
    #: gives one (``LikelihoodProblem.guard_count``: a JointFrailty's
    #: frailty integral, ``joint_frailty.guard_hits``); ``None`` for none.
    guard_count: Callable[[], int] | None = None

    method = "MLE"
    offset = False
    lfp = False
    zi = False
    # No distribution family: the searches look for its edge limits and
    # search scales (``dist._lr_limit_nlls``, ``_lr_search_sd``,
    # ``_lr_profile_starts``) and find none.
    dist: Any = None
    # The likelihood at 50 digits, a function of every parameter as
    # mpmath numbers, where the model gives one (``RegionProblem``)
    mp_neg_ll: Callable[[list], Any] | None = None

    def __init__(
        self,
        neg_ll: Callable[[npt.NDArray], float],
        params: npt.ArrayLike,
        names: list[str],
        bounds: list[tuple[Any, Any]],
        held: set[int],
        cov: npt.NDArray | None,
        point: Any = None,
        neg_ll_grad: Callable[[npt.NDArray], npt.NDArray] | None = None,
    ) -> None:
        self.neg_ll = neg_ll
        self.neg_ll_grad = neg_ll_grad
        self.names = list(names)
        self.point = point
        self.params = np.array(params, dtype=float)
        # What the searches' kept likelihoods are of (``_lr_raw_neg_ll``
        # keys its memo by this object)
        self.surv_data = cast(Any, object())
        self._held_idx = set(held)
        self._bounds = list(bounds)
        free = self._free()
        if cov is not None:
            cov = np.asarray(cov, dtype=float)
            if not np.all(np.isfinite(cov[np.ix_(free, free)])):
                cov = None
        self.hess_inv = cov

    # -- what the searches read --------------------------------------------
    def _user_fixed_idx(self) -> set:
        return self._held_idx

    #: The problem this region's searches move over (``_lr_problem``)
    _problem_class: type = RegionProblem

    def _lr_problem(self) -> RegionProblem:
        """The likelihood the searches move over (``RegionProblem``),
        kept (dropped when the searches pickle, as every ``_lr_``
        attribute is). The mixin's hooks (``_lr_full_neg_ll``,
        ``_lr_lean_data``, ``_lr_declared_bounds``, ``_lr_limits``) ask
        it."""
        kept = self.__dict__.get("_lr_problem_kept")
        if kept is None:
            kept = self._problem_class(self)
            self.__dict__["_lr_problem_kept"] = kept
        return kept

    def _lr_gives_gradient(self) -> bool:
        """``RegionProblem.gives_gradient``."""
        return self._lr_problem().gives_gradient()

    def _lr_neg_ll_gradient(self, theta: npt.NDArray) -> npt.NDArray | None:
        """``RegionProblem.neg_ll_gradient``."""
        return self._lr_problem().neg_ll_gradient(theta)

    def _free(self) -> list[int]:
        return [j for j in range(len(self.params)) if j not in self._held_idx]

    # -- the region --------------------------------------------------------
    def _lr_find_region(self, free: list[int], crit: float) -> tuple[
        list[tuple[Any, Any]],
        list[list[npt.NDArray]],
        list[npt.NDArray] | None,
    ]:
        """The region the searches start from (``_lr_region``): the box
        of the coordinates' ends, no walks' points, and the boundary
        traced along rays in every direction of the Wald metric
        (``_lr_trace_rays``).

        The univariate searches walk every parameter's profile out to the
        critical value first, for the box and the points far out along
        the region's valleys. A regression model has more parameters, and
        a likelihood many times slower (an accelerated life model's, about
        1 ms on 72 units): the walks of the four parameters of #583's
        model were 85% of an 85 s bound. Its region is near an
        ellipsoid in the search coordinates (its log-life is linear in
        them), and each bound is found from the traced point where the
        function is most extreme, which includes the boundary along the
        function's own Wald direction (``_cb_lr_psi_bounds``). The answer
        is checked as the univariate one is (``_PsiBoundSearch``), and
        where it does not check out the searches go on as theirs do."""
        coords, limits = self._lr_coords()
        box = self._lr_box(
            [coords[j] for j in free], [limits[j] for j in free]
        )
        seeds: list[list[npt.NDArray]] = [[] for _ in range(2 * len(free))]
        with np.errstate(all="ignore"):
            trace = self._lr_trace(free, crit, seeds)
        return box, seeds, trace

    def _lr_traces(self, free: list[int]) -> bool:
        return len(free) >= 1

    def _lr_trace_rays(self, L: npt.NDArray) -> list[npt.NDArray]:
        """Rays along each axis of the Wald metric (whose Cholesky factor
        is ``L``) both ways, and, with up to five parameters, along each
        diagonal: ``2 k + 2**k`` rays for ``k`` parameters."""
        k = L.shape[0]
        whitened = [s * e for e in np.eye(k) for s in (1.0, -1.0)]
        if 1 < k <= 5:
            for signs in np.ndindex(*(2,) * k):
                whitened.append((1.0 - 2.0 * np.array(signs)) / np.sqrt(k))
        return [L @ w for w in whitened]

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
        unsettled: set[float] | None = None,
    ) -> tuple[float, float]:
        """``LikelihoodRatioSearches._cb_lr_psi_bounds``, with the boundary
        along the Wald direction of ``psi_of`` added to the traced points:
        where the region is an ellipsoid, the extreme is there."""
        extra = self._psi_rays(psi_of, free, crit)
        trace = (
            None if trace is None and not extra else [*(trace or []), *extra]
        )
        return super()._cb_lr_psi_bounds(
            psi_of,
            free,
            crit,
            want_lower,
            want_upper,
            ends,
            box,
            seeds,
            trace,
            unsettled=unsettled,
        )

    def _psi_rays(
        self,
        psi_of: Callable[[npt.NDArray], float],
        free: list[int],
        crit: float,
    ) -> list[npt.NDArray]:
        """The boundary of the region along the Wald direction of
        ``psi_of`` both ways: ``± Sigma g``, ``g`` its gradient in the
        search coordinates at the estimate and ``Sigma`` the Wald
        covariance there (the points of the Wald ellipsoid where its
        linear approximation is most extreme)."""
        if self._lr_wald_cov() is None:
            return []
        L = self._lr_wald_factor(free)
        if L is None:
            return []
        excess, u_hat, _ = self._lr_ray_excess(free, crit)
        coords, _ = self._lr_coords()

        def psi_u(u: npt.NDArray) -> float:
            theta = self.params.copy()
            theta[free] = [coords[j].from_u(v) for j, v in zip(free, u)]
            return float(psi_of(theta))

        out = []
        with np.errstate(all="ignore"):
            g = central_gradient(psi_u, u_hat)
            d = L @ (L.T @ g)
            size = float(np.sqrt(g @ d))
            if not (np.all(np.isfinite(d)) and np.isfinite(size) and size > 0):
                return []
            for sign in (1.0, -1.0):
                ray = sign * d / size
                r = self._lr_crossing(excess, u_hat, ray, crit)
                if r is not None:
                    out.append(u_hat + r * ray)
        return out


def _not_below_0(value: float) -> float:
    """An end of a bound on a hazard or a density, which cannot be negative
    (``nan`` stays ``nan``)."""
    return float(np.maximum(value, 0.0))


def _constant_hazard_density(
    x: float, h_hat: float, k: int, hazard_side: Callable[[int], _Side]
) -> _Side:
    """The ``k``-th side (0 lower, 1 upper) of ``df(x) = h exp(-h x)``, for
    a hazard ``h`` that is the same at every time (an additive hazards
    model with an Exponential baseline), ``h_hat`` at the estimate, from
    the sides of ``h`` itself (``hazard_side``).

    ``df`` is a function of ``h`` alone, so its extremes over the region
    are its extremes over the interval of ``h``. It rises to its peak at
    ``h = 1 / x`` and falls after it: the lower bound is at one of the two
    ends of the interval, and the upper bound is the peak where the
    interval holds it, else the end nearer to it. It is in doubt, or not
    found, where an end it can depend on is."""

    def density(h: float) -> float:
        if x > 0 and h == np.inf:
            return 0.0
        # (a hazard below 0 is no distribution's: the least is 0)
        h = _not_below_0(h)
        return float(h * np.exp(-h * x))

    if k == 0:
        low, high = hazard_side(0), hazard_side(1)
        value = float(np.minimum(density(low[0]), density(high[0])))
        found = [*low[2], *(f for f in high[2] if f not in low[2])]
        return value, low[1] or high[1], found
    peak = 1.0 / x if x > 0 else np.inf
    rising = h_hat < peak
    h, unsure, found = hazard_side(1 if rising else 0)
    if h >= peak if rising else h <= peak:
        return density(peak), False, []
    return density(h), unsure, found


def _power_of_2(size: float) -> float:
    """The power of 2 at or below ``size``, a positive number."""
    return float(np.ldexp(1.0, int(np.frexp(size)[1]) - 1))


class FamilyLimits:
    """A family's limits at the edges of its parameters' space, as the
    searches read them (``LikelihoodProblem.limit_nlls``, set as a region's
    family, ``dist``): the negative
    log-likelihood at each, by the side ``(idx, direction)`` of a
    parameter's interval that runs to it."""

    def __init__(self, nlls: dict[tuple[int, float], float]) -> None:
        self.nlls = nlls

    def _lr_limit_nlls(
        self, neg_ll: Any, params: Any, data: Any = None
    ) -> dict:
        return dict(self.nlls)


class StableHalfLimit:
    """The limit of an inverse Gaussian frailty's likelihood as its
    variance ``theta`` grows, for the likelihood-ratio searches
    (``_lr_limit_nlls``, set as a region's family, ``dist``).

    The inverse Gaussian frailty's Laplace transform is ``exp((1 - sqrt(1
    + 2 theta s)) / theta)``; with the cumulative hazard scaled by
    ``theta`` as ``theta`` grows (the baseline's scale following), it
    tends to ``exp(-sqrt(2 s'))``, a positive stable frailty of index
    1/2 (Hougaard 2000, section 7.4): ``theta = 1/2`` in the positive
    stable family's terms (index ``1 - theta``). The limit's negative
    log-likelihood is that model's, ``stable_neg_ll`` (on the same
    parameters, in the same order), maximised over the other parameters
    with its ``theta`` at 1/2, from the fit; it is given under
    ``theta``'s upper side, which runs to it. Far along that side the
    profile is level to the limit (a shared-frailty Weibull's at
    12.472337 from ``theta`` = 1e8) and the arithmetic loses it, and the
    walk read noise as a crossing at 5e149 (#1687)."""

    def __init__(
        self,
        stable_neg_ll: Callable[[npt.NDArray], float],
        names: list[str],
        bounds: list[tuple[Any, Any]],
        held: set[int],
        theta_idx: int,
    ) -> None:
        self.stable_neg_ll = stable_neg_ll
        self.names = list(names)
        self.bounds = list(bounds)
        self.held = set(held)
        self.theta_idx = theta_idx

    def _lr_limit_nlls(
        self, neg_ll: Any, params: Any, data: Any = None
    ) -> dict:
        j = self.theta_idx
        start = np.array(params, dtype=float)
        start[j] = 0.5
        bounds = list(self.bounds)
        bounds[j] = (0, 1)
        stable = LikelihoodRegion(
            self.stable_neg_ll, start, self.names, bounds, self.held, None
        )
        from scipy.optimize import minimize

        from surpyval._likelihood_ratio.search import LRPath

        coords, _ = stable._lr_coords()
        free = [i for i in range(start.size) if i != j and i not in self.held]

        def at(u: npt.NDArray) -> float:
            theta = start.copy()
            theta[free] = [coords[i].from_u(v) for i, v in zip(free, u)]
            nll = float(self.stable_neg_ll(theta))
            return nll if np.isfinite(nll) else np.inf

        # The profile's search, then Nelder-Mead from its answer until it
        # no longer improves: the limit decides a side where the walk is
        # within 1e-3 of its deviance (``_lr_walk``), which the gradient
        # search alone stopped short of by 0.8 (a shared-frailty Weibull)
        path = LRPath()
        with ignoring_warnings(), np.errstate(all="ignore"):
            nll = float(stable._profile_neg_ll(j, 0.5, path=path))
            if not path.u:
                return {}
            u = np.asarray(path.u[-1], dtype=float)
            for _ in range(20):
                res = minimize(
                    at,
                    u,
                    method="Nelder-Mead",
                    options={"xatol": 1e-10, "fatol": 1e-12, "maxiter": 20000},
                )
                if not res.fun < nll - 1e-12:
                    break
                nll, u = float(res.fun), np.asarray(res.x)
        return {(j, 1.0): nll} if np.isfinite(nll) else {}


#: How many quantiles a search is given on a side whose end is known already
#: (it takes some 100 to 1,000 where it does not wander), and how many one
#: counts for that has no closed form, or is past the doubles in it
_PATIENCE, _SOLVED = 3000, 100


#: The logs between which an end of a rate is searched for
_RATE_ENDS = (_LN_TINY, _LN_MAX)


#: An end that the searches come to: as a bound, the function's value there,
#: and the parameters, if they are known
_Searched = tuple[Any, float, "npt.NDArray | None"]


class _GaveUp(Exception):
    """A search has asked for more than its ``_PATIENCE``."""


def _further(reached: float, stop: float, hat: float, way: float) -> bool:
    """Whether ``reached`` lies further out from ``hat`` on the side ``way``
    than ``stop``, by more than an end is known to (``SHORT``)."""
    if np.isinf(reached):
        return bool(np.isfinite(stop))
    return bool(way * (reached - stop) > SHORT * abs(reached - hat))


class RegressionProblem(RegionProblem):
    """The likelihood a ``RegressionLikelihoodRatio``'s searches move
    over: a ``RegionProblem``, with an additive hazards model's support."""

    region: RegressionLikelihoodRatio

    def gives_many(self) -> bool:
        return self._many() is not None

    def neg_ll_many(self, thetas: npt.NDArray) -> list[float | None]:
        many = self._many()
        return super().neg_ll_many(thetas) if many is None else many(thetas)

    def _many(self) -> Callable[..., Any] | None:
        """The fitter's likelihood at many parameter vectors together
        (``_many_at_once.neg_ll_many``), kept for the region's data."""
        data = self.region.surv_data
        if self._many_kept is None or self._many_kept[0] is not data:
            from ._many_at_once import neg_ll_many

            self._many_kept = (
                data,
                neg_ll_many(self.region.fitted.model, data),
            )
        return self._many_kept[1]

    #: ``(data, what _many gives for them)``
    _many_kept: tuple[Any, Callable[..., Any] | None] | None = None

    def mp_neg_ll(self) -> Callable[[list], Any] | None:
        """The fitter's likelihood at 50 digits of the region's data, where it
        gives one (``fitter._lr_mp_neg_ll``)."""
        find = getattr(self.region.fitted.model, "_lr_mp_neg_ll", None)
        return None if find is None else find(self.region.surv_data)

    def support(self) -> Callable[[npt.NDArray], npt.NDArray] | None:
        """An additive hazards model's support at the observed points
        (#828): ``H`` at every one, and ``h`` at the times and bounds,
        each as a share of the baseline's (so the constraints are of a
        size), which must be ``>= 0``; the likelihood is not defined
        where one is not, and its region is cut off there (#837)."""
        region = self.region
        if not region.fitted._is_additive():
            return None
        fitter = region.fitted.model
        points = fitter._observed_points(region.surv_data)
        k = fitter.k_dist

        def shares(theta: npt.NDArray) -> npt.NDArray:
            out = []
            for x, Z, observed in points:
                pairs = [(fitter.Hf, fitter.Hf_dist)]
                if observed:
                    pairs.append((fitter.hf, fitter.hf_dist))
                for f, f0 in pairs:
                    v = np.ravel(np.asarray(f(x, Z, *theta), dtype=float))
                    v0 = np.broadcast_to(
                        np.ravel(np.asarray(f0(x, *theta[:k]), dtype=float)),
                        v.shape,
                    )
                    out.append(np.where(v0 > 0, v / v0, v))
            return np.concatenate(out)

        return shares


class RegressionLikelihoodRatio(LikelihoodRegion):
    """The likelihood-ratio searches of a fitted
    :class:`ParametricRegressionModel`, at the parameters ``params`` with
    the baseline at the covariates ``center``.

    ``LikelihoodRegion`` with the regression model's likelihood
    (``model.neg_ll`` on the data, centred at ``center``), its
    parameters' declared bounds (the distribution's, then the life
    model's, or none for a coefficient), the parameters it held fixed or
    could not determine, and its covariance ``cov``. A ``cb`` searches in
    the parameterisation of the centred fit behind a model that reports
    its baseline at ``Z = 0`` (#463), where the coefficients and the
    baseline are not nearly collinear: the likelihood, and so the region
    and its bounds, are the same in both.
    """

    _problem_class = RegressionProblem

    def __init__(
        self,
        model: ParametricRegressionModel,
        params: npt.NDArray,
        center: npt.NDArray | None,
        cov: npt.NDArray | None,
        point: tuple,
    ) -> None:
        from ._fit_skeleton import centred_copy

        names = list(model.parameter_names)
        held = model._held()
        ends = [i for i, nm in enumerate(names) if nm in model._on_an_end()]
        if ends:
            # A share of 1 is at infinity on the search's scale: from beside it
            params = np.array(params, dtype=float)
            params[ends] = 1.0 - 1e-9
        super().__init__(
            self._regression_neg_ll,
            params,
            names,
            list(model._parameter_bounds()),
            {i for i, nm in enumerate(names) if nm in held},
            cov,
            point,
        )
        self.fitted = model
        self.center = center
        data = model.data
        if center is not None and np.any(center):
            data = centred_copy(data, center)
        self.surv_data = data
        self.dist = model.distribution
        # The calls of ``path_band`` so far (each keeps its bounds apart)
        self._path_calls = 0

    def solved(self) -> Direct | None:
        """What solves this model's bounds directly
        (``surpyval.univariate._direct_lr``), kept; ``None`` where they are
        left to the searches."""
        if "_solved_kept" not in self.__dict__:
            self.__dict__["_solved_kept"] = for_regression(self)
        return self.__dict__["_solved_kept"]

    def _lr_truncated(self) -> bool:
        """Whether an observation could only be seen in a window that cuts
        off a part of the distribution (not of an additive hazards model,
        whose region its support cuts off)."""
        if self.fitted._is_additive():
            return False
        t = np.asarray(self.surv_data.t, dtype=float)
        lo, hi = np.nan_to_num(np.asarray(self.dist.support, dtype=float))
        return bool(np.any(t[:, 0] > lo) or np.any(t[:, 1] < hi))

    def _lr_windows_lost(self, theta: npt.NDArray) -> bool:
        data, model = self.surv_data, self.fitted.model
        low = np.concatenate([data.x_tl, data.x_il])
        high = np.concatenate([data.x_tr, data.x_ir])
        n = np.concatenate([data.n_t, data.n_i])
        inside = np.isfinite(low) & np.isfinite(high)
        if not np.any(inside):
            return False
        rows = np.concatenate([data.Z_t, data.Z_i])[inside]
        low, high = low[inside], high[inside]
        return subtraction_lost(
            model.ff(low, rows, *theta),
            model.ff(high, rows, *theta),
            # (by ``ff`` alone, though the likelihood takes a window above
            # the median from ``log_sf``: stricter than it needs, so a bound
            # that rests on such a point still says it is not confirmed)
            None,
            None,
            n[inside],
        )

    def _regression_neg_ll(self, theta: npt.NDArray) -> float:
        data = self.surv_data
        if self._lr_untraced is None or self._lr_untraced[0] is not data:
            self._lr_untraced = data, untraced(self.fitted.model, data)
        return float(self._lr_untraced[1].neg_ll(data, *theta))

    #: ``(data, the fitter for likelihoods of it)``
    _lr_untraced: tuple[Any, Any] | None = None

    def _linear(self) -> AdditiveRegion | None:
        """The region of an additive hazards model linear in its parameters
        (``_linear_region``: an Exponential or a Rayleigh baseline), or in all
        but its shape (``_shape_region``: a Weibull or a Gompertz), whose
        extremes need no walk from the estimate; ``None`` for any other."""
        if "_linear_region" not in self.__dict__:
            from .additive_hazards._linear_region import linear_region
            from .additive_hazards._shape_region import shape_region

            found = linear_region(self) or shape_region(self)
            self.__dict__["_linear_region"] = found
        return self.__dict__["_linear_region"]

    def _linear_alone(self) -> bool:
        """Whether a bound not found in :meth:`_linear` is not to be searched
        for either: on every such baseline but the Exponential the searches
        can stop short with no warning."""
        from .parametric_regression_model import LR_LINEAR_ADDITIVE

        kind = _baseline_kind(self.dist)
        return self.fitted._is_additive() and kind in LR_LINEAR_ADDITIVE

    def _linear_sides(
        self,
        n: int,
        ends_of: Callable[[AdditiveRegion, int, tuple[bool, bool]], tuple],
        want: tuple[bool, bool],
    ) -> tuple[npt.NDArray, npt.NDArray, list[int], list[int]] | None:
        """The bounds of ``n`` queries over the region of :meth:`_linear`,
        ``ends_of(region, i, want)`` the two of the ``i``-th, as ``band``
        returns them; ``None`` for a model that has no such region, or
        where one of them was not found, which the searches then look
        for (unless :meth:`_linear_alone`)."""
        if not self._free():
            return None
        region, alone = self._linear(), self._linear_alone()
        if region is None and not alone:
            return None
        found = np.full((n, 2), np.nan)
        if region is not None:
            with np.errstate(all="ignore"):
                for i in range(n):
                    found[i] = ends_of(region, i, want)
        lost = np.any(np.isnan(found[:, list(want)]), axis=1)
        if np.any(lost) and not alone:
            return None
        lower, upper = found.T
        nan, failed = np.full(n, np.nan), [
            int(i) for i in np.flatnonzero(lost)
        ]
        return (
            lower if want[0] else nan,
            upper if want[1] else nan,
            failed,
            [],
        )

    def band(
        self,
        x: npt.NDArray,
        rows: npt.NDArray,
        on: str,
        crit: float,
        want: tuple[bool, bool],
    ) -> tuple[npt.NDArray, npt.NDArray, list[int], list[int]]:
        """The likelihood-ratio bounds on ``on`` at each pair of a time
        ``x[i]`` and covariate row ``rows[i]``: ``(lower, upper)`` on the
        scale of ``on`` (``nan`` for a side not asked for), and the
        positions where a side was not found, and where its search did
        not converge (``_lr_band``).

        Searched on the scale of the univariate band: the logit of ``sf``
        (from which the ``sf``, ``ff`` and ``Hf`` bounds all come), the
        log of ``hf`` or ``df``. An additive hazards model's hazard and
        cumulative hazard can be negative (documented), so its bounds are
        searched on ``-Hf`` and on ``hf`` or ``df`` themselves, and a
        bound that reaches past the range of its function (parameters in
        the region with a negative hazard or ``Hf`` there, where they
        make no distribution: the support is kept at the observations
        only) ends at it, as the Wald bound stays inside it. The bounds
        are those of the region whatever the scale: it moves only where
        the searches step.

        Those of a truncated regression that ``LinearRegion`` serves are
        looked at in its coordinates too, and an end is taken from there
        (``_survival_by_level``, ``_rates_by_look``).
        """
        model = self.fitted.model
        additive = self.fitted._is_additive()
        survival = on in ("sf", "ff", "Hf")
        value: Callable[[Any], Any]
        if survival:
            to_psi, ends, value = _survival_scale(on, additive)

            def H_at(i: int, theta: npt.NDArray) -> float:
                H = model.Hf(x[i : i + 1], rows[i : i + 1], *theta)
                return float(np.asarray(H, dtype=float).reshape(-1)[0])

            def psi_of(i: int, theta: npt.NDArray) -> float:
                return to_psi(H_at(i, theta))

        else:
            fn = model.hf if on == "hf" else model.df

            def psi_of(i: int, theta: npt.NDArray) -> float:
                g = fn(x[i : i + 1], rows[i : i + 1], *theta)
                g = float(np.asarray(g, dtype=float).reshape(-1)[0])
                return g if additive else float(np.log(g))

            if additive:
                ends, value = (-_FLOAT_MAX, _FLOAT_MAX), _not_below_0
                if on == "df" and self._free() and not self._linear_alone():
                    return self._density_rows(psi_of, x, rows, crit, want)
            else:
                ends, value = _RATE_ENDS, np.exp

        def linear_ends(
            region: AdditiveRegion, i: int, want: tuple[bool, bool]
        ) -> tuple:
            if on == "df":
                return region.density(x[i], rows[i], crit, want)
            if not survival:
                ends = region.hazard(x[i], rows[i], crit, want)
                return tuple(map(value, ends))
            rising = on in ("ff", "Hf")
            low, high = region.cumulative(
                x[i], rows[i], crit, want if rising else want[::-1]
            )
            ends = value(-low), value(-high)
            return ends if rising else ends[::-1]

        linear = self._linear_sides(len(x), linear_ends, want)
        if linear is not None:
            return linear

        def key_of(i: int) -> tuple:
            return float(x[i]), rows[i].tobytes()

        kind = "survival" if survival else on

        def searched(
            at: npt.NDArray, want: tuple[bool, bool]
        ) -> tuple[npt.NDArray, npt.NDArray, list[int], list[int]]:
            """The bounds at the positions ``at`` by the searches alone."""
            found = self._side_by_side(
                lambda i, theta: psi_of(at[i], theta),
                x[at],
                lambda i: key_of(at[i]),
                kind,
                crit,
                ends,
                value,
                want,
                falling=on in ("ff", "Hf"),
            )
            if on == "Hf" and not additive:
                return self._Hf_tail(
                    found,
                    lambda i, theta: H_at(at[i], theta),
                    x[at],
                    lambda i: key_of(at[i]),
                    kind,
                    crit,
                    want,
                )
            return found

        region = self._straight_region(crit)
        if region is None or not self._free():
            return searched(np.arange(len(x)), want)
        if not survival:
            return self._rates_by_look(
                region, x, rows, on, crit, want, psi_of, searched
            )
        return self._survival_by_level(
            region, x, rows, on, crit, want, psi_of, value, searched
        )

    def _one_side(
        self,
        i: int,
        side: int,
        psi_of: Callable[[int, npt.NDArray], float],
        key: tuple,
        kind: str,
        crit: float,
        ends: tuple[float, float],
    ) -> tuple[float, npt.NDArray | None]:
        """The end that the searches come to on the side ``side`` (0 lower, 1
        upper) of ``psi_of(i, theta)``, on its own scale, and the ``theta`` it
        is at; ``nan`` where they are left (``_PATIENCE``)."""
        tried: dict[float, npt.NDArray] = {}
        patience = _PATIENCE

        def counted(i: int, theta: npt.NDArray) -> float:
            nonlocal patience
            patience -= 1
            if patience < 0:
                raise _GaveUp
            value = psi_of(i, theta)
            tried[value] = np.array(theta, dtype=float)
            return value

        try:
            psi = self._lr_band_rows(
                np.array([i]),
                np.array([0]),
                counted,
                lambda i: key,
                f"{kind} by its own look",
                self._free(),
                crit,
                ends,
                float,
                (side == 0, side == 1),
            )[side][0]
        except _GaveUp:
            return np.nan, None
        return psi, tried.get(psi)

    def _rates_by_look(
        self,
        region: LinearRegion,
        x: npt.NDArray,
        rows: npt.NDArray,
        on: str,
        crit: float,
        want: tuple[bool, bool],
        psi_of: Callable[[int, npt.NDArray], float],
        searched: Callable[[npt.NDArray, tuple[bool, bool]], tuple],
    ) -> tuple[npt.NDArray, npt.NDArray, list[int], list[int]]:
        """``band`` on ``hf`` or ``df`` from the ``region`` in the coordinates
        in which it is straight, with the log of the rate held
        (``LinearRegion.rate``). A side whose end is seen there is that end,
        or the one of the searches (``psi_of``) where the two are the same;
        the others are those of ``searched``."""
        n, ways = len(x), (-1.0, 1.0)
        lower, upper = np.full(n, np.nan), np.full(n, np.nan)
        shown: dict[tuple[int, int], float] = {}
        with np.errstate(all="ignore"):
            time = region.f.time(x)

        def query_of(i: int, way: float) -> tuple:
            return on, float(x[i]), rows[i].tobytes()

        def search(i: int, side: int) -> _Searched:
            psi, theta = self._one_side(
                i, side, psi_of, query_of(i, 0.0)[1:], on, crit, _RATE_ENDS
            )
            return psi, psi, theta

        def read(psi: float) -> float:
            with np.errstate(over="ignore", under="ignore"):
                return float(np.exp(psi))

        for i, side in product(range(n), (0, 1)):
            if not want[side] or not np.isfinite(time[i]):
                continue
            found = self._straight_side(
                query_of(i, ways[side]),
                partial(region.rate, on, float(time[i]), rows[i]),
                crit,
                ways[side],
                partial(search, i, side),
                float,
            )
            if found is not None:
                shown[i, side] = read(found[0])
                if found[1]:
                    self._warn_second_range()
        self._warn_higher(region)
        failed, unsettled = self._other_sides(
            (lower, upper),
            shown,
            want,
            crit,
            searched,
            query_of,
            ways,
            lambda at: float(np.log(at)),
        )
        return lower, upper, failed, unsettled

    def _survival_by_level(
        self,
        region: LinearRegion,
        x: npt.NDArray,
        rows: npt.NDArray,
        on: str,
        crit: float,
        want: tuple[bool, bool],
        psi_of: Callable[[int, npt.NDArray], float],
        value: Callable[[Any], Any],
        searched: Callable[[npt.NDArray, tuple[bool, bool]], tuple],
    ) -> tuple[npt.NDArray, npt.NDArray, list[int], list[int]]:
        """``band`` on ``sf``, ``ff`` or ``Hf`` from the ``region`` in the
        coordinates in which it is straight, one of which is the level at
        the time and the covariates asked for (``LinearRegion.level``). A
        side whose end is seen there is that end, or the one of the searches
        on the logit of the survival (``psi_of``, ``value``) where the two
        are the same; the others are those of ``searched``."""
        n, f = len(x), region.f

        def search(i: int, way: float) -> _Searched:
            """The end that the searches come to on the side ``way`` of the
            level: a logit, the level there, and the parameters."""
            psi, theta = self._one_side(
                i,
                int(way < 0),
                psi_of,
                (float(x[i]), rows[i].tobytes()),
                "survival",
                crit,
                (_LN_TINY, -_LN_TINY),
            )
            return ("logit", psi), f.level_of_logit(psi), theta

        def read(found: tuple[str, float]) -> float:
            scale, at = found
            if scale == "logit":
                return float(value(at))
            H = f.cumulative(at)
            return {"sf": np.exp(-H), "ff": -np.expm1(-H), "Hf": H}[on]

        # (the lower side of the survival is the upper one of the level)
        rising = (-1.0, 1.0) if on in ("ff", "Hf") else (1.0, -1.0)
        lower, upper = np.full(n, np.nan), np.full(n, np.nan)
        shown: dict[tuple[int, int], float] = {}
        asked = [side for side in (0, 1) if want[side]]
        with np.errstate(all="ignore"):
            time = f.time(x)

        def look(i: int, way: float, on: str) -> tuple[Any, bool] | None:
            return self._straight_side(
                (on, float(x[i]), rows[i].tobytes()),
                partial(region.level, float(time[i]), rows[i], on),
                crit,
                way,
                partial(search, i, way),
                lambda stop: ("level", stop),
            )

        def scale_of(way: float) -> str:
            """The scale a side is looked at on: one for the three functions,
            but where the survival is 1 to the last double, and ``ff`` and
            ``Hf`` are not 0 yet."""
            return "sf" if on == "sf" and way < 0 else "ff"

        for i, side in product(range(n), asked):
            if not np.isfinite(time[i]):
                continue
            way = rising[side]
            found = look(i, way, scale_of(way))
            if found is None:
                continue
            if on == "Hf" and found[0] == ("level", np.inf):
                # (the survival is 0, and its log can have an end all the
                # same; it is infinite where none is seen)
                found = look(i, way, "Hf") or found
            shown[i, side] = read(found[0])
            if found[1]:
                self._warn_second_range()
        self._warn_higher(region)

        def level_at(value: float) -> float:
            H = {
                "sf": -np.log(value),
                "ff": -np.log1p(-value),
                "Hf": value,
            }[on]
            return f.level_of_logit(float(-H - np.log(-np.expm1(-H))))

        failed, unsettled = self._other_sides(
            (lower, upper),
            shown,
            want,
            crit,
            searched,
            lambda i, way: (scale_of(way), float(x[i]), rows[i].tobytes()),
            rising,
            level_at,
        )
        return lower, upper, failed, unsettled

    def _other_sides(
        self,
        bounds: tuple[npt.NDArray, npt.NDArray],
        shown: dict[tuple[int, int], float],
        want: tuple[bool, bool],
        crit: float,
        searched: Callable[[npt.NDArray, tuple[bool, bool]], tuple],
        query_of: Callable[[int, float], tuple],
        ways: tuple[float, float],
        stop_of: Callable[[float], float],
    ) -> tuple[list[int], list[int]]:
        """Fill in the ``bounds`` (lower, upper) with the sides ``(i, side)``
        that are ``shown`` (``_straight_side``) and, of those asked for
        (``want``), with what the searches ``searched`` come to on the
        others: a side alone, so that nothing is said of one that is shown.
        Returned: the positions where a side was not found, and where one is
        in doubt, the ones that a look went past included (``query_of``, the
        side ``ways`` and the value ``stop_of`` of the function looked at)."""
        failed: set[int] = set()
        unsettled: set[int] = set()
        for side in (0, 1):
            left = [i for i in range(len(bounds[0])) if (i, side) not in shown]
            if not want[side] or not left:
                continue
            *found, bad, unsure = searched(
                np.array(left), (side == 0, side == 1)
            )
            bounds[side][left] = found[side]
            failed |= {left[i] for i in bad}
            unsettled |= {left[i] for i in unsure}
            for i, at in zip(left, found[side]):
                with np.errstate(all="ignore"):
                    stop = stop_of(at)
                query, way = query_of(i, ways[side]), ways[side]
                past, given_up = self._straight_reaches(query, crit, way, stop)
                if past:
                    note("witness")
                if past or given_up:
                    unsettled.add(i)
        for (i, side), value in shown.items():
            bounds[side][i] = value
        return sorted(failed), sorted(unsettled)

    def _Hf_tail(
        self,
        found: tuple[npt.NDArray, npt.NDArray, list[int], list[int]],
        H_at: Callable[[int, npt.NDArray], float],
        x: npt.NDArray,
        key_of: Callable[[int], tuple],
        kind: str,
        crit: float,
        want: tuple[bool, bool],
    ) -> tuple[npt.NDArray, npt.NDArray, list[int], list[int]]:
        """The band ``found`` on ``Hf``, from the survival's scale, with the
        ends past that scale's (``sf`` = 2.2e-308, ``Hf`` = 708.4) searched
        on the log of ``Hf(i, theta)``, ``H_at``, as the univariate
        ``_cb_lr_Hf_tail`` does: they came out as 708.4, or infinite,
        however far the region goes."""
        ends = np.array(found[0]), np.array(found[1])
        failed, unsettled = list(found[2]), list(found[3])
        most = -_LN_TINY * (1 - 1e-6)
        for side in (0, 1):
            at = [
                int(i)
                for i in np.flatnonzero(ends[side] >= most)
                if want[side] and np.isfinite(H_at(int(i), self.params))
            ]
            if not at or not self._free():
                continue

            def psi_of(j: int, theta: npt.NDArray) -> float:
                return float(np.log(H_at(at[j], theta)))

            *redone, bad, unsure = self._side_by_side(
                psi_of,
                x[at],
                lambda j: key_of(at[j]),
                f"{kind}/log Hf",
                crit,
                (_LN_TINY, _LN_MAX),
                np.exp,
                (side == 0, side == 1),
                falling=False,
            )
            ends[side][at] = redone[side]
            failed += [at[j] for j in bad]
            unsettled += [at[j] for j in unsure]
        return ends[0], ends[1], sorted(set(failed)), sorted(set(unsettled))

    def _density_rows(
        self,
        psi_of: Callable[[int, npt.NDArray], float],
        x: npt.NDArray,
        rows: npt.NDArray,
        crit: float,
        want: tuple[bool, bool],
    ) -> tuple[npt.NDArray, npt.NDArray, list[int], list[int]]:
        """``band`` on the density of an additive hazards model,
        ``df = h exp(-H)``: it rises with the hazard ``h`` and falls with
        the cumulative hazard ``H``, which move together over the region,
        so it can be low both where they are low and where they are high,
        and a search on ``df`` itself can stop at the wrong low end with
        nothing to say (a centred ExponentialAH's 99% lower bound on
        ``df(8)`` was 0.0311 for 0.0241). With an Exponential baseline it
        is read from the interval of the hazard
        (``_constant_hazard_density``); no other has likelihood-ratio
        bounds (``LR_CHECKED_ADDITIVE``)."""
        model = self.fitted.model
        constant = _baseline_kind(self.dist) == "Exponential"

        def key_of(i: int) -> tuple:
            return float(x[i]), rows[i].tobytes()

        def search(i: int, k: int, psi: Any, kind: str) -> _Side:
            return self._own_size_side(
                i, k, psi, key_of, kind, crit, (-_FLOAT_MAX, _FLOAT_MAX)
            )

        def hazard(i: int, theta: npt.NDArray) -> float:
            v = model.hf(x[i : i + 1], rows[i : i + 1], *theta)
            return float(np.asarray(v, dtype=float).reshape(-1)[0])

        def hazard_side(i: int, k: int) -> _Side:
            found = self._linear_sides(
                1,
                lambda region, _, want: region.hazard(
                    x[i], rows[i], crit, want
                ),
                (k == 0, k == 1),
            )
            if found is None:
                return search(i, k, hazard, "hf")
            return float(found[k][0]), False, []

        def side_of(i: int, k: int) -> _Side:
            if not constant:
                return search(i, k, psi_of, "df")
            return _constant_hazard_density(
                float(x[i]),
                hazard(i, self.params),
                k,
                partial(hazard_side, i),
            )

        order = np.argsort(x, kind="stable")
        return self._sides(len(x), order, side_of, _not_below_0, want)

    def _size_at_fit(self, psi: Callable[[npt.NDArray], float]) -> float:
        """The size of ``psi`` at the estimate, always a positive number:
        its magnitude there or, where that is larger, the most ``psi``
        moves over one standard error of a free parameter (an estimate of
        0, or next to it, has no size of its own); 1 where neither is a
        positive number."""

        def at(theta: npt.NDArray) -> float:
            try:
                return float(psi(theta))
            except (ArithmeticError, ValueError):
                return float("nan")

        with np.errstate(all="ignore"):
            here = at(self.params)
            moves = [0.0]
            cov = self._lr_wald_cov()
            for j in self._free() if cov is not None else ():
                for sign in (1.0, -1.0):
                    theta = self.params.copy()
                    theta[j] += sign * np.sqrt(np.diag(cov))[j]
                    move = abs(at(theta) - (here if np.isfinite(here) else 0))
                    moves.append(move if np.isfinite(move) else 0.0)
            size = max(moves + [abs(here) if np.isfinite(here) else 0.0])
        return size if size > 0.0 else 1.0

    def _own_size_side(
        self,
        i: int,
        k: int,
        psi_of: Callable[[int, npt.NDArray], float],
        key_of: Callable[[int], tuple],
        kind: str,
        crit: float,
        ends: tuple[float, float],
        value: Callable[[Any], Any] = float,
    ) -> _Side:
        """The ``k``-th side (0 lower, 1 upper) of ``psi_of(i, .)``, on its
        own scale, whether it is not confirmed, and what was found, for a
        function searched on its own scale, not its log: an additive
        hazards model's hazard, cumulative hazard and density, which can
        be 0 or negative.

        The searches' tolerances, and the check after them, are absolute
        below 1 (1e-6), which is not small beside a hazard per hour, a
        cumulative hazard soon after 0 or a density far out: a bound could
        be 5% off with no warning. So a function smaller than ``_SMALL``
        at the estimate is searched as a multiple of its size
        (``_size_at_fit``), and a side whose answer is smaller than
        ``_SMALL`` of the size it was searched at is searched again at
        the answer's own size. The later answer is taken, unless it is
        less far out by more than the earlier one's tolerance (each is the
        function at a point of the region, so the further one is never
        past it), with its own findings and no other's. The size is a
        power of 2, so that dividing by it and multiplying back is
        exact. A side whose bound (``value`` of it) is at the end of its
        range already, an ``sf`` of 1, is not searched again."""

        @reports
        def search(size: float) -> _Side:
            lo, hi = (
                float(np.clip(e / size, -_FLOAT_MAX, _FLOAT_MAX)) for e in ends
            )
            out = self._lr_band_rows(
                np.array([i]),
                np.array([0]),
                lambda j, theta: psi_of(j, theta) / size,
                key_of,
                kind if size == 1.0 else f"{kind}/{size!r}",
                self._free(),
                crit,
                (lo, hi),
                lambda v: v * size,
                (k == 0, k == 1),
            )
            return float(out[k][0]), bool(out[3]), found_so_far()

        size = _power_of_2(self._size_at_fit(lambda theta: psi_of(i, theta)))
        size = size if size < _SMALL else 1.0
        best = search(size)
        for _ in range(4):
            if value(best[0]) == value(ends[k]):
                break
            if not 0.0 < abs(best[0]) < _SMALL * size:
                break
            slack = 1e-6 * size
            size = _power_of_2(abs(best[0]))
            again = search(size)
            if (again[0] - best[0]) * (1.0 if k else -1.0) >= -slack:
                best = again
        return best

    @staticmethod
    def _sides(
        n: int,
        order: npt.NDArray,
        side_of: Callable[[int, int], _Side],
        value: Callable[[Any], Any],
        want: tuple[bool, bool],
    ) -> tuple[npt.NDArray, npt.NDArray, list[int], list[int]]:
        """What ``_lr_band_rows`` returns, from each side apart:
        ``side_of(i, k)`` is the ``k``-th side (0 lower, 1 upper) of query
        ``i``. What a side found, or why it found nothing, is kept for the
        call's warning."""
        out = np.full((2, n), np.nan)
        failed: set[int] = set()
        unsettled: set[int] = set()
        for i in (int(i) for i in order):
            for k in (0, 1):
                if not want[k]:
                    continue
                at, unsure, found = side_of(i, k)
                out[k, i] = value(at)
                if np.isnan(at):
                    failed.add(i)
                if unsure:
                    unsettled.add(i)
                if unsure or np.isnan(at):
                    for reason in found:
                        note(reason)
        return out[0], out[1], sorted(failed), sorted(unsettled)

    def _own_size_rows(
        self,
        n: int,
        order: npt.NDArray,
        psi_of: Callable[[int, npt.NDArray], float],
        key_of: Callable[[int], tuple],
        kind: str,
        crit: float,
        ends: tuple[float, float],
        value: Callable[[Any], Any],
        want: tuple[bool, bool],
    ) -> tuple[npt.NDArray, npt.NDArray, list[int], list[int]]:
        """``_lr_band_rows`` with each side searched at its own size
        (``_own_size_side``)."""

        def side_of(i: int, k: int) -> _Side:
            return self._own_size_side(
                i, k, psi_of, key_of, kind, crit, ends, value
            )

        return self._sides(n, order, side_of, value, want)

    def path_band(
        self,
        H_of: Callable[[npt.NDArray], npt.NDArray],
        x: npt.NDArray,
        on: str,
        crit: float,
        want: tuple[bool, bool],
        given: float | None = None,
    ) -> tuple[npt.NDArray, npt.NDArray, list[int], list[int]]:
        """The likelihood-ratio bounds on ``on`` (``sf``, ``ff`` or
        ``Hf``) at each time ``x[i]`` along a covariate path:
        ``H_of(theta)`` is the cumulative hazard at every ``x`` along the
        path, from ``given`` where it is not ``None``, at the parameters
        ``theta`` (``cb_tvc``'s). Searched, and
        returned, as ``band`` searches the bounds at a covariate row; the
        bounds of one call are not kept for the next (a path has no key
        to keep them by), but the region they search is."""
        additive = self.fitted._is_additive()
        to_psi, ends, value = _survival_scale(on, additive)
        linear = self._linear_path(
            H_of, x, 0.0 if given is None else given, on, crit, want, value
        )
        if linear is not None:
            return linear

        def H_at(i: int, theta: npt.NDArray) -> float:
            return float(np.asarray(H_of(theta), dtype=float).reshape(-1)[i])

        def psi_of(i: int, theta: npt.NDArray) -> float:
            return to_psi(H_at(i, theta))

        def key_of(i: int) -> tuple:
            return (int(i),)

        self._path_calls += 1
        kind = f"path-{self._path_calls}"
        try:
            found = self._side_by_side(
                psi_of,
                x,
                key_of,
                kind,
                crit,
                ends,
                value,
                want,
                falling=on in ("ff", "Hf"),
            )
            if on == "Hf" and not additive:
                return self._Hf_tail(found, H_at, x, key_of, kind, crit, want)
            return found
        finally:
            # This call's bounds, which no later call can ask for again
            bands = self.__dict__.get("_lr_bands", {})
            unsure = self.__dict__.get("_lr_unsettled", set())
            for key in [k for k in bands if k[0].split("/")[0] == kind]:
                del bands[key]
                unsure.discard(key)

    def _linear_path(
        self,
        H_of: Callable[[npt.NDArray], npt.NDArray],
        x: npt.NDArray,
        given: float,
        on: str,
        crit: float,
        want: tuple[bool, bool],
        value: Callable[[Any], Any],
    ) -> tuple[npt.NDArray, npt.NDArray, list[int], list[int]] | None:
        """``path_band`` over the region of :meth:`_linear`. The path moves
        only what the cumulative hazard reads of the coefficients
        (:meth:`_path_reads`), and the baseline's from ``given`` to ``x`` is
        as at any covariate row."""
        coefs, whole = None, self._linear()
        if whole is not None:
            with np.errstate(all="ignore"):
                coefs = self._path_reads(whole.about, H_of, x, given)

        def reads(region: AdditiveRegion) -> npt.NDArray | None:
            if coefs is None:
                return None
            G = region.baseline.G
            return np.column_stack([G(x) - G(np.full(len(x), given)), coefs])

        rising = on in ("ff", "Hf")

        def ends_of(
            region: AdditiveRegion, i: int, want: tuple[bool, bool]
        ) -> tuple:
            low, high = region.along(
                reads, i, crit, want if rising else want[::-1]
            )
            ends = value(-low), value(-high)
            return ends if rising else ends[::-1]

        return self._linear_sides(len(x), ends_of, want)

    @staticmethod
    def _path_reads(
        region: AdditiveRegion,
        H_of: Callable[[npt.NDArray], npt.NDArray],
        x: npt.NDArray,
        given: float,
    ) -> npt.NDArray | None:
        """What each value of ``H_of(params)``, linear in the parameters of
        ``region``, reads of each coefficient: the change of it for a step in
        each, from the estimate with its baseline doubled. A step is made
        smaller, or the other way, where the hazard is then negative along the
        path (``H_of`` is ``nan``); ``None`` where none will do, or the
        baseline's share of it is not as the cumulative hazard's."""

        def read(theta: npt.NDArray) -> npt.NDArray:
            return np.asarray(H_of(region.own(theta)), float).reshape(-1)

        about = region.estimate.copy()
        about[0] = 2 * about[0]
        base = read(about)
        columns = [np.zeros((len(x), 0))]
        size = np.maximum(np.abs(about), 1e-6 * np.max(np.abs(about)))
        for j in range(1, about.size):
            for step in (1.0, -1.0, 1e-3, -1e-3):
                theta = about.copy()
                theta[j] += step * size[j]
                column = (read(theta) - base) / (theta[j] - about[j])
                if np.all(np.isfinite(column)):
                    columns.append(column[:, None])
                    break
            else:
                return None
        coefs = np.hstack(columns)
        G = region.baseline.G
        over = about[0] * (G(x) - G(np.full(len(x), given)))
        same = np.isclose(over + coefs @ about[1:], base, rtol=1e-6, atol=0)
        return coefs if np.all(same) else None

    def _lr_band_rows(
        self, *args: Any
    ) -> tuple[npt.NDArray, npt.NDArray, list[int], list[int]]:
        """``_lr_band``, with the positions whose search did not converge
        on either side (a regression model has no family limits, so each
        is warned of as it is).

        A search that steps to parameters where the likelihood is not
        defined can stop there with the root finder's own error (a fit on
        the boundary of an additive hazards model's support, #1971). Each
        query is then searched alone, and one whose search stops is not
        found (``failed``), which the call's warning says
        (``_why_not_found``); the others are what they are without it, as
        a bound does not depend on the other queries (``_lr_band``)."""
        try:
            lower, upper, failed, unsettled = self._lr_band(*args)
        except ValueError as err:
            if not _stopped_on_nan(err):
                raise
            queries, order, *rest = args
            lower = np.full(len(queries), np.nan)
            upper = np.full(len(queries), np.nan)
            failed, unsettled = [], []
            for i in (int(i) for i in order):
                try:
                    lo, hi, bad, unsure = self._lr_band(
                        queries[i : i + 1], np.array([0]), *rest
                    )
                except ValueError as err_i:
                    if not _stopped_on_nan(err_i):
                        raise
                    note(_STOPPED)
                    failed.append(i)
                    continue
                lower[i], upper[i] = lo[0], hi[0]
                failed += [i] if bad else []
                unsettled += [(i, side) for _, side in unsure]
        return lower, upper, failed, sorted({i for i, _ in unsettled})

    def _side_by_side(
        self,
        psi_of: Callable[[int, npt.NDArray], float],
        x: npt.NDArray,
        key_of: Callable[[int], tuple],
        kind: str,
        crit: float,
        ends: tuple[float, float],
        value: Callable[[Any], Any],
        want: tuple[bool, bool],
        falling: bool,
    ) -> tuple[npt.NDArray, npt.NDArray, list[int], list[int]]:
        """``_lr_band`` over the times ``x`` (searched in their order),
        with ``(lower, upper)`` on a ``falling`` function (``ff``, ``Hf``:
        their lower bound is sf's upper) swapped, and the estimate where
        every parameter was held. An additive hazards model's functions
        are searched at their own size (``_own_size_rows``)."""
        if falling:
            want = (want[1], want[0])
        n = len(x)
        if not self._free():
            # Every parameter was held: the region is the estimate.
            at = np.array([value(psi_of(i, self.params)) for i in range(n)])
            return at, at, [], []
        order = np.argsort(x, kind="stable")
        if self.fitted._is_additive():
            lower, upper, failed, unsettled = self._own_size_rows(
                n,
                order,
                psi_of,
                key_of,
                kind,
                crit,
                ends,
                value,
                want,
            )
        else:
            lower, upper, failed, unsettled = self._lr_band_rows(
                np.arange(n),
                order,
                psi_of,
                key_of,
                kind,
                self._free(),
                crit,
                ends,
                value,
                want,
            )
        if falling:
            lower, upper = upper, lower
        return lower, upper, failed, unsettled

    def quantiles(
        self,
        p: npt.NDArray,
        rows: npt.NDArray,
        t_hat: npt.NDArray,
        crit: float,
        want: tuple[bool, bool],
    ) -> tuple[npt.NDArray, npt.NDArray, list[int], list[int], list[int]]:
        """The likelihood-ratio bounds on the quantile ``qf(p[i])`` at
        each covariate row ``rows[i]`` (centred as the searches' are),
        ``t_hat`` the quantiles at the estimate: the extreme of the
        quantile over the region, searched on its log above the start of
        the support (the quantile itself for a baseline on the whole
        line), as the univariate ``quantile_cb(method="lr")`` searches
        it. Returned as ``band`` returns its bounds, with the positions
        whose ends were shown to be ones by a second look at them
        (``LinearRegion``, ``FarEnd``): none is said to be in doubt."""
        target = -np.log1p(-np.asarray(p, dtype=float))
        linear = self._linear_sides(
            len(p),
            lambda region, i, want: region.time(
                float(target[i]), rows[i], float(t_hat[i]), crit, want
            ),
            want,
        )
        if linear is not None:
            return (*linear, [])
        model = self.fitted.model
        lower_edge = float(self.dist.support[0])
        logged = np.isfinite(lower_edge)
        rising = not self.fitted._is_additive()
        closed = _closed_quantile(model) if rising else None

        def solved(i: int, theta: npt.NDArray) -> float:
            return _invert_H(
                lambda t: model.Hf(t, rows[i : i + 1], *theta),
                lambda t: model.hf(t, rows[i : i + 1], *theta),
                float(target[i]),
                float(t_hat[i]),
                lower_edge,
                rising,
            )

        patience = np.inf

        def psi_of(i: int, theta: npt.NDArray) -> float:
            nonlocal patience
            t = np.nan
            if closed is not None:
                t = closed(theta, rows[i : i + 1], target[i : i + 1])
            patience -= 1 if t > lower_edge else _SOLVED
            if patience < 0:
                raise _GaveUp
            if not t > lower_edge:
                # (no closed form, or one past the doubles on the way)
                t = solved(i, theta)
            if logged:
                return float(np.log(t - lower_edge))
            return t

        climb = _climb_of(model) if rising and closed is None else None

        def psi_many(i: int, thetas: npt.NDArray) -> list[float | None]:
            if climb is None or patience < np.inf:
                # (each look is counted against ``patience``)
                return [None] * len(thetas)
            return climb(rows[i : i + 1], thetas, target[i], t_hat[i])

        psi_of.many = psi_many  # type: ignore[attr-defined]

        if logged:
            ends = (_LN_TINY, _LN_MAX)

            def value(v: Any) -> Any:
                return lower_edge + np.exp(v)

        else:
            ends = (-_FLOAT_MAX, _FLOAT_MAX)

            def value(v: Any) -> Any:
                return v

        n = len(p)
        free = self._free()
        if not free:
            at = np.array([value(psi_of(i, self.params)) for i in range(n)])
            return at, at, [], [], []

        def searched(
            which: npt.NDArray, kind: str, want: tuple[bool, bool]
        ) -> tuple:
            return self._lr_band_rows(
                which,
                np.argsort(p[which], kind="stable"),
                psi_of,
                lambda i: (float(p[i]), rows[i].tobytes()),
                kind,
                free,
                crit,
                ends,
                value,
                want,
            )

        def side_of(i: int, side: int) -> float:
            """The side ``side`` (0 lower, 1 upper) that the searches come
            to for the ``i``-th, ``nan`` where they are left."""
            nonlocal patience
            patience, asked = _PATIENCE, (side == 0, side == 1)
            try:
                found = searched(np.array([i]), "qf by its own look", asked)
                return float(found[side][0])
            except _GaveUp:
                return np.nan
            finally:
                patience = np.inf

        lower, upper = np.full(n, np.nan), np.full(n, np.nan)
        # The sides that a look of their own shows, and the positions where
        # it shows every side asked for
        sides = self._straight_sides(p, rows, t_hat, crit, want, side_of)
        asked_for = [side for side in (0, 1) if want[side]]
        shown = [
            i for i in range(n) if all((i, s) in sides for s in asked_for)
        ]
        failed, unsettled = self._other_sides(
            (lower, upper),
            sides,
            want,
            crit,
            lambda at, want: searched(at, "qf", want),
            lambda i, _: (float(p[i]), rows[i].tobytes()),
            (-1.0, 1.0),
            self._straight_time,
        )
        if logged:
            # A search with no end can come to rest at any number on its
            # way: one far out is looked at again
            psi_hat = np.log(t_hat - lower_edge)
            for side in asked_for:
                bounds, way = (lower, upper)[side], (-1.0, 1.0)[side]
                with np.errstate(all="ignore"):
                    stops = np.log(bounds - lower_edge)
                    out = way * (stops - psi_hat)
                far = np.isfinite(stops) & (out > WALK[-1])
                for i in map(int, np.flatnonzero(far)):
                    if (i, side) in sides:
                        continue
                    closes = out[i] < np.log(_FAR_QUANTILE)
                    if closes and closed is not None:
                        far_end = FarEnd(
                            self, partial(psi_of, i), free, crit, way
                        )
                        closes = far_end.confirms(stops[i])
                    if not closes:
                        unsettled = sorted({*unsettled, i})
        return lower, upper, failed, unsettled, shown

    def _lr_outline(self, crit: float) -> RegionOutline | RegionValleys | None:
        """``EstimateAtOneHalf._lr_outline``, but ``None`` where a bound has
        a look of its own (``quantiles``)."""
        if self.__dict__.get("_lr_no_outline"):
            return None
        return super()._lr_outline(crit)

    def _straight_region(self, crit: float) -> LinearRegion | None:
        """The region in the coordinates in which it is straight, kept for
        the fit, or ``None``: for data without truncation, a model it is
        not of, and a fit that is not the maximum."""
        if crit == 0 or not self._lr_truncated():
            return None
        if self._lr_reference_deviance() > 0:
            return None
        if "_lr_straight" not in self.__dict__:
            self.__dict__["_lr_straight"] = LinearRegion.of(self)
        return self.__dict__["_lr_straight"]

    def _straight_sides(
        self,
        p: npt.NDArray,
        rows: npt.NDArray,
        t_hat: npt.NDArray,
        crit: float,
        want: tuple[bool, bool],
        side_of: Callable[[int, int], float],
    ) -> dict[tuple[int, int], float]:
        """The sides ``(i, side)`` of ``quantiles``' bounds, of those asked
        for, that a look of their own shows (``_straight_side``); ``side_of``
        gives the one that the searches come to."""
        out: dict[tuple[int, int], float] = {}
        region = self._straight_region(crit)
        if region is None:
            return out
        time, logged = region.f.time, region.f.base.logged

        def read(stop: float) -> float:
            with np.errstate(over="ignore"):
                return float(np.exp(stop)) if logged else stop

        def searched(i: int, side: int) -> _Searched:
            value = side_of(i, side)
            return value, float(time(value)), None

        for i, side in product(range(len(p)), (0, 1)):
            if not want[side]:
                continue
            found = self._straight_side(
                (float(p[i]), rows[i].tobytes()),
                partial(
                    region.quantile,
                    float(p[i]),
                    rows[i],
                    float(time(float(t_hat[i]))),
                ),
                crit,
                (-1.0, 1.0)[side],
                partial(searched, i, side),
                read,
            )
            if found is not None:
                out[i, side] = found[0]
                if found[1]:
                    self._warn_second_range()
        self._warn_higher(region)
        return out

    def _warn_higher(self, region: LinearRegion) -> None:
        """Warn, once a call, that the looks at the ``region`` came to a
        likelihood that is higher than at the estimate, which is then of a
        lower peak: with three or more free coefficients, of which the fit's
        own second look (``higher_peak``) sees less."""
        higher = sorted(region.higher, key=lambda point: point[0])
        if not higher or region.free.size < 3:
            return
        gain = -0.5 * higher[0][0]
        if gain < HIGHER or _ELSEWHERE in found_so_far():
            return
        note(_ELSEWHERE)
        advice = "Fit it again from other starts (init=)"
        center = self.center
        if center is None:
            center = np.zeros(region.beta.size)
        with np.errstate(all="ignore"):
            fitted = region.f.uncentred(self.params, center)
        if np.allclose(fitted, self.fitted.params, rtol=1e-6):
            # (the highest that the model's own likelihood is defined at)
            here = self._lr_raw_neg_ll(self.params)
            for _, at in higher[:_TRIED]:
                with np.errstate(all="ignore"):
                    more = here - self._lr_raw_neg_ll(at)
                if more >= HIGHER:
                    at, gain = region.f.uncentred(at, center), more
                    init = ", ".join(f"{v:.6g}" for v in at)
                    advice = f"Fit it again with init=[{init}]"
                    break
        warnings.warn(
            "A local maximum: the likelihood of these truncated data rises "
            "to more than one place, and the look for the likelihood-ratio "
            f"bound found it to be higher elsewhere (by {gain:.3g} in "
            "log-likelihood, and may be more). The estimates and their "
            f"bounds, this one too, are of the lower peak. {advice} and "
            "compare the two, or fit a model with fewer parameters.",
            RuntimeWarning,
            stacklevel=caller_stacklevel(),
        )

    def _straight_side(
        self,
        query: tuple,
        hold: Callable[[], _Held],
        crit: float,
        way: float,
        searched: Callable[[], _Searched],
        read: Callable[[float], Any],
    ) -> tuple[Any, bool] | None:
        """The side ``way`` of the bound on the function ``hold()``, known
        by ``query``, and whether another range of values is known to lie
        past it, where the region in the coordinates in which it is straight
        shows it to end, or to have no end; else ``None``. Kept, as every
        bound is.

        An end is the one that the searches come to, to the last bit, but
        where the region ends elsewhere, or they are left (``_PATIENCE``):
        ``searched`` gives it, the function's value there and, if it is known,
        its parameters, and ``read`` the bound at a value of the function. A
        side that has no end is not searched for: a search only wanders
        there."""
        key = (*query, *self._lr_key(-1, crit, way))
        kept = self.__dict__.setdefault("_lr_straight_sides", {})
        if key in kept:
            return kept[key]
        with np.errstate(all="ignore"):
            held = hold()
        found: list[_Searched] = []

        def by_search() -> _Searched:
            """What the searches come to, once."""
            if not found:
                self.__dict__["_lr_no_outline"] = True
                try:
                    with np.errstate(all="ignore"):
                        found.append(searched())
                finally:
                    self.__dict__.pop("_lr_no_outline")
            return found[0]

        def same(end: End) -> bool:
            apart = abs(by_search()[1] - end.value)
            return bool(apart <= held.told_apart(end.value))

        end, value = held.end(way, crit), None
        if end.seen and np.isfinite(end.value):
            end = held.reaches(way, crit, end, *by_search()[1:])
            value = by_search()[0] if same(end) else None
        if value is None:
            value = read(end.value)
        kept[key] = (value, end.beyond) if end.seen else None
        if not end.seen:
            reached = self.__dict__.setdefault("_lr_straight_reached", {})
            reached[key] = end, held
        return kept[key]

    def _straight_time(self, t: float) -> float:
        """The time ``t`` as a value of the straight coordinates (``nan``
        where there are none)."""
        region = self.__dict__.get("_lr_straight")
        with np.errstate(all="ignore"):
            return np.nan if region is None else float(region.f.time(t))

    def _straight_reaches(
        self, query: tuple, crit: float, way: float, stop: float
    ) -> tuple[bool, bool]:
        """Whether the region was seen to go on past ``stop``, the value at
        the side ``way`` that the searches came to for ``query``, by a look
        that did not come to its end (``_straight_side``), and whether that
        look was left on its way (``End.left``): the bound can be short."""
        key = (*query, *self._lr_key(-1, crit, way))
        found = self.__dict__.get("_lr_straight_reached", {}).get(key)
        if found is None:
            return False, False
        end, held = found
        if held.no_matter(way, stop):
            return False, False
        return _further(end.value, stop, held.hat, way), end.left

    def windows(
        self,
        xs: npt.NDArray,
        gs: npt.NDArray,
        rows: npt.NDArray,
        crit: float,
        want: tuple[bool, bool],
    ) -> tuple[npt.NDArray, npt.NDArray, list[int], list[int]]:
        """The likelihood-ratio bounds on the cumulative hazard over the
        window from ``gs[i]`` to ``gs[i] + xs[i]`` at each covariate row
        ``rows[i]`` (centred as the searches' are): its extreme over the
        region, searched on its log (on itself for an additive hazards
        model, whose hazard can be negative). Returned as ``band``
        returns its bounds."""
        linear = self._linear_sides(
            len(xs),
            lambda region, i, want: region.window(
                xs[i], gs[i], rows[i], crit, want
            ),
            want,
        )
        if linear is not None:
            return linear
        fitted = self.fitted
        additive = fitted._is_additive()

        def psi_of(i: int, theta: npt.NDArray) -> float:
            H = fitted._window_H(
                xs[i : i + 1], gs[i : i + 1], rows[i : i + 1], theta
            )
            v = float(np.asarray(H, dtype=float).reshape(-1)[0])
            return v if additive else float(np.log(v))

        value: Callable[[Any], Any]
        if additive:
            ends, value = (-_FLOAT_MAX, _FLOAT_MAX), (lambda v: v)
        else:
            ends, value = (_LN_TINY, _LN_MAX), np.exp
        n = len(xs)
        free = self._free()
        if not free:
            at = np.array([value(psi_of(i, self.params)) for i in range(n)])
            return at, at, [], []

        def key_of(i: int) -> tuple:
            return float(xs[i]), float(gs[i]), rows[i].tobytes()

        if additive:
            return self._own_size_rows(
                n,
                np.arange(n),
                psi_of,
                key_of,
                "window",
                crit,
                ends,
                value,
                want,
            )
        return self._lr_band_rows(
            np.arange(n),
            np.arange(n),
            psi_of,
            key_of,
            "window",
            free,
            crit,
            ends,
            value,
            want,
        )

    def means(
        self,
        rows: npt.NDArray,
        crit: float,
        want: tuple[bool, bool],
    ) -> tuple[npt.NDArray, npt.NDArray, list[int], list[int]]:
        """The likelihood-ratio bounds on the mean life at each covariate
        row ``rows[i]`` (centred as the searches' are): the extreme of
        the mean (``_mean_at``, the integral of ``sf``) over the region,
        searched on its log above the start of the support (the mean
        itself for a baseline on the whole line), as the univariate
        ``mean_cb(method="lr")`` searches it. Returned as ``band``
        returns its bounds."""
        fitted = self.fitted

        def linear_ends(
            region: AdditiveRegion, i: int, want: tuple[bool, bool]
        ) -> tuple:
            if not self._linear_alone():
                # (the mean of a constant hazard is where H reaches 1)
                return region.time(1.0, rows[i], 1.0, crit, want)

            return region.mean(rows[i], crit, want)

        linear = self._linear_sides(len(rows), linear_ends, want)
        if linear is not None:
            return linear
        lower_edge = float(self.dist.support[0])
        logged = np.isfinite(lower_edge)

        def psi_of(i: int, theta: npt.NDArray) -> float:
            with ignoring_warnings():
                m = float(fitted._mean_at(rows[i : i + 1], theta)[0])
            if logged:
                return float(np.log(m - lower_edge))
            return m

        if logged:
            ends = (_LN_TINY, _LN_MAX)

            def value(v: Any) -> Any:
                # (the end of the scale: the region holds infinite means)
                return np.inf if v >= _LN_MAX else lower_edge + np.exp(v)

        else:
            ends = (-_FLOAT_MAX, _FLOAT_MAX)

            def value(v: Any) -> Any:
                return v

        n = rows.shape[0]
        free = self._free()
        if not free:
            at = np.array([value(psi_of(i, self.params)) for i in range(n)])
            return at, at, [], []
        return self._lr_band_rows(
            np.arange(n),
            np.arange(n),
            psi_of,
            lambda i: (rows[i].tobytes(),),
            "mean",
            free,
            crit,
            ends,
            value,
            want,
        )

    def rmsts(
        self,
        taus: npt.NDArray,
        rows: npt.NDArray,
        crit: float,
        want: tuple[bool, bool],
    ) -> tuple[npt.NDArray, npt.NDArray, list[int], list[int]]:
        """The likelihood-ratio bounds on the restricted mean to
        ``taus[i]`` at each covariate row ``rows[i]`` (centred as the
        searches' are): the extreme of ``_rmst_at``, the integral of
        ``sf`` from 0 to ``tau``, over the region (Cox & Hinkley 1974,
        section 9.3; Meeker & Escobar 1998, section 8.3 and Appendix B),
        searched on the logit of ``rmst / tau``, the scale of the Wald
        bound, on which it ranges over the whole line. Returned as
        ``band`` returns its bounds."""
        fitted = self.fitted
        if self._linear_alone():

            def linear_ends(
                region: AdditiveRegion, i: int, want: tuple[bool, bool]
            ) -> tuple:
                return region.mean(rows[i], crit, want, float(taus[i]))

            linear = self._linear_sides(len(rows), linear_ends, want)
            if linear is not None:
                return linear

        def psi_of(i: int, theta: npt.NDArray) -> float:
            with ignoring_warnings():
                m = float(
                    fitted._rmst_at(taus[i : i + 1], rows[i : i + 1], theta)[0]
                )
            return float(np.log(m) - np.log(taus[i] - m))

        def value_of(i: int) -> Callable[[Any], Any]:
            return lambda v: taus[i] * expit(v)

        n = rows.shape[0]
        lower, upper = np.full(n, np.nan), np.full(n, np.nan)
        failed: list[int] = []
        unsettled: list[int] = []
        free = self._free()
        for i in range(n):
            if not free:
                lower[i] = upper[i] = value_of(i)(psi_of(i, self.params))
                continue
            # (one query a call: the scale's map back depends on tau)
            lo, hi, bad, unsure = self._lr_band_rows(
                np.array([i]),
                np.array([0]),
                psi_of,
                lambda j: (float(taus[j]), rows[j].tobytes()),
                "rmst",
                free,
                crit,
                (_LN_TINY, -_LN_TINY),
                value_of(i),
                want,
            )
            lower[i], upper[i] = lo[0], hi[0]
            failed += [i] if bad else []
            unsettled += [i] if unsure else []
        return lower, upper, failed, unsettled

    def _lr_param_side(self, idx: int, crit: float, direction: Any) -> float:
        """``LikelihoodRatioSearches._lr_param_side``, or the side found
        about the covariate means (``_side_about_the_means``): first where
        the baseline at ``Z = 0`` moves too far for the walk here
        (``_far_from_the_means``), and else where that walk is left open.

        With the covariates far from 0, the scale at ``Z = 0`` moves by
        ``exp(beta'center)`` as a coefficient moves over its interval. The
        walk stops where it passes ``FAR`` times its estimate: a WeibullAFT
        with a covariate near 200 had no upper end on its coefficient, 0.65
        with the covariate near 0. About the means the likelihood, and so
        the profile, is the same, and the scale stays near its estimate."""
        if self.__dict__.get("_lr_reported"):
            shown = self._shape_side(idx, crit, float(direction))
            if shown is not None:
                return shown
        return self._walked_side(idx, crit, direction)

    #: The critical value that the walk under way goes to, for a family's own
    #: starts (``_lr_profile_starts``)
    _lr_walked_to: float = np.inf

    def _walked_side(self, idx: int, crit: float, direction: Any) -> float:
        """``_lr_param_side`` by the walk alone."""
        key = self._lr_key(idx, crit, direction)
        sides = self.__dict__.setdefault("_lr_sides", {})
        if key in sides:
            return sides[key]
        region, alone = self._linear(), self._linear_alone()
        if region is not None or alone:
            end = np.nan
            if region is not None:
                with np.errstate(all="ignore"):
                    end = region.parameter(idx, crit, float(direction))
            if alone and np.isnan(end):
                warnings.warn(
                    "The likelihood-ratio bound on {!r} could not be found; "
                    "nan is returned for it. method='bootstrap' gives a "
                    "bound in its place.".format(self.names[idx]),
                    RuntimeWarning,
                    stacklevel=caller_stacklevel(),
                )
            if alone or np.isfinite(end):
                # (nothing to say of how it was found)
                self.__dict__.setdefault("_lr_side_from", {})[key] = None
                sides[key] = end
                return end
        value = None
        far = self._far_from_the_means(crit)
        self._lr_walked_to = crit
        if not far:
            value = super()._lr_param_side(idx, crit, direction)
            if key not in self.__dict__.get("_lr_open", {}):
                return value
        found = self._side_about_the_means(idx, crit, direction, far)
        if found is not None:
            self.__dict__.setdefault("_lr_side_from", {})[key] = found[1]
            sides[key] = found[0]
        elif value is None:
            super()._lr_param_side(idx, crit, direction)
        return sides[key]

    def _shape_side(
        self, idx: int, crit: float, direction: float
    ) -> float | None:
        """A side of the interval on parameter ``idx``, where it is the one
        that gives the baseline's sigma (a Weibull's ``beta``) and the
        region shows the side to end, or to run to the edge of the
        parameter's range, in the coordinates in which it is straight
        (``LinearRegion``); else ``None``. The end is the walk's, to the
        last bit, where the region ends there."""
        region = self._straight_region(crit)
        held = None if region is None else region.slope()
        if held is None or idx != held.region.f.base.shape:
            return None
        key = self._lr_key(idx, crit, direction)
        kept = self.__dict__.setdefault("_lr_shape_sides", {})
        if key not in kept:
            kept[key] = self._shape_end(held, idx, crit, direction)
        return kept[key][0] if kept[key][1] else None

    def _shape_end(
        self, held: _Held, idx: int, crit: float, direction: float
    ) -> tuple[float, bool, bool]:
        """``_shape_side``'s side, whether it was seen to be the end (else
        it is the furthest value seen in the region), and whether another
        range of values is known to lie past it."""
        # (a scale, sigma, has the other side of the slope 1 / sigma)
        power = held.region.f.base.power
        way = power * direction
        end = held.end(way, crit)
        if end.seen and np.isfinite(end.value):
            self.__dict__["_lr_no_outline"] = True
            try:
                value = self._walked_side(idx, crit, direction)
            finally:
                self.__dict__.pop("_lr_no_outline")
            with np.errstate(all="ignore"):
                stop = power * float(np.log(value))
            end = held.reaches(way, crit, end, stop)
            close = abs(stop - end.value) <= SHORT * abs(end.value - held.hat)
            if end.seen and close:
                return value, True, False
        with np.errstate(all="ignore"):
            return float(np.exp(power * end.value)), end.seen, end.beyond

    def _lr_side_warnings(
        self, name: str, idx: int, crit: float, direction: Any, value: float
    ) -> None:
        """``LikelihoodRatioSearches._lr_side_warnings``, of the searches
        that found the side (a function's are checked as it is found)."""
        key = self._lr_key(idx, crit, direction)
        looked = self.__dict__.get("_lr_shape_sides", {}).get(key)
        if looked is not None:
            at, seen, beyond = looked
            if seen:
                if beyond:
                    self._warn_second_range()
                return
            # (the look did not come to the end, but went further)
            with np.errstate(all="ignore"):
                logs = np.log([at, value, self.params[idx]]).tolist()
            if _further(logs[0], logs[1], logs[2], float(direction)):
                warn_unsettled(
                    f"on '{name}'",
                    bound="upper" if direction > 0 else "lower",
                    instead=self._lr_instead(),
                    found=["witness"],
                )
                return
        kept = self.__dict__.get("_lr_side_from", {})
        if key not in kept:
            super()._lr_side_warnings(name, idx, crit, direction, value)
        elif kept[key] is not None:
            kept[key]._lr_side_warnings(name, idx, crit, direction, value)

    def _about_the_means(self) -> RegressionLikelihoodRatio | None:
        """The searches of the fit about the covariate means behind a model
        that reports its baseline at ``Z = 0`` (``_fit_centring``);
        ``None`` where there is none, or these are they."""
        from ._fit_skeleton import origin_entry

        model = self.fitted
        if (
            model._fit_centring is None
            or origin_entry(model.kind, model.distribution) is None
        ):
            return None
        about = lr_search(model, reported=False)
        return None if about is self else about

    def _far_from_the_means(self, crit: float) -> bool:
        """Whether a scale at ``Z = 0`` passes ``FAR`` times its estimate
        within the region at ``crit``, as the covariance has it. (A
        location moves by ``beta'center`` itself, which a walk follows.)"""
        from ._fit_skeleton import origin_entry

        about = self._about_the_means()
        if about is None or about.hess_inv is None:
            return False
        moved = origin_entry(self.fitted.kind, self.fitted.distribution)[0]
        coords, _ = self._lr_coords()
        if all(coords[j].kind == "identity" for j in moved):
            return False
        return self._scale_reach(about, crit) > np.log(FAR)

    @staticmethod
    def _scale_reach(about: RegressionLikelihoodRatio, crit: float) -> float:
        """How far the log of a scale at ``Z = 0`` goes from its estimate
        within the region at ``crit`` as the coefficients move, as the
        covariance of the fit about the means has it."""
        k = about.fitted.k_dist
        center = np.asarray(about.center, dtype=float)
        if about.hess_inv is None:
            return 0.0
        cov = np.nan_to_num(about.hess_inv[k:, k:])
        return float(np.sqrt(crit * max(center @ cov @ center, 0.0)))

    def _side_about_the_means(
        self, idx: int, crit: float, direction: Any, take_open: bool
    ) -> tuple[float, RegressionLikelihoodRatio | None] | None:
        """A side of the interval on parameter ``idx`` from the searches
        about the covariate means, with those searches where the side is
        one of theirs; ``None`` where they have no end either, but with
        ``take_open`` a side that they leave open is open.

        A coefficient, and a baseline parameter that the move to ``Z = 0``
        leaves as it is, has the same profile there. One that it moves is a
        function of the parameters there, bounded over their region."""
        from ._fit_skeleton import origin_entry

        about = self._about_the_means()
        if about is None:
            return None
        model = self.fitted
        moved, move = origin_entry(model.kind, model.distribution)
        if idx not in moved:
            value = about._lr_param_side(idx, crit, direction)
            opened = about.__dict__.get("_lr_open", {})
            ended = about._lr_key(idx, crit, direction) not in opened
            if np.isnan(value) or not (ended or take_open):
                return None
            return value, about
        k = model.k_dist
        coord = self._lr_coords()[0][idx]
        scales: list[Any] = [coord]
        nothing = np.ones(k)
        nothing[idx] = 0.0
        if coord.kind == "identity" and move(nothing, 1.0)[idx] == 0:
            # (a Normal's mean, which moves by a factor)
            hat = abs(float(self.params[idx]))
            if hat == 0:
                return None
            reach = max(self._scale_reach(about, crit), 1.0)
            least = float(np.log(hat)) - 2.0 * reach * 2.0 ** np.arange(12)
            # (down to where the smallest normal double is well inside)
            least = least[: 1 + int(np.sum(least > _LN_TINY - _CLEAR))]
            scales = [_EitherSideOf0(float(v)) for v in least]

        free = about._free()
        region = about._lr_region(free, crit)
        for scale in scales:

            def at_origin(theta: npt.NDArray, scale: Any = scale) -> float:
                shift = float(np.dot(theta[k:], about.center))
                return scale.to_u(float(move(theta[:k], shift)[idx]))

            unsure: set[float] = set()
            with np.errstate(all="ignore"):
                ends = about._cb_lr_psi_bounds(
                    at_origin,
                    free,
                    crit,
                    direction < 0,
                    direction > 0,
                    scale.ends,
                    *region,
                    unsettled=unsure,
                )
            end = float(ends[0] if direction < 0 else ends[1])
            # (at the end of the coordinate the parameter is past the
            # doubles)
            most = (1 - 1e-9) * abs(scale.ends[1 if end > 0 else 0])
            if unsure or not abs(end) < most:
                return None
            if scale is coord:
                return scale.from_u(end), None
            if abs(end) > _CLEAR:
                value = scale.from_u(end)
                small = abs(value) < np.finfo(float).tiny
                return None if small else (value, None)
            # (too near 0 for this scale to tell values apart: a small
            # sample's end can be many times the covariance's reach away)
        return None


#: How many logs above the size below which ``_EitherSideOf0`` is linear an
#: end must be to be taken from it.
_CLEAR = 20.0


class _EitherSideOf0:
    """The scale of a value of either sign that moves by factors: the log
    of its size, to either side of 0, where it is linear below the size
    ``exp(least)`` (``arcsinh``, taken in logs so that nothing overflows)."""

    def __init__(self, least: float) -> None:
        self.least = least
        end = self.to_u(_FLOAT_MAX)
        self.ends = (-end, end)

    def to_u(self, value: float) -> float:
        if value == 0 or np.isnan(value):
            return float(value)
        size = float(np.log(abs(value))) - self.least
        u = size + np.log(2.0) if size > 30 else np.arcsinh(np.exp(size))
        return float(np.copysign(u, value))

    def from_u(self, u: float) -> float:
        if u == 0:
            return 0.0
        size = abs(u)
        size = size - np.log(2.0) if size > 30 else np.log(np.sinh(size))
        return float(np.copysign(np.exp(size + self.least), u))


def _survival_scale(
    on: str, additive: bool
) -> tuple[Callable[[float], float], tuple[float, float], Callable]:
    """``(to_psi, ends, value)``: the scale the bounds on ``on`` (``sf``,
    ``ff`` or ``Hf``) are searched on, from the cumulative hazard ``H``
    (``to_psi(H)``), the ends of that scale, and the map from it to
    ``on``. The logit of ``sf``; ``-H`` for an additive hazards model,
    whose ``H`` can be negative (documented): there a bound on ``sf``,
    ``ff`` or ``Hf`` that reaches past the range of a probability
    (parameters in the region with a negative ``H``) ends at it, as the
    Wald bound keeps inside it."""
    value: Callable[[Any], Any]
    if additive:

        def to_psi(H: float) -> float:
            return -H

        value = {
            "sf": lambda v: np.exp(min(v, 0.0)),
            "ff": lambda v: 0.0 - np.expm1(min(v, 0.0)),
            "Hf": lambda v: 0.0 - min(v, 0.0),
        }[on]
    else:

        def to_psi(H: float) -> float:
            # The logit of sf, exp(-H) / (1 - exp(-H)), from H
            return float(-H - np.log(-np.expm1(-H)))

        value = {
            "sf": expit,
            "ff": lambda v: expit(-v),
            "Hf": lambda v: np.logaddexp(0.0, -v),
        }[on]
    return to_psi, (_LN_TINY, -_LN_TINY), value


#: A bound on a quantile this many times the estimate, or this small a part
#: of it, is given with the warning that its search did not settle.
_FAR_QUANTILE = 1e100


def _closed_quantile(
    model: Any,
) -> Callable[[npt.NDArray, npt.NDArray, npt.NDArray], float] | None:
    """The time at which the cumulative hazard of the covariate model
    ``model`` reaches ``h``, as a function of its parameters, one covariate
    row and ``h``, where it has a closed form: that of
    :func:`._closed_form_qf.closed_form_times`, or, for an accelerated life
    or a distributional model, which gives each row a distribution of its
    own, that distribution's. ``None`` where there is none."""
    if has_closed_form(model):

        def of_the_family(
            theta: npt.NDArray, row: npt.NDArray, h: npt.NDArray
        ) -> float:
            times = closed_form_times(model, theta, row, h)
            return np.nan if times is None else float(times[0])

        return of_the_family

    from .accelerated_life.parameter_substitution import (
        ParameterSubstitutionFitter,
    )
    from .distributional.fitter import DistributionalFitter

    inverse = baseline_inverse(getattr(model, "dist", None))
    if inverse is None:
        return None
    if type(model) is ParameterSubstitutionFitter:

        def own_at(row: npt.NDArray, theta: tuple) -> list:
            return model._dist_params_by_row(model._stress_matrix(row), theta)

    elif type(model) is DistributionalFitter:

        def own_at(row: npt.NDArray, theta: tuple) -> list:
            return model._dist_params_at(row, theta)

    else:
        return None

    def of_the_row(
        theta: npt.NDArray, row: npt.NDArray, h: npt.NDArray
    ) -> float:
        own = [
            float(np.asarray(v, dtype=float).reshape(-1)[0])
            for v in own_at(row, tuple(theta))
        ]
        with np.errstate(all="ignore"):
            t = float(np.asarray(inverse(np.log(h), *own))[0])
        return t if np.isfinite(t) else np.nan

    return of_the_row


def _invert_H(
    H: Callable[[npt.NDArray], Any],
    h: Callable[[npt.NDArray], Any],
    target: float,
    start: float,
    lower_edge: float,
    rising: bool = False,
) -> float:
    """The time at which the cumulative hazard ``H`` rises through
    ``target``, searched in ``s = log(t - lower_edge)`` (in ``t`` for a
    support with no start) from ``start``, the quantile at the estimate,
    near which the searches ask; ``nan`` where it is not found.

    The crossing is first bracketed, ``a < b`` with ``H(a) < target <=
    H(b)``, so that ``H`` rises through ``target`` inside it
    (``_HCrossing.bracket``), and then solved inside the bracket
    (``_HCrossing.solve``). ``H`` need not be positive at ``start``: an
    additive hazards model's is negative early where a coefficient is,
    and its quantile is further out.

    The crossing found is one where ``H`` rises through ``target``,
    never one where it falls back through it (where ``h`` is negative,
    outside an additive model's support). It is the first, the quantile,
    where the hazard changes sign at most from negative to positive to
    negative, as ``h_0 + beta'Z`` does for a baseline hazard that is
    monotone or has one peak (every named additive hazards model's:
    Exponential, Weibull, Gamma, Gumbel, Normal, Logistic and LogNormal):
    ``H`` then rises through a positive ``target`` once. A hazard that
    falls below 0 and rises again (a baseline with a bathtub hazard and a
    negative coefficient) can make ``H`` rise through ``target`` twice,
    and the crossing found is then the one bracketed from ``start``.
    ``nan`` where a step passes over a whole top and bottom of ``H``
    unseen, or, above the start of a support, ``start`` is where ``h`` is
    negative and ``H`` is not positive past a top.

    ``rising`` says that ``H`` never falls (any model but an additive
    one): it then crosses ``target`` once, and Newton's own steps find it
    (``_HCrossing.climb``), at once for a Weibull baseline and
    wherever the quantile is. A bound with no end asks for quantiles
    hundreds of factors of e from ``start``, which steps of at most one
    reached in as many evaluations. The search above is for a hazard found
    negative on the way (a spline baseline's can be), or no answer."""
    crossing = _HCrossing(H, h, target, lower_edge)
    s0 = crossing.s_of(start)
    H0, h0 = crossing.at(s0)
    if np.isnan(H0) or np.isnan(h0):
        return np.nan
    if rising:
        t = crossing.climb(s0, H0, h0)
        if not np.isnan(t):
            # (past the doubles there is no quantile)
            return t if np.isfinite(t) else np.nan
    bracket = crossing.bracket(s0, H0, h0)
    if bracket is None:
        return np.nan
    return crossing.solve(s0, H0, h0, *bracket)


def _climb_together(
    hazards: Callable[[npt.NDArray, npt.NDArray], tuple],
    size: int,
    target: float,
    start: float,
    lower_edge: float,
) -> list[float | None]:
    """``_invert_H`` of ``size`` models whose ``H`` never falls, each taken
    through the steps it takes alone (``_HCrossing.climbing``) with their
    ``H`` and ``h`` asked for together: ``hazards(t, which)`` gives those of
    the models ``which`` at a time each. ``None`` for a model whose climb
    gives way to a search of another kind, which is taken alone."""

    def elsewhere(t: npt.NDArray) -> Any:
        raise AssertionError("the hazards are asked for together")

    crossing = _HCrossing(elsewhere, elsewhere, target, lower_edge)
    found: list[float | None] = [None] * size
    at = dict.fromkeys(range(size), crossing.s_of(start))
    climbs: dict[int, Generator[float, tuple[float, float], float]] = {}
    while at:
        t = np.array([crossing.t_of(s) for s in at.values()])
        H, h = hazards(t, np.array(list(at)))
        for i, H_i, h_i in zip(list(at), H.tolist(), h.tolist()):
            s = at.pop(i)
            try:
                if i not in climbs:
                    if np.isnan(H_i) or np.isnan(h_i):
                        found[i] = np.nan
                        continue
                    climbs[i] = crossing.climbing(s, H_i, h_i)
                    at[i] = next(climbs[i])
                else:
                    at[i] = climbs[i].send((H_i, h_i))
            except StopIteration as end:
                if not np.isnan(end.value):
                    # (past the doubles there is no quantile)
                    here = np.isfinite(end.value)
                    found[i] = end.value if here else np.nan
    return found


def _climb_of(model: Any) -> Callable[..., list[float | None]] | None:
    """The quantile of ``model`` on the scale of its searches (the log above
    the start of the support, or the time itself) at many parameter vectors
    together, ``f(Z, thetas, target, start)`` (``_climb_together``); ``None``
    where its hazards are not to be had so (``_many_at_once``)."""
    from ._many_at_once import hazards_many

    together = hazards_many(model)
    if together is None:
        return None
    lower_edge = float(model.support[0])

    def climb(
        Z: npt.NDArray, thetas: npt.NDArray, target: Any, start: Any
    ) -> list[float | None]:
        times = _climb_together(
            together(Z, thetas),
            len(thetas),
            float(target),
            float(start),
            lower_edge,
        )
        if not np.isfinite(lower_edge):
            return times
        return [
            None if t is None else float(np.log(t - lower_edge)) for t in times
        ]

    return climb


class _HCrossing:
    """Where a cumulative hazard ``H`` (hazard ``h``) rises through
    ``target``, in ``s = log(t - lower_edge)``, or ``t`` itself for a
    support with no start: ``_invert_H``'s searches."""

    def __init__(
        self,
        H: Callable[[npt.NDArray], Any],
        h: Callable[[npt.NDArray], Any],
        target: float,
        lower_edge: float,
    ) -> None:
        self.H = H
        self.h = h
        self.target = target
        self.lower_edge = lower_edge
        self.logged = bool(np.isfinite(lower_edge))

    def s_of(self, t: float) -> float:
        if self.logged:
            return float(np.log(t - self.lower_edge))
        return float(t)

    def t_of(self, s: float) -> float:
        if self.logged:
            return float(self.lower_edge + np.exp(s))
        return float(s)

    def at(self, s: float) -> tuple[float, float]:
        t = np.array([self.t_of(s)])
        H_t = float(np.asarray(self.H(t), dtype=float).reshape(-1)[0])
        h_t = float(np.asarray(self.h(t), dtype=float).reshape(-1)[0])
        return H_t, h_t

    def bracket(
        self, s0: float, H0: float, h0: float
    ) -> tuple[float, float, float, float] | None:
        """``(a, b, H(b), h(b))``, ``a < b`` with ``H(a) < target <=
        H(b)``, stepped out from ``s0``: to a point at or above
        ``target`` (up where ``h`` is not negative at ``s0``, or ``H`` is
        not positive there; down otherwise, as ``H`` is then falling from
        a top below ``s0``), and then down from it to a point below
        ``target``; on the whole line, where ``h`` is negative at ``s0``
        (below a bottom of ``H``, as for a rising baseline hazard and a
        negative coefficient), up to a point below ``target`` and then
        up to one above. ``None`` where a search finds no such point."""
        if H0 >= self.target and h0 < 0 and not self.logged:
            lowest = self.seek(s0, h0, 1.0, False)
            if lowest is None:
                return None
            found = self.seek(lowest[0], lowest[2], 1.0, True)
            if found is None:
                return None
            return lowest[0], *found[:3]
        if H0 >= self.target:
            found = (s0, H0, h0, np.nan)
        else:
            ahead = -1.0 if (self.logged and h0 < 0 and H0 > 0) else 1.0
            seen = self.seek(s0, h0, ahead, True)
            if seen is None:
                return None
            found = seen
            if ahead > 0:
                # The point before, below the target
                return found[3], *found[:3]
        below = self.seek(found[0], found[2], -1.0, False)
        if below is None:
            return None
        return below[0], *found[:3]

    def climb(self, s: float, H_s: float, h_s: float) -> float:
        """The crossing of an ``H`` that never falls, by Newton's steps on
        ``log H`` from ``s``, unclipped; ``nan`` where a hazard is negative
        after all. A step past a point already known to be on the other
        side gives way to the midpoint of the two, or, with none known
        there, to a step out twice the one before; so does every second
        step after the 20th."""
        steps = self.climbing(s, H_s, h_s)
        try:
            s = next(steps)
            while True:
                s = steps.send(self.at(s))
        except StopIteration as end:
            return end.value

    def climbing(
        self, s: float, H_s: float, h_s: float
    ) -> Generator[float, tuple[float, float], float]:
        """``climb``, as the points it asks for ``H`` and ``h`` at."""
        a, b = -np.inf, np.inf
        out = 1.0 if self.logged else (abs(s) if s != 0.0 else 1.0)
        for i in range(200):
            if not h_s >= 0 or np.isnan(H_s):
                return np.nan
            if H_s < self.target and np.isinf(self.t_of(s)):
                # (``H`` levels off below the target, as where a share
                # never fails: there is no crossing)
                return np.inf
            if H_s >= self.target:
                b = s
            else:
                a = s
            if np.isfinite(b) and b - a <= 1e-13 * max(1.0, abs(b)):
                return self.t_of(b)
            step = self.newton(s, H_s, h_s, np.inf)
            nxt = s - step
            if abs(step) <= 1e-13 * max(1.0, abs(s)):
                return self.t_of(nxt)
            if not a < nxt < b or (i > 20 and i % 2):
                if np.isfinite(a) and np.isfinite(b):
                    nxt = 0.5 * (a + b)
                else:
                    nxt = s + (out if np.isinf(b) else -out)
                    out *= 2.0
            s = nxt
            H_s, h_s = yield s
        return np.nan

    def seek(
        self, s: float, h_s: float, ahead: float, above: bool
    ) -> tuple[float, float, float, float] | None:
        """The first point ``(s, H, h)`` on the side of ``target`` asked
        (``above``, at or above it), stepping from ``s`` in the direction
        ``ahead`` (+1 up, -1 down), each step twice the one before (the
        first 1 in ``s``, a factor of e, or ``|s|`` in ``t``). Where a
        step passes a turn of ``H`` (a top where ``H`` was rising to
        ``target``, a bottom where it was falling to it: ``h`` changing
        sign against the step), the turn is the point, found between the
        step's ends by bisecting on the sign of ``h``; ``None`` if it is
        not on the side asked, as ``H`` turns away from ``target`` there,
        or no point is found in 100 steps. With it, the point before it,
        on the other side."""
        step = 1.0 if self.logged else (abs(s) if s != 0.0 else 1.0)
        toward = ahead if above else -ahead
        for _ in range(100):
            nxt = s + ahead * step
            step *= 2.0
            H_n, h_n = self.at(nxt)
            if np.isnan(H_n) or np.isnan(h_n):
                return None
            if not np.isfinite(self.t_of(nxt)):
                return None
            if toward * h_s >= 0 > toward * h_n:
                nxt = self.turn(s, nxt, toward)
                H_n, h_n = self.at(nxt)
                if (H_n >= self.target) != above:
                    return None
            if (H_n >= self.target) == above:
                return nxt, H_n, h_n, s
            s, h_s = nxt, h_n
        return None

    def turn(self, near: float, far: float, toward: float) -> float:
        """The turn of ``H`` between ``near``, where ``toward * h`` is not
        negative, and ``far``, where it is: bisected on its sign."""
        for _ in range(200):
            mid = 0.5 * (near + far)
            if abs(far - near) <= 1e-13 * max(1.0, abs(mid)):
                break
            if toward * self.at(mid)[1] >= 0:
                near = mid
            else:
                far = mid
        return near

    def solve(
        self,
        s0: float,
        H0: float,
        h0: float,
        a: float,
        b: float,
        H_b: float,
        h_b: float,
    ) -> float:
        """The crossing inside the bracket ``(a, b)``: Newton's steps on
        ``log H`` (at most 1 in ``s``), from ``s0`` where it is in the
        bracket and from ``b`` otherwise, where ``H`` and ``h`` are
        positive and the step stays inside the bracket, and otherwise the
        bracket's midpoint; each point solved narrows it."""
        if a <= s0 <= b:
            s, H_s, h_s = s0, H0, h0
        else:
            s, H_s, h_s = b, H_b, h_b
        for _ in range(200):
            if H_s >= self.target:
                b = min(b, s)
            else:
                a = max(a, s)
            nxt = 0.5 * (a + b)
            newton = self.newton(s, H_s, h_s)
            if abs(newton) <= 1e-13 * max(1.0, abs(s)):
                # (``s`` may be an end of the bracket, which the step is
                # then not inside)
                return self.t_of(s - newton)
            if a < s - newton < b:
                nxt = s - newton
            if abs(nxt - s) <= 1e-13 * max(1.0, abs(s)):
                return self.t_of(nxt)
            if b - a <= 1e-13 * max(1.0, abs(b)):
                return self.t_of(b)
            s = nxt
            H_s, h_s = self.at(s)
            if np.isnan(H_s):
                return np.nan
        return np.nan

    def newton(
        self, s: float, H_s: float, h_s: float, most: float = 1.0
    ) -> float:
        """Newton's step on ``log H`` at ``s`` (clipped to ``most`` in the
        log coordinate), or ``nan`` where ``H`` or ``h`` is not positive."""
        if not (np.isfinite(H_s) and H_s > 0 and np.isfinite(h_s)):
            return np.nan
        if h_s <= 0:
            return np.nan
        # d log H / ds = h dt/ds / H
        dt_ds = self.t_of(s) - self.lower_edge if self.logged else 1.0
        step = (np.log(H_s) - np.log(self.target)) / (h_s * dt_ds / H_s)
        if self.logged:
            return float(np.clip(step, -most, most))
        return float(step)


def _warn_rate_in_columns(model: Any) -> None:
    """Warn that the likelihood-ratio bounds of an additive hazards model
    on the Exponential baseline can stop short where its covariate columns
    hold a constant: one that is constant, or some that add up to one (an
    indicator for every group). The baseline's hazard is a constant too,
    so the likelihood is level along their difference, and the search can
    lose its way along that line. The fit aliases the column wherever it
    is the same fit without it (:func:`._fit_skeleton.alias_coefficients`),
    and there is nothing to say then; it keeps one it needs, where the
    hazard at ``Z = 0`` would be negative without it."""
    if (
        not model._is_additive()
        or _baseline_kind(model.distribution) != "Exponential"
    ):
        return
    names = list(model.parameter_names)
    k = int(model.k_dist)
    held = {names[k + int(j)] for j in model.aliased}.union(model.fixed)
    free = [j for j, name in enumerate(names[k:]) if name not in held]
    if not free or any(name in model.fixed for name in names[:k]):
        return
    Z = onp.asarray(model.data.Z, dtype=float)[:, free]
    ones = onp.ones(Z.shape[0])
    share = finite_lstsq(Z, ones, rcond=None)[0]
    if not onp.allclose(Z @ share, ones, rtol=0, atol=1e-9):
        return
    constant = [
        names[k + free[j]] for j in onp.flatnonzero(constant_columns(Z))
    ]
    if constant:
        what, instead = f"the column of '{constant[0]}' is constant", "it"
    else:
        what = "some covariate columns add up to a constant"
        instead = "one of them"
    warnings.warn(
        f"The likelihood-ratio bounds of this fit can be short: {what}, and "
        "so is the baseline's failure rate, so the data cannot tell them "
        "apart and the search for a bound can stop early. Fit the model "
        f"without {instead}, or check a bound on a parameter, cb, quantile_cb "
        "or mean_cb with bound_check.",
        RuntimeWarning,
        stacklevel=caller_stacklevel(),
    )


def _warn_around_estimate(model: Any) -> None:
    """Warn that the likelihood-ratio bounds of an additive hazards fit whose
    likelihood has no highest point are of the region around the estimate."""
    from .additive_hazards._shape_region import SHAPES

    family = SHAPES.get(_baseline_kind(model.distribution))
    if (
        family is None
        or not model._is_additive()
        or getattr(model, "maximum", None) != "local maximum"
    ):
        return
    shape = model.parameter_names[family.at]
    warnings.warn(
        "This fit is a local maximum: the likelihood has no highest point, as "
        "it rises without limit where the baseline's hazard gathers at the "
        "last failure. The likelihood-ratio bounds are of the region around "
        "the reported estimate, with the likelihood measured from it, and "
        "leave out any region apart from that one. A fit with the shape held, "
        f"fixed={{{shape!r}: value}}, has a highest point.",
        RuntimeWarning,
        stacklevel=caller_stacklevel(),
    )


def lr_search(model: Any, reported: bool) -> RegressionLikelihoodRatio:
    """The likelihood-ratio searches of ``model``: in the
    parameterisation its bounds on the functions are computed in
    (``_inference_state``), or, with ``reported``, in that of the
    parameters it reports (whose profiles ``param_cb`` walks). Kept on
    the model, with what they have found, while its parameters and data
    are as they are."""
    from ._inference import _same_point

    if getattr(model, "data", None) is None or model._restored:
        raise ValueError(
            "Likelihood-ratio bounds need the data the model was fitted "
            "to, which a model restored from a dict does not keep; use "
            "method='wald'."
        )
    _warn_rate_in_columns(model)
    _warn_around_estimate(model)
    with ignoring_warnings():
        # The searches need no covariance (it only scales their steps):
        # without one, they go on without it.
        if reported or model._fit_centring is None:
            params = np.asarray(model._eval_params(), dtype=float)
            center = model.center
            cov = model.covariance()
        else:
            params, center, cov = model._inference_state()
    point = model._covariance_point(params, center)
    kept = model._lr_searches
    if kept is None:
        kept = model._lr_searches = []
    for search in kept:
        if _same_point(search.point, point):
            return search
    search = RegressionLikelihoodRatio(model, params, center, cov, point)
    # (one per parameterisation: the model's own, and the centred fit's)
    del kept[:-1]
    kept.append(search)
    return search


def warn_on_the_boundary(model: Any, found: npt.NDArray) -> None:
    """Warn that the likelihood-ratio bounds ``found`` can be too narrow,
    where ``model`` is an additive hazards fit on the boundary of its
    support and there is a bound among them."""
    if np.all(np.isnan(np.asarray(found, dtype=float))):
        return
    from .additive_hazards._boundary import warn_ratio_on_the_boundary

    warn_ratio_on_the_boundary([("", model)])


def says_on_the_boundary(fn: Callable) -> Callable:
    """``fn(model, ...)``, a likelihood-ratio bound on a function of the
    model, with :func:`warn_on_the_boundary` of what it gives."""

    @wraps(fn)
    def wrapper(model: Any, *args: Any, **kwargs: Any) -> Any:
        found = fn(model, *args, **kwargs)
        warn_on_the_boundary(model, found)
        return found

    return wrapper


def param_cb_lr(
    model: Any,
    name: str,
    alpha_ci: float,
    bound: str,
) -> npt.NDArray:
    """``param_cb(method="lr")``: the profile-likelihood interval on the
    parameter ``name`` of ``model`` (already checked to be one it
    estimated or held), as the univariate ``param_cb(method="lr")``
    defines it (``profile_bounds``).

    A coefficient of an additive hazards model whose rate took in a
    constant column (#2049) is walked about the covariate means, where
    the fit was made: the rate reported, at ``Z = 0``, stops at 0, which
    is no edge of the model with the column, and would cut its interval
    short."""
    coefficient = name in list(model.parameter_names)[model.k_dist :]
    centred = model._is_additive() and coefficient
    search = lr_search(model, reported=not centred)
    level, side = signed_side(alpha_ci, bound)
    want = (side in ("two-sided", "lower"), side in ("two-sided", "upper"))
    crit = critical_value(level, side)

    def solved(direct: Direct) -> tuple[npt.NDArray, npt.NDArray] | None:
        ends = direct.parameter(name, crit, want)
        return ends and (np.array([ends[0]]), np.array([ends[1]]))

    lower, upper, left = filled(search.solved, crit, want, 1, solved)
    if not left.any():
        ends = np.concatenate([lower, upper])
        return ends[list(want)]
    with search._lr_reporting():
        found = profile_bounds(search, name, alpha_ci, bound, model.fixed)
    if coefficient:
        # (a parameter of the baseline has as good an interval on the boundary)
        warn_on_the_boundary(model, found)
    return found


@says_on_the_boundary
@reports
def cb_lr(
    model: Any,
    x: npt.ArrayLike,
    Z: Any,
    on: str,
    alpha_ci: float,
    bound: str,
    outside: npt.NDArray | None = None,
) -> npt.NDArray:
    """``cb(method="lr")``: at each time and covariate row, the extreme
    of ``on`` over the likelihood region of all the model's free
    parameters, ``{theta : 2[nll(theta) - nll_hat] <= chi2_1}``, as the
    univariate ``cb(method="lr")`` finds it (``RegressionLikelihoodRatio
    .band``). Below the support the bound is the estimate (``sf`` is 1
    there), as the Wald bound's. At a point ``outside`` an additive
    hazards model's support at the estimate the bound is ``nan``, and is
    not searched for."""
    check_option("on", on, CB_ON)
    check_option("bound", bound, BOUNDS)
    on = {"R": "sf", "F": "ff"}.get(on, on)
    search = lr_search(model, reported=False)
    Zp = model._centred(model._prepare_Z(Z), search.center)
    rows = covariate_rows(Zp, model._n_covariates())
    t = np.atleast_1d(np.asarray(x, dtype=float)).reshape(-1)
    check_paired_rows(t.size, rows.shape[0], grid=False)
    n = max(t.size, rows.shape[0])
    t = np.broadcast_to(t, (n,)).copy()
    rows = np.ascontiguousarray(np.broadcast_to(rows, (n, rows.shape[1])))
    asked, asked_alpha = bound, alpha_ci
    alpha_ci, bound = signed_side(alpha_ci, bound)
    want = (bound in ("two-sided", "lower"), bound in ("two-sided", "upper"))
    crit = critical_value(alpha_ci, bound)

    lower = np.full(n, np.nan)
    upper = np.full(n, np.nan)
    below = t < model.distribution.support[0]
    searched = ~below
    if outside is not None:
        searched = searched & ~np.broadcast_to(outside, (n,))
    inside = np.flatnonzero(searched)
    failed: list[float] = []
    unsettled: list[float] = []
    if inside.size and on in ("sf", "ff", "Hf"):
        lower[inside], upper[inside], left = filled(
            search.solved,
            crit,
            want,
            inside.size,
            lambda direct: direct.band(
                t[inside], rows[inside], on, crit, want
            ),
        )
        inside = inside[left]
    if inside.size:
        with search._lr_asked_for(f" on {on}", asked_alpha, asked):
            lo, hi, bad, unsure = search.band(
                t[inside], rows[inside], on, crit, want
            )
        lower[inside], upper[inside] = lo, hi
        failed = [float(t[inside][i]) for i in bad]
        unsettled = [float(t[inside][i]) for i in unsure]
    if below.any():
        # Nothing has happened yet: the bound is the estimate.
        at = 1.0 if on == "sf" else 0.0
        lower[below] = at if want[0] else np.nan
        upper[below] = at if want[1] else np.nan
    _warn_band(failed, unsettled, asked_alpha, asked)
    if bound == "two-sided":
        return np.column_stack([lower, upper])
    return lower if bound == "lower" else upper


def _warn_band(
    failed: list[float],
    unsettled: list[float],
    alpha_ci: float | None = None,
    bound: str | None = None,
) -> None:
    """The warnings of a band (``cb``, ``cb_tvc``): the times at which a
    bound's search did not converge, and those at which a bound was not
    found."""
    if unsettled:
        warn_unsettled(f"at x = {sorted(set(unsettled))}", alpha_ci, bound)
    if failed:
        warnings.warn(
            "The likelihood-ratio bound could not be found at "
            f"x = {sorted(set(failed))} ({_why_not_found()}); nan is "
            "returned there. "
            "method='wald' gives a bound in its place.",
            RuntimeWarning,
            stacklevel=caller_stacklevel(),
        )


@reports
def cb_tvc_lr(
    search: RegressionLikelihoodRatio,
    x: npt.NDArray,
    H_of: Callable[[npt.NDArray], npt.NDArray],
    H_hat: npt.NDArray,
    on: str,
    alpha_ci: float,
    bound: str,
    given: float | None = None,
) -> npt.NDArray:
    """``cb_tvc(method="lr")``: at each time ``x`` along a covariate path,
    the extreme of ``on`` (``sf``, ``ff`` or ``Hf``) over the likelihood
    region of all the model's free parameters, as ``cb(method="lr")``
    finds it at a covariate row (``RegressionLikelihoodRatio
    .path_band``). ``H_of(theta)`` is the cumulative hazard along the
    path at every ``x`` (``cb_tvc``'s, in the parameterisation of
    ``search``), from ``given`` where there is one, and ``H_hat`` its value
    at the estimate. Where nothing can
    have happened yet (``H_hat`` is 0: at or before ``given``, or the
    start of the support), and where ``sf`` is 0 at the estimate, the
    bound is the estimate, as the Wald bound's; a missing time is
    ``nan``."""
    on = {"R": "sf", "F": "ff"}.get(on, on)
    asked, asked_alpha = bound, alpha_ci
    alpha_ci, bound = signed_side(alpha_ci, bound)
    want = (bound in ("two-sided", "lower"), bound in ("two-sided", "upper"))
    crit = critical_value(alpha_ci, bound)
    t = np.asarray(x, dtype=float).reshape(-1)
    H_hat = np.asarray(H_hat, dtype=float).reshape(-1)
    lower = np.full(t.size, np.nan)
    upper = np.full(t.size, np.nan)
    settled = (H_hat == 0) | np.isinf(H_hat)
    inside = np.flatnonzero(np.isfinite(t) & np.isfinite(H_hat) & ~settled)
    failed: list[float] = []
    unsettled: list[float] = []
    if inside.size:

        def H_inside(theta: npt.NDArray) -> npt.NDArray:
            return np.asarray(H_of(theta), dtype=float).reshape(-1)[inside]

        lo, hi, bad, unsure = search.path_band(
            H_inside, t[inside], on, crit, want, given
        )
        lower[inside], upper[inside] = lo, hi
        failed = [float(t[inside][i]) for i in bad]
        unsettled = [float(t[inside][i]) for i in unsure]
    if settled.any():
        with np.errstate(over="ignore"):
            H = H_hat[settled]
            at = {"sf": np.exp(-H), "ff": -np.expm1(-H), "Hf": H}[on]
        lower[settled] = at if want[0] else np.nan
        upper[settled] = at if want[1] else np.nan
    _warn_band(failed, unsettled, asked_alpha, asked)
    shape = np.shape(x)
    if bound == "two-sided":
        return np.column_stack([lower, upper]).reshape(shape + (2,))
    return (lower if bound == "lower" else upper).reshape(shape)


@says_on_the_boundary
@reports
def quantile_cb_lr(
    model: Any,
    p: npt.NDArray,
    rows: npt.NDArray,
    t_hat: npt.NDArray,
    alpha_ci: float,
    bound: str,
) -> npt.NDArray:
    """``quantile_cb(method="lr")``: at each probability ``p[i]`` and
    covariate row ``rows[i]`` (as given), the extreme of the quantile
    over the likelihood region (``RegressionLikelihoodRatio.quantiles``),
    ``t_hat`` the quantiles at the estimate."""
    search = lr_search(model, reported=False)
    rows_c = np.asarray(model._centred(rows, search.center), dtype=float)
    rows_c = np.ascontiguousarray(rows_c)
    asked, asked_alpha = bound, alpha_ci
    alpha_ci, bound = signed_side(alpha_ci, bound)
    want = (bound in ("two-sided", "lower"), bound in ("two-sided", "upper"))
    crit = critical_value(alpha_ci, bound)
    # (past an estimated share the quantile is infinite, or 0, at the fit:
    # there is nothing to search from, and the band on ff has the answer)
    flat = np.zeros(p.size, dtype=bool)
    if getattr(model, "_share_kind", None) is not None:
        edge = float(model.distribution.support[0])
        flat = np.isposinf(t_hat) | (t_hat == edge)
    lower = np.full(p.size, np.nan)
    upper = np.full(p.size, np.nan)
    failed: list[int] = []
    unsettled: list[int] = []
    shown: list[int] = []
    inside = np.flatnonzero(~flat)
    if inside.size:
        lower[inside], upper[inside], left = filled(
            search.solved,
            crit,
            want,
            inside.size,
            lambda direct: direct.quantiles(
                p[inside], rows_c[inside], crit, want
            ),
        )
        inside = inside[left]
    if inside.size:
        where = f" on qf at p = {sorted(set(p[inside].tolist()))}"
        with search._lr_asked_for(where, asked_alpha, asked):
            lo, hi, bad, unsure, ends = search.quantiles(
                p[inside], rows_c[inside], t_hat[inside], crit, want
            )
        shown = [int(inside[i]) for i in ends]
        lower[inside], upper[inside] = lo, hi
        failed = [int(inside[i]) for i in bad]
        unsettled = [int(inside[i]) for i in unsure]
    read: list[int] = []
    for i in np.flatnonzero(flat):
        for side, out in enumerate((lower, upper)):
            if not want[side]:
                continue
            if (side == 1) == np.isposinf(t_hat[i]):
                # (the end the quantile is at already: it goes no further)
                out[i] = t_hat[i]
                continue
            found, lost, unsure_there, beyond = _quantile_from_band(
                search, float(p[i]), rows_c[i : i + 1], crit, side == 1
            )
            if not lost:
                found, sure = _held_to_the_edge(
                    model,
                    float(p[i]),
                    rows[i : i + 1],
                    found,
                    crit,
                    side == 1,
                    beyond,
                )
                unsure_there = unsure_there and not sure
            out[i] = found
            if lost:
                failed.append(int(i))
            elif unsure_there:
                read.append(int(i))
    if unsettled:
        at = sorted({float(p[i]) for i in unsettled})
        warn_unsettled(f"on qf at p = {at}", asked_alpha, asked)
    told = unsettled + read + shown
    with np.errstate(all="ignore"):
        edge = float(search.dist.support[0])
        out = np.log(upper - edge) - np.log(t_hat - edge)
    if np.isfinite(edge) and _closed_quantile(search.fitted.model):
        # (``quantiles`` looked at these again, and has shown the end)
        told += [int(i) for i in np.flatnonzero(out > WALK[-1])]
    huge = _may_have_no_end(search, upper, t_hat, told)
    if huge:
        at = sorted({float(p[i]) for i in huge})
        _warn_may_have_no_end(f"on qf at p = {at}")
    if read:
        at = sorted({float(p[i]) for i in read})
        warn_read_from(
            f"on qf at p = {at}",
            "the likelihood-ratio bound on ff at the same covariate rows",
            None,
            asked_alpha,
            asked,
        )
    if failed:
        at = sorted({float(p[i]) for i in failed})
        warnings.warn(
            f"The likelihood-ratio bound on qf could not be found at p = {at} "
            f"({_why_not_found()}); nan is "
            "returned there. method='wald' gives a bound in its place.",
            RuntimeWarning,
            stacklevel=caller_stacklevel(),
        )
    if bound == "two-sided":
        return np.column_stack([lower, upper])
    return lower if bound == "lower" else upper


def _may_have_no_end(
    search: RegressionLikelihoodRatio,
    upper: npt.NDArray,
    at: npt.NDArray,
    told: list[int],
) -> list[int]:
    """The positions of the bounds ``upper`` on a time, of truncated data,
    that are finite but more than ``_HUGE`` times both the largest in the
    data and the estimate ``at`` (which can be a far extrapolation), and
    not among those a warning was given for (``told``): the search can
    stop there where the region has no end."""
    if not search._lr_truncated():
        return []
    x = np.abs(np.asarray(search.surv_data.x, dtype=float))
    size = np.maximum(float(np.max(x[np.isfinite(x)])), np.abs(at))
    huge = np.isfinite(upper) & (upper > _HUGE * size)
    return [int(i) for i in np.flatnonzero(huge) if int(i) not in told]


def _warn_may_have_no_end(where: str) -> None:
    warnings.warn(
        f"The likelihood-ratio upper bound {where} is more than {_HUGE:.0e} "
        "times both the estimate and the largest value in the data. On "
        "truncated data a bound that far out can stand for one with no end: "
        "read it as no upper bound, or compare it with method='bootstrap'.",
        RuntimeWarning,
        stacklevel=caller_stacklevel(),
    )


class _Jump(Exception):
    """The band on ``ff`` jumps across the level sought."""


def _quantile_from_band(
    search: Any, p: float, row: npt.NDArray, crit: float, upper: bool
) -> tuple[float, bool, bool, tuple[float, float] | None]:
    """``(bound, failed, unsettled, beyond)``: a side of the likelihood-ratio
    bound on the quantile at ``p`` and the covariate ``row`` (centred as
    the searches' are), read from the band on ``ff`` at the same critical
    value (#2043).

    A quantile is at most ``t`` where ``ff(t)`` is at least ``p``. So its
    least value over the region is the time at which the greatest ``ff``
    reaches ``p``, and its greatest (``upper``) the time at which the least
    does: infinite where that never happens (the region holds no share
    that can fail of ``p``), and the start of the support where it has at
    the start (the region holds no share failed there below ``p``).

    Each point of the band is a search of its own, and one that stops
    short leaves the band with a jump, which the root search takes for
    its crossing. The bound is unsettled where the band does not meet
    ``p`` there, or where any point the root search asked for is
    (:func:`_held_to_the_edge` settles it). At a jump ``beyond`` is the
    time and the band there on the side that is past ``p``: a point of the
    region that goes on further than the bound."""
    edge = float(search.dist.support[0])
    lost = unsure = False
    met: list[bool] = []

    def above(y: float) -> float:
        """The band's side at the time ``edge + exp(y)``, less ``p``."""
        nonlocal lost, unsure
        lo, hi, bad, unsettled = search.band(
            np.array([edge + np.exp(y)]), row, "ff", crit, (upper, not upper)
        )
        value = float((lo if upper else hi)[0])
        lost = bool(bad) or not np.isfinite(value)
        unsure = bool(unsettled)
        met.append(unsure)
        return value - p

    times = np.asarray(search.fitted.data.x, dtype=float) - edge
    times = times[np.isfinite(times) & (times > 0)]
    middle = float(np.log(np.median(times))) if times.size else 0.0
    at = above(middle)
    step = 1.0
    ends = [middle, middle]
    while not lost and step <= _FARTHEST_LOG:
        # (a step on, each twice the last, to the other side of p)
        y = middle - step if at > 0 else middle + step
        beyond = above(y)
        ends = [ends[1], y]
        met = met[-2:]
        if lost or (beyond > 0) != (at > 0):
            break
        step *= 2.0
    else:
        if not lost:
            return (edge if at > 0 else np.inf), False, unsure, None
    if lost:
        return np.nan, True, False, None
    low, high = sorted(ends)
    at_low, at_high = above(low), above(high)

    def narrowed(y: float) -> float:
        """``above``, and an end to the root search at a jump: the values
        either side of ``p`` further apart than their times can make
        them."""
        nonlocal low, high, at_low, at_high
        value = above(y)
        if low < y < high and np.isfinite(value):
            if (value > 0) == (at_low > 0):
                low, at_low = y, value
            else:
                high, at_high = y, value
        if high - low < 1e-3 and abs(at_high - at_low) > 1e-2:
            raise _Jump
        return value

    try:
        y = brentq(narrowed, low, high, xtol=1e-8)
        jumps = not abs(above(y)) <= _MEETS
    except _Jump:
        y, jumps = np.nan, True
    except ValueError:
        # (the band failed between two times where it had not)
        return np.nan, True, False, None
    if not jumps:
        return edge + float(np.exp(y)), False, any(met), None
    # (the side of the jump that is within the region)
    y, value = (low, at_low) if upper else (high, at_high)
    time = edge + float(np.exp(y))
    return time, False, True, (time, p + value)


def _held_to_the_edge(
    model: Any,
    p: float,
    row: npt.NDArray,
    bound: float,
    crit: float,
    up: bool,
    beyond: tuple[float, float] | None = None,
) -> tuple[float, bool]:
    """``(bound, sure)``: a likelihood-ratio bound on the quantile at ``p``
    and the covariate ``row`` (as given), checked by refits with the
    quantile held at it (those of ``bound_check``, which use none of the
    band's searches), and moved out where the region goes on (``up``: an
    upper bound). A held refit that fits within ``crit`` is a point of the
    region, so a bound with one is short, whatever the refit missed; one
    that fits as well as ``crit`` allows is the edge of its part of the
    region (``sure``); another part, further out, is not looked for.
    An infinite bound (or one at the start of the support) is held far out
    instead.

    A refit follows one part of the region, and the band can have met
    another: where the band jumped, it is sure only of a bound it moved,
    and if it finds the band's own point (``beyond``) in the region too."""
    from surpyval.univariate.parametric._function_check import (
        NotMet,
        regression_problem,
    )

    edge = float(model.distribution.support[0])
    problem = regression_problem(model, "quantile", p, row)
    best = float(model.neg_ll())
    near = 1e-4 * crit + 1e-6
    refits: dict[float, float] = {}

    def past(y: float) -> float:
        """How far the refit at ``edge + exp(y)`` is outside the region (a
        long way, where no parameters bring the quantile there)."""
        if y not in refits:
            try:
                held = problem.hold(edge + float(np.exp(y))).neg_ll
                refits[y] = min(2.0 * (held - best) - crit, 1e3)
            except NotMet:
                refits[y] = 1e3
        return refits[y]

    way = 1.0 if up else -1.0
    finite = np.isfinite(bound) and bound > edge
    times = np.asarray(model.data.x, dtype=float) - edge
    middle = float(np.log(np.median(times[times > 0])))
    y = float(np.log(bound - edge)) if finite else middle - way * _HELD_FAR
    here = past(y)
    if not here < -near:
        # (a refit past the region may have stopped short of its maximum)
        sure = here <= near if finite else here > near
        return bound, sure and beyond is None
    step = 0.05 if finite else 0.5 * _HELD_FAR
    last = y
    while here < 0.0:
        last, y = y, y + way * step
        if abs(y - middle) > _FARTHEST_LOG:
            return edge + float(np.exp(last)), False
        here, step = past(y), 2.0 * step
    y = brentq(past, *sorted((last, y)), xtol=1e-7)
    sure = abs(past(y)) <= near
    if sure and beyond is not None:
        time, level = beyond
        problem = regression_problem(model, "quantile", level, row)
        try:
            sure = 2.0 * (problem.hold(time).neg_ll - best) - crit <= near
        except NotMet:
            sure = False
    return edge + float(np.exp(y)), sure


@says_on_the_boundary
@reports
def window_cb_lr(
    model: Any,
    xs: npt.NDArray,
    gs: npt.NDArray,
    rows: npt.NDArray,
    alpha_ci: float,
    bound: str,
) -> npt.NDArray:
    """``cs_cb(method="lr")``: the likelihood-ratio bounds on the
    cumulative hazard over each window (``[lower, upper]`` for a
    two-sided bound), ``RegressionLikelihoodRatio.windows``. Where it is
    0 at the estimate (an empty window, or one before the support) or
    undefined, the bound is that value."""
    search = lr_search(model, reported=False)
    rows_c = np.asarray(model._centred(rows, search.center), dtype=float)
    rows_c = np.ascontiguousarray(rows_c)
    asked, asked_alpha = bound, alpha_ci
    alpha_ci, bound = signed_side(alpha_ci, bound)
    want = (bound in ("two-sided", "lower"), bound in ("two-sided", "upper"))
    crit = critical_value(alpha_ci, bound)
    H_hat = np.asarray(
        model._window_H(xs, gs, rows_c, search.params), dtype=float
    )
    lower = np.where(want[0], H_hat, np.nan)
    upper = np.where(want[1], H_hat, np.nan)
    inside = np.flatnonzero(np.isfinite(H_hat) & (H_hat != 0))
    failed: list[int] = []
    unsettled: list[int] = []
    if inside.size:
        lo, hi, bad, unsure = search.windows(
            xs[inside], gs[inside], rows_c[inside], crit, want
        )
        lower[inside], upper[inside] = lo, hi
        failed = [int(inside[i]) for i in bad]
        unsettled = [int(inside[i]) for i in unsure]
    if unsettled:
        warn_unsettled(
            f"on the window's hazard at positions {unsettled}",
            asked_alpha,
            asked,
        )
    if failed:
        warnings.warn(
            "The likelihood-ratio bound on the conditional survival could "
            f"not be found at positions {failed} ({_why_not_found()}); nan "
            "is returned there. "
            "method='wald' gives a bound in its place.",
            RuntimeWarning,
            stacklevel=caller_stacklevel(),
        )
    if bound == "two-sided":
        return np.column_stack([lower, upper])
    return lower if bound == "lower" else upper


@says_on_the_boundary
@reports
def mean_cb_lr(
    model: Any,
    rows: npt.NDArray,
    alpha_ci: float,
    bound: str,
) -> npt.NDArray:
    """``mean_cb(method="lr")``: at each covariate row ``rows[i]`` (as
    given), the extreme of the mean life over the likelihood region
    (``RegressionLikelihoodRatio.means``). A mean that is infinite at the
    estimate has an infinite upper bound, and an infinite lower one where
    no model of the region found has a finite mean (a survival that levels
    off above 0)."""
    search = lr_search(model, reported=False)
    rows_c = np.asarray(model._centred(rows, search.center), dtype=float)
    rows_c = np.ascontiguousarray(rows_c)
    asked, asked_alpha = bound, alpha_ci
    alpha_ci, bound = signed_side(alpha_ci, bound)
    want = (bound in ("two-sided", "lower"), bound in ("two-sided", "upper"))
    crit = critical_value(alpha_ci, bound)
    with ignoring_warnings():
        at = np.asarray(model._mean_at(rows_c, search.params), dtype=float)
    lower = np.full(at.size, np.nan)
    upper = np.full(at.size, np.nan)
    defined = np.flatnonzero(~np.isnan(at))
    failed: list[int] = []
    unsettled: list[int] = []
    if defined.size:
        lo, hi, bad, unsure = search.means(rows_c[defined], crit, want)
        lower[defined], upper[defined] = lo, hi
        failed = [int(defined[i]) for i in bad]
        unsettled = [int(defined[i]) for i in unsure]
    if unsettled:
        warn_unsettled(
            f"on the mean at the covariate rows {unsettled}",
            asked_alpha,
            asked,
        )
    huge = _may_have_no_end(search, upper, at, unsettled)
    if huge:
        _warn_may_have_no_end(f"on the mean at the covariate rows {huge}")
    if failed:
        warnings.warn(
            "The likelihood-ratio bound on the mean could not be found at "
            f"the covariate rows {failed} ({_why_not_found()}); nan is "
            "returned there. method='wald' gives "
            "a bound in its place.",
            RuntimeWarning,
            stacklevel=caller_stacklevel(),
        )
    if bound == "two-sided":
        return np.column_stack([lower, upper])
    return lower if bound == "lower" else upper


@says_on_the_boundary
@reports
def rmst_cb_lr(
    model: Any,
    taus: npt.NDArray,
    rows: npt.NDArray,
    alpha_ci: float,
    bound: str,
    undefined: npt.NDArray,
) -> npt.NDArray:
    """``rmst_cb(method="lr")``: at each pair of horizon ``taus[i]`` and
    covariate row ``rows[i]`` (as given), the extreme of the restricted
    mean over the likelihood region (``RegressionLikelihoodRatio.rmsts``).
    Where the restricted mean at the estimate is 0 (``tau = 0``) or
    ``tau`` (no failure is possible before ``tau``), every model in the
    region gives that value too, and the bound is it, as the Wald
    bound's. At the pairs ``undefined`` (no restricted mean at the
    estimate, ``_rmst_undefined``) it is ``nan``. A model of the region
    with none at a pair inside at the estimate counts by its integral of
    ``sf``, up to ``tau``, as ``band`` counts one whose ``Hf`` is
    negative up to ``sf = 1``."""
    search = lr_search(model, reported=False)
    rows_c = np.asarray(model._centred(rows, search.center), dtype=float)
    rows_c = np.ascontiguousarray(rows_c)
    asked, asked_alpha = bound, alpha_ci
    alpha_ci, bound = signed_side(alpha_ci, bound)
    want = (bound in ("two-sided", "lower"), bound in ("two-sided", "upper"))
    crit = critical_value(alpha_ci, bound)
    with ignoring_warnings():
        at = np.asarray(model._rmst_at(taus, rows_c, search.params), float)
    at = np.where(undefined, np.nan, at)
    lower = np.where(want[0], at, np.nan)
    upper = np.where(want[1], at, np.nan)
    inside = np.flatnonzero(np.isfinite(at) & (at > 0) & (at < taus))
    failed: list[int] = []
    unsettled: list[int] = []
    if inside.size:
        lo, hi, bad, unsure = search.rmsts(
            taus[inside], rows_c[inside], crit, want
        )
        lower[inside], upper[inside] = lo, hi
        failed = [int(inside[i]) for i in bad]
        unsettled = [int(inside[i]) for i in unsure]
    if unsettled:
        warn_unsettled(
            f"on the restricted mean at positions {unsettled}",
            asked_alpha,
            asked,
        )
    if failed:
        warnings.warn(
            "The likelihood-ratio bound on the restricted mean could not be "
            f"found at positions {failed} ({_why_not_found()}); nan is "
            "returned there. method='wald' gives "
            "a bound in its place.",
            RuntimeWarning,
            stacklevel=caller_stacklevel(),
        )
    if bound == "two-sided":
        return np.column_stack([lower, upper])
    return lower if bound == "lower" else upper
