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
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, cast

import autograd.numpy as np
import numpy.typing as npt
from scipy.special import expit

from surpyval._likelihood_ratio.engine import LikelihoodRatioSearches
from surpyval._likelihood_ratio.profile import profile_bounds
from surpyval._likelihood_ratio.search import (
    LikelihoodProblem,
    central_gradient,
    critical_value,
    signed_side,
    warn_unsettled,
)
from surpyval.utils.shapes import check_paired_rows, covariate_rows
from surpyval.utils.validation import (
    BOUNDS,
    CB_ON,
    check_bound_method,
    check_option,
)
from surpyval.utils.warnings import caller_stacklevel, ignoring_warnings

if TYPE_CHECKING:
    from .additive_hazards._ridge import Ridge
    from .parametric_regression_model import ParametricRegressionModel

# The ends of the scales the searches move a function on (as the
# univariate band's): past them it is no longer a double distinct from the
# edge of its range.
_LN_MAX = float(np.log(np.finfo(float).max))
_LN_TINY = float(np.log(np.finfo(float).tiny))
_FLOAT_MAX = float(np.finfo(float).max)

#: The names ``method`` takes for the likelihood-ratio bounds (as the
#: univariate models'; case does not matter).
LR_NAMES = ("lr", "likelihood", "likelihood-ratio", "profile")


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


class LikelihoodRegion(LikelihoodRatioSearches):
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
        hints: dict[float, npt.NDArray] | None = None,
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
            hints=hints,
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


class RegressionProblem(RegionProblem):
    """The likelihood a ``RegressionLikelihoodRatio``'s searches move
    over: a ``RegionProblem``, with an additive hazards model's support."""

    region: RegressionLikelihoodRatio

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

    def _regression_neg_ll(self, theta: npt.NDArray) -> float:
        return float(self.fitted.model.neg_ll(self.surv_data, *theta))

    def _lr_ridge(self) -> Ridge | None:
        """The ridge along which an additive hazards model's likelihood
        is unbounded, the baseline concentrating at the last failure
        (``additive_hazards._ridge``), followed from the fit in these
        searches' parameterisation; ``None`` for any other model, or
        where there is none. Kept."""
        kept = self.__dict__.get("_lr_ridge_kept")
        if kept is None:
            ridge = None
            if self.fitted._is_additive():
                from .additive_hazards._ridge import find_ridge

                with ignoring_warnings(), np.errstate(all="ignore"):
                    ridge = find_ridge(
                        self.fitted.model,
                        self.surv_data,
                        np.asarray(self.params, dtype=float),
                        self._held_idx,
                    )
            kept = (ridge,)
            self.__dict__["_lr_ridge_kept"] = kept
        return kept[0]

    def _lr_unbounded_note(self) -> str | None:
        """Why a profile can rise above the fitted maximum, for the
        warning of a side that does (``_lr_side_warnings``): the ridge,
        where there is one."""
        ridge = self._lr_ridge()
        if ridge is None:
            return None
        return (
            "The fit is a local maximum: "
            + ridge.describe()
            + ", as an offset model's is as its offset approaches the "
            "first failure (Smith 1985), and the profile ran along it; "
            + ridge.remedy()
            + "."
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
        bound on ``sf``, ``ff`` or ``Hf`` that reaches past the range of
        a probability (parameters in the region with a negative ``Hf``
        there) ends at it, as the Wald bound stays inside it. The bounds
        are those of the region whatever the scale: it moves only where
        the searches step.
        """
        model = self.fitted.model
        additive = self.fitted._is_additive()
        survival = on in ("sf", "ff", "Hf")
        value: Callable[[Any], Any]
        if survival:
            to_psi, ends, value = _survival_scale(on, additive)

            def psi_of(i: int, theta: npt.NDArray) -> float:
                H = model.Hf(x[i : i + 1], rows[i : i + 1], *theta)
                return to_psi(float(np.asarray(H, dtype=float).reshape(-1)[0]))

        else:
            fn = model.hf if on == "hf" else model.df

            def psi_of(i: int, theta: npt.NDArray) -> float:
                g = fn(x[i : i + 1], rows[i : i + 1], *theta)
                g = float(np.asarray(g, dtype=float).reshape(-1)[0])
                return g if additive else float(np.log(g))

            if additive:
                ends, value = (-_FLOAT_MAX, _FLOAT_MAX), lambda v: v
            else:
                ends, value = (_LN_TINY, _LN_MAX), np.exp
        # Past the ridge's x*: a survival to 0 (the scale's -H to -inf), a
        # hazard to infinity, a density to 0
        end = {"hf": (None, np.inf), "df": (0.0, None)}.get(
            on, (-np.inf, None)
        )
        return self._side_by_side(
            psi_of,
            x,
            lambda i: (float(x[i]), rows[i].tobytes()),
            "survival" if survival else on,
            crit,
            ends,
            value,
            want,
            falling=on in ("ff", "Hf"),
            edges=self._past_the_ridge(x, end),
        )

    def path_band(
        self,
        H_of: Callable[[npt.NDArray], npt.NDArray],
        x: npt.NDArray,
        on: str,
        crit: float,
        want: tuple[bool, bool],
    ) -> tuple[npt.NDArray, npt.NDArray, list[int], list[int]]:
        """The likelihood-ratio bounds on ``on`` (``sf``, ``ff`` or
        ``Hf``) at each time ``x[i]`` along a covariate path:
        ``H_of(theta)`` is the cumulative hazard at every ``x`` along the
        path at the parameters ``theta`` (``cb_tvc``'s). Searched, and
        returned, as ``band`` searches the bounds at a covariate row; the
        bounds of one call are not kept for the next (a path has no key
        to keep them by), but the region they search is."""
        additive = self.fitted._is_additive()
        to_psi, ends, value = _survival_scale(on, additive)

        def psi_of(i: int, theta: npt.NDArray) -> float:
            H = np.asarray(H_of(theta), dtype=float).reshape(-1)
            return to_psi(float(H[i]))

        self._path_calls += 1
        kind = f"path-{self._path_calls}"
        try:
            return self._side_by_side(
                psi_of,
                x,
                lambda i: (int(i),),
                kind,
                crit,
                ends,
                value,
                want,
                falling=on in ("ff", "Hf"),
                edges=self._past_the_ridge(x, (-np.inf, None)),
            )
        finally:
            # This call's bounds, which no later call can ask for again
            bands = self.__dict__.get("_lr_bands", {})
            unsure = self.__dict__.get("_lr_unsettled", set())
            for key in [k for k in bands if k[0] == kind]:
                del bands[key]
                unsure.discard(key)

    def _lr_band_rows(
        self,
        *args: Any,
        edges: Callable[[Any], tuple[Any, Any]] | None = None,
    ) -> tuple[npt.NDArray, npt.NDArray, list[int], list[int]]:
        """``_lr_band``, with the positions whose search did not converge
        on either side (a regression model has no family limits, so each
        is warned of as it is), and each side that runs to the edge of
        the function's range along the ridge (``_lr_ridge_edges``) at
        that edge."""
        lower, upper, failed, unsettled = self._lr_band(*args)
        if edges is not None:
            queries, value, want = args[0], args[8], args[9]
            self._lr_ridge_edges(queries, edges, value, want, lower, upper)
        return lower, upper, failed, sorted({i for i, _ in unsettled})

    def _lr_ridge_edges(
        self,
        queries: Any,
        edges: Callable[[Any], tuple[Any, Any]],
        value: Callable[[Any], Any],
        want: tuple[bool, bool],
        lower: npt.NDArray,
        upper: npt.NDArray,
    ) -> None:
        """Each side (``lower``, ``upper``, in place) of each of
        ``queries`` that runs to the edge of the function's range along
        the ridge, at that edge, with one warning: ``edges(query)`` is
        the pair of ends ``(lower, upper)`` on the scale searched that
        the function runs to along the ridge (``None`` for a side it does
        not), carried by ``value``.

        A function of the time past the last failure, x*, runs to an edge
        along the ridge whatever the coefficients: the baseline's
        cumulative hazard there grows without bound as it concentrates
        at x* (a survival, or a conditional survival over a window that
        ends past x*, to 0; a cumulative hazard or a hazard to infinity;
        a density to 0), while the likelihood rises above the fit's
        without limit, so that every point far enough along the ridge is
        in the region at any level. The bound is the extreme over the
        region: no value out to the edge is excluded (the wall's rule, as
        for an offset model's profile that rises above the fit). A side
        not found (``nan``) stays so. The searches from the fit stay
        behind the rise of the likelihood on the way to the ridge, and
        whether they got past it depended on where they stopped: a
        WeibullAH's conditional survival from 20 to 22 (x* = 16.977) had
        the 95% lower bound 2.2e-75, and 1.6e-166 or 0 at 99% one-sided
        as the BLAS threads went; it is 0."""
        ridge = self._lr_ridge()
        if ridge is None:
            return
        n_at = 0
        for i, q in enumerate(queries):
            moved = False
            for w, end, out in zip(want, edges(q), (lower, upper)):
                if w and end is not None and not np.isnan(out[i]):
                    out[i] = value(end)
                    moved = True
            n_at += int(moved)
        if n_at:
            _warn_ridge_band(ridge, n_at, len(queries))

    def _past_the_ridge(
        self, t: npt.NDArray, end: tuple[Any, Any]
    ) -> Callable[[Any], tuple[Any, Any]] | None:
        """``edges`` for ``_lr_band_rows``: ``end`` at each query whose
        time ``t`` is past the ridge's x* (``_lr_ridge_edges``), none
        before it; ``None`` where there is no ridge."""
        ridge = self._lr_ridge()
        if ridge is None:
            return None
        past = np.asarray(t, dtype=float) > ridge.x_star
        return lambda i: end if past[i] else (None, None)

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
        edges: Callable[[Any], tuple[Any, Any]] | None = None,
    ) -> tuple[npt.NDArray, npt.NDArray, list[int], list[int]]:
        """``_lr_band`` over the times ``x`` (searched in their order),
        with ``(lower, upper)`` on a ``falling`` function (``ff``, ``Hf``:
        their lower bound is sf's upper) swapped, and the estimate where
        every parameter was held; ``edges`` as ``_lr_band_rows``'s."""
        if falling:
            want = (want[1], want[0])
        n = len(x)
        if not self._free():
            # Every parameter was held: the region is the estimate.
            at = np.array([value(psi_of(i, self.params)) for i in range(n)])
            return at, at, [], []
        lower, upper, failed, unsettled = self._lr_band_rows(
            np.arange(n),
            np.argsort(x, kind="stable"),
            psi_of,
            key_of,
            kind,
            self._free(),
            crit,
            ends,
            value,
            want,
            edges=edges,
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
    ) -> tuple[npt.NDArray, npt.NDArray, list[int], list[int]]:
        """The likelihood-ratio bounds on the quantile ``qf(p[i])`` at
        each covariate row ``rows[i]`` (centred as the searches' are),
        ``t_hat`` the quantiles at the estimate: the extreme of the
        quantile over the region, searched on its log above the start of
        the support (the quantile itself for a baseline on the whole
        line), as the univariate ``quantile_cb(method="lr")`` searches
        it. Returned as ``band`` returns its bounds."""
        model = self.fitted.model
        lower_edge = float(self.dist.support[0])
        logged = np.isfinite(lower_edge)
        target = -np.log1p(-np.asarray(p, dtype=float))

        def psi_of(i: int, theta: npt.NDArray) -> float:
            t = _invert_H(
                lambda t: model.Hf(t, rows[i : i + 1], *theta),
                lambda t: model.hf(t, rows[i : i + 1], *theta),
                float(target[i]),
                float(t_hat[i]),
                lower_edge,
            )
            if logged:
                return float(np.log(t - lower_edge))
            return t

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
            return at, at, [], []
        return self._lr_band_rows(
            np.arange(n),
            np.argsort(p, kind="stable"),
            psi_of,
            lambda i: (float(p[i]), rows[i].tobytes()),
            "qf",
            free,
            crit,
            ends,
            value,
            want,
        )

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
        # A window that ends past the ridge's x*: its hazard to infinity
        ending = np.where(xs > 0, gs + xs, -np.inf)
        return self._lr_band_rows(
            np.arange(n),
            np.arange(n),
            psi_of,
            lambda i: (float(xs[i]), float(gs[i]), rows[i].tobytes()),
            "window",
            free,
            crit,
            ends,
            value,
            want,
            edges=self._past_the_ridge(ending, (None, np.inf)),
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
                return lower_edge + np.exp(v)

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
            "ff": lambda v: -np.expm1(min(v, 0.0)),
            "Hf": lambda v: -min(v, 0.0),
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


def _invert_H(
    H: Callable[[npt.NDArray], Any],
    h: Callable[[npt.NDArray], Any],
    target: float,
    start: float,
    lower_edge: float,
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
    negative and ``H`` is not positive past a top."""
    crossing = _HCrossing(H, h, target, lower_edge)
    s0 = crossing.s_of(start)
    H0, h0 = crossing.at(s0)
    if np.isnan(H0) or np.isnan(h0):
        return np.nan
    bracket = crossing.bracket(s0, H0, h0)
    if bracket is None:
        return np.nan
    return crossing.solve(s0, H0, h0, *bracket)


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

    def newton(self, s: float, H_s: float, h_s: float) -> float:
        """Newton's step on ``log H`` at ``s`` (clipped to 1 in the log
        coordinate), or ``nan`` where ``H`` or ``h`` is not positive."""
        if not (np.isfinite(H_s) and H_s > 0 and np.isfinite(h_s)):
            return np.nan
        if h_s <= 0:
            return np.nan
        # d log H / ds = h dt/ds / H
        dt_ds = self.t_of(s) - self.lower_edge if self.logged else 1.0
        step = (np.log(H_s) - np.log(self.target)) / (h_s * dt_ds / H_s)
        if self.logged:
            return float(np.clip(step, -1.0, 1.0))
        return float(step)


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


def _warn_ridge_band(ridge: Ridge, n_at: int, n: int) -> None:
    """The warning of a band whose bounds at ``n_at`` of its ``n``
    values are the edge of the function's range along the ridge
    (``RegressionLikelihoodRatio._lr_ridge_edges``)."""
    warnings.warn(
        f"The likelihood-ratio bound at {n_at} of the {n} values asked for "
        "is the edge of the function's range: "
        + ridge.describe()
        + ", and past x* the function runs to that edge along it (a "
        "survival to 0, a cumulative hazard or a hazard to infinity, a "
        "density to 0) while the likelihood rises above the fit's without "
        "limit, so no value out to the edge is excluded. The fit is a "
        "local maximum (as an offset model's is as its offset approaches "
        "the first failure, Smith 1985). method='wald' gives the bound of "
        "the local maximum alone; " + ridge.remedy() + ".",
        RuntimeWarning,
        stacklevel=caller_stacklevel(),
    )


def param_cb_lr(
    model: Any,
    name: str,
    alpha_ci: float,
    bound: str,
) -> npt.NDArray:
    """``param_cb(method="lr")``: the profile-likelihood interval on the
    parameter ``name`` of ``model`` (already checked to be one it
    estimated or held), as the univariate ``param_cb(method="lr")``
    defines it (``profile_bounds``), with the side of a baseline
    parameter that runs to its edge along the ridge of an additive
    hazards likelihood (``_ridge_side``) at that edge."""
    search = lr_search(model, reported=True)
    out = profile_bounds(search, name, alpha_ci, bound, model.fixed)
    return _ridge_side(search, name, out, alpha_ci, bound)


def _ridge_side(
    search: RegressionLikelihoodRatio,
    name: str,
    out: npt.NDArray,
    alpha_ci: float,
    bound: str,
) -> npt.NDArray:
    """``out``, the profile interval on ``name`` at ``alpha_ci`` and
    ``bound``, with its side towards the ridge (``_lr_ridge``) at the
    edge of the parameter's space, with a warning, where the profile
    from that side's value on runs along the ridge inside the region.

    Only a parameter that runs to an edge along the ridge has such a
    side (a Weibull's ``beta`` upper, a LogNormal's ``sigma`` lower, a
    Gamma's ``alpha`` and ``beta`` upper). Its profile at a value is at
    most the deviance of the ridge's point with that value (the
    location at x*, the coefficients refitted): where that point and
    every point followed beyond it are inside the region, the value is
    no crossing of the profile, and no value out to the edge is
    excluded, so the side is the edge (the wall's rule, as for an
    offset's profile that rises above the fit). A side whose value is
    short of the ridge's entry into the region is the first crossing on
    the estimate's side, as ``profile_bounds`` defines it; so are the
    other parameters' sides (the location's spike at x* and the
    coefficients' values along the ridge lie beyond a rise of the
    profile above the critical value)."""
    ridge = search._lr_ridge()
    idx = search.names.index(name)
    if ridge is None or idx in search._held_idx:
        return out
    direction = ridge.path.edges.get(idx)
    alpha_ci, bound = signed_side(alpha_ci, bound)
    if direction is None or bound == ("lower" if direction > 0 else "upper"):
        return out
    crit = critical_value(alpha_ci, bound)
    pos = out.size - 1 if direction > 0 else 0
    value = float(out[pos])
    coords, _ = search._lr_coords()
    edge = float(coords[idx].edge(direction))
    if np.isnan(value):
        return out
    if value == edge:
        # The walk went out to the edge: along the ridge, where its far
        # points are in the region
        if not ridge.far_deviance <= crit:
            return out
    else:
        with ignoring_warnings(), np.errstate(all="ignore"):
            eps = float(
                ridge.path.spread(value, idx, ridge.x_star, ridge.scale)
            )
            beyond = [d for e, _, d in ridge.points if e < eps]
            if not (beyond and all(d <= crit for d in beyond)):
                return out
            _, d_at = ridge.point(eps, ridge.nearest_start(eps))
            if not d_at <= crit:
                return out
    out = np.array(out, dtype=float)
    out[pos] = edge
    key = search._lr_key(idx, crit, direction)
    if key not in search.__dict__.get("_lr_above", {}):
        side = "upper" if direction > 0 else "lower"
        warnings.warn(
            f"The likelihood-ratio {side} bound on '{name}' is the edge of "
            f"its space, {edge}: "
            + ridge.describe()
            + ", and the profile "
            + ("" if value == edge else f"from {name} = {value:.6g} ")
            + "runs out along it inside the region at this level, so no "
            "value out to the edge is excluded. The fit is a local maximum "
            "(as an offset model's is as its offset approaches the first "
            "failure, Smith 1985); method='wald' gives the bound of the "
            "local maximum alone; " + ridge.remedy() + ".",
            RuntimeWarning,
            stacklevel=caller_stacklevel(),
        )
    return out


def cb_lr(
    model: Any,
    x: npt.ArrayLike,
    Z: Any,
    on: str,
    alpha_ci: float,
    bound: str,
) -> npt.NDArray:
    """``cb(method="lr")``: at each time and covariate row, the extreme
    of ``on`` over the likelihood region of all the model's free
    parameters, ``{theta : 2[nll(theta) - nll_hat] <= chi2_1}``, as the
    univariate ``cb(method="lr")`` finds it (``RegressionLikelihoodRatio
    .band``). Below the support the bound is the estimate (``sf`` is 1
    there), as the Wald bound's."""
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
    alpha_ci, bound = signed_side(alpha_ci, bound)
    want = (bound in ("two-sided", "lower"), bound in ("two-sided", "upper"))
    crit = critical_value(alpha_ci, bound)

    lower = np.full(n, np.nan)
    upper = np.full(n, np.nan)
    below = t < model.distribution.support[0]
    inside = np.flatnonzero(~below)
    failed: list[float] = []
    unsettled: list[float] = []
    if inside.size:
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
    _warn_band(failed, unsettled)
    if bound == "two-sided":
        return np.column_stack([lower, upper])
    return lower if bound == "lower" else upper


def _warn_band(failed: list[float], unsettled: list[float]) -> None:
    """The warnings of a band (``cb``, ``cb_tvc``): the times at which a
    bound's search did not converge, and those at which a bound was not
    found."""
    if unsettled:
        warn_unsettled(f"at x = {sorted(set(unsettled))}")
    if failed:
        warnings.warn(
            "The likelihood-ratio bound could not be found at "
            f"x = {sorted(set(failed))} (the constrained optimiser "
            "failed from every start); nan is returned there. "
            "method='wald' gives a bound in its place.",
            RuntimeWarning,
            stacklevel=caller_stacklevel(),
        )


def cb_tvc_lr(
    search: RegressionLikelihoodRatio,
    x: npt.NDArray,
    H_of: Callable[[npt.NDArray], npt.NDArray],
    H_hat: npt.NDArray,
    on: str,
    alpha_ci: float,
    bound: str,
) -> npt.NDArray:
    """``cb_tvc(method="lr")``: at each time ``x`` along a covariate path,
    the extreme of ``on`` (``sf``, ``ff`` or ``Hf``) over the likelihood
    region of all the model's free parameters, as ``cb(method="lr")``
    finds it at a covariate row (``RegressionLikelihoodRatio
    .path_band``). ``H_of(theta)`` is the cumulative hazard along the
    path at every ``x`` (``cb_tvc``'s, in the parameterisation of
    ``search``), ``H_hat`` its value at the estimate. Where nothing can
    have happened yet (``H_hat`` is 0: at or before ``given``, or the
    start of the support), and where ``sf`` is 0 at the estimate, the
    bound is the estimate, as the Wald bound's; a missing time is
    ``nan``."""
    on = {"R": "sf", "F": "ff"}.get(on, on)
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
            H_inside, t[inside], on, crit, want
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
    _warn_band(failed, unsettled)
    shape = np.shape(x)
    if bound == "two-sided":
        return np.column_stack([lower, upper]).reshape(shape + (2,))
    return (lower if bound == "lower" else upper).reshape(shape)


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
    alpha_ci, bound = signed_side(alpha_ci, bound)
    want = (bound in ("two-sided", "lower"), bound in ("two-sided", "upper"))
    crit = critical_value(alpha_ci, bound)
    lower, upper, failed, unsettled = search.quantiles(
        p, rows_c, t_hat, crit, want
    )
    if unsettled:
        at = sorted({float(p[i]) for i in unsettled})
        warn_unsettled(f"on qf at p = {at}")
    if failed:
        at = sorted({float(p[i]) for i in failed})
        warnings.warn(
            f"The likelihood-ratio bound on qf could not be found at p = {at} "
            "(the constrained optimiser failed from every start); nan is "
            "returned there. method='wald' gives a bound in its place.",
            RuntimeWarning,
            stacklevel=caller_stacklevel(),
        )
    if bound == "two-sided":
        return np.column_stack([lower, upper])
    return lower if bound == "lower" else upper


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
        warn_unsettled(f"on the window's hazard at positions {unsettled}")
    if failed:
        warnings.warn(
            "The likelihood-ratio bound on the conditional survival could "
            f"not be found at positions {failed} (the constrained optimiser "
            "failed from every start); nan is returned there. "
            "method='wald' gives a bound in its place.",
            RuntimeWarning,
            stacklevel=caller_stacklevel(),
        )
    if bound == "two-sided":
        return np.column_stack([lower, upper])
    return lower if bound == "lower" else upper


def mean_cb_lr(
    model: Any,
    rows: npt.NDArray,
    alpha_ci: float,
    bound: str,
) -> npt.NDArray:
    """``mean_cb(method="lr")``: at each covariate row ``rows[i]`` (as
    given), the extreme of the mean life over the likelihood region
    (``RegressionLikelihoodRatio.means``); an infinite mean at the
    estimate (a survival that levels off above 0) has infinite bounds,
    as the Wald bound's."""
    search = lr_search(model, reported=False)
    rows_c = np.asarray(model._centred(rows, search.center), dtype=float)
    rows_c = np.ascontiguousarray(rows_c)
    alpha_ci, bound = signed_side(alpha_ci, bound)
    want = (bound in ("two-sided", "lower"), bound in ("two-sided", "upper"))
    crit = critical_value(alpha_ci, bound)
    with ignoring_warnings():
        at = np.asarray(model._mean_at(rows_c, search.params), dtype=float)
    lower = np.full(at.size, np.nan)
    upper = np.full(at.size, np.nan)
    finite = np.flatnonzero(np.isfinite(at))
    failed: list[int] = []
    unsettled: list[int] = []
    if finite.size:
        lo, hi, bad, unsure = search.means(rows_c[finite], crit, want)
        lower[finite], upper[finite] = lo, hi
        failed = [int(finite[i]) for i in bad]
        unsettled = [int(finite[i]) for i in unsure]
    infinite = np.isinf(at)
    lower[infinite] = np.inf if want[0] else np.nan
    upper[infinite] = np.inf if want[1] else np.nan
    if unsettled:
        warn_unsettled(f"on the mean at the covariate rows {unsettled}")
    if failed:
        warnings.warn(
            "The likelihood-ratio bound on the mean could not be found at "
            f"the covariate rows {failed} (the constrained optimiser failed "
            "from every start); nan is returned there. method='wald' gives "
            "a bound in its place.",
            RuntimeWarning,
            stacklevel=caller_stacklevel(),
        )
    if bound == "two-sided":
        return np.column_stack([lower, upper])
    return lower if bound == "lower" else upper


def rmst_cb_lr(
    model: Any,
    taus: npt.NDArray,
    rows: npt.NDArray,
    alpha_ci: float,
    bound: str,
) -> npt.NDArray:
    """``rmst_cb(method="lr")``: at each pair of horizon ``taus[i]`` and
    covariate row ``rows[i]`` (as given), the extreme of the restricted
    mean over the likelihood region (``RegressionLikelihoodRatio.rmsts``).
    Where the restricted mean at the estimate is 0 (``tau = 0``) or
    ``tau`` (no failure is possible before ``tau``), every model in the
    region gives that value too, and the bound is it, as the Wald
    bound's."""
    search = lr_search(model, reported=False)
    rows_c = np.asarray(model._centred(rows, search.center), dtype=float)
    rows_c = np.ascontiguousarray(rows_c)
    alpha_ci, bound = signed_side(alpha_ci, bound)
    want = (bound in ("two-sided", "lower"), bound in ("two-sided", "upper"))
    crit = critical_value(alpha_ci, bound)
    with ignoring_warnings():
        at = np.asarray(model._rmst_at(taus, rows_c, search.params), float)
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
        warn_unsettled(f"on the restricted mean at positions {unsettled}")
    if failed:
        warnings.warn(
            "The likelihood-ratio bound on the restricted mean could not be "
            f"found at positions {failed} (the constrained optimiser failed "
            "from every start); nan is returned there. method='wald' gives "
            "a bound in its place.",
            RuntimeWarning,
            stacklevel=caller_stacklevel(),
        )
    if bound == "two-sided":
        return np.column_stack([lower, upper])
    return lower if bound == "lower" else upper
