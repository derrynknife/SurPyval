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
from surpyval._likelihood_ratio.search import (
    LikelihoodProblem,
    LRPath,
    central_gradient,
    critical_value,
    lr_gradient_in,
    lr_walk,
    signed_side,
    warn_unsettled,
)
from surpyval.utils.shapes import check_paired_rows, covariate_rows
from surpyval.utils.validation import BOUNDS, CB_ON, check_option
from surpyval.utils.warnings import caller_stacklevel, ignoring_warnings

if TYPE_CHECKING:
    from .parametric_regression_model import ParametricRegressionModel

# The ends of the scales the searches move a function on (as the
# univariate band's): past them it is no longer a double distinct from the
# edge of its range.
_LN_MAX = float(np.log(np.finfo(float).max))
_LN_TINY = float(np.log(np.finfo(float).tiny))
_FLOAT_MAX = float(np.finfo(float).max)

#: How far out (in Wald half-widths) a parameter's profile is probed
#: before its likelihood-ratio bound is searched for, and the most steps
#: a walk out along a profile that is still below the critical value there
#: takes (``LikelihoodRegion.param_sides``).
_LR_PROBE = (2.0, 4.0)
_LR_WALK_STEPS = 60

#: The names ``method`` takes for the likelihood-ratio bounds (as the
#: univariate models'; case does not matter).
LR_NAMES = ("lr", "likelihood", "likelihood-ratio", "profile")


def is_lr(method: str | None) -> bool:
    """Whether ``method`` asks for the likelihood-ratio bounds: ``"lr"``
    or one of its aliases; ``"wald"`` is the other option (and ``None``,
    the default, means it, #655), and anything else is refused."""
    if method is None:
        return False
    m = str(method).lower()
    if m in LR_NAMES:
        return True
    if m != "wald":
        note = (
            "Case does not matter, and 'likelihood', 'likelihood-ratio' "
            "and 'profile' also mean 'lr'."
        )
        if m in ("bootstrap", "bca"):
            from surpyval.utils.validation import BCA_OFFERED

            where = (
                f" (method='bca' is offered by {BCA_OFFERED})"
                if m == "bca"
                else ""
            )
            note = (
                "This bound has no bootstrap: one is not built for "
                f"it{where}. Use method='wald' (the default) or method='lr'."
            )
        check_option("method", method, ("wald", "lr"), note)
    return False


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

    def gives_gradient(self) -> bool:
        """Whether ``neg_ll_gradient`` gives the gradient."""
        return self.region.neg_ll_grad is not None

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
    (#617).
    """

    method = "MLE"
    offset = False
    lfp = False
    zi = False
    # No distribution family: the searches look for its edge limits and
    # search scales (``dist._lr_limit_nlls``, ``_lr_search_sd``,
    # ``_lr_profile_starts``) and find none.
    dist: Any = None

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

    # -- the bounds --------------------------------------------------------
    def param_sides(
        self, idx: int, crit: float, want: tuple[bool, bool]
    ) -> tuple[float, float]:
        """``(lower, upper)`` of the profile-likelihood interval on
        parameter ``idx`` at the critical value ``crit`` (``nan`` for a
        side not asked for, or not found): the extreme of the parameter
        over the region, which is where its profile deviance reaches
        ``crit`` -- the same bound as the univariate walk out along the
        profile (``_lr_param_side``) finds, by the searches of a band
        (``_PsiBoundSearch``), searched in the parameter's coordinate
        (its log, for a positive one). A side whose region reaches the
        edge of the parameter's space is that edge. Each side is kept.

        Each side is first probed: the profile deviance at up to four
        times the Wald half-width out (``_probe_open``). Where it is at
        ``crit`` or above there, the bound lies inside, and the searches
        find it as before. Where it is still below ``crit`` the profile is
        far from quadratic on that side, and perhaps flat to the end of
        the parameter's range, where the searches wandered out to a finite
        "bound" at which the likelihood could no longer be solved (a joint
        frailty model's ``alpha`` at -1.6e31, its profile level at a
        deviance of 2.96, below 3.84, after minutes). The profile is then
        walked out (``_lr_walk``, levelling off on a plateau): to the edge
        of the space where it levels off below ``crit`` (an open end,
        ``inf`` for an unbounded parameter, with a warning), to ``nan``
        after ``_LR_WALK_STEPS`` steps or in noise (with a warning), or to
        the first step at ``crit`` or above, inside which the searches
        find the bound. An answer of the searches beyond the probe or
        that step is not the first crossing: the walk solves for it
        instead."""
        cache = self.__dict__.setdefault("_lr_params", {})
        keys = [(idx, float(crit), side) for side in (-1.0, 1.0)]
        need = [w and key not in cache for w, key in zip(want, keys)]
        if any(need):
            coords, _ = self._lr_coords()
            coord = coords[idx]
            # The sides the walks settle (an open end, or no bound found);
            # the others are searched, within the probe or the walk's
            # bracket where there is one.
            walked = {}
            for key, n_ in zip(keys, need):
                side = key[2]
                if n_ and self._probe_open(idx, crit, side):
                    value = self._walk_side(idx, crit, side, bracket=True)
                    if value is not None:
                        walked[side] = value
            search = [
                n_ and key[2] not in walked for key, n_ in zip(keys, need)
            ]
            found: tuple[float, float] = (np.nan, np.nan)
            sides: set[float] = set()
            if any(search):
                free = self._free()
                box, seeds, trace = self._lr_region(free, crit)
                with np.errstate(all="ignore"):
                    found = self._cb_lr_psi_bounds(
                        lambda theta: coord.to_u(theta[idx]),
                        free,
                        crit,
                        search[0],
                        search[1],
                        coord.ends,
                        box,
                        seeds,
                        trace,
                        unsettled=sides,
                    )
            for key, n_, s_, v in zip(keys, need, search, found):
                side = key[2]
                if not n_:
                    continue
                if not s_:
                    cache[key] = (walked[side], False)
                    continue
                probe = self._lr_probes.get((idx, float(crit), side))
                if (
                    probe is not None
                    and np.isfinite(v)
                    and side * (v - probe) > 0
                ):
                    # Beyond a point where the profile is already above
                    # crit: not the first crossing. The walk solves it.
                    value = self._walk_side(idx, crit, side)
                    cache[key] = (np.nan if value is None else value, False)
                    continue
                reached = self._lr_reached.get((idx, float(crit), side))
                if (
                    reached is not None
                    and np.isfinite(v)
                    and side * (v - reached) < 0
                ):
                    # Short of a point a probe or walk found inside the
                    # region. Where the profile just beyond the answer is
                    # below crit too, the searches stopped before the
                    # extreme, and the walk goes on from there; otherwise
                    # the answer is the first crossing (the profile may
                    # dip back below crit further out).
                    beyond = self._beyond(idx, crit, side, v)
                    if beyond is not None:
                        value = self._walk_side(idx, crit, side, start=beyond)
                        cache[key] = (
                            np.nan if value is None else value,
                            False,
                        )
                        continue
                # At the end of the coordinate the bound is the edge
                # of the space itself (a frailty variance of 0, not
                # 2.2e-308), as the univariate walk gives it.
                end = coord.ends[1] if side > 0 else coord.ends[0]
                value = coord.from_u(v)
                if side * (v - end) >= 0:
                    value = float(coord.edge(side))
                cache[key] = (value, side in sides)
        out = []
        for w, key in zip(want, keys):
            out.append(cache[key] if w else (np.nan, False))
        if any(unsure for _, unsure in out):
            warn_unsettled(f"on '{self.names[idx]}'")
        return out[0][0], out[1][0]

    @property
    def _lr_reached(self) -> dict:
        """The farthest point out on each side, in the search coordinate,
        where a probe (``_probe_open``) or a walk (``_walk_side``) found
        the profile below ``crit`` (``_reach``)."""
        return self.__dict__.setdefault("_lr_reached_points", {})

    def _beyond(
        self, idx: int, crit: float, side: float, w: float
    ) -> tuple[float, float] | None:
        """``(w', D(w'))`` a thousandth of a Wald half-width beyond ``w``
        on ``side``, ``D`` the profile deviance of parameter ``idx``,
        where it is below ``crit`` (the region goes on past ``w``);
        ``None`` where it is not (``w`` is a crossing, or the end)."""
        coords, _ = self._lr_coords()
        coord = coords[idx]
        out = float(np.clip(w + side * 1e-3 * self._wald_u(idx), *coord.ends))
        if out == w:
            return None
        deviance = self._profile_deviance(idx, self._lr_path(idx, side))
        d = deviance(out)
        return (out, d) if np.isfinite(d) and d < crit else None

    def _reach(self, idx: int, crit: float, side: float, w: float) -> None:
        """Keep ``w`` as the farthest point out on ``side`` where the
        profile of parameter ``idx`` was found below ``crit``
        (``_lr_reached``): a search stopped short of the profile's
        minimum overstates the deviance, so the region reaches it."""
        key = (idx, float(crit), side)
        far = self._lr_reached.get(key)
        if far is None or side * (w - far) > 0:
            self._lr_reached[key] = float(w)

    @property
    def _lr_probes(self) -> dict:
        """Where each side was probed (``_probe_open``), in the search
        coordinate, where the profile was at ``crit`` or above."""
        return self.__dict__.setdefault("_lr_probe_points", {})

    def _wald_u(self, idx: int) -> float:
        """The Wald standard error of parameter ``idx`` in its search
        coordinate; 1 without a usable one."""
        coords, _ = self._lr_coords()
        sd = self._lr_wald_sd_u(coords, [idx], self.params)
        se = np.nan if sd is None else float(sd[0])
        return se if np.isfinite(se) and se > 0 else 1.0

    def _profile_deviance(
        self, idx: int, path: Any, quick: bool = False
    ) -> Callable:
        """The profile deviance of parameter ``idx`` as a function of its
        search coordinate, the points solved kept in ``path``: solved by
        the univariate walk's searches (``_profile_neg_ll``), or with
        ``quick`` by searches from the points ``path`` predicts only
        (``_probe_neg_ll``)."""
        coords, _ = self._lr_coords()
        coord = coords[idx]
        nll_hat = self._lr_neg_ll(np.asarray(self.params, dtype=float))

        def deviance(w: float) -> float:
            with np.errstate(all="ignore"):
                if quick:
                    nll = self._probe_neg_ll(idx, w, path, precise=True)
                else:
                    nll = self._profile_neg_ll(idx, coord.from_u(w), path=path)
            return 2.0 * (nll - nll_hat)

        return deviance

    def _probe_open(self, idx: int, crit: float, side: float) -> bool:
        """Whether the profile deviance of parameter ``idx`` is still
        below ``crit`` at ``_LR_PROBE`` Wald half-widths out on ``side``
        (or at the end of its coordinate, if that is nearer): the side is
        then walked (``param_sides``). Probed at two and then four
        half-widths, stopping at the first at ``crit`` or above.

        Each probe is one search of the other parameters, started where
        their Wald (conditional) means put them, or along the line through
        the probe before (``_lr_path``): where the likelihood is near
        quadratic it starts at its answer and takes a few steps. (Solved
        from the estimate alone, a joint frailty model's profile four
        half-widths out found no finite likelihood.) A probe need not be
        the profile's minimum: the first point below ``crit`` shows the
        region reaches that far (the search stops there), and a search
        that stops above it leaves the side to the searches, as before.
        Not where the deviance is not finite."""
        coords, _ = self._lr_coords()
        coord = coords[idx]
        w_hat = float(np.clip(coord.to_u(self.params[idx]), *coord.ends))
        half = np.sqrt(crit) * self._wald_u(idx)
        path = self._lr_path(idx, side)
        nll_hat = self._lr_neg_ll(np.asarray(self.params, dtype=float))
        last = w_hat
        for k in _LR_PROBE:
            w = float(np.clip(w_hat + side * k * half, *coord.ends))
            if w == last:
                return False
            # Where no start has a finite likelihood, the points halfway
            # back towards the last one solved are solved first, for the
            # starts they give (at most three times)
            targets = [w]
            dev = np.nan
            for _ in range(4):
                v = targets[-1]
                nll = self._probe_neg_ll(idx, v, path, nll_hat + 0.5 * crit)
                dev = 2.0 * (nll - nll_hat)
                if np.isfinite(dev) and dev >= crit:
                    self._lr_probes[(idx, float(crit), side)] = v
                    return False
                if np.isfinite(dev):
                    self._reach(idx, crit, side, v)
                    if v == w:
                        break
                    targets.pop()
                    last = v
                else:
                    targets.append(0.5 * (last + v))
            else:
                dev = np.nan
            if not np.isfinite(dev):
                # (the likelihood is 0 there, or could not be solved: the
                # searches, as before)
                return False
            last = w
        return True

    def _probe_neg_ll(
        self,
        idx: int,
        w: float,
        path: Any,
        below: float = -np.inf,
        precise: bool = False,
    ) -> float:
        """The least negative log-likelihood found with parameter ``idx``
        at ``w`` in its coordinate, by L-BFGS-B in the other parameters'
        coordinates scaled by their Wald standard errors, started from the
        points ``path`` predicts there (its line through the two nearest
        points solved, then the nearest), else from the estimate. A quick
        search (the probes') takes the first start with a finite
        likelihood, at most 25 iterations, and stops as soon as it finds a
        value below ``below``; a ``precise`` one (the walks') runs from
        each start to convergence and keeps the least. The point found is
        added to ``path``; ``nan`` where no start has a finite
        likelihood."""
        from scipy.optimize import minimize

        coords, _ = self._lr_coords()
        others = [j for j in self._free() if j != idx]
        theta = np.asarray(self.params, dtype=float).copy()
        theta[idx] = coords[idx].from_u(w)
        if not others:
            return float(self._lr_neg_ll(theta))
        u_hat = np.array([coords[j].to_u(self.params[j]) for j in others])
        scale = np.ones(len(others))
        sd = self._lr_wald_sd_u(coords, others, self.params)
        if sd is not None and np.all(np.isfinite(sd) & (sd > 0)):
            scale = sd
        if precise:
            options = {"ftol": 1e-13, "gtol": 1e-8, "maxiter": 300}
        else:
            options = {"ftol": 1e-10, "gtol": 1e-6, "maxiter": 25}

        class _Below(Exception):
            pass

        best = [np.inf, u_hat]
        starts = path.starts(w)[::-1]
        exact = self._lr_gives_gradient()
        others_coords = [coords[j] for j in others]
        for k, start in enumerate([*starts, u_hat]):
            if k == len(starts) and np.isfinite(best[0]):
                break  # (the estimate only where no other start serves)

            def obj(step: npt.NDArray, start: npt.NDArray = start) -> float:
                u = start + scale * step
                th = theta.copy()
                th[others] = [coords[j].from_u(v) for j, v in zip(others, u)]
                with np.errstate(all="ignore"):
                    nll = float(self._lr_neg_ll(th))
                if not np.isfinite(nll):
                    return np.inf
                if nll < best[0]:
                    best[0], best[1] = nll, u
                    if nll < below:
                        raise _Below
                return nll

            def obj_grad(
                step: npt.NDArray, start: npt.NDArray = start
            ) -> npt.NDArray:
                u = start + scale * step
                th = theta.copy()
                th[others] = [c.from_u(v) for c, v in zip(others_coords, u)]
                with np.errstate(all="ignore"):
                    finite = np.isfinite(self._lr_neg_ll(th))
                g = (
                    lr_gradient_in(self, th, others, others_coords)
                    if finite
                    else None
                )
                if g is None:
                    return central_gradient(obj, step)
                return g * scale

            z0 = np.zeros(len(others))
            try:
                if not np.isfinite(obj(z0)):
                    continue
                with np.errstate(all="ignore"):
                    minimize(
                        obj,
                        z0,
                        method="L-BFGS-B",
                        jac=obj_grad if exact else "2-point",
                        options=options,
                    )
            except _Below:
                break
            if not precise:
                break
        if not np.isfinite(best[0]):
            return np.nan
        path.add(w, best[1], float(best[0]))
        return float(best[0])

    def _lr_path(self, idx: int, side: float) -> Any:
        """The points of parameter ``idx``'s profile solved on ``side``
        (``LRPath``), shared by the probes and the walk, whose solves
        start from them. It starts with the estimate and a point on the
        line along which the other parameters' Wald (conditional) means
        move with this one: where the likelihood is near quadratic, the
        first probe starts at its answer."""
        paths = self.__dict__.setdefault("_lr_profile_paths", {})
        key = (idx, side)
        if key in paths:
            return paths[key]
        path = LRPath()
        coords, _ = self._lr_coords()
        others = [j for j in self._free() if j != idx]
        theta = np.asarray(self.params, dtype=float)
        u_hat = np.array([coords[j].to_u(theta[j]) for j in others])
        w_hat = float(np.clip(coords[idx].to_u(theta[idx]), *coords[idx].ends))
        path.add(w_hat, u_hat)
        cov_u = (
            self._lr_wald_cov_u(coords, [idx] + others, theta)
            if others
            else None
        )
        if cov_u is not None:
            with np.errstate(all="ignore"):
                step = float(np.sqrt(cov_u[0, 0]))
                line = cov_u[1:, 0] / cov_u[0, 0]
            if np.isfinite(step) and step > 0 and np.all(np.isfinite(line)):
                path.add(w_hat + side * step, u_hat + side * step * line)
        paths[key] = path
        return path

    def _walk_side(
        self,
        idx: int,
        crit: float,
        side: float,
        bracket: bool = False,
        start: tuple[float, float] | None = None,
    ) -> float | None:
        """One side of the profile-likelihood interval on parameter
        ``idx``, by walking its profile out from the estimate
        (``_lr_walk``): the crossing, the edge of the space (an open end,
        with a warning where it is infinite), or ``nan`` with a warning.
        With ``bracket``, ``None`` where the walk reaches ``crit``: the
        searches then find the crossing, within the point it reached
        (``_lr_probes``). That walk solves the profile from the points it
        predicts only (``_probe_neg_ll``), not from the estimate as well:
        the univariate walk's searches took 25 s at a joint frailty model's
        terminal shape of 35, twice as long as the searches for the bound.
        A search that stops short of the minimum overstates the deviance,
        so it cannot make a side open that is not; it can make a step seem
        at ``crit``, and an answer of the searches beyond it is then walked
        again with the full searches."""
        coords, _ = self._lr_coords()
        coord = coords[idx]
        w_hat = float(np.clip(coord.to_u(self.params[idx]), *coord.ends))
        d_hat = 0.0
        if start is not None:
            w_hat, d_hat = start
        end = coord.ends[1] if side > 0 else coord.ends[0]
        profile = self._profile_deviance(
            idx, self._lr_path(idx, side), bracket
        )

        last = [np.nan, np.nan]

        def deviance(w: float) -> float:
            d = profile(w)
            if d < crit:
                self._reach(idx, crit, side, w)
            if np.isfinite(d):
                last[:] = [w, d]
            return d

        status, w = lr_walk(
            deviance,
            w_hat,
            self._wald_u(idx),
            side,
            crit,
            end=end,
            d_hat=d_hat,
            per_step=True,
            max_steps=_LR_WALK_STEPS,
            bracket=bracket,
        )
        which = "upper" if side > 0 else "lower"
        name = self.names[idx]
        if status == "bracket":
            self._lr_probes[(idx, float(crit), side)] = w
            return None
        if status == "root":
            return coord.from_u(w)
        if status == "edge":
            edge = float(coord.edge(side))
            if not np.isfinite(edge):
                warnings.warn(
                    f"The likelihood-ratio interval on '{name}' has no "
                    f"{which} end: its profile likelihood stays within the "
                    "critical value however far the parameter goes (the "
                    "data do not rule any value out on that side), so "
                    f"{edge} is returned for it.",
                    RuntimeWarning,
                    stacklevel=caller_stacklevel(),
                )
            return edge
        where = coord.from_u(w)
        message = (
            f"The likelihood-ratio {which} bound on '{name}' could not be "
            "found: its profile likelihood is still below the critical "
            "value"
            + (
                f" at {name} = {where:.6g}, beyond which it could not be "
                "solved precisely"
                if np.isfinite(where)
                else f" after {_LR_WALK_STEPS} steps out (the last solved "
                f"at {name} = {coord.from_u(last[0]):.6g}, a deviance of "
                f"{last[1]:.6g} against {crit:.6g})"
            )
            + ". nan is returned for it; method='wald' gives a bound in "
            "its place."
        )
        # Kept for ``profile_interval``, which says it again when the
        # side is asked for from the cache, and not its own reason
        self.__dict__.setdefault("_lr_walk_notes", {})[
            (idx, float(crit), side)
        ] = message
        self.__dict__.setdefault("_lr_walk_warned", []).append(
            (idx, float(crit), side)
        )
        warnings.warn(message, RuntimeWarning, stacklevel=caller_stacklevel())
        return np.nan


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
            )
        finally:
            # This call's bounds, which no later call can ask for again
            bands = self.__dict__.get("_lr_bands", {})
            unsure = self.__dict__.get("_lr_unsettled", set())
            for key in [k for k in bands if k[0] == kind]:
                del bands[key]
                unsure.discard(key)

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
        every parameter was held."""
        if falling:
            want = (want[1], want[0])
        n = len(x)
        if not self._free():
            # Every parameter was held: the region is the estimate.
            at = np.array([value(psi_of(i, self.params)) for i in range(n)])
            return at, at, [], []
        lower, upper, failed, unsettled = self._lr_band(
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
        return self._lr_band(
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
        return self._lr_band(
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
        return self._lr_band(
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


def param_cb_lr(
    model: Any,
    name: str,
    alpha_ci: float,
    bound: str,
) -> npt.NDArray:
    """``param_cb(method="lr")``: the profile-likelihood interval on the
    parameter ``name`` of ``model`` (already checked to be one it
    estimated or held), as the univariate ``param_cb(method="lr")``
    defines it (``profile_interval``)."""
    check_option("bound", bound, BOUNDS)
    search = lr_search(model, reported=True)
    return profile_interval(search, name, alpha_ci, bound, model.fixed)


def profile_interval(
    search: LikelihoodRegion,
    name: str,
    alpha_ci: float,
    bound: str,
    fixed: Any = (),
) -> npt.NDArray:
    """The profile-likelihood (likelihood-ratio) interval on the parameter
    ``name`` of ``search``'s likelihood, at ``alpha_ci`` and ``bound``
    (checked), as the univariate ``param_cb(method="lr")`` defines it: the
    values whose profile deviance, the other parameters re-fitted, stays
    below the critical value (``LikelihoodRegion.param_sides``); the edge
    of the parameter's space where it stays below it to there, and
    ``nan``, with a warning, for a side that cannot be found. A parameter
    the searches hold has the degenerate interval at its value where it
    was held fixed (named in ``fixed``), else ``nan`` (one the data do not
    determine), as the Wald bound has."""
    idx = search.names.index(name)
    if idx in search._held_idx:
        value = float(search.params[idx])
        if name not in fixed:
            value = np.nan
        return np.array([value, value] if bound == "two-sided" else [value])
    alpha_ci, bound = signed_side(alpha_ci, bound)
    want = (bound in ("two-sided", "lower"), bound in ("two-sided", "upper"))
    crit = critical_value(alpha_ci, bound)
    warned = search.__dict__.setdefault("_lr_walk_warned", [])
    before = len(warned)
    found = search.param_sides(idx, crit, want)
    notes = search.__dict__.get("_lr_walk_notes", {})
    for which, side, w, value in zip(
        ("lower", "upper"), (-1.0, 1.0), want, found
    ):
        if not (w and np.isnan(value)):
            continue
        key = (idx, float(crit), side)
        if key in notes:
            # The walk's own reason, once: it warned in this call, or
            # the side came from the cache
            if key not in warned[before:]:
                warnings.warn(
                    notes[key],
                    RuntimeWarning,
                    stacklevel=caller_stacklevel(),
                )
            continue
        warnings.warn(
            f"The likelihood-ratio {which} bound on '{name}' could "
            "not be found (the constrained optimiser failed from every "
            "start); nan is returned for it. method='wald' gives a "
            "bound in its place.",
            RuntimeWarning,
            stacklevel=caller_stacklevel(),
        )
    return np.array([v for w, v in zip(want, found) if w])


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
