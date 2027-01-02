"""The likelihood-ratio search engine's searches: one fitted
likelihood's profile likelihood, the parameters' intervals, and the
bands and summary bounds of its functions.

``LikelihoodRatioSearches`` holds the searches; each family's searches
subclass it and give it their likelihood as a ``LikelihoodProblem``
(``search``): ``ParametricSearches`` (a plain parametric model's),
``ExtendedLikelihoodRatio`` and ``LikelihoodRegion``. The searches move
each parameter in an unbounded coordinate (``_LRCoord``), continue along
the solved points (``_LRPath``) and walk out to the critical value
(``_lr_walk``); see #421, #519, #535 and #587.
"""

from __future__ import annotations

import functools
import warnings
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as onp
import numpy.typing as npt
from scipy.optimize import (
    brentq,
    minimize,
    minimize_scalar,
)
from scipy.special import expit

import surpyval.utils.boxed_numpy as np
from surpyval._likelihood_ratio.ahead import SlopesAtOnce
from surpyval._likelihood_ratio.check import (
    bound_as_asked,
    note,
    parameter_side_reason,
    reports,
    warn_unsettled,
)
from surpyval._likelihood_ratio.own_way import own_end
from surpyval._likelihood_ratio.search import (
    _LN_MAX,
    _LN_TINY,
    _LR_AT_ONCE,
    _LR_BRANCH_RESTARTS,
    _LR_CONFIRM_GAP,
    _LR_CONFIRM_SPREAD,
    _LR_CONFIRM_STARTS,
    _LR_EDGE_FLAT,
    _LR_FD_FINE,
    _LR_HAIR,
    _LR_MEMO_SIZE,
    _LR_NOISE,
    _LR_RESOLVED,
    _LR_SAME,
    _LR_SHARE_END,
    _LR_UNREACHABLE,
    LikelihoodProblem,
    LimitFit,
    _lr_follow_valley,
    _lr_steady,
    _lr_walk,
    _LRCoord,
    _LRPath,
    _PsiBoundSearch,
    _scaled_bounds,
    _wald_sd,
    central_gradient,
    central_jacobian,
    critical_value,
    lr_gradient_in,
    signed_side,
)
from surpyval.utils.validation import BOUNDS, CB_ON, check_option
from surpyval.utils.warnings import caller_stacklevel, ignoring_warnings

if TYPE_CHECKING:
    from surpyval.utils.surpyval_data import SurpyvalData


#: The words that open the warning of a function's likelihood-ratio bound
#: not found at some times (a discrete quantile's band gathers its counts'
#: warnings into one).
NOT_FOUND = "The likelihood-ratio bound could not be found at "


class LikelihoodRatioSearches:
    """The likelihood-ratio searches over one fitted likelihood: the
    profile likelihood and the parameters' intervals, and the bands and
    summary bounds of the functions, with the warnings they give.

    The likelihood comes from the problem (``_lr_problem``, a
    ``LikelihoodProblem``) that each family's searches give:
    ``ParametricSearches`` (a plain parametric model's),
    ``ExtendedLikelihoodRatio`` (an offset, limited-failure,
    zero-inflated or hazard-ratio model's) and ``LikelihoodRegion`` (a
    likelihood given as a function). Their own attributes are the fit
    the searches start from (declared below), and their caches are kept
    on them under ``_lr_`` keys.
    """

    if TYPE_CHECKING:
        # Supplied by each family's searches (``ParametricSearches`` reads
        # them from its model). Declared rather than defined so the
        # methods below type check without pretending to own them.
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

    def _lr_problem(self) -> LikelihoodProblem:
        """The likelihood the searches move over: ``ParametricProblem``,
        ``ExtendedProblem`` or ``RegionProblem``, which each family's
        searches give."""
        raise NotImplementedError

    def _lr_support(self) -> Callable[[npt.NDArray], npt.NDArray] | None:
        """``LikelihoodProblem.support`` (none for every univariate
        model)."""
        return self._lr_problem().support()

    def _lr_extended(self) -> Any:
        """The searches over every fitted parameter of an offset,
        limited-failure, zero-inflated or hazard-ratio model
        (``ExtendedLikelihoodRatio``) where these searches are a plain
        model's that has them (``ParametricSearches``); ``None``
        otherwise."""
        return None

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
        if self._lr_below_the_fit(nll):
            return np.nan
        return nll

    def _lr_below_the_fit(self, nll: Any) -> Any:
        """Whether a negative log-likelihood (or each of an array of them)
        is below the fit's own minimum by more than the fit's precision
        (``_lr_neg_ll``)."""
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
        return 2.0 * (nll - floor) < -slack

    def _lr_neg_ll_many(self, thetas: npt.NDArray) -> npt.NDArray:
        """``_lr_neg_ll`` at each row of ``thetas``, those not kept yet
        worked out at once where the likelihood gives many
        (``LikelihoodProblem.neg_ll_many``)."""
        problem = self._lr_problem()
        keys = [theta.tobytes() for theta in thetas]
        kept = self._lr_nll_kept()[0]
        new = [
            i
            for i, key in enumerate(keys)
            if key not in kept and onp.isfinite(thetas[i]).all()
        ]
        rows = np.size(getattr(self.surv_data, "x", 0))
        size = _LR_AT_ONCE // max(1, rows)
        if size > 1 and len(kept) + len(new) <= _LR_MEMO_SIZE:
            for first in range(0, len(new), size):
                these = new[first : first + size]
                with np.errstate(all="ignore"):
                    found = problem.neg_ll_many(thetas[these])
                for i, nll in zip(these, found, strict=True):
                    if nll is not None:
                        kept[keys[i]] = nll
        if not self._lr_one_by_one():
            nlls = [kept.get(key) for key in keys]
            if None not in nlls:
                out = onp.array(nlls, dtype=float)
                out[self._lr_below_the_fit(out)] = onp.nan
                return out
        return onp.array([self._lr_neg_ll(theta) for theta in thetas])

    def _lr_values_near(
        self,
        theta: npt.NDArray,
        free: list[int],
        coords: list[_LRCoord],
        scale: npt.NDArray,
        z: npt.NDArray,
        steps: npt.NDArray,
    ) -> npt.NDArray:
        """The negative log-likelihood (infinite where it is not finite)
        at ``theta`` with its parameters ``free`` at ``z`` in their scaled
        search coordinates, and with each coordinate in turn at each of
        its ``steps`` (``SlopesAtOnce``)."""
        here = theta.copy()
        here[free] = [c.from_u(v) for c, v in zip(coords, scale * z)]
        thetas = onp.tile(here, (2 * len(free) + 1, 1))
        for k, (j, c) in enumerate(zip(free, coords)):
            for side in (0, 1):
                at = scale[k] * steps[k, side]
                thetas[2 * k + 1 + side, j] = c.from_u(at)
        nlls = self._lr_neg_ll_many(thetas)
        nlls[~onp.isfinite(nlls)] = onp.inf
        return nlls

    def _lr_many_at(
        self, theta: npt.NDArray, free: list[int], coords: list[_LRCoord]
    ) -> Callable[[list[npt.NDArray]], npt.NDArray] | None:
        """The negative log-likelihood (infinite where it is not finite)
        at ``theta`` with its parameters ``free`` at many points in their
        search coordinates together; ``None`` where the likelihood does not
        give many."""
        if not self._lr_problem().gives_many():
            return None

        def many(points: list[npt.NDArray]) -> npt.NDArray:
            thetas = onp.tile(theta, (len(points), 1))
            for th, u in zip(thetas, points):
                th[free] = [c.from_u(v) for c, v in zip(coords, u)]
            nlls = self._lr_neg_ll_many(thetas)
            nlls[~onp.isfinite(nlls)] = onp.inf
            return nlls

        return many

    def _lr_one_by_one(self) -> bool:
        """Whether each likelihood is to be asked for by ``_lr_neg_ll``
        alone, kept or not: where the asking is counted."""
        return False

    def _lr_supremum_nll(self) -> float | None:
        """The negative log-likelihood of a model the family only tends
        to, where it fits the data better than the fit: the fit is then
        not the maximum, and the likelihood's supremum is there. ``None``
        for a family without such a limit; a distribution with one gives
        it as ``_lr_limit_nlls`` (the GeneralizedF's, as P runs to
        infinity) or fits it as ``_lr_limit_fits`` (``_lr_limit_fits``).
        See ``ExtendedLikelihoodRatio._lr_supremum_nll``."""
        nlls = list(self._lr_family_limits().values())
        nlls += [float(fit.model._neg_ll) for fit in self._lr_limit_fits()]
        if not nlls:
            return None
        return float(min(nlls))

    def _lr_family_limits(self) -> dict:
        """The distribution's limits at the edges of its parameters'
        space (``dist._lr_limit_nlls``, given the likelihood, the fit and
        the data), by the side of a parameter's interval that runs to
        each, ``{(idx, direction): nll}``, kept; empty for a family
        without them or with a parameter held fixed at fit time (which
        the limit cannot follow)."""
        find = self._lr_problem().limit_nlls()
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
                    limits = dict(
                        find(self._lr_raw_neg_ll, self.params, self.surv_data)
                    )
            kept = (key, limits)
            self.__dict__["_lr_limits_kept"] = kept
        return kept[1]

    def _lr_limit_fits(self) -> list[LimitFit]:
        """The models the family tends to at the edges of its parameters'
        space, fitted to the data (``LikelihoodProblem.limit_fits``), with
        a finite likelihood, kept."""
        key = (
            np.asarray(self.params, dtype=float).tobytes(),
            id(self.surv_data),
        )
        kept = self.__dict__.get("_lr_limit_fits_kept")
        if kept is None or kept[0] != key:
            with np.errstate(all="ignore"):
                fits = [
                    fit
                    for fit in self._lr_problem().limit_fits()
                    if onp.isfinite(float(fit.model._neg_ll))
                ]
            kept = (key, fits)
            self.__dict__["_lr_limit_fits_kept"] = kept
        return kept[1]

    def _lr_limit_deviance(self, fit: LimitFit, crit: float) -> float | None:
        """The deviance of the limit ``fit`` (``LimitFit``) from the
        reference (``_lr_reference_nll``) where the limit is in the piece
        of the region at ``crit`` that holds the estimate, else ``None``.

        It is there where its deviance is below ``crit`` and the side of
        its path (the offset's lower side) is the edge at ``crit``: the
        profile out to the limit stays inside the region all the way. The
        deviance is measured from the reference to the limit's own
        (``fit.model``'s searches'), so that the limit's region at
        ``crit`` less it is the region's part at the limit."""
        theirs = fit.model._lr_searches()._lr_reference_nll()
        d = 2.0 * (theirs - self._lr_reference_nll())
        if not (onp.isfinite(d) and d < crit):
            return None
        idx, direction = fit.path
        coords, _ = self._lr_coords()
        with ignoring_warnings():
            side = self._lr_param_side(idx, crit, direction)
        if side != coords[idx].edge(direction):
            return None
        return float(max(d, 0.0))

    def _lr_limit_side(self, idx: int, crit: float, direction: Any) -> bool:
        """Whether the side ``direction`` of parameter ``idx``'s interval
        at ``crit`` runs to a limit of the family in the region
        (``_lr_limit_deviance``; ``LimitFit.sides``): it is then the edge
        of the parameter's space. Its walk lost the profile in the valley
        to the limit, and read a crossing where there was none (an offset
        LogNormal's ``mu`` upper bound of 7.29 with the offset's lower
        bound minus infinity, where ``mu`` runs to infinity on the way to
        the Normal)."""
        side = (idx, float(np.sign(direction)))
        return any(
            side in fit.sides
            and self._lr_limit_deviance(fit, crit) is not None
            for fit in self._lr_limit_fits()
        )

    def _lr_widen(
        self,
        found: Any,
        crit: float,
        bound: str,
        theirs: Callable[[Any, float, list], Any],
        unsettled: list[tuple[int, float]] | None = None,
    ) -> Any:
        """Bounds ``found`` at ``crit`` (shaped as ``bound`` asks: rows of
        ``[lower, upper]``, or one side), each taken out to the same bound
        on each limit of the family in the region (``_lr_limit_deviance``)
        where that is more extreme: ``theirs(searches, crit_limit)``, from
        the limit's own searches at the critical value its region has
        within the region (``LimitFit``).

        The extreme over the region is the more extreme of the members'
        and the limit's, and the members' searches stop short of the
        limit wherever they stall on the valley to it: an offset
        LogNormal's 99% ``Hf(6)`` upper bound was 0.2039 or 0.1016 with a
        change of one ulp in the critical value, where the Normal it tends
        to gives 0.20389. A side not found (``nan``) stays so, and a
        limit's side not found is not taken. ``theirs`` adds the
        ``(position, side)`` pairs its searches left unsettled to the list
        it is given; those of a side taken from the limit are added to
        ``unsettled``."""
        # (position, side) of each value taken from a limit whose own
        # search left it unsettled, the limit's searches checked as the
        # members' are (``check.side_confirmed``)
        theirs_unsettled: dict[tuple[int, float], bool] = {}
        for fit in self._lr_limit_fits():
            d = self._lr_limit_deviance(fit, crit)
            if d is None:
                continue
            limit_unsettled: list[tuple[int, float]] = []
            with ignoring_warnings(), np.errstate(all="ignore"):
                other = onp.asarray(
                    theirs(
                        fit.model._lr_searches(), crit - d, limit_unsettled
                    ),
                    dtype=float,
                )
            found = onp.array(found, dtype=float)
            # One column per side, -1 the lower and 1 the upper
            signs = {"two-sided": (-1.0, 1.0), "lower": (-1.0,)}.get(
                bound, (1.0,)
            )
            ours = found.reshape(len(found), -1)
            other = other.reshape(ours.shape)
            for k, sign in enumerate(signs):
                a, b = ours[:, k], other[:, k]
                taken = ~(onp.isnan(a) | onp.isnan(b)) & (sign * b > sign * a)
                for i in onp.flatnonzero(taken):
                    theirs_unsettled[(int(i), sign)] = (
                        int(i),
                        sign,
                    ) in limit_unsettled
                ours[:, k] = onp.where(
                    onp.isnan(a) | onp.isnan(b),
                    a,
                    sign * onp.maximum(sign * a, sign * b),
                )
        if unsettled is not None:
            unsettled.extend(at for at, u in theirs_unsettled.items() if u)
        return found

    def _lr_wald_cov(self) -> npt.NDArray | None:
        """The Wald covariance the searches take their scale from: the
        model's ``hess_inv`` (the region's or extended model's own, which
        set it), as a float matrix, or ``None`` where there is none (the
        searches then go on without a Wald scale). The one read of it:
        every scale below comes from here, so it is checked here. Anything
        but a square matrix with a row for each parameter is refused, as
        no scale can be read from it."""
        cov = getattr(self, "hess_inv", None)
        if cov is None:
            return None
        k = len(self.params)
        try:
            out = np.asarray(cov, dtype=float)
        except (TypeError, ValueError):
            out = None
        if out is None or out.shape != (k, k):
            shape = "not an array" if out is None else f"shape {out.shape}"
            raise ValueError(
                f"The model's covariance 'hess_inv' has {shape}, not the "
                f"({k}, {k}) matrix of its {k} parameters, so the "
                "likelihood-ratio searches cannot take their scale from "
                f"it. Set 'hess_inv' to the {k} x {k} inverse Hessian of "
                "the fitted parameters, or to None for the searches to go "
                "on without it."
            )
        return out

    def _lr_wald_sd_u(
        self, coords: list[_LRCoord], idxs: list[int], theta: Any
    ) -> npt.NDArray | None:
        """The Wald standard errors of the parameters ``idxs`` in their
        search coordinates (``coords``, the slopes at ``theta``), or
        ``None`` without a covariance; not checked (``nan`` or 0 where
        the covariance has no usable variance)."""
        cov = self._lr_wald_cov()
        if cov is None:
            return None
        slopes = np.array(
            [coords[j].slope(theta[j]) for j in idxs], dtype=float
        )
        with np.errstate(all="ignore"):
            sd = np.sqrt(np.diag(cov)[idxs]) / np.abs(slopes)
        # On the edge of its space a parameter's Wald variance is no scale
        # (the inverse Hessian at a bound): its edge coordinate is in the
        # likelihood's own units there (``_LRCoord``), 1 a unit
        held = onp.array([coords[j].held for j in idxs], dtype=bool)
        return onp.where(held, 1.0, sd) if held.any() else sd

    def _lr_wald_cov_u(
        self, coords: list[_LRCoord], idxs: list[int], theta: Any
    ) -> npt.NDArray | None:
        """The Wald covariance of the parameters ``idxs`` in their search
        coordinates (``coords``, the slopes at ``theta``), or ``None``
        without one."""
        cov = self._lr_wald_cov()
        if cov is None:
            return None
        slopes = np.array(
            [coords[j].slope(theta[j]) for j in idxs], dtype=float
        )
        with np.errstate(all="ignore"):
            out = cov[np.ix_(idxs, idxs)] / np.outer(slopes, slopes)
        # A parameter on the edge of its space: unit variance in its edge
        # coordinate, uncorrelated (``_lr_wald_sd_u``)
        held = onp.array([coords[j].held for j in idxs], dtype=bool)
        if held.any():
            out = onp.array(out, dtype=float)
            out[held, :] = 0.0
            out[:, held] = 0.0
            out[held, held] = 1.0
        return out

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
        # The points where the likelihood's own guard bound
        # (``LikelihoodProblem.guard_count``) are kept with it, and each
        # call at one is counted (``_lr_guard_met``), memo or not, for the
        # check of a crossing (``_lr_confirm_root``).
        key = np.asarray(theta, dtype=float).tobytes()
        kept, guarded = self._lr_nll_kept()
        if key in kept:
            if key in guarded:
                self._lr_count_guard()
            return kept[key]
        problem = self._lr_problem()
        before = problem.guard_count()
        with np.errstate(all="ignore"):
            lean = self._lr_lean_data()
            if lean is not None:
                nll = problem.lean_neg_ll(lean, theta)
            else:
                nll = self._lr_full_neg_ll(theta)
        if len(kept) >= _LR_MEMO_SIZE:
            kept.clear()
            guarded.clear()
        kept[key] = nll
        if before is not None and (problem.guard_count() or 0) > before:
            guarded.add(key)
            self._lr_count_guard()
        return nll

    def _lr_nll_kept(self) -> tuple[dict[bytes, float], set[bytes]]:
        """The likelihoods kept by the parameters' bytes, and those of them
        where the likelihood's own guard bound (``_lr_raw_neg_ll``)."""
        memo = self.__dict__.get("_lr_nll_memo")
        if memo is None or memo[0] is not self.surv_data:
            memo = (self.surv_data, {}, set())
            self.__dict__["_lr_nll_memo"] = memo
        # (a memo set by hand, without the third entry, keeps its own)
        guarded: set[bytes] = (
            memo[2]
            if len(memo) > 2
            else self.__dict__.setdefault("_lr_guarded", set())
        )
        return memo[1], guarded

    def _lr_minimum_guarded(
        self, idx: int, value: float, u: npt.NDArray | None
    ) -> bool:
        """Whether the likelihood's own guard (``guard_count``) binds at a
        profile minimum: parameter ``idx`` at ``value``, the others at
        ``u`` in their search coordinates. Always False for a likelihood
        with no guard."""
        if self._lr_problem().guard_count() is None:
            return False
        coords, _ = self._lr_coords()
        user_fixed = self._user_fixed_idx()
        free = [
            j
            for j in range(len(self.params))
            if j != idx and j not in user_fixed
        ]
        if u is None:
            # (nothing else free: the profile is the likelihood at the
            # point, which no path keeps; else no minimum was kept)
            if free:
                return False
            u = np.zeros(0)
        theta = np.array(self.params, dtype=float)
        theta[idx] = value
        theta[free] = [coords[j].from_u(v) for j, v in zip(free, u)]
        met = self.__dict__.get("_lr_guard_met", 0)
        with np.errstate(all="ignore"):
            self._lr_raw_neg_ll(theta)
        return self.__dict__.get("_lr_guard_met", 0) > met

    @staticmethod
    def _lr_guarded_lower(
        path: _LRPath, nll: float, nll_hat: float, crit: float
    ) -> bool:
        """Whether the last profile solve on ``path`` found a minimum
        where the likelihood's guard binds lower than the one it took
        (``nll``), and below ``crit``: the point is then not settled."""
        low = getattr(path, "guarded_low", None)
        return bool(
            low is not None and low < nll and 2.0 * (low - nll_hat) < crit
        )

    def _lr_count_guard(self) -> None:
        """Count a call of the likelihood where its own guard bound
        (``_lr_guard_met``)."""
        self.__dict__["_lr_guard_met"] = (
            self.__dict__.get("_lr_guard_met", 0) + 1
        )

    def _lr_full_neg_ll(self, theta: npt.NDArray) -> float:
        """``ParametricProblem.full_neg_ll``."""
        return self._lr_problem().full_neg_ll(theta)

    def _lr_lean_ll_gradient(self, theta: npt.NDArray) -> npt.NDArray:
        """``ParametricProblem.lean_ll_gradient``."""
        return self._lr_problem().lean_ll_gradient(theta)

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
        """``ParametricProblem.declared_bounds``."""
        return self._lr_problem().declared_bounds()

    def _lr_plain(self) -> bool:
        """``ParametricProblem.plain``."""
        return self._lr_problem().plain()

    def _lr_function(self, name: str) -> Callable[..., Any]:
        """``ParametricProblem.function``."""
        return self._lr_problem().function(name)

    def _lr_functions_many(
        self, names: tuple[str, ...], psi: Callable[..., Any]
    ) -> Callable[[Any, npt.NDArray], list[float | None]] | None:
        """``psi`` of the family's functions ``names`` at a time and each
        row of many parameter vectors together
        (``LikelihoodProblem.functions_many``), ``None`` for a row to be
        asked for alone; ``None`` where the family gives none."""
        many = self._lr_problem().functions_many(names)
        if many is None:
            return None

        def psi_many(time: Any, thetas: npt.NDArray) -> list[float | None]:
            found = many(np.atleast_1d(time) - self.gamma, thetas)
            if found is None:
                return [None] * len(thetas)
            values, alone = found
            out = psi(*values).tolist()
            return [None if a else v for v, a in zip(out, alone)]

        return psi_many

    def _lr_lean_data(self) -> tuple | None:
        """``ParametricProblem.lean_data``."""
        return self._lr_problem().lean_data()

    def _lr_coords(self) -> tuple[list[_LRCoord], list[tuple[Any, Any]]]:
        """Each core parameter's likelihood-ratio search coordinate
        (``_LRCoord``), and its box in that coordinate: the data-derived
        limits of ``_lr_limits``, ``None`` where the limit is the declared
        bound (which the coordinate maps to infinity). A parameter
        estimated on the edge of its space has the edge coordinate
        (``_lr_edges``)."""
        coords, boxes = [], []
        for (lo, hi), (l_lo, l_hi), edges in zip(
            self._lr_declared_bounds(),
            self._lr_limits(),
            self._lr_edges(),
            strict=True,
        ):
            coord = _LRCoord(lo, hi, edges)
            coords.append(coord)
            boxes.append(
                (
                    None if l_lo == coord.lo else coord.to_u(l_lo),
                    None if l_hi == coord.hi else coord.to_u(l_hi),
                )
            )
        return coords, boxes

    def _lr_edges(self) -> list[tuple[float | None, float | None]]:
        """For each core parameter, the scale of the edge coordinate at its
        lower and upper bound (``_LRCoord``), ``None`` where it is not
        estimated on that edge; kept for the estimate.

        A parameter is on an edge of its space where halving its distance
        from it changes the deviance by at most ``_LR_EDGE_FLAT`` (1e-9),
        the others held at the estimate: an estimate in the space's
        interior is at a minimum of the likelihood, which halving its
        distance from a bound moves by far more (a WeibullFrailty's
        Weibull ``beta`` by 27, its frailty variance of 2.8e-17 by 0); and
        where its distance is at most 1e-6 of the edge's scale
        (``_lr_edge_scale``), as the frailty variances' 1e-17 to 1e-21
        and 0 are."""
        theta = onp.asarray(self.params, dtype=float)
        key = theta.tobytes()
        kept = self.__dict__.get("_lr_edges_kept")
        if kept is not None and kept[0] == key:
            return kept[1]
        out: list[tuple[float | None, float | None]] = []
        held = set(self._user_fixed_idx())
        with ignoring_warnings(), onp.errstate(all="ignore"):
            nll_hat = float(self._lr_neg_ll(theta))
            for j, (lo, hi) in enumerate(self._lr_declared_bounds()):
                found: list[float | None] = [None, None]
                for k, edge in enumerate((lo, hi)):
                    if j in held or edge is None or not onp.isfinite(nll_hat):
                        continue
                    edge = float(edge)
                    far = abs(theta[j] - edge)
                    half = theta.copy()
                    half[j] = edge + 0.5 * (theta[j] - edge)
                    flat = 2.0 * (float(self._lr_neg_ll(half)) - nll_hat)
                    if not abs(flat) <= _LR_EDGE_FLAT:
                        continue
                    other = hi if k == 0 else lo
                    width = onp.inf if other is None else abs(other - edge)
                    scale = self._lr_edge_scale(
                        j, edge, 1.0 if k == 0 else -1.0, width, nll_hat
                    )
                    if scale is not None and far <= 1e-6 * scale:
                        found[k] = scale
                out.append((found[0], found[1]))
        self.__dict__["_lr_edges_kept"] = (key, out)
        return out

    def _lr_edge_scale(
        self,
        idx: int,
        edge: float,
        inward: float,
        width: float,
        nll_hat: float,
    ) -> float | None:
        """The distance from ``edge`` into the space (``inward``) at which
        the deviance of parameter ``idx``, the others held at the
        estimate, has risen to 1: the first such distance among powers of
        ten (searched from 1, down while the deviance there is 1 or more,
        else up), solved between its neighbours; at most ``width``, the
        space's. ``None`` where the deviance does not reach 1 in it."""
        theta = onp.asarray(self.params, dtype=float)

        def deviance(log_d: float) -> float:
            moved = theta.copy()
            moved[idx] = edge + inward * float(onp.exp(log_d))
            v = 2.0 * (float(self._lr_neg_ll(moved)) - nll_hat)
            return v if onp.isfinite(v) else onp.inf

        step = float(onp.log(10.0))
        top = float(onp.log(width)) if onp.isfinite(width) else _LN_MAX
        log_d = min(0.0, top)
        if deviance(log_d) >= 1.0:
            while log_d > -_LN_MAX and deviance(log_d - step) >= 1.0:
                log_d -= step
            low, high = log_d - step, log_d
        else:
            while True:
                if log_d >= top:
                    return None
                nxt = min(log_d + step, top)
                if deviance(nxt) >= 1.0:
                    low, high = log_d, nxt
                    break
                log_d = nxt
        if not deviance(low) < 1.0:
            return float(onp.exp(high))
        root = brentq(
            lambda v: deviance(v) - 1.0, low, high, xtol=1e-6, rtol=1e-6
        )
        return float(onp.exp(root))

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
        self,
        idx: int,
        value: Any,
        path: _LRPath | None = None,
        only: list[npt.NDArray] | None = None,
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

        ``only``: the searches start from these points alone (the check of
        a crossing from the points a walk carried, ``_lr_confirm_root``).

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
        if only is not None:
            starts = [np.asarray(x, dtype=float) for x in only]
        # A family can add starts of its own: the GeneralizedF's from P of
        # 1 where the fit is at its generalised gamma edge, P near 0, where
        # the likelihood is flat in log P and a search started there does
        # not leave it.
        extra = self._lr_problem().profile_starts()
        if extra is not None and only is None:
            for th in extra(self, theta, idx):
                starts.append(
                    np.array(
                        [coords[j].to_u(th[j]) for j in free], dtype=float
                    )
                )
        best, best_u, zero = np.inf, None, False
        # The lowest minimum where the likelihood's own guard binds, kept
        # apart: a search ending there is taken only where every search
        # does (and the walk reads it as unsolved, ``_lr_minimum_guarded``)
        guarded_best, guarded_u = np.inf, None
        # Searched in the coordinates divided by the Wald standard errors
        # (``_wald_sd``), where L-BFGS-B's first steps are to scale.
        scale = _wald_sd(self, coords, free)
        if scale is None:
            scale = np.ones(len(free))
        z_bounds = _scaled_bounds(bounds, np.zeros(len(free)), scale)

        # Whether the search has met a point where the likelihood is 0
        met_zero = [False]

        def obj_z(z: npt.NDArray) -> float:
            v = obj(scale * z)
            met_zero[0] = met_zero[0] or v == np.inf
            return v

        def values_z(
            z: npt.NDArray, steps: npt.NDArray
        ) -> tuple[float, npt.NDArray]:
            """``obj_z`` at ``z`` and at each of its ``steps``."""
            nlls = self._lr_values_near(
                theta, free, free_coords, scale, z, steps
            )
            met_zero[0] = met_zero[0] or bool((nlls == np.inf).any())
            return float(nlls[0]), nlls[1:].reshape(-1, 2)

        # The model's exact gradient where it gives one (one pass in place
        # of 2p + 1 likelihoods), else three-point differences.
        def exact_jac(z: npt.NDArray) -> npt.NDArray:
            u = scale * z
            th = theta.copy()
            th[free] = [c.from_u(v) for c, v in zip(free_coords, u)]
            g = lr_gradient_in(self, th, free, free_coords)
            if g is None or not np.isfinite(obj(u)):
                return central_gradient(obj_z, z)
            return g * scale

        jac: Any = exact_jac if self._lr_gives_gradient() else "3-point"

        # A likelihood defined only on a support (an additive hazards
        # model's, ``support(theta) >= 0``): the profile is the least over
        # the other parameters within it, a constrained minimum (SLSQP),
        # each start first moved to the nearest point of the support with
        # parameter ``idx`` held. From the estimate alone every start
        # was outside it once the support binds, and the profile read as
        # infinite there: a WeibullAH's 99% lower bound on a coefficient
        # at the first such value, -0.0076, where the crossing is -0.0419.
        cons = self._lr_support_constraints(theta, free, free_coords, scale)

        def start_z(x0: npt.NDArray) -> npt.NDArray:
            z0 = self._lr_start(x0, start_box) / scale
            if cons and np.any(cons[0]["fun"](z0) < 0):
                # (a start, not an answer: held 1e-6 of a constraint's
                # size inside, where the likelihood is defined; SLSQP ends
                # on the constraints only to within its tolerance)
                inside = [
                    {**cons[0], "fun": lambda z: cons[0]["fun"](z) - 1e-6}
                ]
                z0 = minimize(
                    lambda z: float(np.sum((z - z0) ** 2)),
                    z0,
                    jac=lambda z: 2.0 * (z - z0),
                    method="SLSQP",
                    bounds=z_bounds,
                    constraints=inside,
                ).x
            return z0

        with np.errstate(all="ignore"):
            # The estimate is a start too, but not where the walk has read
            # the profile as level, beyond dev's last step
            # (``_LRPath.beyond_level``): solved from the walk's own points
            fit_start = only is None and not (
                path is not None and starts and path.beyond_level(w)
            )
            for x0 in starts + ([u_hat] if fit_start else []):
                res = self._lr_search_from(
                    obj_z,
                    start_z(x0),
                    cons,
                    jac,
                    exact_jac,
                    z_bounds,
                    met_zero,
                    values_z,
                )
                zero = zero or res.fun == np.inf
                if np.isfinite(res.fun) and res.fun < best:
                    if self._lr_minimum_guarded(idx, value, scale * res.x):
                        if res.fun < guarded_best:
                            guarded_best = float(res.fun)
                            guarded_u = scale * res.x
                    else:
                        best, best_u = float(res.fun), scale * res.x
            if best_u is None and guarded_u is not None:
                best, best_u = guarded_best, guarded_u
            if path is not None:
                # (a guarded minimum lower than the one taken: the walk
                # reads the point as unsolved where it is below crit,
                # ``_lr_guarded_lower``)
                path.guarded_low = (
                    guarded_best if guarded_best < best else None
                )
            if best_u is None and only is None:
                # Every gradient search failed: derivative free from the
                # fit, as a last resort (not for the starts ``only``: a
                # reading from the fit is not one from them).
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
                obj,
                best,
                best_u,
                bounds,
                self._lr_many_at(theta, free, free_coords),
            )
            if not settled:
                # Not shown to be the profile's minimum: the deviance
                # here is an upper bound only, which the walk must not
                # read as a crossing (``_lr_walk``'s *Resolution*).
                return np.nan
        if path is not None:
            path.add(w, best_u, best)
        return best

    def _lr_search_from(
        self,
        obj_z: Callable[[npt.NDArray], float],
        z0: npt.NDArray,
        cons: list[dict],
        jac: Any,
        exact_jac: Callable[[npt.NDArray], npt.NDArray],
        z_bounds: Any,
        met_zero: list[bool],
        values_z: Callable[..., tuple[float, npt.NDArray]],
    ) -> Any:
        """One profile search (``_profile_neg_ll``) from ``z0``, in the
        scaled coordinates: SLSQP within the likelihood's support where it
        has one (``cons``), else L-BFGS-B, carried on derivative free where
        its line search met a point where the likelihood is 0
        (``met_zero``, set by ``obj_z``). ``values_z`` gives ``obj_z`` at a
        point and at those of its slopes together (``SlopesAtOnce``)."""
        if cons:
            # (differences in steps of 1e-8, as the region's own
            # constrained searches take them: wider ones step out
            # of the support from a point on its edge)
            return minimize(
                obj_z,
                z0,
                method="SLSQP",
                jac=(
                    exact_jac
                    if self._lr_gives_gradient()
                    else lambda z: central_gradient(obj_z, z, _LR_FD_FINE)
                ),
                bounds=z_bounds,
                constraints=cons,
                options={"ftol": 1e-13, "maxiter": 1000},
            )
        met_zero[0] = False
        fun: Any = obj_z
        options = {"ftol": 1e-13, "gtol": 1e-9, "maxiter": 1000}
        if jac == "3-point" and self._lr_problem().gives_many():
            at_once = SlopesAtOnce(values_z, z_bounds, len(z0))
            fun, jac = at_once.objective, at_once.gradient
            options["maxfun"] = at_once.maxfun
        res = minimize(
            fun,
            z0,
            method="L-BFGS-B",
            jac=jac,
            bounds=z_bounds,
            options=options,
        )
        if met_zero[0] and np.isfinite(res.fun):
            # Its line search met a point where the likelihood
            # is 0, which a gradient search cannot step past
            # (it stops where it was): the derivative-free
            # search, which only rejects such points, goes on
            # from there (an ARI's ``beta`` with ``rho`` held
            # at 1, whose first step fell where the likelihood
            # is 0, read 3.84 for 0.78, #1697).
            more = minimize(
                obj_z,
                res.x,
                method="Nelder-Mead",
                bounds=z_bounds,
                options={
                    "xatol": 1e-10,
                    "fatol": 1e-12,
                    "maxiter": 4000,
                },
            )
            if more.fun < res.fun:
                res = more
        return res

    def _lr_support_constraints(
        self,
        theta: npt.NDArray,
        free: list[int],
        free_coords: list[_LRCoord],
        scale: npt.NDArray,
    ) -> list[dict]:
        """The likelihood's support (``LikelihoodProblem.support``) as
        SLSQP's inequality constraints on a profile search's scaled
        coordinates ``z`` of the parameters ``free`` (``u = scale z``),
        the others as in ``theta``; none without a support."""
        support = self._lr_support()
        if support is None:
            return []

        def fun(z: npt.NDArray) -> npt.NDArray:
            th = np.array(theta, dtype=float)
            th[free] = [c.from_u(v) for c, v in zip(free_coords, scale * z)]
            with np.errstate(all="ignore"):
                v = onp.asarray(support(th), dtype=float)
            return onp.where(onp.isfinite(v), v, -1.0)

        return [
            {
                "type": "ineq",
                "fun": fun,
                "jac": lambda z: central_jacobian(fun, z, _LR_FD_FINE),
            }
        ]

    def _lr_limits(self) -> list[tuple[float, float]]:
        """``ParametricProblem.limits``."""
        return self._lr_problem().limits()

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
        the edge of the parameter's space (solved there, or levelling off
        below it on the way), the bound is that edge (0, 1 or ``inf``): no
        value up to it is excluded. Where it is still below ``c`` after
        the walk's last step, the deviance at the edge decides: at ``c``
        or above, the crossing between them is solved; not solved there,
        the bound is open (the edge), with a warning naming the deviance
        reached. Where the profile cannot be solved, ``nan`` with a
        warning (``_lr_side_warnings``). A data-derived limit (a
        Uniform's ``a`` at the smallest observation) reached first is the
        bound. The
        regression, frailty and other likelihoods given as a function walk
        the same side (``profile_bounds``).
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
        asked, asked_alpha = bound, alpha_ci
        alpha_ci, bound = signed_side(alpha_ci, bound)
        if self._is_fixed_param(name):
            # A parameter fixed at fit time is known, not estimated: the
            # degenerate interval at its value, as the Wald method gives
            # (its variance is zero).
            value = float(searches.params[idx])
            if bound == "two-sided":
                return np.array([value, value])
            return np.array([value])
        crit = critical_value(alpha_ci, bound)

        def solve_side(direction: Any) -> Any:
            own = searches._lr_own_side(idx, crit, direction)
            if own is not None:
                return own
            value = searches._lr_param_side(idx, crit, direction)
            with bound_as_asked(asked, alpha_ci=asked_alpha):
                searches._lr_side_warnings(name, idx, crit, direction, value)
            return value

        if bound == "two-sided":
            return np.array([solve_side(-1), solve_side(1)])
        elif bound == "lower":
            return np.array([solve_side(-1)])
        else:
            return np.array([solve_side(1)])

    def _lr_side_warnings(
        self, name: str, idx: int, crit: float, direction: Any, value: float
    ) -> None:
        """The warning for side ``direction`` of the interval on parameter
        ``idx`` (named ``name``) at ``crit``, whose value is ``value``
        (``_lr_param_side``): none for a crossing or for the edge of the
        space where the deviance stays within ``crit`` to it; for an open
        side (still below ``crit`` after the walk's last step, and not
        solved at the edge), what the deviance reached; for ``nan``, why
        the bound could not be found."""
        side = "upper" if direction > 0 else "lower"
        key = self._lr_key(idx, crit, direction)
        rose = self.__dict__.get("_lr_above", {}).get(key)
        if rose is not None:
            offset = getattr(self, "_gamma_idx", None) is not None
            warnings.warn(
                f"The likelihood-ratio {side} bound on '{name}' is the edge "
                f"of its space, {value}: on that side its profile rose "
                f"above the fitted maximum (at {name} = {rose:.6g}), so no "
                "value out to the edge is excluded. "
                + (
                    "The likelihood is unbounded as the offset approaches "
                    "the first failure (Smith 1985; a LogNormal's along a "
                    "path, Hill 1963), and the profile ran there; fix the "
                    "offset with fixed={'gamma': value} for a bound from "
                    "a maximum."
                    if offset
                    else "The fit is not the maximum of the likelihood; "
                    "refit from another start (init=...)."
                ),
                RuntimeWarning,
                stacklevel=caller_stacklevel(),
            )
            return
        opened = self.__dict__.get("_lr_open", {}).get(key)
        # A crossing the doubles found and the check at 50 digits did not
        # keep (``_lr_check_root``): its own warning, which says what the
        # check found there and what to do
        rejected = self.__dict__.get("_lr_rejected", {}).get(key)
        why_rejected = self.__dict__.get("_lr_rejected_why", {}).get(key)
        if (
            rejected is not None
            and opened is not None
            and why_rejected in ("guard", "branch", "branch past")
        ):
            at, d_low, _ = rejected
            found = (
                "solved again from its own point, the search for the "
                "minimum over the other parameters met the likelihood's "
                "own guard, where it is not computed in double precision, "
                "so the profile there, and whether the bound crosses it, "
                "cannot be settled"
                if why_rejected == "guard"
                else "solved again from another point the walk carried, "
                f"the profile there is {d_low:.6g}, below the critical "
                "value: the crossing was on a higher branch of the profile, "
                "not its minimum, and "
                + (
                    "the walk, gone on from the lower branch, did not "
                    "settle on a crossing"
                    if why_rejected == "branch"
                    else "the search past the walk's points does not "
                    "follow the lower branch"
                )
            )
            instead = (
                "method='wald' or method='bootstrap' gives a finite bound "
                "in its place, or refit the model in a parametrisation "
                "that keeps the likelihood within double precision there."
                if why_rejected == "guard"
                else "method='wald' or method='bootstrap' gives a finite "
                "bound in its place."
            )
            warnings.warn(
                f"The likelihood-ratio interval on '{name}' has no {side} "
                "end that could be shown short of the edge of the "
                "parameter's space: the walk read a crossing of the "
                f"critical value {crit:.4g} at {name} = {at:.6g}, but "
                f"{found}. The bound is open: the edge of the space, "
                f"{value}, is returned for it. {instead}",
                RuntimeWarning,
                stacklevel=caller_stacklevel(),
            )
            return
        if rejected is not None and opened is not None:
            at, d50, has_mp = rejected
            missing = self._lr_mp_neg_ll()[1]
            if np.isfinite(d50) and d50 > crit:
                found = (
                    f"At 50 digits the deviance there is {d50:.6g}, above "
                    "the critical value: the profile crosses before that "
                    "point, but double precision could not resolve where. "
                )
            elif np.isfinite(d50):
                found = (
                    f"At 50 digits the deviance there is {d50:.6g}, below "
                    "the critical value: the profile has not crossed "
                    "there, and beyond it double precision does not "
                    "resolve it. "
                )
            elif has_mp:
                found = (
                    "The likelihood at 50 digits could not be solved "
                    "there (its minimum over the other parameters not "
                    "found, or not finite). "
                )
            elif missing:
                found = (
                    "It could not be checked at 50 digits because mpmath "
                    "is not installed. "
                )
            else:
                found = (
                    "The model gives no likelihood at 50 digits to check "
                    "it. "
                )
            instead = (
                "Install mpmath (pip install surpyval[precision]) to "
                "check it, or use method='wald' or method='bootstrap' for "
                "a finite bound in its place."
                if missing
                else "method='wald' or method='bootstrap' gives a finite "
                "bound in its place."
            )
            warnings.warn(
                f"The likelihood-ratio interval on '{name}' has no {side} "
                "end that could be shown short of the edge of the "
                "parameter's space: the walk read a crossing of the "
                f"critical value {crit:.4g} at {name} = {at:.6g}, where a "
                "parameter is far from its estimate (more than 1e8 times "
                "its scale, or at the smallest double) and double "
                "precision may have "
                f"lost the profile. {found}The bound is open: the edge of "
                f"the space, {value}, is returned for it. {instead}",
                RuntimeWarning,
                stacklevel=caller_stacklevel(),
            )
            return
        if opened is not None and not np.isnan(value):
            where, reached = opened
            stop = self.__dict__.get("_lr_far_stop", {}).get(key)
            if stop is not None:
                end = self.__dict__.get("_lr_end_deviance", {}).get(
                    (idx, float(np.sign(direction)), *key[3:])
                )
                unsolved = (
                    "; and its deviance could not be solved at the edge"
                    if end is not None and not np.isfinite(end)
                    else ""
                )
                far_name, far_value, far_why = stop
                missing = self._lr_mp_neg_ll()[1]
                check = (
                    "mpmath, which checks a crossing further out at 50 "
                    "digits, is not installed"
                    if missing
                    else "the model gives no likelihood at 50 digits to "
                    "check a crossing further out"
                )
                instead = (
                    "Install mpmath (pip install surpyval[precision]) to "
                    "check it, or use method='wald' or method='bootstrap' "
                    "for a finite bound in its place."
                    if missing
                    else "method='wald' or method='bootstrap' gives a "
                    "finite bound in its place."
                )
                why = (
                    f"{name} = {where:.6g}). The walk stopped there: "
                    f"along this profile {far_name} reaches {far_value:.6g}, "
                    f"{far_why}, beyond which "
                    "double precision no longer resolves the profile, "
                    f"and {check}{unsolved}. The bound is "
                    f"open, beyond {name} = {where:.6g}: the edge of the "
                    f"space, {value}, is returned for it. " + instead
                )
            else:
                why = (
                    f"{name} = {where:.6g}), and could not be solved at "
                    f"the edge, so the edge, {value}, is returned for it. "
                    "The bound is beyond the points solved; method='wald' "
                    "gives a finite bound in its place."
                )
            warnings.warn(
                f"The likelihood-ratio interval on '{name}' has no {side} "
                "end short of the edge of the parameter's space: its "
                "profile deviance is still below the critical value "
                f"{crit:.4g} after the walk's last step ({reached:.4g} at "
                + why,
                RuntimeWarning,
                stacklevel=caller_stacklevel(),
            )
            return
        if not np.isnan(value):
            # A crossing, or the edge where no value out to it is
            # excluded: checked after its walk as a function's bound is
            # (``check.parameter_side_confirmed``), and warned where it is
            # not confirmed (once per side and fit, as the side is kept)
            checked = self.__dict__.setdefault("_lr_param_checked", {})
            if key not in checked:
                checked[key] = parameter_side_reason(
                    self, idx, crit, float(np.sign(direction)), value
                )
            if checked[key] is not None:
                warn_unsettled(
                    f"on '{name}'",
                    bound=side,
                    instead=self._lr_instead(),
                    found=[checked[key]],
                )
            return
        beyond = self.__dict__.get("_lr_unresolved", {}).get(key)
        if key in self.__dict__.get("_lr_outside", set()):
            warnings.warn(
                f"The likelihood-ratio {side} bound on '{name}' "
                "could not be found: the fit is not the maximum of "
                "the likelihood, and is outside the region at this "
                "level (its deviance from the best fit, "
                f"{self._lr_reference_deviance():.4g}, is above "
                f"the critical value {crit:.4g}). A simpler model "
                "the family tends to fits the data better (see the "
                "fit's warning); fit it instead. nan is returned.",
                RuntimeWarning,
                stacklevel=caller_stacklevel(),
            )
        elif beyond is not None:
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
        else:
            warnings.warn(
                f"The likelihood-ratio {side} bound on '{name}' could "
                "not be found (the profile deviance was not finite, or "
                "its crossing of the critical value could not be "
                "solved); nan is returned for it. method='wald' gives a "
                "bound in its place.",
                RuntimeWarning,
                stacklevel=caller_stacklevel(),
            )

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
        ``_param_cb_lr``. The one side search of every family: the plain
        parametric, the extended (which wraps it with its closed edges,
        corners and limits) and a ``LikelihoodRegion``'s
        (``profile_bounds``).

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

        coords, limits = self._lr_coords()
        coord = coords[idx]
        w_hat = float(np.clip(coord.to_u(theta_hat), *coord.ends))
        step = self._lr_first_step(idx, coords, coord, theta_hat)

        state = _LRSideSearch(
            self, idx, coord, crit, direction, key, nll_hat, w_hat
        )
        path, reached = state.path, state.reached
        deviance, checked, beyond = state.deviance, state.checked, state.beyond
        w_end = coord.ends[1] if direction > 0 else coord.ends[0]

        # The fit's own deviance: 0, but where the fit is not the maximum
        # the deviance there from the supremum (``_lr_reference_nll``)
        d_hat = self._lr_reference_deviance()
        if d_hat > crit:
            # The fit is outside the region, ``{D <= crit}``: the walk out
            # from it finds no piece of the region around it
            # (``_param_cb_lr`` warns). At ``crit`` 0 (a one-sided level of
            # one half) the fit at the maximum is the region, and the walk
            # returns it (#1698).
            self.__dict__.setdefault("_lr_outside", set()).add(key)
            cache[key] = np.nan
            self.__dict__.setdefault("_lr_points", {})[key] = []
            return np.nan
        # The walk first: a crossing it finds is the bound, and a limit of
        # the family the side runs to decides only a side it does not
        # cross (``_lr_walk``'s *Limit*; the maintainer, 11 Dec 2026). (A
        # GeneralizedF whose supremum is its limit as P grows was decided
        # at the limit before the walk, which read noise far along the
        # valley to it as a crossing, 1.1e15 for infinity: the walk now
        # stops on reaching the limit.)
        # Where a crossing could be shown (``_lr_far_test``)
        far = self._lr_far_test(idx, coord, path)
        status, w = _lr_walk(
            deviance,
            w_hat,
            step,
            direction,
            crit,
            end=w_end,
            stop=limits[idx][1] if direction > 0 else limits[idx][0],
            d_hat=d_hat,
            limit=self._lr_side_limit(idx, direction, nll_hat),
            far=far,
            level=lambda v: path.mark_level(v, direction),
        )
        if status == "root":
            # A far root is checked at 50 digits (``precision``): where it
            # is not the critical value there, the doubles lost the
            # profile, and the side is as it is short of a crossing, from
            # the last point walked below crit (#1690)
            status, w = self._lr_check_root(
                idx, coord, path, float(w), crit, reached[0], key
            )
        given_up = state.past_a_false_crossing(status, float(w))
        if given_up is not None:
            status, w = "branch", reached[0]
        for _ in range(_LR_BRANCH_RESTARTS):
            if status != "branch":
                break
            # A lower branch of the profile at the crossing
            # (``_lr_confirm_root``): the walk goes on from it
            u_low, f_low = self.__dict__["_lr_branch"].pop(key)
            for kept in ("_lr_rejected", "_lr_rejected_why"):
                self.__dict__.get(kept, {}).pop(key, None)
            # (the points the walk solved on the higher branch, at and
            # beyond the crossing's neighbourhood, go: the walk's starts
            # past it are the lower branch's)
            gap = max(
                _LR_CONFIRM_GAP * step, 10.0 * _LR_HAIR * max(1.0, abs(w))
            )
            keep = [
                k for k, wk in enumerate(path.w) if direction * (w - wk) > gap
            ]
            path.w = [path.w[k] for k in keep]
            path.u = [path.u[k] for k in keep]
            path.f = [path.f[k] for k in keep]
            path.add(w, u_low, f_low)
            d_low = 2.0 * (f_low - nll_hat)
            if direction * (w - reached[0]) >= 0:
                reached[:] = [float(w), float(d_low)]
            status, w = _lr_walk(
                deviance,
                float(w),
                step,
                direction,
                crit,
                end=w_end,
                stop=limits[idx][1] if direction > 0 else limits[idx][0],
                d_hat=d_low,
                limit=self._lr_side_limit(idx, direction, nll_hat),
                far=far,
                level=lambda v: path.mark_level(v, direction),
            )
            if status == "root":
                status, w = self._lr_check_root(
                    idx, coord, path, float(w), crit, reached[0], key
                )
        if status == "branch":
            # (still a lower branch after the restarts: not a crossing)
            self.__dict__["_lr_branch"].pop(key, None)
            status, w = "steps", float(reached[0])
        if given_up is not None and not (
            status == "root" and state.stands(float(w))
        ):
            status, w = state.as_given_up(given_up)
        side = (idx, float(np.sign(direction)))
        # A walk's root not kept at 50 digits (``_lr_check_root``): the
        # side is open, unless the profile there at 50 digits is below
        # crit and the side's limit is in the region
        rejected = self.__dict__.get("_lr_rejected", {}).get(key)
        below_at_root = (
            rejected is not None
            and bool(np.isfinite(rejected[1]) and rejected[1] < crit)
            and self.__dict__.get("_lr_rejected_why", {}).get(key) != "branch"
        )
        on_limit = status == "limit" or (
            status == "steps" and self._lr_limit_side(idx, crit, direction)
        )
        if on_limit and any(
            side == fit.path or side in fit.sides
            for fit in self._lr_limit_fits()
        ):
            # A limit fitted as a model is a candidate of the band's own
            # (``_lr_widen``): the side is not walked on further along the
            # valley to it (``_lr_find_region``). A limit known by its
            # likelihood alone (a NegativeBinomial's shifted Poisson, which
            # is no model of the package's) is approached by the members.
            # So is a side whose walk stopped short of the limit on the
            # way to it (``"steps"``: the profile read as level, or its
            # noise) where the limit is in the region: on macOS arm64 an
            # offset LogNormal's ``mu`` upper walk stops so at log mu 7.4
            # where Linux reaches the Normal, and walked on, its band read
            # sf(18) as 0.5 against the Normal's 0.7745.
            self.__dict__.setdefault("_lr_on_limit", {})[key] = (
                self._lr_side_limit(idx, direction, nll_hat)
            )
        if self._lr_limit_side(idx, crit, direction):
            # The side runs to a limit of the family that is in the
            # region: no value out to the edge is excluded. (The walk is
            # still run: the points it solves on the way along the valley
            # to the limit are where the band's searches start from.)
            value = float(coord.edge(direction))
        elif status in ("root", "stop"):
            value = coord.from_u(w)
        elif status == "limit":
            # The walk reached the side's limit, below crit (``_lr_walk``)
            value = float(coord.edge(direction))
        elif status == "above":
            # The profile rose above the fitted maximum (``_lr_walk``): the
            # edge, with a warning (``_lr_side_warnings``)
            value = float(coord.edge(direction))
            self.__dict__.setdefault("_lr_above", {})[key] = float(
                coord.from_u(w)
            )
        elif status == "edge":
            # Reached the end of the coordinate below crit, or levelled
            # off below it on the way: the edge. A finite deviance at the
            # end at or above crit contradicts a levelling off (a profile
            # flat for three steps that turns up later, the one shape the
            # walk misreads, ``_lr_walk``: a WeibullAH's 1e-10 lower bound
            # on its shape, flat at 16.2 from 0.5 to 0.05 and 51.5 at
            # 0.001), and the crossing beyond the last point is solved.
            # Not solved (the profile not solvable on the way out, or a
            # root in noise), the levelling off stands, the edge with no
            # warning: a search can only overstate a profile deviance, so
            # an unconfirmed reading at the end is no evidence against the
            # solved readings below crit (a Gamma offset model's offset a
            # hair below the first failure, where the likelihood is
            # unbounded: not solved 1e-7 below it, 4.8 at it, and 0.02 to
            # 8 between, #1417). A side out of steps warns (below).
            value, _ = checked(
                *self._lr_beyond_steps(
                    coord,
                    beyond(),
                    reached[0],
                    w_end,
                    direction,
                    crit,
                    False,
                    self._lr_edge_limit(idx, direction, nll_hat),
                )
            )
        elif (rejected is None or below_at_root) and self._lr_limit_below(
            idx, crit, direction, nll_hat
        ):
            # The walk lost the profile along the valley to a limit of the
            # family at the edge of this parameter's space, and that limit
            # is inside the region: no value out to the edge is excluded.
            value = float(coord.edge(direction))
        elif status == "steps" and rejected is not None:
            # The walk's root was not kept: open, not searched beyond (the
            # side search would solve the same doubles' crossing again)
            value = float(coord.edge(direction))
            self.__dict__.setdefault("_lr_open", {})[key] = (
                float(coord.from_u(reached[0])),
                reached[1],
            )
        elif (
            status == "steps"
            and far is not None
            and far(float(w))
            and not self._lr_end_below(
                idx, direction, w_end, beyond, crit, key, path.level_at
            )
        ):
            # The walk stopped where a crossing could no longer be shown
            # (``_lr_far_test``), and the deviance at the end of the
            # coordinate is not solved below crit: open, not searched
            # beyond
            value = float(coord.edge(direction))
            self.__dict__.setdefault("_lr_far_stop", {})[key] = (
                self._lr_far_at(idx, coord, path, float(w))
            )
            self.__dict__.setdefault("_lr_open", {})[key] = (
                float(coord.from_u(reached[0])),
                reached[1],
            )
        elif status == "steps" and far is not None and far(float(w)):
            # ... and solved below crit there: the edge, settled, as the
            # side search reads it (``_lr_beyond_steps``)
            value = float(coord.edge(direction))
        elif status == "steps":
            value, settled = checked(
                *self._lr_beyond_steps(
                    coord,
                    beyond(),
                    float(w),
                    w_end,
                    direction,
                    crit,
                    True,
                    self._lr_edge_limit(idx, direction, nll_hat),
                )
            )
            if not settled:
                self.__dict__.setdefault("_lr_open", {})[key] = (
                    float(coord.from_u(reached[0])),
                    reached[1],
                )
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

    def _lr_first_step(
        self, idx: int, coords: list, coord: _LRCoord, theta_hat: float
    ) -> float:
        """The walk's first step on parameter ``idx``, in its search
        coordinate (``_lr_param_side``)."""
        # The first step: the Wald standard error in the search
        # coordinate (``_lr_wald_sd_u``); without one, 1 on an edge
        # coordinate, whose unit is the distance from the edge at which
        # the deviance rises by 1 (``_LRCoord``), else half the
        # estimate's size there (1 for an estimate of 0). An estimate of
        # 0 on its edge took 1 of the parameter's own units, 30 of the
        # edge coordinate's for a restoration factor ``q`` (scale 0.033),
        # and stepped over the profile's first crossing at 0.1406 (#1687)
        sd = self._lr_wald_sd_u(coords, [idx], self.params)
        adjust = self._lr_problem().search_sd()
        if sd is not None and adjust is not None:
            # The family's own scale where its Wald standard error is none
            # (``_wald_sd``): the GeneralizedF's log P at its generalised
            # gamma edge, in the thousands there, sent the walk's first
            # step to the end of the coordinate
            sd = adjust(np.asarray(self.params, dtype=float), [idx], sd)
        step = np.nan if sd is None else float(sd[0])
        if not (np.isfinite(step) and step > 0) and coord.held:
            step = 1.0
        if not (np.isfinite(step) and step > 0):
            se = 0.5 * abs(theta_hat) if theta_hat != 0 else 1.0
            slope = coord.slope(theta_hat)
            step = se / slope if slope != 0 else np.nan
        if not (np.isfinite(step) and step > 0):
            step = 1.0
        return step

    @staticmethod
    def _lr_beyond_steps(
        coord: _LRCoord,
        deviance: Callable[[float], float],
        w: float,
        w_end: float,
        direction: Any,
        crit: float,
        infinite_above: bool,
        d_edge: float | None = None,
    ) -> tuple[float, bool]:
        """A side whose walk is still below ``crit`` at its last point
        ``w`` (``"steps"``): the deviance at the end of the coordinate,
        ``w_end``, decides, an infinite one counting as above ``crit`` as
        in the walk where ``infinite_above`` (else as no evidence, the
        edge: a side that levelled off). At ``crit`` or above there, the
        crossing between ``w`` and the edge, solved in the log of the
        distance out from ``w`` (the bracket can span hundreds of orders
        of magnitude) and checked as the walk checks its roots
        (``_lr_steady``); below it,
        the edge. Otherwise (not solved there, or a crossing in noise) the
        edge too, not settled: the caller marks the side open (a side out
        of steps) or keeps the levelling off (a side that levelled off).
        Where the family knows the deviance at the edge as a limit
        (``d_edge``, ``_lr_edge_limit``), that is the deviance there: the
        likelihood evaluated at the end of the coordinate has lost its
        digits (an offset LogNormal's offset at -2.6e12 read round-off as
        a crossing on the way to the Normal). A last point ``w`` at the end
        itself is the edge, settled: there is no distance left to solve a
        crossing in. Returns the side, as the parameter, and whether it is
        settled."""
        edge = float(coord.edge(direction))

        def at(v: float) -> float:
            return d_edge if d_edge is not None and v == w_end else deviance(v)

        def above(v: float) -> float:
            d = at(v)
            return (_LR_UNREACHABLE if d == np.inf else d) - crit

        d_end = at(w_end)
        if not (d_end >= crit and (infinite_above or np.isfinite(d_end))):
            return edge, bool(d_end < crit or not infinite_above)
        if w == w_end:
            # The walk reached the end itself below crit: the bound is the
            # edge (a crossing, if a known limit there, ``d_edge``, is above
            # crit, lies within the end's last double).
            return edge, True

        def out(t: float) -> float:
            return w + direction * float(np.exp(t))

        far = float(np.log(abs(w_end - w)))
        near = far - 2.0 * _LN_MAX
        while above(out(near)) >= 0:
            # Halfway between two neighbouring doubles is one of them, so
            # the halving ends when it no longer moves: above crit all the
            # way out from ``w``, there is no crossing to solve.
            middle = 0.5 * (near + far)
            if not near < middle < far:
                return edge, False
            near = middle
        try:
            t = brentq(lambda t: above(out(t)), near, far, xtol=1e-12)
        except (ValueError, RuntimeError):
            return edge, False
        root = out(float(t))
        a, b = sorted((w, w_end))
        slope = abs(above(b) - above(a)) / (b - a)
        if not _lr_steady(above, root, 0.0, slope):
            return edge, False
        return coord.from_u(root), True

    def _lr_end_below(
        self,
        idx: int,
        direction: Any,
        w_end: float,
        beyond: Callable[[], Callable[[float], float]],
        crit: float,
        key: tuple,
        mark: float | None = None,
    ) -> bool:
        """Whether the profile deviance at the end of parameter ``idx``'s
        coordinate on side ``direction`` (``w_end``), or the family's
        limit there (``_lr_edge_limit``), is solved below ``crit``: the
        side is then the edge, as ``_lr_beyond_steps`` reads it. Solved
        once a side and ``mark``, where the walk read the profile as level
        (``_LRPath.level_at``; the walk at another level may mark it
        elsewhere, and the end is solved from the estimate or not by it)."""
        kept = self.__dict__.setdefault("_lr_end_deviance", {})
        marked = self.__dict__.setdefault("_lr_end_deviance_at", {})
        # (the side, at these parameters and data, as ``_lr_key`` keys it;
        # solved on a copy of the walk's path, so that the end is not one of
        # the band's start points at the level asked first only)
        side = (idx, float(np.sign(direction)), *key[3:])
        at = (*side, mark)
        if at not in marked:
            known = self._lr_edge_limit(
                idx, direction, self._lr_reference_nll()
            )
            marked[at] = float(beyond()(w_end)) if known is None else known
        # (the latest, for the open side's warning)
        kept[side] = marked[at]
        return bool(np.isfinite(marked[at]) and marked[at] < crit)

    def _lr_param_name(self, j: int) -> str:
        """The name of parameter ``j`` of the searches' vector, for a
        warning."""
        names = getattr(self, "names", None)
        if names is not None and j < len(names):
            return str(names[j])
        pmap = getattr(self, "param_map", None)
        if isinstance(pmap, dict):
            for name, k in pmap.items():
                if k == j:
                    return str(name)
        dist = getattr(self, "dist", None)
        dist_names = getattr(dist, "parameter_names", None)
        if dist_names is not None and j < len(dist_names):
            return str(dist_names[j])
        return f"parameter {j}"

    def _lr_at_rest(self, theta: npt.NDArray, j: int) -> bool:
        """Whether parameter ``j``, at the bottom of the doubles at ``theta``
        (``precision.LOWEST``), is there because its best value is 0: the
        likelihood with it at 0 is a number, and the same but for rounding.
        One on its way to a limit past the doubles (a scale) has none at 0,
        or another."""
        at_zero = onp.array(theta, dtype=float)
        at_zero[j] = 0.0
        try:
            with onp.errstate(all="ignore"):
                here = float(self._lr_neg_ll(onp.asarray(theta, dtype=float)))
                there = float(self._lr_neg_ll(at_zero))
        except (ArithmeticError, ValueError):
            return False
        if not (onp.isfinite(here) and onp.isfinite(there)):
            return False
        return 2.0 * abs(there - here) <= _LR_SAME * max(1.0, abs(here))

    def _lr_far_at(
        self, idx: int, coord: _LRCoord, path: _LRPath, w: float
    ) -> tuple[str, float, str]:
        """The parameter that is far at the walk's point ``w`` on
        parameter ``idx`` (``precision.is_far``), the walked one or a
        nuisance at the path's point nearest it, its value there, and why
        it is far, for the warning."""
        from surpyval._likelihood_ratio import precision

        coords, _ = self._lr_coords()
        held = self._user_fixed_idx()
        free = [j for j in range(len(coords)) if j != idx and j not in held]
        hat = np.asarray(self.params, dtype=float)
        theta = np.array(self.params, dtype=float)
        theta[idx] = coord.from_u(w)
        if path.w:
            k = int(np.argmin(np.abs(np.asarray(path.w) - w)))
            theta[free] = [
                coords[j].from_u(v) for j, v in zip(free, path.u[k])
            ]
        for j in [idx, *free]:
            if precision.is_far(
                [theta[j]],
                [hat[j]],
                lambda _, j=j: self._lr_at_rest(theta, j),  # type: ignore
            ):
                t = float(theta[j])
                if not np.isfinite(t):
                    why = "not a finite double"
                elif t != 0.0 and abs(t) < np.finfo(float).tiny:
                    why = "a denormal, below the smallest normal double"
                elif t != 0.0 and abs(t) < precision.LOWEST:
                    why = "at the smallest normal double"
                else:
                    why = "more than 1e8 times its estimate's scale"
                return self._lr_param_name(j), t, why
        return (
            self._lr_param_name(idx),
            float(theta[idx]),
            "more than 1e8 times its estimate's scale",
        )

    def _lr_far_test(
        self, idx: int, coord: _LRCoord, path: _LRPath
    ) -> Callable[[float], bool] | None:
        """Whether a point ``w`` of the walk on parameter ``idx``
        (``coord``) is far (``precision.is_far``: a parameter there, the
        walked one or a nuisance at the path's point nearest it, more than
        1e8 times its estimate's scale, or at the bottom of the doubles),
        for a model with
        no likelihood at 50 digits; ``None`` for a model with one. Beyond
        such a point a crossing could not be shown, nor checked, so the
        walk stops there and the side search does not look beyond it
        (#1690): a JointFrailty's flat ``alpha`` (2.96 from 20 out to
        1e10) walked 80 steps to 5e16, and the side search then sought a
        crossing out to 1.8e308, where the profile is not solved, at every
        level: 389 s for four bounds, 33 s now."""
        from surpyval._likelihood_ratio import precision

        if self._lr_mp_neg_ll()[0] is not None:
            return None
        coords, _ = self._lr_coords()
        held = self._user_fixed_idx()
        free = [j for j in range(len(coords)) if j != idx and j not in held]
        hat = np.asarray(self.params, dtype=float)

        def far(w: float) -> bool:
            # every parameter: the walked one, and the nuisances at the
            # path's point nearest ``w`` (a WeibullAH's scale pinned at the
            # largest double, 1.8e308, as its shape falls, where the true
            # profile needs e^4627 and more, read a crossing at 0.00129 for
            # a profile level at 16.19)
            theta = np.array(self.params, dtype=float)
            theta[idx] = coord.from_u(w)
            if path.w:
                k = int(np.argmin(np.abs(np.asarray(path.w) - w)))
                theta[free] = [
                    coords[j].from_u(v) for j, v in zip(free, path.u[k])
                ]
            if not precision.is_far(
                theta, hat, lambda j: self._lr_at_rest(theta, j)
            ):
                return False
            # (one with as good as the same likelihood nearer, where the
            # doubles resolve it, is no reason to stop: a promotion-time
            # cure's theta runs off on a level, and its time scale with it)
            if self._lr_problem().nearer() is None:
                return True
            d = 2.0 * (self._lr_neg_ll(theta) - self._lr_reference_nll())
            return not self._lr_same_nearer(theta, idx, d)

        return far

    def _lr_confirm_root(
        self,
        idx: int,
        coord: _LRCoord,
        path: _LRPath,
        w: float,
        crit: float,
    ) -> tuple[str, float, tuple | None]:
        """Whether a walk's crossing ``w`` on parameter ``idx`` stands as
        the profile's: its minimum over the other parameters is solved
        again there from points the walk carried (``path``), at most
        ``_LR_CONFIRM_STARTS`` of them, chosen for their spread over the
        other parameters: the root's own first, then each the farthest
        from those chosen; and from both ends of the range of each other
        parameter that has two (``_lr_other_end_starts``).

        ``("guard", nan, None)`` where the root's own search met the
        likelihood's own guard (``LikelihoodProblem.guard_count``): ended
        where it binds, or found no value with it binding at its start.
        There the likelihood is not computed in double precision, so the
        profile there, and whether the bound crosses it, cannot be
        settled (a JointFrailty's frailty integral whose mode is not
        found, or whose adaptive rule did not resolve it). Else
        ``("branch", d, (u, f))`` from the first start whose search ended
        cleanly (clear of the guard) at a
        deviance ``d`` below ``crit`` (to ``_LR_RESOLVED``): a branch of
        the profile lower than the one the walk followed, at ``u`` (``f``
        its negative log-likelihood). Else ``("kept", nan, None)``. A
        start other than the root's whose search fails or ends where the
        guard binds is passed over: it was solved at another value of the
        parameter, and says nothing of the profile here."""
        nll_hat = self._lr_reference_nll()
        value = coord.from_u(w)
        coords, _ = self._lr_coords()
        held = self._user_fixed_idx()
        free = [j for j in range(len(coords)) if j != idx and j not in held]
        if not path.w:
            # (nothing else free, no path keeps a point: the root is the
            # likelihood there, which says no more where its guard binds)
            if not free and self._lr_minimum_guarded(idx, value, None):
                return "guard", float("nan"), None
            return "kept", float("nan"), None
        # The starts are chosen for their spread over the other parameters
        # (in Wald standard errors): the root's own point first, then each
        # the farthest from those chosen. A branch the walk left is where
        # the nuisances jumped, not where the walked parameter is near the
        # crossing (nearest first, the root's neighbourhood and the higher
        # branch's steps took every start)
        sd = _wald_sd(self, coords, free)
        sd = np.ones(len(free)) if sd is None else np.asarray(sd, float)
        sd = np.where(np.isfinite(sd) & (sd > 0), sd, 1.0)
        carried = [np.asarray(u, dtype=float) for u in path.u]
        with np.errstate(over="ignore", invalid="ignore"):
            spots = np.array([u / sd for u in carried])
        spots = np.where(np.isfinite(spots), spots, 0.0)
        first = int(np.argmin(np.abs(np.asarray(path.w) - w)))
        chosen = [first]
        apart = np.linalg.norm(spots - spots[first], axis=1)
        while len(chosen) < _LR_CONFIRM_STARTS:
            k = int(np.argmax(apart))
            if apart[k] <= _LR_CONFIRM_SPREAD:
                break
            chosen.append(k)
            apart = np.minimum(apart, np.linalg.norm(spots - spots[k], axis=1))
        if path.level_at is not None:
            # Past where the walk read the profile as level its points were
            # solved from its own points alone (``_LRPath.beyond_level``),
            # not from the estimate: the check takes the estimate's
            # nuisances too, the one start the walk left out, which alone
            # reaches a lower branch narrow about them (#1690's review)
            carried.append(
                np.array(
                    [coords[j].to_u(self.params[j]) for j in free], dtype=float
                )
            )
            chosen.append(len(carried) - 1)
        for u in self._lr_other_end_starts(free, [carried[k] for k in chosen]):
            carried.append(u)
            chosen.append(len(carried) - 1)

        def at(u: npt.NDArray) -> npt.NDArray:
            theta = np.array(self.params, dtype=float)
            theta[idx] = value
            theta[free] = [coords[j].from_u(v) for j, v in zip(free, u)]
            return theta

        def guarded(u: npt.NDArray) -> bool:
            # whether the likelihood's own guard binds at ``u``
            met = self.__dict__.get("_lr_guard_met", 0)
            with np.errstate(all="ignore"):
                self._lr_raw_neg_ll(at(u))
            return self.__dict__.get("_lr_guard_met", 0) > met

        # (the first start that decides it ends the check: each is a
        # search of its own, 60 s and more for a JointFrailty)
        for k in chosen:
            x0 = carried[k]
            scratch = _LRPath()
            nll = self._profile_neg_ll(idx, value, path=scratch, only=[x0])
            # Only the root's own search speaks for the guard: where it
            # found no value with the guard binding at its start, or ended
            # where the guard binds (judged where it ended: its trial
            # points may step where the likelihood is not resolved and
            # step back). Another start is a point the walk solved at
            # another value of the parameter: a search from it that fails
            # or ends inside the guard says nothing of the profile here
            # (a valley clear of the guard, with the fit's nuisances taken
            # to the crossing in it, opened a side whose crossing is
            # right), and is passed over.
            if not scratch.w:
                if k == first and guarded(x0):
                    return "guard", float("nan"), None
                continue
            if guarded(scratch.u[-1]):
                if k == first:
                    return "guard", float("nan"), None
                continue
            d = 2.0 * (nll - nll_hat)
            if not (np.isfinite(d) and d < crit - _LR_RESOLVED):
                continue
            # Not a branch: a point below the fit's deviance by more than
            # half the noise, the searches' wall (the walk's own test,
            # ``_lr_walk``: an offset at the first failure, where the
            # likelihood is unbounded, refused at -_LR_NOISE). That is the
            # wall's, which a crossing before it comes first of: a Gamma
            # offset model's 80% lower bound on beta, 0.1951, read the
            # corner at gamma = x(1), D = -1e-6, as a lower branch, and
            # ran to the edge. A branch at the fit's level or just above it
            # is one (a second maximum, the profile 0 there)
            if d < -0.5 * _LR_NOISE:
                continue
            return "branch", float(d), (scratch.u[-1], scratch.f[-1])
        return "kept", float("nan"), None

    def _lr_other_end_starts(
        self, free: list[int], chosen: list[npt.NDArray]
    ) -> list[npt.NDArray]:
        """The first of the points ``chosen`` with one of the parameters
        ``free`` near an end of its range, for each that has two ends and
        where no other of ``chosen`` has it near there.

        The best value of a share or a repair effect can jump from one end to
        the other along a profile, and a walk from the estimate stays at its
        own: a repair regression's 95% lower bound on ``alpha`` was 8.43 with
        the effect at 1, where it is 6.26 with the effect at 0 (#2498)."""
        coords, _ = self._lr_coords()
        out = []
        for k, j in enumerate(free):
            coord = coords[j]
            if coord.kind != "logit":
                continue
            for end in (-_LR_SHARE_END, _LR_SHARE_END):
                end = float(np.clip(end, *coord.ends))
                way = np.sign(end)
                if any(way * (u[k] - end) > -1.0 for u in chosen):
                    continue
                u = np.array(chosen[0], dtype=float)
                u[k] = end
                out.append(u)
        return out

    def _lr_mp_neg_ll(self) -> tuple[Any, bool]:
        """The model's likelihood at 50 digits for the check of a far root
        (``LikelihoodProblem.mp_neg_ll``), or ``None``, and whether it is
        ``None`` only because mpmath, which the check needs, is not
        installed (the optional ``surpyval[precision]``; the maintainer,
        12 Dec 2026): a far root is then treated as for a model with no
        likelihood at 50 digits, and the side's warning says to install
        it."""
        from surpyval._likelihood_ratio import precision

        neg_ll = self._lr_problem().mp_neg_ll()
        if neg_ll is None:
            return None, False
        if not precision.available():
            return None, True
        return neg_ll, False

    def _lr_check_root(
        self,
        idx: int,
        coord: _LRCoord,
        path: _LRPath,
        w: float,
        crit: float,
        last: float,
        key: tuple,
    ) -> tuple[str, float]:
        """A walk's root ``w`` on parameter ``idx`` (``coord``), checked at
        50 digits where it is far (``precision.check_root``): ``("root",
        w)`` where it stands, else ``("steps", last)``, ``last`` the
        farthest point the walk solved below ``crit``, with the root and
        its deviance at 50 digits (``nan`` for a model with no likelihood
        at 50 digits, whose far root is not kept) for the side's warning
        (``_lr_rejected``)."""
        from surpyval._likelihood_ratio import precision

        # Confirmed first, from every point the walk carried
        # (``_lr_confirm_root``): a lower branch there, or a check that met
        # the likelihood's guard, is no crossing
        outcome, d_low, low = self._lr_confirm_root(idx, coord, path, w, crit)
        if outcome != "kept":
            self.__dict__.setdefault("_lr_rejected", {})[key] = (
                float(coord.from_u(w)),
                d_low,
                False,
            )
            self.__dict__.setdefault("_lr_rejected_why", {})[key] = outcome
            if outcome == "branch":
                self.__dict__.setdefault("_lr_branch", {})[key] = low
                return "branch", w
            return "steps", float(last)
        neg_ll, _ = self._lr_mp_neg_ll()
        coords, _ = self._lr_coords()
        held = self._user_fixed_idx()
        free = [j for j in range(len(coords)) if j != idx and j not in held]
        # The profile's nuisance point at the root: the path's point there
        # (the walk's last solve); with no other free parameter, none
        theta = np.array(self.params, dtype=float)
        theta[idx] = coord.from_u(w)
        if path.w and free:
            k = int(np.argmin(np.abs(np.asarray(path.w) - w)))
            theta[free] = [
                coords[j].from_u(v) for j, v in zip(free, path.u[k])
            ]
        if self._lr_same_nearer(theta, idx, crit):
            return "root", w
        kept, d50 = precision.check_root(
            neg_ll,
            theta,
            np.asarray(self.params, dtype=float),
            free,
            coords,
            crit,
            _LR_RESOLVED,
            lambda j: self._lr_at_rest(theta, j),
        )
        if kept:
            return "root", w
        self.__dict__.setdefault("_lr_rejected", {})[key] = (
            float(theta[idx]),
            d50,
            neg_ll is not None,
        )
        return "steps", float(last)

    def _lr_same_nearer(
        self, theta: npt.NDArray, idx: int, crit: float
    ) -> bool:
        """Whether a far root at ``theta`` on parameter ``idx`` has the
        critical deviance ``crit`` at a point that is not far too, with the
        same value of ``idx``: one that the family knows to have as good as
        the same likelihood (``family._lr_nearer``), on a level that the walk
        went along. The doubles resolve it there."""
        from surpyval._likelihood_ratio import precision

        nearer = self._lr_problem().nearer()
        hat = np.asarray(self.params, dtype=float)
        if nearer is None or not precision.is_far(theta, hat):
            return False
        near = nearer(self, theta, idx)
        if near is None or near[idx] != theta[idx]:
            return False
        if precision.is_far(near, hat):
            return False
        d = 2.0 * (self._lr_neg_ll(near) - self._lr_reference_nll())
        return bool(np.isfinite(d) and abs(d - crit) <= _LR_RESOLVED)

    def _lr_edge_limit(
        self, idx: int, direction: Any, nll_hat: float
    ) -> float | None:
        """The profile deviance from ``nll_hat`` at the edge that side
        ``direction`` of parameter ``idx``'s interval runs to, where the
        family knows it as a limit (``_lr_family_limits``); ``None``
        otherwise."""
        nll = self._lr_family_limits().get((idx, float(np.sign(direction))))
        return None if nll is None else float(2.0 * (nll - nll_hat))

    def _lr_side_limit(
        self, idx: int, direction: Any, nll_hat: float
    ) -> float | None:
        """The deviance from ``nll_hat`` of the limit of the family that
        side ``direction`` of parameter ``idx``'s interval runs to, known
        as a likelihood (``_lr_family_limits``) or fitted to the data
        (``_lr_limit_fits``, the side its path or one of its sides);
        the least where there are several, ``None`` where there is none.
        The walk stops at the edge where it reaches it (``_lr_walk``)."""
        side = (idx, float(np.sign(direction)))
        found = []
        d = self._lr_edge_limit(idx, direction, nll_hat)
        if d is not None:
            found.append(d)
        for fit in self._lr_limit_fits():
            if side == fit.path or side in fit.sides:
                theirs = fit.model._lr_searches()._lr_reference_nll()
                found.append(float(2.0 * (theirs - nll_hat)))
        found = [d for d in found if onp.isfinite(d)]
        return min(found) if found else None

    def _lr_limit_below(
        self, idx: int, crit: float, direction: Any, nll_hat: float
    ) -> bool:
        """Whether the limit of the family that side ``direction`` of
        parameter ``idx``'s interval runs to (``_lr_side_limit``) has a
        deviance from ``nll_hat`` below ``crit``: where the walk did not
        cross, the family's members near it are inside the region, and
        the side is the edge."""
        d = self._lr_side_limit(idx, direction, nll_hat)
        return d is not None and bool(d < crit)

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

    @reports
    def _summary_cb_lr(
        self,
        fns: list,
        alpha_ci: float,
        bound: str,
        what: str,
        scale: tuple | None = None,
        limit_fns: Callable[[Any], list] | None = None,
    ) -> npt.NDArray:
        """Likelihood-ratio bounds on the functions ``fns`` of the core
        parameters (a quantile, the mean): the extreme of each over the
        parameters' likelihood region, searched as ``_cb_lr`` searches for
        a function of time, on the scale of ``_summary_scale`` (or the
        ``scale`` given, in its form: the log for the mean residual
        life). ``limit_fns(model)`` gives the same functions of a limit
        of the family (``_lr_widen``), a plain :class:`Parametric`
        model."""
        self._ensure_surv_data()
        extended = self._lr_extended()
        if extended is not None:
            return extended._summary_cb_lr(
                fns, alpha_ci, bound, what, scale, limit_fns
            )
        asked, asked_alpha = bound, alpha_ci
        alpha_ci, bound = signed_side(alpha_ci, bound)
        crit = critical_value(alpha_ci, bound)
        unsettled: list[tuple[int, float]] = []
        found = self._summary_cb_lr_at(
            fns, crit, bound, what, scale, unsettled
        )
        out = found
        limit_unsettled: list[tuple[int, float]] = []
        if limit_fns is not None:
            out = self._lr_widen(
                found,
                crit,
                bound,
                lambda searches, c, u: searches._summary_cb_lr_at(
                    limit_fns(searches.model), c, bound, what, scale, u
                ),
                limit_unsettled,
            )
        at = self._lr_still_unsettled(found, out, bound, unsettled)
        at = sorted(set(at) | {i for i, _ in limit_unsettled})
        if at:
            warn_unsettled(
                f"on {what} for {len(at)} of {len(fns)} value(s)",
                asked_alpha,
                asked,
                self._lr_instead(),
            )
        return out

    def _summary_cb_lr_at(
        self,
        fns: list,
        crit: float,
        bound: str,
        what: str,
        scale: tuple | None = None,
        unsettled: list[tuple[int, float]] | None = None,
    ) -> npt.NDArray:
        """``_summary_cb_lr`` at the critical value ``crit``, on the side
        ``bound`` (``signed_side``'s), without the family's limits; the
        ``(position, side)`` pairs whose search did not converge are added
        to ``unsettled``, as ``_cb_lr_at`` adds them."""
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
                crit,
                bound,
                unsettled,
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
        with np.errstate(all="ignore"):
            for i, f in enumerate(fns):

                def psi(theta: npt.NDArray, f: Callable = f) -> float:
                    return to_psi(f(theta))

                sides: set[float] = set()
                lo, hi = self._lr_function_sides(
                    psi, free, crit, (want_lower, want_upper), ends, sides
                )
                if (want_lower and np.isnan(lo)) or (
                    want_upper and np.isnan(hi)
                ):
                    failed.append(i)
                if unsettled is not None:
                    unsettled += [(i, s) for s in sorted(sides)]
                lower[i], upper[i] = to_value(lo), to_value(hi)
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

    def _lr_instead(self) -> str | None:
        """What a warning of these searches says to use: the model's own
        (``_lr_instead``), where the searches are a model's
        (``ParametricSearches``, ``ExtendedLikelihoodRatio``) and it says;
        else ``None``, and the warning says what a caller gave or names
        no method (``check.instead_text``)."""
        model = self.__dict__.get("model")
        instead = getattr(model, "_lr_instead", None)
        try:
            return instead() if callable(instead) else None
        except Exception:
            return None

    def _lr_said_times(self, t: npt.NDArray) -> list[float]:
        """The times ``t`` as a warning names them: these, where the
        searches have no other unit than the one who asked."""
        return [float(v) for v in t]

    @staticmethod
    def _lr_still_unsettled(
        found: Any,
        widened: Any,
        bound: str,
        unsettled: list[tuple[int, float]],
    ) -> list[int]:
        """The positions among the ``(position, side)`` pairs
        ``unsettled`` whose side is still the members' search's after
        ``_lr_widen`` (``widened`` equal to ``found`` there): a side the
        family's limit replaced is the limit's exact bound, and is not
        warned of (#1573)."""
        cols = {"two-sided": (-1.0, 1.0), "lower": (-1.0,)}.get(bound, (1.0,))
        a = onp.asarray(found, dtype=float).reshape(-1, len(cols))
        b = onp.asarray(widened, dtype=float).reshape(-1, len(cols))
        out = set()
        for i, side in unsettled:
            if side not in cols:
                continue
            k = cols.index(side)
            if a[i, k] == b[i, k] or (
                onp.isnan(a[i, k]) and onp.isnan(b[i, k])
            ):
                out.add(i)
        return sorted(out)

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

    @reports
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
        level; each time's searches start from that region alone, never
        from another time's bound, so a bound does not depend on what was
        asked before it; and the searches run in the coordinates scaled
        by the Wald standard errors (``_wald_sd``), the check beyond each
        answer starting beside it.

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
        asked, asked_alpha = bound, alpha_ci
        alpha_ci, bound = signed_side(alpha_ci, bound)
        check_option("on", on, CB_ON)

        crit = critical_value(alpha_ci, bound)
        unsettled: list[tuple[int, float]] = []
        found = self._cb_lr_at(t, on, crit, bound, unsettled)
        limit_unsettled: list[tuple[int, float]] = []
        band = self._lr_widen(
            found,
            crit,
            bound,
            lambda searches, c, u: searches._cb_lr_at(t, on, c, bound, u),
            limit_unsettled,
        )
        at = self._lr_still_unsettled(found, band, bound, unsettled)
        at = sorted(set(at) | {i for i, _ in limit_unsettled})
        if at:
            t = np.atleast_1d(t).astype(float)
            warn_unsettled(
                f"at t = {sorted(set(self._lr_said_times(t[at])))}",
                asked_alpha,
                asked,
                self._lr_instead(),
            )
        return band

    def _cb_lr_at(
        self,
        t: Any,
        on: str,
        crit: float,
        bound: str,
        unsettled: list[tuple[int, float]] | None = None,
    ) -> Any:
        """``_cb_lr`` at the critical value ``crit``, on the side ``bound``
        (``signed_side``'s), without the family's limits. The ``(position,
        side)`` pairs of the band whose search did not converge are added
        to ``unsettled`` (``side`` -1 the band's lower, 1 its upper), for
        ``_cb_lr`` to warn of once the limits are taken."""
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
                t, self._cb_lr_on_func(on), free[0], crit, bound, unsettled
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

            at_many = self._lr_functions_many(
                ("sf", "ff"), lambda s, f: np.log(s) - np.log(f)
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

            at_many = (
                None
                if discrete
                else self._lr_functions_many(
                    ("hf" if on == "hf" else "df",), np.log
                )
            )
            if discrete:
                ends = (_LN_TINY, -_LN_TINY)
                value = expit
            else:
                ends = (_LN_TINY, _LN_MAX)
                value = np.exp
        psi_of.many = at_many  # type: ignore[attr-defined]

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
        # (a falling function's sides are the survival band's swapped)
        sign = -1.0 if falling else 1.0
        if unsettled is not None:
            unsettled += [(i, sign * s) for i, s in unsettled_at]
        if failed:
            at = sorted(set(self._lr_said_times(t[failed])))
            warnings.warn(
                f"{NOT_FOUND}t = {at} (the constrained optimiser "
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
        unsettled_at: list[tuple[int, float]],
        free: list[int],
        crit: float,
    ) -> tuple[npt.NDArray, npt.NDArray, list[int], list[tuple[int, float]]]:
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
        unsettled_at = [(i, s) for i, s in unsettled_at if not redo[i]]
        # (the Hf band's lower side is the survival band's upper)
        unsettled_at += [(int(idx[j]), -s) for j, s in unsettled_H]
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
    ) -> tuple[npt.NDArray, npt.NDArray, list[int], list[tuple[int, float]]]:
        """The likelihood-ratio bounds on ``psi_of(query, theta)`` at
        each of ``queries`` (a band's times; a regression model's pairs of
        time and covariates), searched in ``order``: ``(lower, upper)``,
        each carried from the psi scale by ``value``, and the positions
        of the queries where a side asked for (``want``) was not found,
        and the ``(position, side)`` pairs (``side`` -1 the lower, 1 the
        upper) where a side's search did not converge (for the caller's
        warnings).

        A bound is solved once per function (``kind``), query (by
        ``key_of``), level and side, and kept: the sf, ff and Hf bands
        are one band, and a one-sided bound at alpha is an end of the
        two-sided one at 2 alpha. Each side's search starts from the
        level's region alone (``_lr_region``), never from another query's
        bound, so a bound is the same whatever was asked before it, in
        this call or an earlier one."""
        want_lower, want_upper = want
        cache = self.__dict__.setdefault("_lr_bands", {})
        # The keys of the bounds whose search did not converge
        unsure = self.__dict__.setdefault("_lr_unsettled", set())
        n = len(queries)
        lower = np.full(n, np.nan)
        upper = np.full(n, np.nan)
        failed: list[int] = []
        unsettled_at: list[tuple[int, float]] = []
        with np.errstate(all="ignore"):
            for i in order:
                q = queries[i]
                key_lo = (kind, *key_of(q), *self._lr_key(-1, crit, -1))
                key_hi = (kind, *key_of(q), *self._lr_key(-1, crit, 1))
                need_lo = want_lower and key_lo not in cache
                need_hi = want_upper and key_hi not in cache
                if need_lo or need_hi:

                    def psi(theta: npt.NDArray) -> float:
                        return psi_of(q, theta)

                    many = getattr(psi_of, "many", None)
                    if many is not None:
                        psi.many = functools.partial(many, q)  # type: ignore
                    self._cb_lr_time(
                        psi,
                        free,
                        crit,
                        ends,
                        (key_lo, key_hi),
                        (need_lo, need_hi),
                    )
                lo = cache[key_lo] if want_lower else np.nan
                hi = cache[key_hi] if want_upper else np.nan
                if (want_lower and np.isnan(lo)) or (
                    want_upper and np.isnan(hi)
                ):
                    failed.append(int(i))
                if want_lower and key_lo in unsure:
                    unsettled_at.append((int(i), -1.0))
                if want_upper and key_hi in unsure:
                    unsettled_at.append((int(i), 1.0))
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
    ) -> None:
        """The sides ``needs`` (lower, upper) of one time of ``_cb_lr``'s
        band, kept under ``keys`` in the model's band cache, and in
        ``_lr_unsettled`` where the search did not converge."""
        cache = self.__dict__.setdefault("_lr_bands", {})
        unsure = self.__dict__.setdefault("_lr_unsettled", set())
        sides: set[float] = set()
        found = self._lr_function_sides(psi, free, crit, needs, ends, sides)
        for key, need, value, side in zip(keys, needs, found, (-1.0, 1.0)):
            if need:
                cache[key] = value
                if side in sides:
                    unsure.add(key)

    def _lr_own_side(
        self, idx: int, crit: float, direction: Any
    ) -> float | None:
        """The end of the interval on parameter ``idx`` that the family has
        by its own way (``own_way``), kept; ``None`` where it is the
        walk's."""
        kept = self.__dict__.setdefault("_lr_own_sides", {})
        key = self._lr_key(idx, crit, direction)
        if key not in kept:
            held = self._user_fixed_idx()
            free = [j for j in range(len(self.params)) if j not in held]
            way = float(np.sign(direction))
            found = own_end(self, free.index(idx), free, crit, way)
            # (as the parameter is, and not from its coordinate and back)
            kept[key] = None if found is None else float(found.theta[idx])
        return kept[key]

    def _lr_function_sides(
        self,
        psi: Callable[[npt.NDArray], float],
        free: list[int],
        crit: float,
        needs: tuple[bool, bool],
        ends: tuple[float, float],
        unsettled: set[float],
    ) -> tuple[float, float]:
        """The sides ``needs`` (lower, upper) of the bounds on ``psi`` at
        ``crit``: those that the family has by its own way (``own_way``), and
        the others over the region (``_cb_lr_psi_bounds``), with those whose
        search did not converge in ``unsettled``."""
        out, left = [np.nan, np.nan], list(needs)
        for i, way in enumerate((-1.0, 1.0)):
            own = own_end(self, psi, free, crit, way) if needs[i] else None
            if own is not None and ends[0] < own.value < ends[1]:
                out[i], left[i] = float(own.value), False
        if any(left):
            found = self._cb_lr_psi_bounds(
                psi,
                free,
                crit,
                left[0],
                left[1],
                ends,
                *self._lr_region(free, crit),
                unsettled=unsettled,
            )
            out = [f if w else v for f, w, v in zip(found, left, out)]
        return out[0], out[1]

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
                    reached = self._lr_key(j, crit, d) in self.__dict__.get(
                        "_lr_on_limit", {}
                    )
                    # (not along a side whose walk reached its limit: the
                    # limit is a candidate of its own, ``_lr_widen``; walked
                    # on, a band's search went from those points on to an
                    # offset of -e^42, where the times lose their digits,
                    # and read an offset LogNormal's sf(18) as 0.5 against
                    # the Normal's 0.7745)
                    if not np.isfinite(edge) and not reached:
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
        if self._lr_wald_cov() is None:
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
        cov_u = self._lr_wald_cov_u(coords, free, theta_hat)
        if cov_u is None:
            return None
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
        try:
            r = brentq(
                lambda r: excess(u_hat + r * d),
                r_lo,
                r_hi,
                xtol=1e-12 * r_hi,
                rtol=1e-12,
            )
        except ValueError:
            # (nan on the way: brentq refuses it)
            return None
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
        out = search.run(want_lower, want_upper, seeds, trace)
        if unsettled is not None:
            unsettled.update(search.unsettled_sides)
        return out

    def _cb_lr_one_param(
        self,
        t: Any,
        g: Any,
        j: int,
        crit: float,
        bound: str,
        unsettled: list[tuple[int, float]] | None = None,
    ) -> Any:
        """The likelihood-ratio band of a model with one free parameter.

        Its likelihood region is an interval, the profile bound on the
        parameter, so the band at each time is the extreme of ``g`` over
        that interval: at an end, or at an interior stationary point of
        ``g`` (a density at ``x`` peaks in the scale). A constrained
        search from a warm start found one end or the other, not always
        the more extreme: a Geometric df(5) lower bound of 0.0740 in a
        sweep but 0.0652 queried alone (#421). ``None`` (the general
        search is used instead) where the interval cannot be found. The
        ends of the interval are checked as a parameter's bound is
        (``check.parameter_side_confirmed``); a side of the band taken at
        an end that is not confirmed is added to ``unsettled`` as
        ``(position, side)``.
        """
        # (a one-sided bound at alpha is an end of the two-sided region at
        # 2 alpha, at the same critical value; at a level of 0 or 1 there
        # is no interval)
        if not 0 < crit < np.inf:
            return None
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
        taken: list[tuple[int, float, int]] = []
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
                # (the end of the interval each side was taken at, if any)
                for side, value in ((-1.0, lower[i]), (1.0, upper[i])):
                    for end in (0, 1):
                        if value == values[end]:
                            taken.append((i, side, end))
        if unsettled is not None and taken:
            asked = {"lower": (-1.0,), "upper": (1.0,)}.get(bound, (-1.0, 1.0))
            checked = self.__dict__.setdefault("_lr_param_checked", {})
            confirmed = []
            for end, (value, d) in enumerate(
                ((ends[0], -1.0), (ends[1], 1.0))
            ):
                key = self._lr_key(j, crit, d)
                if key not in checked:
                    checked[key] = parameter_side_reason(
                        self, j, crit, d, float(value)
                    )
                confirmed.append(checked[key] is None)
                if checked[key] is not None and any(
                    side in asked and at == end for _, side, at in taken
                ):
                    note(checked[key])
            unsettled += sorted(
                {
                    (i, side)
                    for i, side, end in taken
                    if side in asked and not confirmed[end]
                }
            )
        if bound == "two-sided":
            return np.column_stack([lower, upper])
        return lower if bound == "lower" else upper


class _LRSideSearch:
    """The state of one side's likelihood-ratio search
    (``LikelihoodRatioSearches._lr_param_side``): its path, the farthest
    point walked below ``crit`` (``reached``, for an open side's
    warning), the profile deviance its walks read (``deviance``), the
    check of a crossing found beyond the walk (``checked``) and the
    deviance continued there (``beyond``)."""

    def __init__(
        self,
        searches: Any,
        idx: int,
        coord: _LRCoord,
        crit: float,
        direction: Any,
        key: tuple,
        nll_hat: float,
        w_hat: float,
    ) -> None:
        self.s, self.idx, self.coord = searches, idx, coord
        self.crit, self.direction, self.key = crit, direction, key
        self.nll_hat = nll_hat
        self.path = _LRPath()
        # The profile points solved by this side's walks at every level.
        # A walk's steps do not depend on the level, so the walks at two
        # levels solve the same points, in the same order from the same
        # path, until the lower one brackets its crossing: those are
        # taken from here, as they were solved. (A point is kept under
        # the path it was solved from, so one solved from another is
        # solved again: the bounds are those of each level alone, to the
        # bit.)
        self.solved = searches.__dict__.setdefault("_lr_profiles", {})
        self.side = (idx, *key[2:])
        # The farthest point walked with the deviance below crit, and
        # that deviance (for an open side's warning)
        self.reached = [w_hat, 0.0]
        self.beyond_paths: list[_LRPath] = []

    def deviance(self, w: float) -> float:
        s, path, idx, coord = self.s, self.path, self.idx, self.coord
        nll_hat, crit, reached = self.nll_hat, self.crit, self.reached
        # (keyed by whether the point is solved from the estimate too:
        # where the walk reads the profile as level depends on crit,
        # and a point solved without it at one level is not the same
        # point at another)
        at = (
            self.side,
            float(w),
            tuple(path.w),
            path.level_at,
            path.beyond_level(w),
        )
        if at in self.solved:
            nll, kept, low = self.solved[at]
            if kept is not None:
                path.add(*kept)
        else:
            n_path = len(path.w)
            path.guarded_low = None
            nll = s._profile_neg_ll(idx, coord.from_u(w), path=path)
            kept = None
            if len(path.w) > n_path:
                kept = (path.w[-1], path.u[-1], path.f[-1])
            low = path.guarded_low
            self.solved[at] = (nll, kept, low)
        if s._lr_minimum_guarded(
            idx, coord.from_u(w), None if kept is None else kept[1]
        ):
            # A minimum where the likelihood's own guard binds decides
            # nothing: not a crossing, not the side's edge (a profile
            # read above the fitted maximum), and not a point below
            # crit to go on from. Unsolved, as a deviance that is not
            # finite (a JointFrailty's integral not resolved off its
            # valley read the deviance -13553).
            return np.nan
        if low is not None and 2.0 * (low - nll_hat) < crit:
            # A guarded minimum below the one taken, and below crit:
            # the point is not settled (#1690's review: an unguarded
            # higher minimum read as the profile gave a crossing where
            # the profile may be below crit)
            return np.nan
        d = 2.0 * (nll - nll_hat)
        if d < crit and self.direction * (w - reached[0]) >= 0:
            reached[:] = [float(w), float(d)]
        return d

    def past_a_false_crossing(self, status: str, w: float) -> tuple | None:
        """Where the walk stopped (``"steps"``, at ``w``) short of a point
        that it solved below crit: the crossing between the two did not
        stand, as the profile a hair past it is lower (``_lr_steady``). A
        search can only overstate the profile, so the side does not end
        there: the lower point is given to the walk to go on from, as a
        lower branch is (``_lr_confirm_root``). Returns what the side goes
        back to where the walk finds no crossing from there that ``stands``
        (``as_given_up``), or ``None`` for any other walk. (A LogLogistic's
        ``beta`` on data that run off to a limit: on a processor without
        AVX-512 the other parameter stayed where the estimate had it, 5e7,
        on a level part, up to a crossing at 2.3132. A hair past it the
        deviance was 3.67 for 3.84, and the side was left open. It ends at
        2.3597.)"""
        path, reached = self.path, self.reached
        if status != "steps" or not self.direction * (reached[0] - w) > 0:
            return None
        if reached[0] not in path.w:
            return None
        k = path.w.index(reached[0])
        low = (path.u[k], path.f[k])
        self.s.__dict__.setdefault("_lr_branch", {})[self.key] = low
        return w, list(reached), list(path.w), list(path.u), list(path.f)

    def stands(self, w: float) -> bool:
        """Whether the check after the search (``parameter_side_reason``)
        confirms the crossing ``w`` of a walk gone on past a false one. The
        walk left the level part of the likelihood once, and can be on
        another: a LogNormal's ``sigma`` ended at 1.368, where it goes on to
        1.0. An open side, which says so, is better than one that is short."""
        s, key = self.s, self.key
        s._lr_keep_points(
            self.idx, key, self.coord, self.path, self.crit, self.nll_hat
        )
        why = parameter_side_reason(
            s,
            self.idx,
            self.crit,
            float(np.sign(self.direction)),
            float(self.coord.from_u(w)),
        )
        s.__dict__["_lr_points"].pop(key)
        return why is None

    def as_given_up(self, given_up: tuple) -> tuple[str, float]:
        """The side as it was before ``past_a_false_crossing``."""
        w, self.reached[:], *points = given_up
        self.path.w, self.path.u, self.path.f = points
        for kept in ("_lr_branch", "_lr_rejected", "_lr_rejected_why"):
            self.s.__dict__.get(kept, {}).pop(self.key, None)
        return "steps", w

    def checked(self, value: float, settled: bool) -> tuple[float, bool]:
        # A crossing the side search found beyond the walk's points is
        # checked as the walk's own roots are (``_lr_check_root``): one
        # not kept leaves the side open
        s, coord, key, reached = self.s, self.coord, self.key, self.reached
        edge = float(coord.edge(self.direction))
        if not (settled and np.isfinite(value) and value != edge):
            return value, settled
        status_w, _ = s._lr_check_root(
            self.idx,
            coord,
            self.beyond_paths[-1],
            float(coord.to_u(value)),
            self.crit,
            reached[0],
            key,
        )
        if status_w == "root":
            return value, settled
        # (a lower branch past the walk is not walked: no crossing)
        if s.__dict__.get("_lr_branch", {}).pop(key, None):
            s.__dict__["_lr_rejected_why"][key] = "branch past"
        # not kept: open, with the rejected root's warning
        s.__dict__.setdefault("_lr_open", {})[key] = (
            float(coord.from_u(reached[0])),
            reached[1],
        )
        return edge, False

    def beyond(self) -> Callable[[float], float]:
        # The profile deviance beyond the walk's last step, continued
        # from the points the walk solved on a copy of its path (whose
        # own points seed the band's searches): from the estimate alone
        # the minimiser loses the valley out there and the deviance
        # jumps (a WeibullAH's shape at 1e-10, 4.4 below crit to above
        # it at 0.00165).
        path = self.path
        far = _LRPath()
        far.w, far.u, far.f = list(path.w), list(path.u), list(path.f)
        far.level_at, far.level_side = path.level_at, path.level_side
        # (its points, for the check of a crossing found on it)
        self.beyond_paths.append(far)
        return lambda w: self._continued(far, w)

    def _continued(self, far: _LRPath, w: float) -> float:
        s, idx, coord, nll_hat = self.s, self.idx, self.coord, self.nll_hat
        n_far = len(far.w)
        far.guarded_low = None
        nll = s._profile_neg_ll(idx, coord.from_u(w), path=far)
        # (a guarded minimum decides nothing, as in the walk; with
        # nothing else free, no path keeps the point: checked there)
        grown = len(far.w) > n_far
        if s._lr_minimum_guarded(
            idx, coord.from_u(w), far.u[-1] if grown else None
        ):
            return np.nan
        if s._lr_guarded_lower(far, nll, nll_hat, self.crit):
            return np.nan
        return 2.0 * (nll - nll_hat)
