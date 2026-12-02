"""The likelihood-ratio bounds of a fitted parametric model.

``LikelihoodRatioMixin`` holds them for
:class:`~surpyval.univariate.parametric.parametric.Parametric`, which
inherits it: the profile likelihood and the parameters' intervals
(``param_cb(method="lr")``), and the bands and summary bounds of the
functions (``cb``, ``quantile_cb`` and ``mean_cb`` with ``method="lr"``).
The searches move each parameter in an unbounded coordinate
(``_LRCoord``), continue along the solved points (``_LRPath``) and walk
out to the critical value (``_lr_walk``); see #421, #519, #535 and #587.
That machinery is the engine's (``surpyval._likelihood_ratio.search``),
which every family's searches share; the mixin gives it the likelihood
and words its answers.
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

from surpyval._likelihood_ratio.search import (
    _LN_MAX,
    _LN_TINY,
    _LR_MEMO_SIZE,
    _LR_NOISE,
    _LR_RESOLVED,
    LikelihoodProblem,
    _lr_follow_valley,
    _lr_walk,
    _LRCoord,
    _LRPath,
    _PsiBoundSearch,
    _scaled_bounds,
    _wald_sd,
    central_gradient,
    lr_gradient_in,
    warn_unsettled,
)
from surpyval.utils.validation import BOUNDS, CB_ON, check_option
from surpyval.utils.warnings import caller_stacklevel, ignoring_warnings

if TYPE_CHECKING:
    from surpyval.utils.surpyval_data import SurpyvalData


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


class ParametricProblem(LikelihoodProblem):
    """The likelihood a plain :class:`Parametric` model's searches move
    over (``LikelihoodProblem``): the distribution's, on the model's data,
    at its offset, zero inflation, limited failure proportion and hazard
    ratio, read from ``model`` as they are when asked. Where the data and
    the distribution allow it, the searches evaluate it lean, without the
    distribution's guards (``lean_data``).

    ``LikelihoodRatioMixin._lr_problem`` keeps one per model; its hooks
    (``_lr_full_neg_ll``, ``_lr_lean_data`` and the rest) ask it. An offset,
    limited-failure, zero-inflated or hazard-ratio model's searches are
    ``ExtendedLikelihoodRatio``'s, which answer those hooks themselves.
    """

    def __init__(self, model: Any) -> None:
        self.model = model
        # The lean data and the data they are of (``lean_data``)
        self._lean: tuple | None = None

    @property
    def family(self) -> Any:
        return self.model.dist

    def lean_neg_ll(self, lean: tuple, theta: npt.NDArray) -> float:
        return _lean_neg_ll(self.model.dist, lean, theta)

    def full_neg_ll(self, theta: npt.NDArray) -> float:
        """The negative log-likelihood at ``theta`` where there is no lean
        one (``_lr_lean_data``): the distribution's own. (A regression
        model's searches supply theirs, ``RegressionLikelihoodRatio``.)"""
        m = self.model
        return float(
            m.dist._neg_ll_func(
                m.surv_data,
                *theta,
                m.gamma,
                m.f0,
                m.lfp_p,
                hr=getattr(m, "hr", 1.0),
            )
        )

    def lean_ll_gradient(self, theta: npt.NDArray) -> npt.NDArray:
        """The gradient of the log-likelihood at core parameters
        ``theta``, autograd's through the lean likelihood
        (``_lean_ll_gradient``), for the searches of a band
        (``_PsiBoundSearch.dev_grad_u``); only where there is a lean
        likelihood (``_lr_lean_data``)."""
        m = self.model
        return np.asarray(
            _lean_ll_gradient(m.dist, self.lean_data(), theta),
            dtype=float,
        )

    def declared_bounds(self) -> list[tuple[Any, Any]]:
        """The declared ``(lower, upper)`` of each parameter the searches
        move (``None`` for no bound): the distribution's."""
        m = self.model
        return list(m.dist.bounds)

    def plain(self) -> bool:
        """Whether the likelihood-ratio searches may evaluate the
        distribution's formulas without their guards where the data or
        query are inside its support and not missing (see
        ``_lr_lean_data``): a continuous distribution of
        ``ParametricFitter``'s, with a support that does not depend on its
        parameters, and no offset, zero inflation or limited failure
        population."""
        m = self.model
        from .parametric_fitter import ParametricFitter

        dist = m.dist
        if not isinstance(dist, ParametricFitter) or dist.discrete:
            return False
        if getattr(m, "hr", 1.0) != 1:
            # The lean terms are the likelihood's without a hazard ratio
            return False
        lo, hi = (float(v) for v in dist.support)
        return (
            not (np.isnan(lo) or np.isnan(hi))
            and m.gamma == 0
            and m.f0 == 0
            and m.lfp_p == 1
        )

    def function(self, name: str) -> Callable[..., Any]:
        """The distribution's function ``name`` as the likelihood-ratio
        band evaluates it, ``f(x, *theta)``: without its guards where
        every ``x`` is inside the support (which they leave unchanged
        there; see ``_lr_lean_data``), and as it is otherwise."""
        m = self.model
        full = getattr(m.dist, name)
        if not self.plain():
            return full
        dist = m.dist
        raw = _unguarded(dist, name)
        lo, hi = (float(v) for v in dist.support)

        def f(x: npt.NDArray, *theta: Any) -> Any:
            # (False for a missing x, which takes the full path.)
            if (x >= lo).all() and (x <= hi).all():
                return raw(dist, x, *theta)
            return full(x, *theta)

        return f

    def lean_data(self) -> tuple | None:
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
        m = self.model
        data = m.surv_data
        kept = self._lean
        if kept is not None and kept[0] is data:
            return kept[1]
        lean = None
        plain = self.plain()
        if plain:
            lo, hi = (float(v) for v in m.dist.support)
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
                    None if x.size == 0 else (x - m.gamma, np.asarray(n))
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
                inputs = m.dist._window_inputs(xl, xr, m.gamma, m.params)
                safe = np.concatenate(inputs[-2:])
                plain = plain and not (
                    np.any(np.isnan(safe))
                    or np.any(safe < lo)
                    or np.any(safe > hi)
                )
                windows.append((inputs, n))
            if plain:
                lean = (*terms, *windows, (m.gamma, m.f0, m.lfp_p))
        self._lean = (data, lean)
        return lean

    def limits(self) -> list[tuple[float, float]]:
        """``(lower, upper)`` of each core parameter for the
        likelihood-ratio searches: its declared bounds, and for a
        parameter that is an edge of the support (the Uniform's and the
        4-parameter Beta's ``a`` and ``b``) the data's extremes, beyond
        which the likelihood is 0. The searches could not follow that
        cliff: a Uniform band stalled at the estimate (#421)."""
        m = self.model
        limits = [
            (-np.inf if lo is None else lo, np.inf if hi is None else hi)
            for lo, hi in self.declared_bounds()
        ]
        support = np.asarray(
            getattr(m.dist, "support", (0.0, 0.0)), dtype=float
        )
        if np.any(np.isnan(support)):
            x = np.asarray(m.surv_data.x, dtype=float)
            x = x[np.isfinite(x)]
            i_lo, i_hi = m.dist.support_param_index
            if np.isnan(support[0]):
                lo, hi = limits[i_lo]
                limits[i_lo] = (lo, min(hi, float(x.min())))
            if np.isnan(support[1]):
                lo, hi = limits[i_hi]
                limits[i_hi] = (max(lo, float(x.max())), hi)
        return limits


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

    def _lr_problem(self) -> LikelihoodProblem:
        """The likelihood the searches move over (``ParametricProblem``
        for a plain parametric model; ``LikelihoodRegion`` and
        ``ExtendedLikelihoodRatio`` give their own), kept on the model
        (dropped when it pickles, as every ``_lr_`` attribute is)."""
        kept = self.__dict__.get("_lr_problem_kept")
        if kept is None:
            kept = self.__dict__["_lr_problem_kept"] = ParametricProblem(self)
        return kept

    def _lr_support(self) -> Callable[[npt.NDArray], npt.NDArray] | None:
        """``LikelihoodProblem.support`` (none for every univariate
        model)."""
        return self._lr_problem().support()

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
                nll = self._lr_problem().lean_neg_ll(lean, theta)
            else:
                nll = self._lr_full_neg_ll(theta)
        if len(kept) >= _LR_MEMO_SIZE:
            kept.clear()
        kept[key] = nll
        return nll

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

    def _lr_lean_data(self) -> tuple | None:
        """``ParametricProblem.lean_data``."""
        return self._lr_problem().lean_data()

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
        extra = self._lr_problem().profile_starts()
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
            g = lr_gradient_in(self, th, free, free_coords)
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
