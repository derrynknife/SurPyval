"""The likelihood-ratio bounds of a fitted parametric model.

``LikelihoodRatioMixin`` gives them to
:class:`~surpyval.univariate.parametric.parametric.Parametric`, which
inherits it: the profile likelihood and the parameters' intervals
(``param_cb(method="lr")``), and the bands and summary bounds of the
functions (``cb``, ``quantile_cb`` and ``mean_cb`` with ``method="lr"``).
The searches are the engine's (``surpyval._likelihood_ratio.engine``):
a plain model's are ``ParametricSearches``, which move over its
likelihood, ``ParametricProblem``; an offset, limited-failure,
zero-inflated or hazard-ratio model's are ``ExtendedLikelihoodRatio``.
A family whose region has a closed form gives its own bounds, and the
searches are not asked (``LikelihoodRatioMixin._lr_closed_form``).
"""

from __future__ import annotations

import copy
import functools
import warnings
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import autograd.numpy as np
import numpy.typing as npt
from autograd import grad

from surpyval._likelihood_ratio.check import (
    bound_as_asked,
    instead_text,
    side_text,
)
from surpyval._likelihood_ratio.search import (
    LikelihoodProblem,
    LimitFit,
    critical_value,
    signed_side,
)
from surpyval.univariate._lr_one_half import EstimateAtOneHalf
from surpyval.utils.validation import BOUNDS, CB_ON
from surpyval.utils.warnings import caller_stacklevel

if TYPE_CHECKING:
    from surpyval.utils.surpyval_data import SurpyvalData

#: The most that rounding may move a log-likelihood the searches read
#: (``ParametricProblem.full_neg_ll``): a tenth of their own noise.
_LOST_TO_ROUNDING = 1e-7

#: How far a crossing's deviance may rise when the searches may lose only a
#: tenth as much to rounding, as a share of the critical value, and the
#: crossing still be the profile's (``ParametricSearches
#: ._lr_confirm_root``).
_LIMIT_MOVES_IT = 1e-3

#: What ``Parametric.maximum`` says of a fit that a profile can rise above
#: because the fit is not at the highest point.
_NOT_AT_A_MAXIMUM = ("unverified", "no finite maximum")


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

    def limit_fits(self) -> list[LimitFit]:
        """The models the family tends to at the edges of its parameters'
        space, fitted to the model's data (``family._lr_limit_fits``):
        none for a model with a parameter fixed at fit time, which a limit
        cannot follow."""
        m = self.model
        find = getattr(m.dist, "_lr_limit_fits", None)
        if find is None or m._user_fixed_idx():
            return []
        return list(find(m))

    def mp_neg_ll(self) -> Callable[[list], Any] | None:
        """The distribution's likelihood of the model's data at 50 digits
        (``precision.parametric_neg_ll``), at the model's offset, where
        the family gives its functions at 50 digits and the model has no
        zero inflation, limited failure proportion or hazard ratio (whose
        fitted parameters' own searches are ``ExtendedProblem``'s)."""
        from surpyval._likelihood_ratio.precision import parametric_neg_ll

        m = self.model
        if (
            np.any(np.asarray(getattr(m, "hr", 1.0)) != 1.0)
            or float(m.f0) != 0.0
            or float(m.lfp_p) != 1.0
        ):
            return None
        base = parametric_neg_ll(m.dist, m.surv_data)
        if base is None:
            return None
        shift = float(m.gamma)
        return lambda params: base(params, shift)

    def full_neg_ll(self, theta: npt.NDArray) -> float:
        """The negative log-likelihood at ``theta`` where there is no lean
        one (``_lr_lean_data``): the distribution's own. (A regression
        model's searches supply theirs, ``RegressionLikelihoodRatio``.)

        ``nan`` where rounding would decide it, for a family that says how
        much it loses (``family._lr_rounding``): more than
        ``_LOST_TO_ROUNDING`` over the data, or 100 times what is lost at
        the estimate. A search takes noise for the best point there: a
        4-parameter Beta with an end of its support at -6e14 read as good a
        fit as the estimate, and its 5% quantile, 0 or 1 to rounding, made
        the 95% interval [0, 1]."""
        m = self.model
        if self.lost(theta) > self.most_lost:
            return np.nan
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

    #: The most of ``lost`` that ``full_neg_ll`` takes. Only the check of
    #: a crossing raises it (``ParametricSearches._lr_confirm_root``).
    most_lost = 1.0

    def lost(self, theta: npt.NDArray) -> float:
        """What rounding loses of the log-likelihood at ``theta``, as a
        share of the most the searches take (``full_neg_ll``); 0 for a
        family that does not say (``_lr_rounding``)."""
        m = self.model
        rounding = getattr(m.dist, "_lr_rounding", None)
        if rounding is None:
            return 0.0
        n = float(np.sum(np.abs(m.surv_data.n)))
        most = max(_LOST_TO_ROUNDING / n**0.5, 100.0 * rounding(m.params))
        return float(rounding(theta) / most)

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
        move (``None`` for no bound): the distribution's, and the data's
        (``support_limits``) for an end of the support that is estimated
        outside them, as an offset's is the first failure. Without it the
        interval on a 4-parameter Beta's ``a`` ran past the smallest
        observation, to ``inf`` (#1872). An end estimated on the data (the
        Uniform's) moves as itself, in the box of ``limits``."""
        m = self.model
        bounds = list(m.dist.bounds)
        for i, limit in self.support_limits().items():
            if float(m.params[i]) not in limit:
                bounds[i] = tuple(
                    v if np.isfinite(v) else given
                    for v, given in zip(limit, bounds[i], strict=True)
                )
        return bounds

    def support_limits(self) -> dict[int, tuple[float, float]]:
        """``{index: (lower, upper)}`` of each core parameter that is an
        end of the support (the Uniform's and the 4-parameter Beta's ``a``
        and ``b``): what the data leave it, beyond which the likelihood is
        0. The lower end is at most the smallest time by which an item is
        known to have failed (a failure, a left-censored time, the end of an
        interval), the upper end at least the largest that one is known to
        have reached (a failure, a right-censored time, the start of an
        interval)."""
        m = self.model
        support = np.asarray(
            getattr(m.dist, "support", (0.0, 0.0)), dtype=float
        )
        if not np.any(np.isnan(support)):
            return {}
        d = m.surv_data
        failed_by = np.concatenate([d.x_o, d.x_l, d.x_ir])
        reached = np.concatenate([d.x_o, d.x_r, d.x_il])
        i_lo, i_hi = m.dist.support_param_index
        limits = {}
        if np.isnan(support[0]):
            limits[i_lo] = (
                -np.inf,
                float(np.min(failed_by, initial=np.inf)),
            )
        if np.isnan(support[1]):
            limits[i_hi] = (float(np.max(reached, initial=-np.inf)), np.inf)
        return limits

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
        4-parameter Beta's ``a`` and ``b``) the data's
        (``support_limits``), beyond which the likelihood is 0. The
        searches could not follow that cliff: a Uniform band stalled at
        the estimate (#421)."""
        limits = [
            (-np.inf if lo is None else lo, np.inf if hi is None else hi)
            for lo, hi in self.declared_bounds()
        ]
        for i, (lo, hi) in self.support_limits().items():
            limits[i] = (max(limits[i][0], lo), min(limits[i][1], hi))
        return limits


class ParametricSearches(EstimateAtOneHalf):
    """The likelihood-ratio searches of a plain :class:`Parametric`
    model ``model``, over its likelihood (``ParametricProblem``). The fit
    they start from is the model's, read as it is when asked; their
    caches are their own (``LikelihoodRatioMixin._lr_searches`` keeps
    them on the model)."""

    def __init__(self, model: Any) -> None:
        self.model = model
        self._problem = ParametricProblem(model)

    def _lr_problem(self) -> ParametricProblem:
        return self._problem

    def _lr_extended(self) -> Any:
        return self.model._lr_extended()

    def _lr_side_warnings(
        self, name: str, idx: int, crit: float, direction: Any, value: float
    ) -> None:
        """The engine's, but where the profile rose above the fit on a
        family whose likelihood is unbounded: that family's own words
        (``_lr_unbounded``, the 4-parameter Beta's), as an offset's has
        them there. The engine's say to refit from another start, which
        does not help."""
        key = self._lr_key(idx, crit, direction)
        rose = self.__dict__.get("_lr_above", {}).get(key)
        why = getattr(self.dist, "_lr_unbounded", None)
        # (a fit that says it is not a verified maximum, or that has run off
        # to a limit of the family: the profile rises above it for that, and
        # the engine's words are the true ones; as they are where no end of
        # the support can meet an observation)
        short = getattr(self.model, "maximum", None) in _NOT_AT_A_MAXIMUM
        if rose is None or why is None or short or not self._lr_able_ends():
            super()._lr_side_warnings(name, idx, crit, direction, value)
            if (
                rose is None
                and why is not None
                and np.isfinite(value)
                and value != 0
            ):
                self._warn_side_unbounded(name, idx, crit, direction, value)
            return
        side = "upper" if direction > 0 else "lower"
        warnings.warn(
            f"The likelihood-ratio {side} bound on '{name}' is the edge of "
            f"its space, {value}: on that side its profile rose above the "
            f"fitted maximum (at {name} = {rose:.6g}), so no value out to "
            f"the edge is excluded. {why}",
            RuntimeWarning,
            stacklevel=caller_stacklevel(),
        )

    def _lr_confirm_root(
        self, idx: int, coord: Any, path: Any, w: float, crit: float
    ) -> tuple[str, float, tuple | None]:
        """The engine's, but a crossing that is there only because the
        search may go no further (``ParametricProblem.full_neg_ll``) is
        that limit's, not the profile's: ``"guard"``, which leaves the side
        open. The profile of an end that runs off to a family's limit is
        level there, and rises only at the limit (a 4-parameter Beta's
        ``b``, 906163 for infinity).

        Where the minimum over the other parameters lies within a factor
        of 10 of the limit, it is solved again with the limit 10 times
        nearer. A crossing of the limit's own is then past it, or higher.
        One of the profile's stays: another parameter has run off there, to
        where the likelihood no longer depends on it (the gamma that the
        family tends to as ``b`` grows, on the way to an ordinary end of
        the interval on ``a``). A search that fails here leaves the side
        open, with its warning. (With the limit further out instead, one
        that did not move from the crossing kept it: an upper bound of
        9192726 on ``alpha``, with no warning, where the profile levels off
        at three quarters of the critical value.)"""
        found = super()._lr_confirm_root(idx, coord, path, w, crit)
        if found[0] != "kept" or not path.w:
            return found
        value = coord.from_u(w)
        theta = np.array(self.params, dtype=float)
        coords, _ = self._lr_coords()
        held = self._user_fixed_idx()
        free = [j for j in range(len(theta)) if j != idx and j not in held]
        points = [path.u[k] for k in np.argsort(np.abs(np.array(path.w) - w))]
        points.append(np.array([coords[j].to_u(theta[j]) for j in free]))
        theta[idx] = value
        lost = []
        for u in points:
            theta[free] = [coords[j].from_u(v) for j, v in zip(free, u)]
            lost.append(self._problem.lost(theta))
        if lost[0] <= 0.1:
            return found
        starts = [np.asarray(u) for u, much in zip(points, lost) if much < 0.1]
        if not starts:
            return "guard", float("nan"), None
        # (the likelihoods kept are those of the limit as it was)
        kept = self.__dict__.pop("_lr_nll_memo", None)
        self._problem.most_lost = 0.1
        try:
            nll = self._profile_neg_ll(idx, value, only=starts[:3])
        finally:
            del self._problem.most_lost
            self.__dict__.pop("_lr_nll_memo", None)
            if kept is not None:
                self.__dict__["_lr_nll_memo"] = kept
        deviance = 2.0 * (nll - self._lr_reference_nll())
        if deviance <= crit * (1.0 + _LIMIT_MOVES_IT):
            return found
        return "guard", float("nan"), None

    def _lr_able_ends(self) -> list[int]:
        """The ends of the support at which the likelihood can be
        unbounded: free, with an observation for its extreme time (not a
        censored time or an interval's side, where the likelihood is
        bounded), and a shape that is not held at 1 or more."""
        held = self._user_fixed_idx()
        observed = self.surv_data.x_o
        i_lo, _ = self.dist.support_param_index
        able = []
        for idx, (lo, hi) in self._problem.support_limits().items():
            shape = 0 if idx == i_lo else 1
            if (
                idx not in held
                and (hi if np.isfinite(hi) else lo) in observed
                and not (shape in held and self.params[shape] >= 1)
            ):
                able.append(idx)
        return able

    def _lr_unbounded_ends(self, crit: float) -> tuple[list[int], list[int]]:
        """``(reached, able)``: the ends of the support on which the region
        at ``crit`` reaches a likelihood without limit, and all that can.

        The region reaches one that can (``_lr_able_ends``) where an end's
        own profile stays below ``crit`` up to its extreme time and rises
        above the fit there (``_lr_above``). That may be the other end's
        doing: with ``a`` on its observation the profile of ``b`` is above
        the fit everywhere. The profile of a fit that has run off to a
        limit of the family ("no finite maximum") rises above it on the way
        to that limit, which says nothing of an observation."""
        able = self._lr_able_ends()
        ran_off = getattr(self.model, "maximum", None) == "no finite maximum"
        if crit == 0 or not able or ran_off:
            # (at 0 the region is the estimate)
            return [], able
        held = self._user_fixed_idx()
        rose = []
        for idx, (_, hi) in self._problem.support_limits().items():
            if idx in held:
                continue
            direction = 1.0 if np.isfinite(hi) else -1.0
            self._lr_param_side(idx, crit, direction)
            key = self._lr_key(idx, crit, direction)
            if key in self.__dict__.get("_lr_above", {}):
                rose.append(idx)
        if not rose:
            return [], able
        return [idx for idx in rose if idx in able] or able, able

    def _lr_on_observation(self, ends: list[int]) -> str:
        """``"'a' on the smallest observation"`` for each of ``ends``."""
        limits = self._problem.support_limits()
        return " and ".join(
            f"'{self.dist.parameter_names[idx]}' on the "
            f"{'smallest' if np.isfinite(limits[idx][1]) else 'largest'} "
            "observation"
            for idx in ends
        )

    def _warn_side_unbounded(
        self, name: str, idx: int, crit: float, direction: Any, value: float
    ) -> None:
        """Warn of the end ``value`` of the interval on parameter ``idx``
        where the region reaches the place where the family's likelihood is
        unbounded (``_lr_unbounded_ends``). The points there have any value
        of the other parameters, so the region goes on past ``value``,
        which is where the profile followed from the estimate crosses.

        Not on a side that such points cannot pass. Where ``a`` alone can
        meet an observation, they have ``a`` there and ``alpha`` below 1:
        the far end of ``a``, and an upper end of ``alpha`` at 1 or more,
        are the region's. Where both ends can, the region that reaches one
        reaches the other from there, and no side is left."""
        ends, able = self._lr_unbounded_ends(crit)
        if not ends:
            return
        if len(able) == 1:
            shape = 0 if able[0] == self.dist.support_param_index[0] else 1
            if idx == able[0] or (
                idx == shape and direction > 0 and value >= 1
            ):
                return
        warnings.warn(
            "The likelihood-ratio region at this level reaches "
            + self._lr_on_observation(ends)
            + f", where the {self.dist.name} likelihood is unbounded (a shape "
            "below 1 makes the density infinite at an end of the support; "
            "Smith 1985). The data cannot rule out that degenerate fit at "
            f"this level, and it goes with values of '{name}' past the "
            f"{'upper' if direction > 0 else 'lower'} bound returned, "
            f"{value:.6g}, which is where the profile followed from the "
            "estimate crosses the critical value. Use method='wald' instead, "
            "a larger alpha_ci, or a fit with how='MPS' and its bootstrap "
            "bounds.",
            RuntimeWarning,
            stacklevel=caller_stacklevel(),
        )

    def _warn_region_unbounded(
        self, what: str, alpha_ci: float, bound: str
    ) -> None:
        """Warn of a bound on the function ``what`` where the likelihood
        region at this level reaches the place where the family's
        likelihood is unbounded: an end of the support on its extreme
        observation, the end's own profile staying below the critical value
        up to it and rising above the fit there (``_lr_above``). The region
        then holds points of any likelihood, so the extreme of a function
        over it is not defined, as for an offset on the first failure
        (``ExtendedLikelihoodRatio._lr_corner``, whose bound is ``nan``)."""
        if (
            getattr(self.dist, "_lr_unbounded", None) is None
            or self._lr_extended() is not None
        ):
            return
        alpha_ci, bound = signed_side(alpha_ci, bound)
        ends, _ = self._lr_unbounded_ends(critical_value(alpha_ci, bound))
        if not ends:
            return
        warnings.warn(
            "The likelihood-ratio region at this level reaches "
            + self._lr_on_observation(ends)
            + f", where the {self.dist.name} likelihood is unbounded (a shape "
            "below 1 makes the density infinite at an end of the support; "
            "Smith 1985). The data cannot rule out that degenerate fit at "
            f"this level, so the extreme of {what} over the region is not "
            "defined, and the bound returned is as far as the search went. "
            "Use method='wald' instead, a larger alpha_ci, or a fit with "
            "how='MPS' and its bootstrap bounds.",
            RuntimeWarning,
            stacklevel=caller_stacklevel(),
        )

    def _cb_lr(self, t: Any, on: str, alpha_ci: float, bound: str) -> Any:
        """The engine's, with the warning of ``_warn_region_unbounded``."""
        self._warn_region_unbounded(f"{on} at each time", alpha_ci, bound)
        return super()._cb_lr(t, on, alpha_ci, bound)

    def _summary_cb_lr(
        self,
        fns: list,
        alpha_ci: float,
        bound: str,
        what: str,
        scale: tuple | None = None,
        limit_fns: Callable[[Any], list] | None = None,
    ) -> npt.NDArray:
        """The engine's, with the warning of ``_warn_region_unbounded``."""
        self._warn_region_unbounded(what, alpha_ci, bound)
        return super()._summary_cb_lr(
            fns, alpha_ci, bound, what, scale, limit_fns
        )

    def _lr_inside(self, crit: float) -> ParametricSearches | None:
        """The searches of the same model at a member well inside the
        region at ``crit`` (a deviance of half of it or less), as the
        family gives it (``dist._lr_inside``), kept for each level."""
        find = getattr(self.model.dist, "_lr_inside", None)
        if find is None:
            return None
        params = np.asarray(self.params, dtype=float)
        key = (params.tobytes(), id(self.surv_data), float(crit))
        kept = self.__dict__.setdefault("_lr_inside_kept", {})
        if key not in kept:
            most = self._lr_reference_nll() + crit / 4.0
            with np.errstate(all="ignore"):
                at = find(self._lr_raw_neg_ll, self._lr_limit_fits(), most)
            if at is not None:
                start = copy.copy(self.model)
                start.params, start.hess_inv = at, None
                at = start._lr_searches()
            kept[key] = at
        return kept[key]

    def __getattr__(self, name: str) -> Any:
        # The model's fit and the helpers the searches read
        # (``_FROM_MODEL``), as they are when asked: ``surv_data`` is set
        # when first needed (``_ensure_surv_data``), and ``hr`` and
        # ``hess_inv`` are read with a default where a model has none.
        if name in _FROM_MODEL:
            return getattr(self.__dict__["model"], name)
        raise AttributeError(
            f"{type(self).__name__!r} object has no attribute {name!r}"
        )


#: What ``ParametricSearches`` reads from its model: the fit the searches
#: start from, and the model's helpers the entry points call.
_FROM_MODEL = frozenset(
    {
        "dist",
        "method",
        "params",
        "gamma",
        "lfp_p",
        "f0",
        "offset",
        "lfp",
        "zi",
        "param_map",
        "surv_data",
        "hr",
        "hess_inv",
        "_resolve_param_name",
        "_ensure_surv_data",
        "_no_bounds_error",
        "_is_fixed_param",
        "_user_fixed_idx",
        "_summary_scale",
    }
)


def _short_of_its_edge(out: npt.ArrayLike, bound: str) -> npt.NDArray:
    """Which ends of the bound ``out`` a longer search could move outwards:
    all but ``nan``, a lower end at 0 or minus infinity, and an upper one at
    infinity. An upper end at 0 (``sf`` past the last failure) is not at its
    edge, nor is an infinite lower one (``Hf`` there)."""
    ends = np.asarray(out, dtype=float)
    lower = (ends == ends) & (ends != 0) & (ends != -np.inf)
    upper = (ends == ends) & (ends != np.inf)
    if bound == "two-sided":
        return np.stack([lower[..., 0], upper[..., 1]], axis=-1)
    return lower if bound == "lower" else upper


class LikelihoodRatioMixin:
    """The likelihood-ratio bounds of a :class:`Parametric` model, which
    inherits this: each asks the model's searches (``_lr_searches``, or
    ``_lr_extended``'s for an offset, limited-failure, zero-inflated or
    hazard-ratio model, which ``_lr_searches`` hands on to)."""

    if TYPE_CHECKING:
        params: npt.NDArray
        gamma: float
        lfp_p: float
        f0: float
        offset: bool
        lfp: bool
        zi: bool
        surv_data: SurpyvalData
        dist: Any
        method: str
        maximum: str

        def _ensure_surv_data(self) -> None: ...

    def __getstate__(self) -> dict:
        """What pickles: everything but the likelihood-ratio searches and
        their caches (the ``_lr_`` attributes: the likelihoods, walks,
        regions and bounds they have found), which are rebuilt where a
        bound is asked for again (#617). A Weibull's band at 50 times
        kept 16,000 likelihoods."""
        return {
            k: v for k, v in self.__dict__.items() if not k.startswith("_lr_")
        }

    def _lr_searches(self) -> ParametricSearches:
        """The model's likelihood-ratio searches (``ParametricSearches``),
        kept on it (dropped when it pickles, as every ``_lr_`` attribute
        is)."""
        kept = self.__dict__.get("_lr_searches_kept")
        if kept is None:
            kept = self.__dict__["_lr_searches_kept"] = ParametricSearches(
                self
            )
        return kept

    def _lr_hr(self) -> float:
        """The model's known hazard ratio (1 where it has none)."""
        return float(getattr(self, "hr", 1.0))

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
        # An offset fit with no maximum (#1689) has no likelihood region
        kept[1]._refuse_unbounded_fit()
        return kept[1]

    def _lr_closed_form(
        self, kind: str, at: Any, alpha_ci: float, bound: str
    ) -> npt.NDArray | None:
        """The likelihood-ratio bounds the family gives itself, from a
        closed form of its region, or ``None`` where the searches are to
        find them.

        A family with a closed form defines ``_lr_closed_form(model, kind,
        at, crit)``: the least and the greatest value of what is asked for
        over the region of deviance at most ``crit``, one of each for each
        of ``at``, as a pair of arrays; or ``None``, where the form does
        not hold for the model or does not cover ``kind``. ``kind`` is
        ``"param"`` (``at`` is ``[name]``), an ``on`` of ``cb`` (the
        times; ``"R"`` and ``"F"`` among them), ``"qf"`` (the
        probabilities), ``"mean"`` (``[None]``), or another of
        ``_lr_summary``'s. The level and the side are settled
        here, as the searches settle them, and what is not a bound (an
        unknown name, ``on`` or ``bound``) is left to them to refuse."""
        own = getattr(self.dist, "_lr_closed_form", None)
        if own is None or self.method != "MLE" or bound not in BOUNDS:
            return None
        self._ensure_surv_data()
        alpha_ci, bound = signed_side(alpha_ci, bound)
        found = own(self, kind, at, critical_value(alpha_ci, bound))
        if found is None:
            return None
        lower, upper = found
        if bound == "two-sided":
            return np.column_stack([lower, upper])
        return lower if bound == "lower" else upper

    def _param_cb_lr(
        self, name: str, alpha_ci: float, bound: str
    ) -> npt.NDArray:
        """The family's own bound (``_lr_closed_form``), or
        ``LikelihoodRatioSearches._param_cb_lr``, whose warnings say to
        check the bound with ``bound_check``."""
        from ._bound_check import advice

        own = self._lr_closed_form("param", [name], alpha_ci, bound)
        if own is not None:
            return np.ravel(own)
        with bound_as_asked(instead=advice(self, name, alpha_ci, bound)):
            out = self._lr_searches()._param_cb_lr(name, alpha_ci, bound)
            self._warn_may_be_short(out, f"on '{name}'", alpha_ci, bound)
        return out

    def _cb_lr(self, t: Any, on: str, alpha_ci: float, bound: str) -> Any:
        """The family's own bounds (``_lr_closed_form``), or
        ``LikelihoodRatioSearches._cb_lr``, whose warnings say to check
        the bound with ``bound_check``."""
        from ._bound_check import function_advice

        if on in CB_ON:
            own = self._lr_closed_form(on, t, alpha_ci, bound)
            if own is not None:
                return own
        instead = function_advice(self, on, t, alpha_ci, bound)
        with bound_as_asked(instead=instead):
            out = self._lr_searches()._cb_lr(t, on, alpha_ci, bound)
            # Up to where the lives start (time 0) the function is known
            start = np.nan if self.offset else float(self.dist.support[0])
            asked = ~(np.ravel(np.asarray(t, dtype=float)) <= start)
            self._warn_may_be_short(out[asked], f"on {on}", alpha_ci, bound)
        return out

    def _summary_cb_lr(
        self,
        fns: list,
        alpha_ci: float,
        bound: str,
        what: str,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        """``LikelihoodRatioSearches._summary_cb_lr``."""
        out = self._lr_searches()._summary_cb_lr(
            fns, alpha_ci, bound, what, *args, **kwargs
        )
        self._warn_may_be_short(out, f"on {what}", alpha_ci, bound)
        return out

    def _warn_may_be_short(
        self, out: Any, where: str, alpha_ci: float, bound: str
    ) -> None:
        """Warn that the likelihood-ratio bound ``where``, ``out``, can be
        short of its region with nothing else to say so, and how to check
        it, on a family known for it (its ``_lr_can_be_short`` says when)
        and on a fit that a limit of the family is better than, or that ran
        off to one (``_below_a_limit``): the check after a search looks
        near the bound and within the limits the search had, so it cannot
        see it. An end at the edge of its space (``_short_of_its_edge``) is
        not one that can be short, nor is a one-sided bound at one half,
        the estimate."""
        from ._bootstrap import _fixed

        if (alpha_ci == 0.5 and bound != "two-sided") or not np.any(
            _short_of_its_edge(out, bound)
        ):
            return
        how = "short of the region's extreme"
        says = getattr(self.dist, "_lr_can_be_short", None)
        why = None if says is None else says(_fixed(self))
        if why is None:
            how, why = self._below_a_limit(alpha_ci, bound, how)
        if why is not None:
            self._warn_doubt(where, alpha_ci, bound, how, why)

    def _below_a_limit(
        self, alpha_ci: float, bound: str, how: str
    ) -> tuple[str, str | None]:
        """How the likelihood-ratio bounds of a fit that a limit of the
        family is better than can be wrong (``how``: short), and why: the
        likelihood has two peaks, the fit's and, higher, the limit's, and a
        search from the first can miss a part of the region that the
        second adds. Those of a limited-failure, zero-inflated or
        hazard-ratio model are measured from the fit as well. A fit that
        ran off to the limit is on the other side: the search starts next
        to it, and can miss what the first peak adds (the family says for
        which limit, ``_lr_ran_off``). The reason is ``None`` for any other
        fit, and at a level that the fit is outside of, whose bounds say so
        themselves (``EstimateAtOneHalf._told``)."""
        if self.maximum == "no finite maximum":
            says = getattr(self.dist, "_lr_ran_off", None)
            return how, None if says is None else says(self.params)
        fits_better = "a limit of the family fits better"
        if self.maximum == "local maximum":
            fits_better += " (see the fit's warning)"
        fits_better += ", and the "
        if self._lr_extended() is not None:
            if self.maximum != "local maximum":
                return how, None
            return f"too wide, or {how}", (
                f"{fits_better}bound is measured and searched from the fit"
            )
        searches = self._lr_searches()
        if (
            not searches._lr_reference_deviance() > 1e-3
            or searches._lr_leaves_fit_out(
                critical_value(*signed_side(alpha_ci, bound))
            )
        ):
            return how, None
        return how, (
            f"{fits_better}search starts from the fit, so it can miss a "
            "part of what the level allows"
        )

    def _warn_may_be_finite(
        self, out: Any, where: str, alpha_ci: float, bound: str
    ) -> None:
        """Warn that the likelihood-ratio bound ``where`` can be infinite,
        as it is in ``out``, where the region's is finite, on a family
        known for it (its ``_lr_can_run_off`` says when)."""
        why = getattr(self.dist, "_lr_can_run_off", None)
        if why is not None and np.any(np.isposinf(out)):
            self._warn_doubt(
                where,
                alpha_ci,
                bound,
                "infinite where the region's extreme is not",
                why,
            )

    def _warn_doubt(
        self, where: str, alpha_ci: float, bound: str, how: str, why: str
    ) -> None:
        """The warning of a bound ``where`` that can be wrong as ``how``
        says, because of ``why``, with what to check it by."""
        warnings.warn(
            f"The likelihood-ratio bound {where}{side_text(alpha_ci, bound)} "
            f"can be {how}: {why}. "
            f"{instead_text(self._lr_searches()._lr_instead())}.",
            RuntimeWarning,
            stacklevel=caller_stacklevel(),
        )
