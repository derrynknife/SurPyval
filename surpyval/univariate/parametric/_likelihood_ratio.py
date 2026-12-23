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
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, cast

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
from surpyval.univariate._lr_outline import subtraction_lost
from surpyval.univariate._search_budget import ON_STEP
from surpyval.utils.validation import BOUNDS, CB_ON
from surpyval.utils.warnings import caller_stacklevel, ignoring_warnings

if TYPE_CHECKING:
    from surpyval.utils.surpyval_data import SurpyvalData


#: How much further out, relative to the bound, the end of a second range
#: must be to count as past it.
_SAME_END = 1e-6


def _well_inside(kind: str, near: float, far: float) -> str | None:
    """A value well inside a range from ``near`` to ``far`` of a function
    (``kind``), written in six digits; ``None`` where there is none.

    A refit that holds the function on the edge of the range can stop short
    of its best there, and rounding can step over it (``bound_check`` said
    "outside"). It is half-way on the log scale or, where the range is open,
    at twice the end or at half of it; for a probability, those of the
    cumulative hazard."""
    if kind in ("ff", "F"):
        near, far = 1.0 - near, 1.0 - far
    probability = kind in ("sf", "ff", "R", "F")
    with np.errstate(all="ignore"):
        if probability:
            near, far = -np.log(near), -np.log(far)
        if 0 < near < np.inf and 0 < far < np.inf:
            if max(near, far) < 1.05 * min(near, far):
                return None  # (nowhere well inside)
            value = np.sqrt(near * far)
        else:
            value = near * 2.0 if far > near else near / 2.0
        if probability:
            near, far, value = np.exp(-np.array([near, far, value]))
        if kind in ("ff", "F"):
            near, far, value = 1.0 - near, 1.0 - far, 1.0 - value
    text = f"{value:.6g}"
    # (a normal double, as far from the ends as what it is written with)
    room = 1e-4 * abs(value) if kind not in ("ff", "F") else 1e-6
    low, high = min(near, far), max(near, far)
    if not (np.isfinite(value) and abs(value) > np.finfo(float).tiny):
        return None
    return text if low + room < float(text) < high - room else None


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

    def gives_gradient(self) -> bool:
        """Whether ``neg_ll_gradient`` gives the gradient: the family has
        its density's (``dist._log_df_gradient``), and the likelihood is
        of failure times alone, lean (``lean_data``)."""
        if getattr(self.model.dist, "_log_df_gradient", None) is None:
            return False
        lean = self.lean_data()
        return lean is not None and lean[0] is not None and not any(lean[1:5])

    def neg_ll_gradient(self, theta: npt.NDArray) -> npt.NDArray | None:
        """The exact gradient of the negative log-likelihood at core
        parameters ``theta`` (``gives_gradient``)."""
        if not self.gives_gradient():
            return None
        x, n = cast(tuple, self.lean_data())[0]
        with np.errstate(all="ignore"):
            g = self.model.dist._log_df_gradient(x, *theta)
            return np.asarray(-(g * n).sum(axis=1), dtype=float)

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

    def _lr_truncated(self) -> bool:
        """Whether an observation could only be seen in a window that cuts
        off a part of the distribution."""
        t = np.asarray(self.surv_data.t, dtype=float)
        lo, hi = np.nan_to_num(np.asarray(self.dist.support, dtype=float))
        return bool(np.any(t[:, 0] > lo) or np.any(t[:, 1] < hi))

    def _lr_windows_lost(self, theta: npt.NDArray) -> bool:
        data = self.surv_data
        low = np.concatenate([data.tl_unique, data.x_il])
        high = np.concatenate([data.tr_unique, data.x_ir])
        n = np.concatenate([data.n_t_unique, data.n_i])
        inside = np.isfinite(low) & np.isfinite(high)
        if not np.any(inside):
            return False
        ff, sf = self._lr_function("ff"), self._lr_function("sf")
        low, high = low[inside], high[inside]
        return subtraction_lost(
            ff(low, *theta),
            ff(high, *theta),
            sf(low, *theta),
            sf(high, *theta),
            n[inside],
        )

    def _lr_inside(self, crit: float) -> ParametricSearches | None:
        """The searches of the same model at a member well inside the
        region at ``crit`` (a deviance of half of it or less), as the
        family gives it (``dist._lr_inside``), kept for each level;
        ``None`` where it gives none, or where the region there costs
        more than the family allows (``InsideSearches``)."""
        find = getattr(self.model.dist, "_lr_inside", None)
        if find is None:
            return None
        params = np.asarray(self.params, dtype=float)
        key = (params.tobytes(), id(self.surv_data), float(crit))
        kept = self.__dict__.setdefault("_lr_inside_kept", {})
        if key not in kept:
            most = self._lr_reference_nll() + crit / 4.0
            with np.errstate(all="ignore"):
                at = find(
                    self._lr_raw_neg_ll, self._lr_limit_fits(), most, params
                )
            if at is not None:
                start = copy.copy(self.model)
                start.params, start.hess_inv = at, None
                at = InsideSearches(start, self)
                at = at if at._lr_affordable(crit) else None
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


class _OverBudget(Exception):
    """A search has asked for more than its budget (``InsideSearches``)."""


class InsideSearches(ParametricSearches):
    """The searches of ``ParametricSearches`` from a member inside the
    region, for a fit outside it (``ParametricSearches._lr_inside``).

    They take the density's own gradient where the family has it
    (``ParametricProblem.gives_gradient``). The searches from the fit take
    differences, so that their bounds stay as they are to the last bit.

    A family can set a budget (``dist._LR_INSIDE_BUDGET``), in likelihoods
    and steps of the quantile's solver: for finding the region at a level,
    and again for each side of each function's bound. Past the first the
    bound is searched for from the fit, as without a member inside; past
    the second that side is (``_from_the_fit``), and is ``nan``, with the
    searches' warning, where that finds nothing either.
    What is counted is what is asked for, whether it has been computed
    before or not, so that a bound does not depend on the ones asked for
    before it.

    The start is one member. The limit can have several peaks inside the
    region, and an end reached from another of them only is short, so with
    a budget the bound's warning says that it can be."""

    def __init__(self, model: Any, outside: ParametricSearches) -> None:
        super().__init__(model)
        #: The searches from the fit
        self._outside = outside
        self._budget: int | None = getattr(
            model.dist, "_LR_INSIDE_BUDGET", None
        )
        self._lr_inside_can_be_short = self._budget is not None

    @contextmanager
    def _within_budget(self) -> Iterator[None]:
        """Within it, what is asked for is counted, from none."""
        left = None if self._budget is None else [self._budget]

        def spend() -> None:
            if left is not None:
                left[0] -= 1
                if left[0] < 0:
                    raise _OverBudget

        token = ON_STEP.set(None if left is None else spend)
        try:
            yield
        finally:
            ON_STEP.reset(token)

    def _lr_neg_ll(self, theta: npt.NDArray) -> float:
        spend = ON_STEP.get()
        if spend is not None:
            spend()
        return super()._lr_neg_ll(theta)

    def _lr_gives_gradient(self) -> bool:
        """Whether ``_lr_neg_ll_gradient`` gives the gradient."""
        return self._problem.gives_gradient()

    def _lr_neg_ll_gradient(self, theta: npt.NDArray) -> npt.NDArray | None:
        """``ParametricProblem.neg_ll_gradient``."""
        return self._problem.neg_ll_gradient(theta)

    def _lr_affordable(self, crit: float) -> bool:
        """Whether the region at ``crit`` is found within the budget (it is
        kept, ``_lr_region``)."""
        if self._budget is None:
            return True
        held = self._user_fixed_idx()
        free = [j for j in range(len(self.params)) if j not in held]
        try:
            with self._within_budget(), np.errstate(all="ignore"):
                self._lr_region(free, crit)
        except _OverBudget:
            return False
        return True

    def _cb_lr_psi_bounds(
        self,
        psi_of: Callable[[npt.NDArray], float],
        free: list[int],
        crit: float,
        want_lower: bool,
        want_upper: bool,
        *region: Any,
        **options: Any,
    ) -> tuple[float, float]:
        """``ParametricSearches._cb_lr_psi_bounds``, each side within the
        budget, or ``nan``. The sides are searched one at a time where
        there is a budget, so that a side is the same whether the other is
        asked for or not."""
        ask = super()._cb_lr_psi_bounds
        if self._budget is None:
            return ask(
                psi_of, free, crit, want_lower, want_upper, *region, **options
            )
        out = [np.nan, np.nan]
        for k, want in enumerate((want_lower, want_upper)):
            if not want:
                continue
            try:
                with self._within_budget():
                    sides = (k == 0, k == 1)
                    out[k] = ask(
                        psi_of, free, crit, *sides, *region, **options
                    )[k]
            except _OverBudget:
                continue
        return out[0], out[1]

    def _from_the_fit(self, ask: Callable[[Any], Any], bound: str) -> Any:
        """The bounds that ``ask`` has of these searches, with those not
        found, where there is a budget, as it has them of the searches from
        the fit."""
        if self._budget is None:
            return ask(super())
        # (``EstimateAtOneHalf._told`` says that one can be ``nan``)
        with ignoring_warnings():
            found = np.asarray(ask(super()), dtype=float)
        lost = np.isnan(found)
        if not lost.any():
            return found
        theirs = self._lr_none_found(ask(self._outside), bound)
        return np.where(lost, theirs, found)

    def _cb_lr_at(
        self,
        t: Any,
        on: str,
        crit: float,
        bound: str,
        unsettled: list[tuple[int, float]] | None = None,
    ) -> Any:
        """``ParametricSearches._cb_lr_at``, an end not found taken from
        the searches from the fit."""
        return self._from_the_fit(
            lambda searches: searches._cb_lr_at(t, on, crit, bound, unsettled),
            bound,
        )

    def _summary_cb_lr_at(
        self,
        fns: list,
        crit: float,
        bound: str,
        what: str,
        scale: tuple | None = None,
        unsettled: list[tuple[int, float]] | None = None,
    ) -> npt.NDArray:
        """``ParametricSearches._summary_cb_lr_at``, an end not found
        taken from the searches from the fit."""
        return self._from_the_fit(
            lambda searches: searches._summary_cb_lr_at(
                fns, crit, bound, what, scale, unsettled
            ),
            bound,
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


def _short_of_its_edge(
    out: npt.ArrayLike, bound: str, most: float = np.inf
) -> npt.NDArray:
    """Which ends of the bound ``out`` a longer search could move outwards:
    all but ``nan``, a lower end at 0 or minus infinity, and an upper one at
    ``most``, the most it can be (1 for ``ff`` and ``sf``). An upper end at
    0 (``sf`` past the last failure) is not at its edge, nor is an infinite
    lower one (``Hf`` there)."""
    ends = np.asarray(out, dtype=float)
    lower = (ends == ends) & (ends != 0) & (ends != -np.inf)
    upper = (ends == ends) & (ends != most)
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
            out = self._lr_out_to_a_second_range(
                out,
                lambda searches, crit: searches._cb_lr_at(
                    t, on, crit, "two-sided"
                ),
                (on, t),
                alpha_ci,
                bound,
            )
            # Up to where the lives start (time 0) the function is known
            start = np.nan if self.offset else float(self.dist.support[0])
            asked = ~(np.ravel(np.asarray(t, dtype=float)) <= start)
            most = 1.0 if on in ("sf", "R", "ff", "F") else np.inf
            self._warn_may_be_short(
                out[asked], f"on {on}", alpha_ci, bound, most
            )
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
        limit_fns = kwargs.get("limit_fns") or (args[1:2] or [None])[0]
        scale = kwargs.get("scale") or (args[:1] or [None])[0]
        if limit_fns is not None:
            out = self._lr_out_to_a_second_range(
                out,
                lambda searches, crit: searches._summary_cb_lr_at(
                    limit_fns(searches.model), crit, "two-sided", what, scale
                ),
                (what, None),
                alpha_ci,
                bound,
            )
        self._warn_may_be_short(out, f"on {what}", alpha_ci, bound)
        return out

    def _lr_out_to_a_second_range(
        self,
        out: Any,
        ask: Callable[[Any, float], Any],
        what: tuple[str, Any],
        alpha_ci: float,
        bound: str,
    ) -> Any:
        """The bounds ``out`` on functions (``what``: the kind, and the
        times), each end taken out to the end of a second range of values
        that the level allows too, near a limit of the family, where the
        two overlap: the values not rejected are then one range (#2091).
        Where values between the two are rejected, or are not shown to be
        allowed, the bound stays, and a warning says so, with the second
        range's ends and how to check it where they can be told.
        ``ask(searches, crit)`` gives a limit's own bounds; the family finds
        the second range (``_lr_second_range``), and no other family has one.
        """
        find = getattr(self.dist, "_lr_second_range", None)
        if find is None or self._lr_extended() is not None:
            return out
        level, side = signed_side(alpha_ci, bound)
        crit = critical_value(level, side)
        found = find(self, ask, crit) if crit > 0 else None
        if found is None:
            return out
        wider = np.array(out, dtype=float)
        ends = wider.reshape(len(found), -1)
        sides = {"two-sided": (-1.0, 1.0), "lower": (-1.0,)}.get(side, (1.0,))
        apart = []
        for i, (low, high) in enumerate(found):
            for k, way in enumerate(sides):
                end = ends[i, k]
                near, far = (high, low) if way < 0 else (low, high)
                if not way * (far - end) > _SAME_END * abs(end):
                    continue
                if way * (near - end) <= 0:
                    ends[i, k] = far
                else:
                    apart.append((i, near, far))
        if apart and self.maximum == "verified":
            self._warn_second_range(apart, what, alpha_ci, bound)
        return wider

    def _warn_second_range(
        self,
        apart: list[tuple[int, float, float]],
        what: tuple[str, Any],
        alpha_ci: float,
        bound: str,
    ) -> None:
        """Warn that the level allows values past a bound that are not
        joined to its range (``apart``: the place of each, and the nearest
        and the furthest of them). They are given in numbers where one of
        them, as it is written, is not an edge of what the function can be,
        and not for a window's (``cs``): those are cumulative hazards,
        whatever ``cs_cb`` was asked for. The check it names holds a value
        well inside the range (``_well_inside``), where there is one."""
        kind, at = what
        edges = {0.0, np.inf, -np.inf}
        if kind in ("sf", "ff", "R", "F"):
            edges.add(1.0)

        def told(end: tuple[int, float, float]) -> bool:
            written = {float(f"{value:.6g}") for value in end[1:]}
            return kind != "cs" and not written <= edges

        def held(end: tuple[int, float, float]) -> str | None:
            return _well_inside(kind, *end[1:]) if told(end) else None

        chosen = next(filter(held, apart), next(filter(told, apart), apart[0]))
        i, near, far = chosen
        hold = held(chosen)
        where = f"on {kind}"
        point = ""
        if at is not None:
            first = float(np.ravel(np.asarray(at, dtype=float))[i])
            where += f" at {first:g}"
            point = f"{first:g}, "
        if len(apart) > 1:
            where += f" (one of {len(apart)} such ends)"
        on = {"R": "sf", "F": "ff", "qf": "quantile"}.get(kind, kind)
        if kind == "qf":
            point = "p, "
        side = "" if bound == "two-sided" else f", bound={bound!r}"
        check = (
            f"; bound_check({point}on={on!r}, alpha_ci={alpha_ci:g}{side}, "
            f"values=[{hold}]) shows it"
            if hold
            and on in ("sf", "ff", "Hf", "hf", "df", "quantile", "mean")
            else ""
        )
        ends = f" from {near:.6g} to {far:.6g}," if told(chosen) else ""
        warnings.warn(
            f"The likelihood-ratio bound {where}{side_text(alpha_ci, bound)} "
            "is the end of the range of values around the estimate, and this "
            "level also allows a separate range further out,"
            f"{ends} near a simpler model that the family tends to{check}.",
            RuntimeWarning,
            stacklevel=caller_stacklevel(),
        )

    def _warn_may_be_short(
        self,
        out: Any,
        where: str,
        alpha_ci: float,
        bound: str,
        most: float = np.inf,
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
            _short_of_its_edge(out, bound, most)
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
