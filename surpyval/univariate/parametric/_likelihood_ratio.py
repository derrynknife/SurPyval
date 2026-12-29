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

import numpy.typing as npt
from autograd import grad
from scipy.optimize import minimize, minimize_scalar

import surpyval.utils.boxed_numpy as np
from surpyval._likelihood_ratio.check import (
    bound_as_asked,
    instead_text,
    side_text,
)
from surpyval._likelihood_ratio.search import (
    LN_MAX,
    LN_TINY,
    LikelihoodProblem,
    LimitFit,
    critical_value,
    signed_side,
)
from surpyval.univariate._lr_one_half import EstimateAtOneHalf
from surpyval.univariate._lr_outline import subtraction_lost
from surpyval.univariate._search_budget import ON_STEP
from surpyval.univariate.parametric._at_many import (
    at_many,
    gives_many_at_once,
)
from surpyval.univariate.parametric._at_many import unguarded as _unguarded
from surpyval.utils.no_maximum import PASSED_CHECKS, state_of_checks
from surpyval.utils.validation import BOUNDS, CB_ON
from surpyval.utils.warnings import caller_stacklevel, ignoring_warnings

from ._lr_split_start import SplitStartSearch
from ._lr_tails import (
    allows_a_law,
    region_of,
    tail_limit_nlls,
    tail_start,
)
from ._since_entry import is_huge

if TYPE_CHECKING:
    from surpyval.utils.surpyval_data import SurpyvalData

    from .parametric import Parametric

#: The most that rounding may move a log-likelihood the searches read
#: (``ParametricProblem.full_neg_ll``): a tenth of their own noise.
_LOST_TO_ROUNDING = 1e-7

#: How far a crossing's deviance may rise when the searches may lose only a
#: tenth as much to rounding, as a share of the critical value, and the
#: crossing still be the profile's (``ParametricSearches
#: ._lr_confirm_root``).
_LIMIT_MOVES_IT = 1e-3

#: The walk of an end of the support to its ridge (``ParametricSearches
#: ._lr_ridge``): its step, in the log of the distance from the observation;
#: how far the profile falls (in log-likelihood) before the walk stops, more
#: than a dip on the way does; and the moves of one unit that a minimum may
#: take.
_RIDGE_STEP = 0.5
_RIDGE_FALL = 5.0
_RIDGE_MOVES = 40


#: How much further on, in the log of the parameter, the profile of a side is
#: solved at 50 digits where they reject its crossing, and how far the log of
#: a double goes (``ParametricSearches._lr_level_to_the_edge``).
_ON_BY, _LOG_RANGE = (7.0, 14.0), 745.0


#: How much further out, relative to the bound, the end of a second range
#: must be to count as past it.
_SAME_END = 1e-6


#: How many ranges of the data below them a time's lower bound is not an end
#: of its region, but where the search for one stopped (``_far_below``).
_FAR_BELOW = 1e4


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
    observed, right, left, interval, truncated, extra, data = lean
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
        inside = dist._window_log_likelihood(windows, n, params, extra, fns)
        if is_huge(inside):
            at = (*params, *extra)
            ways = dist._steep_windows(data, at, 1.0)
            if ways is not None:
                return dist._ll_given_windows(data, ways, at, 1.0)
        ll = ll - inside
    return ll


#: The gradient of ``_lean_log_likelihood`` in ``theta`` (autograd's).
_lean_ll_gradient = grad(_lean_log_likelihood, 2)


def neg_ll_at_50_digits(dist: Any, data: Any) -> Callable[..., Any] | None:
    """``precision.parametric_neg_ll``, or ``None`` for a family that has its
    functions at 50 digits used on other data than these
    (``family._lr_at_50_digits``)."""
    from surpyval._likelihood_ratio.precision import parametric_neg_ll

    asks = getattr(dist, "_lr_at_50_digits", None)
    if asks is not None and not asks(data):
        return None
    return parametric_neg_ll(dist, data)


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
        if self._lr_at_an_edge(theta):
            return self.full_neg_ll(theta)
        return _lean_neg_ll(self.model.dist, lean, theta)

    def gives_many(self) -> bool:
        lean = self.lean_data()
        return (
            lean is not None
            and lean[3] is None
            and lean[4] is None
            and gives_many_at_once(self.model.dist)
        )

    def neg_ll_many(self, thetas: npt.NDArray) -> list[float | None]:
        lean = self.lean_data()
        assert lean is not None
        params = tuple(thetas[:, [j]] for j in range(thetas.shape[1]))
        ll: Any = 0
        known = np.ones(len(thetas), dtype=bool)
        for term, name in zip(lean, ("log_df", "log_sf", "log_ff")):
            if term is not None:
                # (a row of times for each of thetas, summed along it as
                # ``_lean_log_likelihood`` sums the one)
                x, n = term
                dist = self.model.dist
                (value,), ordinary = at_many(dist, (name,), x, params)
                ll = ll + (n * value).sum(axis=-1)
                known &= ordinary
        return [float(-v) if ok else None for v, ok in zip(ll, known)]

    def functions_many(
        self, names: tuple[str, ...]
    ) -> Callable[[npt.NDArray, npt.NDArray], tuple | None] | None:
        dist = self.model.dist
        if not self.plain() or not gives_many_at_once(dist):
            return None
        lo, hi = (float(v) for v in dist.support)

        def f(x: npt.NDArray, thetas: npt.NDArray) -> tuple | None:
            if not ((x >= lo).all() and (x <= hi).all()):
                return None
            params = tuple(thetas[:, [j]] for j in range(thetas.shape[1]))
            values, known = at_many(dist, names, x, params)
            return [v[:, 0] for v in values], ~known

        return f

    def _lr_at_an_edge(self, theta: npt.NDArray) -> bool:
        """Whether ``theta`` is where the distribution's own likelihood
        takes a limit its functions refuse to give (a Hypoexponential's
        rate rounded to 0 or infinity), which the lean one has not."""
        edge = getattr(self.model.dist, "_lr_at_an_edge", None)
        return edge is not None and edge(theta)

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

    def limit_nlls(self) -> Callable[..., dict] | None:
        """The family's own (``family._lr_limit_nlls``) or, for a location and
        scale family, the exponential law that its tail tends to where every
        unit is truncated on one side (``_lr_tails``)."""
        own = super().limit_nlls()
        if own is not None or not np.isfinite(self.model.surv_data.t).any():
            return own
        return functools.partial(tail_limit_nlls, dist=self.model.dist)

    def mp_neg_ll(self) -> Callable[[list], Any] | None:
        """The distribution's likelihood of the model's data at 50 digits
        (``neg_ll_at_50_digits``), at the model's offset, where
        the family gives its functions at 50 digits and the model has no
        zero inflation, limited failure proportion or hazard ratio (whose
        fitted parameters' own searches are ``ExtendedProblem``'s)."""
        m = self.model
        if (
            np.any(np.asarray(getattr(m, "hr", 1.0)) != 1.0)
            or float(m.f0) != 0.0
            or float(m.lfp_p) != 1.0
        ):
            return None
        base = neg_ll_at_50_digits(m.dist, m.surv_data)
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
        if self._lr_at_an_edge(theta):
            # (level there, or the likelihood is 0)
            return np.zeros(np.size(theta))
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

    def truncated(self) -> bool:
        """Whether any observation could only be seen in a window
        (``tl``, ``tr``)."""
        return bool(np.any(np.isfinite(self.model.surv_data.t)))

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

        inside = getattr(dist, "_lr_off_the_edge", None)

        def f(x: npt.NDArray, *theta: Any) -> Any:
            if inside is not None:
                theta = inside(theta)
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
                lean = (*terms, *windows, (m.gamma, m.f0, m.lfp_p), data)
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


#: Where the searches keep values of a parameter for their warnings: at the
#: side's key, one value, a value and more, or a parameter's name and value
_SAID_OF_A_SIDE = (
    "_lr_above",
    "_lr_open",
    "_lr_rejected",
    "_lr_unresolved",
    "_lr_far_stop",
)


@contextmanager
def said_in_the_callers_unit(
    searches: Any, name: str, key: tuple, value: float
) -> Iterator[float]:
    """Within it, what ``searches`` kept of the side ``key`` of parameter
    ``name`` for the engine's warnings is in the unit of the model that was
    asked, where these are of that model in a larger unit
    (``LikelihoodRatioMixin._lr_in_a_larger_unit``). It gives the side's
    ``value``, in that unit too where the warning says it: at an open side,
    or one whose profile rose above the fit. Elsewhere the engine checks the
    side at it."""
    model = searches.model
    if model._lr_unit() == 1.0:
        yield value
        return
    kept = {
        at: searches.__dict__[at]
        for at in _SAID_OF_A_SIDE
        if key in searches.__dict__.get(at, {})
    }
    own = model._lr_in_the_callers_unit
    for at, sides in kept.items():
        said = sides[key]
        if at == "_lr_far_stop":
            other, reached, *rest = said
            said = (other, own(other, reached), *rest)
        elif isinstance(said, tuple):
            said = (own(name, said[0]), *said[1:])
        else:
            said = own(name, said)
        searches.__dict__[at] = {**sides, key: said}
    try:
        told = "_lr_above" in kept or "_lr_open" in kept
        yield own(name, value) if told else value
    finally:
        searches.__dict__.update(kept)


#: The most that the negative log-likelihood may rise from the fit to where
#: the searches of functions start (``ParametricSearches._lr_of_functions``)
_LR_THE_SAME = 1e-7
#: ... and where they start further in (``dist._LR_INSIDE_THE_EDGE``)
_LR_AS_LIKELY = 1e-3


class ParametricSearches(EstimateAtOneHalf):
    """The likelihood-ratio searches of a plain :class:`Parametric`
    model ``model``, over its likelihood (``ParametricProblem``). The fit
    they start from is the model's, read as it is when asked; their
    caches are their own (``LikelihoodRatioMixin._lr_searches`` keeps
    them on the model)."""

    _psi_search_class = SplitStartSearch
    #: Whether an end is asked of the region's own lines (``_tail_region``),
    #: where the family runs off to a law that the level allows
    _BY_LINES = True

    def __init__(self, model: Any) -> None:
        self.model = model
        self._problem = ParametricProblem(model)

    def _lr_problem(self) -> ParametricProblem:
        return self._problem

    def _lr_extended(self) -> Any:
        return self.model._lr_extended()

    def _lr_said_times(self, t: npt.NDArray) -> list[float]:
        """``LikelihoodRatioSearches._lr_said_times``, in the unit of the
        model that was asked (``LikelihoodRatioMixin._lr_unit``)."""
        return super()._lr_said_times(t * self.model._lr_unit())

    def _lr_limits(self) -> list[tuple[float, float]]:
        """The engine's, but an end of the support whose likelihood is
        unbounded at its extreme observation is held on the estimate's side
        of the ridge before it (``_lr_ridges``). Past the ridge is another
        piece of the region, or none of it. A search over the ends that
        stepped across took the points there for its own path: the 99% lower
        bound on ``beta`` of 100 draws of a Beta(4, 6) was 0.495 for
        1.385."""
        limits = super()._lr_limits()
        for idx, (ridge, _) in self._lr_ridges().items():
            lo, hi = limits[idx]
            limits[idx] = (lo, ridge) if np.isfinite(hi) else (ridge, hi)
        return limits

    def _lr_one_by_one(self) -> bool:
        """Where the family has a least value of a parameter
        (``_lr_raw_neg_ll``)."""
        return hasattr(self.dist, "_LR_LEAST") or super()._lr_one_by_one()

    def _lr_raw_neg_ll(self, theta: npt.NDArray) -> float:
        """The engine's, ``nan`` where a parameter is below the least that
        its family has the searches go to (``dist._LR_LEAST``): a
        GeneralizedF's P, which is as good as 0 long before. Below the
        normal numbers a point counts as one that doubles do not hold
        (``precision.is_far``), and a bound there was given as infinite; and
        with a value at 0 itself the searches lose their scale."""
        for idx, least in getattr(self.dist, "_LR_LEAST", {}).items():
            if theta[idx] < least:
                return float("nan")
        return super()._lr_raw_neg_ll(theta)

    def _lr_ridges(self) -> dict[int, tuple[float, float]]:
        """``{index: (value, deviance)}``: for each end of the support that
        can meet an observation where the likelihood is unbounded
        (``_lr_able_ends``), the highest point of its profile between the
        estimate and that observation. The deviance rises to it, and falls
        without limit past it. A region at a lower critical value ends
        before it; one at a higher goes on to the observation. Where the
        profile still rises at the last double, that is the point, and its
        deviance the one it rises to (``_lr_through_one``). Kept for the
        estimate."""
        kept = self.__dict__.setdefault("_lr_ridges_kept", {})
        key = (
            np.asarray(self.params, dtype=float).tobytes(),
            id(self.surv_data),
        )
        if key not in kept:
            # (the walk to a ridge reads the limits without them)
            kept[key] = {}
            if getattr(self.dist, "_lr_unbounded", None) is not None:
                found: dict[int, tuple[float, float]] = {}
                # (one whose other end has run off needs that one's first)
                order = sorted(self._lr_able_ends(), key=self._lr_other_is_off)
                with ignoring_warnings(), np.errstate(all="ignore"):
                    for idx in order:
                        found[idx] = self._lr_ridge(idx, found)
                kept[key] = found
        return kept[key]

    def _lr_other_is_off(self, idx: int) -> bool:
        """Whether the estimate has the end of the support that is not
        ``idx`` further than 100 ranges of the data from it: on its way to
        infinity."""
        ends = self.dist.support_param_index
        theta = np.asarray(self.params, dtype=float)
        far = abs(theta[ends[1]] - theta[ends[0]])
        other = ends[1] if idx == ends[0] else ends[0]
        return other not in self._user_fixed_idx() and bool(
            far > 100.0 * np.ptp(self.surv_data.x)
        )

    def _lr_ridge(
        self, idx: int, ridges: dict[int, tuple[float, float]]
    ) -> tuple[float, float]:
        """The ridge of the end ``idx`` (``_lr_ridges``): its profile is
        followed from the estimate towards the observation, in steps of a
        factor of ``exp(0.5)`` in the distance, each minimum over the other
        parameters found from the last (``_lr_least_near``). A search free
        to go further finds the unbounded likelihood of the other end, or
        that past the ridge.

        From an estimate whose other end has run off, the fits with that
        end near the data are followed too, no nearer than its own ridge
        (``ridges``), and the profile is the lower of the two: near the
        observation they can fit better, and be lower at their highest (2.84
        for more than 3.84 on 40 left-censored draws)."""
        theta = np.asarray(self.params, dtype=float)
        lo, hi = self._problem.support_limits()[idx]
        at, inward = (hi, -1.0) if np.isfinite(hi) else (lo, 1.0)
        coords, _ = self._lr_coords()
        held = self._user_fixed_idx()
        free = [j for j in range(len(theta)) if j != idx and j not in held]

        def value(gap: float) -> float:
            return at + inward * float(np.exp(gap))

        other = self.dist.support_param_index[1 - idx % 2]
        limits: dict[int, tuple[float, float]] = {}

        def least(gap: float, u: tuple) -> tuple[float, tuple]:
            """The lowest of the paths from ``u``, and all of them;
            ``inf`` where the likelihood is not defined on one."""
            th = theta.copy()
            th[idx] = value(gap)
            found = [
                self._lr_least_near(th, free, v, limits if k else {})
                for k, v in enumerate(u)
            ]
            f = [f for f, _ in found]
            f_min = min(f) if np.all(np.isfinite(f)) else np.inf
            return f_min, tuple(v for _, v in found)

        gap = float(np.log(abs(at - theta[idx])))
        # (nearer, the distance is a few doubles)
        last = float(np.log(8.0 * np.spacing(max(abs(at), abs(theta[idx])))))
        start = [coords[j].to_u(theta[j]) for j in free]
        u: tuple = (np.array(start, dtype=float),)
        if idx in self.dist.support_param_index and self._lr_other_is_off(idx):
            near = theta.copy()
            near[[j for j in free if j != other]] = 1.5
            lo, hi = self._problem.support_limits()[other]
            spread = 0.5 * float(np.ptp(self.surv_data.x))
            near[other] = hi - spread if np.isfinite(hi) else lo + spread
            u += (np.array([coords[j].to_u(near[j]) for j in free]),)
            if other in ridges:
                edge = coords[other].to_u(ridges[other][0])
                inside = coords[other].to_u(near[other]) < edge
                limits[free.index(other)] = (
                    (-np.inf, edge) if inside else (edge, np.inf)
                )
        f, v = least(gap, u)
        if not np.isfinite(f):
            u = u[:1]
            f, v = least(gap, u)
        u = v
        walked = [(gap, f, u)]
        top = 0
        while gap > last:
            gap = max(gap - _RIDGE_STEP, last)
            f, u = least(gap, u)
            if not np.isfinite(f) or f < walked[top][1] - _RIDGE_FALL:
                break
            walked.append((gap, f, u))
            if f > walked[top][1]:
                top = len(walked) - 1
        gap, f, u = walked[top]
        if walked[-1][0] == last and value(gap) == value(last):
            # (the last steps can be one double)
            th = theta.copy()
            th[idx] = value(gap)
            f = max(f, min(self._lr_through_one(idx, th, free, v) for v in u))
        elif 0 < top < len(walked) - 1:
            found = minimize_scalar(
                lambda g: -least(g, u)[0],
                bounds=(walked[top + 1][0], walked[top - 1][0]),
                method="bounded",
                options={"xatol": 1e-4},
            )
            if -found.fun > f:
                gap, f = float(found.x), -float(found.fun)
        nearest = value(gap) if top else float(theta[idx])
        return nearest, 2.0 * (f - self._lr_reference_nll())

    def _lr_through_one(
        self, idx: int, theta: npt.NDArray, free: list[int], u: npt.NDArray
    ) -> float:
        """The least negative log-likelihood with the end ``idx`` as near its
        observation as in ``theta`` and its shape 1, where the density there
        is finite: the height of a ridge whose profile still rises at the
        last double. The likelihood is without limit past that shape, and
        the profile's falls to it as the distance does, but on 400 draws not
        before the doubles end: 6.35 there, for a ridge of 7.24. ``-inf``
        where the shape is at 1 already, or held."""
        shape = 0 if idx == self.dist.support_param_index[0] else 1
        if shape not in free:
            return -np.inf
        k = free.index(shape)
        if not self._lr_coords()[0][shape].from_u(u[k]) > 1.0:
            return -np.inf
        theta = theta.copy()
        theta[shape] = 1.0
        rest = [j for j in free if j != shape]
        return self._lr_least_near(theta, rest, np.delete(u, k), {})[0]

    def _lr_least_near(
        self,
        theta: npt.NDArray,
        free: list[int],
        u: npt.NDArray,
        limits: dict[int, tuple[float, float]],
    ) -> tuple[float, npt.NDArray]:
        """The least negative log-likelihood over the parameters ``free``,
        the others held at ``theta``, on the slope down from ``u`` (their
        search coordinates), and where it is: found in moves of at most
        one unit of each, so that it does not step across a rise, and
        within ``limits``, by position in ``free``."""
        if not free:
            return float(self._lr_neg_ll(theta)), u
        coords, _ = self._lr_coords()

        def obj(v: npt.NDArray) -> float:
            theta[free] = [coords[j].from_u(x) for j, x in zip(free, v)]
            # (not ``_lr_neg_ll``, which gives none below the fit's own: from
            # a fit short of its maximum the walk has to go there)
            nll = float(self._lr_raw_neg_ll(theta))
            return nll if np.isfinite(nll) else np.inf

        box = [limits.get(k, (-np.inf, np.inf)) for k in range(len(free))]
        f = np.inf
        for _ in range(_RIDGE_MOVES):
            res = minimize(
                obj,
                u,
                method="L-BFGS-B",
                bounds=[
                    (max(v - 1.0, lo), min(v + 1.0, hi))
                    for v, (lo, hi) in zip(u, box)
                ],
                options={"ftol": 1e-12, "gtol": 1e-5},
            )
            moved = float(np.max(np.abs(res.x - u)))
            f, u = float(res.fun), res.x
            if moved < 0.999:
                break
        return f, u

    def _profile_neg_ll(
        self,
        idx: int,
        value: Any,
        path: Any = None,
        only: list[npt.NDArray] | None = None,
    ) -> float:
        """The engine's, or that of the family's limit with the end of its
        support on the other side at infinity (``_lr_far_neg_ll``), where
        that fits better: the least over the other parameters is then not
        at any value of them, and the nearest that double precision can
        read left an 80% upper bound on ``b`` open. Not solved where the
        engine's least has that end within 100 ranges of the data."""
        least = super()._profile_neg_ll(idx, value, path, only)
        far = getattr(self.dist, "_lr_far_neg_ll", None)
        if self._user_fixed_idx():
            return least
        if far is None:
            # (the walked searches have ``TailRegion.members`` for it)
            if only is None and self._BY_LINES:
                least = self._lr_not_short(idx, value, path, least)
            return least
        coords, _ = self._lr_coords()
        if (
            path is not None
            and path.w
            and path.w[-1] == coords[idx].to_u(value)
        ):
            other = self.dist.support_param_index[1 - idx % 2]
            free = [j for j in range(len(self.params)) if j != idx]
            ends = self.params[list(self.dist.support_param_index)]
            at = coords[other].from_u(path.u[-1][free.index(other)])
            times = self.surv_data.x
            if abs(at - ends[1 - idx % 2]) < 100.0 * np.ptp(times):
                return least
        end = self.dist.support_param_index[idx % 2]
        near = 0.0
        if end in self._lr_ridges():
            at = self._problem.support_limits()[end]
            at = at[1] if np.isfinite(at[1]) else at[0]
            near = abs(at - self._lr_ridges()[end][0])
        beyond = float(far(self.surv_data, idx, float(value), near))
        return beyond if beyond < least else least

    def _lr_not_short(
        self, idx: int, value: Any, path: Any, least: float
    ) -> float:
        """The profile's ``least``, or a lower one from a look along the other
        parameter (``_lr_tails.tail_start``), which the point on the ``path``
        then has."""
        found = tail_start(self, float(value), idx)
        if found is None or not found[0] < least - _LR_THE_SAME:
            return least
        coords, _ = self._lr_coords()
        start = np.array([coords[1 - idx].to_u(found[1])])
        mark = None if path is None else len(path.w)
        lower = super()._profile_neg_ll(idx, value, path, [start])
        if not lower < least:
            if path is not None:
                del path.w[mark:], path.u[mark:], path.f[mark:]
            return least
        if mark and path.w[mark - 1] == path.w[-1] and mark < len(path.w):
            del path.w[mark - 1], path.u[mark - 1], path.f[mark - 1]
        return lower

    def _lr_param_side(self, idx: int, crit: float, direction: Any) -> float:
        """The engine's. The side of an end of the support that is still
        below ``crit`` at its ridge (``_lr_ridges``) goes on to the extreme
        observation, and is that. Where the level allows an exponential law
        that the family tends to, the side is asked of the region's own lines
        first (``_lr_tail_side``), and the engine's walk is not made."""
        value = self._lr_tail_side(idx, crit, direction)
        if value is not None:
            return value
        value = super()._lr_param_side(idx, crit, direction)
        if self._lr_level_to_the_edge(idx, crit, direction):
            key = self._lr_key(idx, crit, direction)
            for kept in ("_lr_open", "_lr_rejected"):
                self.__dict__[kept].pop(key)
        value = self._lr_not_left_open(idx, crit, direction, value)
        if crit > 0 and idx in self._lr_reached_ends(crit):
            lo, hi = self._problem.support_limits()[idx]
            if (direction > 0) == bool(np.isfinite(hi)):
                value = hi if direction > 0 else lo
                self.__dict__["_lr_sides"][
                    self._lr_key(idx, crit, direction)
                ] = value
        # (a bound on Q is one that a function's searches start from too)
        if idx == 2 or (idx < 2 and self.__dict__.get("_lr_reported")):
            theirs = self._lr_ranges_on_limits(idx, crit)
            value = _joined(value, 1 if direction > 0 else 0, theirs)
        if np.isfinite(value) and idx in self._lr_endless(crit):
            value = np.inf if direction > 0 else -np.inf
        return value

    def _lr_tail_side(
        self, idx: int, crit: float, direction: Any
    ) -> float | None:
        """A side of a parameter's interval where the level allows an
        exponential law that the family tends to: its first crossing
        (``_tail_region``), or, where it runs to such a law and there is none
        on the way, the edge. ``None`` where the engine is to be asked."""
        region = region_of(self) if self._BY_LINES and crit > 0 else None
        if region is None or not allows_a_law(self, crit):
            return None
        key = self._lr_key(idx, crit, direction)
        cache = self.__dict__.setdefault("_lr_sides", {})
        if key in cache:
            return cache[key]
        if self._lr_reference_deviance() > crit:
            # (the fit itself is outside: the engine says so)
            return None
        end = self._lr_measured(region, idx, crit, direction)
        way = float(np.sign(direction))
        if end is None and self._lr_limit_inside(
            idx, crit, way, self._lr_reference_nll()
        ):
            end = float(self._lr_coords()[0][idx].edge(way))
        if end is None:
            return None
        cache[key] = end
        # (nothing is left for the engine's own check to look at: a hair past
        # the crossing the deviance is above the level)
        self.__dict__.setdefault("_lr_param_checked", {})[key] = None
        return end

    def _lr_measured(
        self, region: Any, idx: int, crit: float, direction: Any
    ) -> float | None:
        """The crossing of a side by the region's lines, as the parameter."""
        way = float(np.sign(direction))
        turned = region.inverse and idx == 1
        at = region.crossing(idx, crit, -way if turned else way)
        return None if at is None else float(region.theta(at, at)[idx])

    def _lr_walked(self) -> ParametricSearches:
        """These searches without the lines (``_BY_LINES``), kept."""
        kept = self.__dict__.get("_lr_walked_kept")
        if kept is None:
            kept = self.__dict__["_lr_walked_kept"] = WalkedSearches(self)
        return kept

    def _lr_function_sides(
        self,
        psi: Callable[[npt.NDArray], float],
        free: list[int],
        crit: float,
        needs: tuple[bool, bool],
        ends: tuple[float, float],
        unsettled: set[float],
    ) -> tuple[float, float]:
        """The engine's. It starts from the points of the walks to the
        parameters' sides, and none is made to a side that is found by a line
        (``_lr_tail_side``): the bound is then asked of searches that walk to
        them all (``_lr_walked``)."""
        by_lines = self._BY_LINES and crit > 0 and region_of(self) is not None
        if by_lines and allows_a_law(self, crit):
            return self._lr_walked()._lr_function_sides(
                psi, free, crit, needs, ends, unsettled
            )
        return super()._lr_function_sides(
            psi, free, crit, needs, ends, unsettled
        )

    def _lr_not_left_open(
        self, idx: int, crit: float, direction: Any, value: float
    ) -> float:
        """``value``, or the crossing that the region's own lines have
        (``_tail_region``): of a side that the engine left open, or gave as
        the edge of the parameter's space though it runs to no law that the
        level allows."""
        key = self._lr_key(idx, crit, direction)
        coord = self._lr_coords()[0][idx]
        # (0 is an edge for a scale or a shape, and an ordinary location)
        at_edge = not np.isfinite(value) or (
            value == 0 and coord.kind != "identity"
        )
        region = region_of(self) if self._BY_LINES and crit > 0 else None
        if region is None or not (
            at_edge or key in self.__dict__.get("_lr_open", {})
        ):
            return value
        end = self._lr_measured(region, idx, crit, direction)
        if end is None:
            return value
        self._lr_settled(key)
        self.__dict__["_lr_sides"][key] = end
        self.__dict__.setdefault("_lr_param_checked", {})[key] = None
        return end

    def _lr_settled(self, key: tuple) -> None:
        """Forget what the walk had to say of a side that is known without
        it."""
        for kept in (
            "_lr_open",
            "_lr_rejected",
            "_lr_rejected_why",
            "_lr_far_stop",
            "_lr_above",
            "_lr_unresolved",
        ):
            self.__dict__.get(kept, {}).pop(key, None)

    def _lr_level_to_the_edge(
        self, idx: int, crit: float, direction: Any
    ) -> bool:
        """Whether a side that the engine left open, as the profile at 50
        digits is below ``crit`` where the doubles read a crossing
        (``_lr_check_root``), is shown to have no end: solved at 50 digits
        twice more, further on, the profile is level enough to stay below
        ``crit`` for as far as a double goes. The edge is then the bound. (A
        Weibull's ``beta`` towards 0 on left-truncated data, whose ``alpha``
        runs out of doubles on the way to a Pareto that ``crit`` allows.)"""
        from surpyval._likelihood_ratio import precision

        key = self._lr_key(idx, crit, direction)
        rejected = self.__dict__.get("_lr_rejected", {}).get(key)
        points = self.__dict__.get("_lr_points", {}).get(key)
        if (
            rejected is None
            or not points
            or key not in self.__dict__.get("_lr_open", {})
            or key in self.__dict__.get("_lr_rejected_why", {})
            or not rejected[1] < crit
        ):
            return False
        neg_ll, _ = self._lr_mp_neg_ll()
        coords, _ = self._lr_coords()
        if neg_ll is None or coords[idx].kind not in ("log", "neglog"):
            return False
        held = self._user_fixed_idx()
        free = [j for j in range(len(coords)) if j != idx and j not in held]
        at = coords[idx].to_u(rejected[0])
        theta = np.array(
            min(points, key=lambda v: abs(coords[idx].to_u(v[idx]) - at)),
            dtype=float,
        )
        found = []
        for by in _ON_BY:
            theta[idx] = coords[idx].from_u(at + direction * by)
            found.append(
                precision.deviance_at(neg_ll, theta, self.params, free, coords)
            )
        if not np.all(np.isfinite(found)):
            return False
        rise = max(found[1] - found[0], 0.0) / (_ON_BY[1] - _ON_BY[0])
        return bool(max(found) + rise * _LOG_RANGE < crit)

    def _lr_side_warnings(
        self, name: str, idx: int, crit: float, direction: Any, value: float
    ) -> None:
        """The engine's, and those of a family whose likelihood is
        unbounded where an end of its support meets an observation
        (``_lr_unbounded``, the 4-parameter Beta's), where the region
        reaches one. Nothing of an end that is brought back from over a
        gap (``_lr_gap``): it is not the end given."""
        if self._lr_gap(idx, crit, float(direction), float(value)) is not None:
            return
        why = getattr(self.dist, "_lr_unbounded", None)
        limits = self._problem.support_limits()
        if (
            why is not None
            and idx in self._lr_reached_ends(crit)
            and np.isfinite(value)
            and value in limits[idx]
        ):
            side = "upper" if direction > 0 else "lower"
            which = "smallest" if direction > 0 else "largest"
            warnings.warn(
                f"The likelihood-ratio {side} bound on '{name}' is the "
                f"{which} observation, "
                f"{self.model._lr_in_the_callers_unit(name, value):.6g}: "
                "the data do not exclude "
                f"any value up to it at this level. {why}",
                RuntimeWarning,
                stacklevel=caller_stacklevel(),
            )
            return
        key = self._lr_key(idx, crit, direction)
        with said_in_the_callers_unit(self, name, key, value) as said:
            super()._lr_side_warnings(name, idx, crit, direction, said)
        if why is not None and np.isfinite(value) and value != 0:
            self._warn_side_unbounded(name, idx, crit, direction, value)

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
        # An end held on its ridge, which is above ``crit``: no point of the
        # estimate's piece of the region has it there. (Where the region
        # reaches an observation, the bound says so.)
        nearest = path.u[int(np.argmin(np.abs(np.array(path.w) - w)))]
        reached = self._lr_reached_ends(crit)
        for end, (ridge, _) in self._lr_ridges().items():
            if end in free and not reached:
                gap = nearest[free.index(end)] - coords[end].to_u(ridge)
                if abs(gap) < 0.05:
                    return "guard", float("nan"), None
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

    def _lr_reached_ends(self, crit: float) -> list[int]:
        """The ends of the support on which the region at ``crit`` reaches
        a likelihood without limit: those whose ridge is below ``crit``
        (``_lr_ridges``). None at 0, where the region is the estimate."""
        if crit == 0:
            return []
        ridges = self._lr_ridges()
        return [idx for idx, (_, top) in ridges.items() if top < crit]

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
        unbounded (``_lr_reached_ends``). The points there have any value
        of the other parameters, so the region goes on past ``value``,
        which is where the profile followed from the estimate crosses.

        Not on a side that such points cannot pass. Where ``a`` alone can
        meet an observation, they have ``a`` there and ``alpha`` below 1:
        the far end of ``a``, and an upper end of ``alpha`` at 1 or more,
        are the region's. Where both ends can, the region that reaches one
        reaches the other from there, and no side is left."""
        ends, able = self._lr_reached_ends(crit), self._lr_able_ends()
        if not ends:
            return
        said = self.model._lr_in_the_callers_unit(name, value)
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
            f"{said:.6g}, which is where the profile followed from the "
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
        observation (``_lr_reached_ends``). The region
        then holds points of any likelihood, so the extreme of a function
        over it is not defined, as for an offset on the first failure
        (``ExtendedLikelihoodRatio._lr_corner``, whose bound is ``nan``)."""
        if (
            getattr(self.dist, "_lr_unbounded", None) is None
            or self._lr_extended() is not None
        ):
            return
        alpha_ci, bound = signed_side(alpha_ci, bound)
        ends = self._lr_reached_ends(critical_value(alpha_ci, bound))
        if not ends:
            return
        warnings.warn(
            "The likelihood-ratio region at this level reaches "
            + self._lr_on_observation(ends)
            + f", where the {self.dist.name} likelihood is unbounded (a shape "
            "below 1 makes the density infinite at an end of the support; "
            "Smith 1985). The data cannot rule out that degenerate fit at "
            f"this level, so the extreme of {what} over the region is not "
            "defined. The bound returned is over the fits short of that one, "
            "on the estimate's side of it. "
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

    def _lr_gap(
        self, idx: int, crit: float, way: float, end: float
    ) -> tuple[float, float] | None:
        """Where the walk to side ``way`` (-1 or 1) of parameter ``idx``'s
        interval, which ended at ``end``, went over values that the level
        rejects: the first of them, and a value in the range past them;
        else ``None``. The family finds the gap (``_lr_parameter_gap``),
        and no other family has one. Kept, as it is asked for twice."""
        find = getattr(self.dist, "_lr_parameter_gap", None)
        if find is None:
            return None
        kept = self.__dict__.setdefault("_lr_gaps_kept", {})
        key = (self._lr_key(idx, crit, way), end)
        if key not in kept:
            kept[key] = find(self.model, idx, crit, way, end)
        return kept[key]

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
                    self._lr_raw_neg_ll,
                    self._lr_limit_fits(),
                    most,
                    params,
                    self.surv_data,
                )
            if at is not None:
                start = copy.copy(self.model)
                start.params, start.hess_inv = at, None
                at = InsideSearches(start, self)
                at = at if at._lr_affordable(crit) else None
            kept[key] = at
        return kept[key]

    def _lr_of_functions(self) -> ParametricSearches:
        """The searches for a bound on a function: these, but for a fit
        with a parameter so close to the edge of its space that its
        coordinate does not tell it from the edge, where the family has no
        likelihood at the edge itself (``dist._LR_LEAST``). They start
        further in then (``dist._LR_FROM_THE_EDGE``), if the likelihood is
        the same there.

        By its edge a parameter is searched as its distance from a point
        outside the space (``_LRCoord``). With that point 46,350 away, a
        GeneralizedF's P of 1e-11 rounded to 0: the likelihood at the start
        itself was ``nan``, no search took a step, and the bound was
        ``nan``. (A parameter's own bound is walked to, and is as good or
        better from the fit.)

        They start further in still (``dist._LR_INSIDE_THE_EDGE``) where the
        fit is about as likely there: how near the edge it stopped is up to
        the rounding, and from beside it a search can end short."""
        inside = getattr(self.dist, "_LR_INSIDE_THE_EDGE", {})
        inwards = getattr(self.dist, "_LR_FROM_THE_EDGE", {})
        params = np.asarray(self.params, dtype=float)
        nearest = (*inside.items(), *inwards.items())
        if not any(params[idx] < value for idx, value in nearest):
            return self
        if self._lr_extended() is not None:
            return self
        key = (params.tobytes(), id(self.surv_data))
        kept = self.__dict__.get("_lr_of_functions_kept")
        if kept is None or kept[0] != key:
            at = self._lr_further_in(params, inside)
            if at is None:
                at = self._lr_told_from_edge(params, inwards)
            found = self
            if at is not None:
                start = copy.copy(self.model)
                start.params = at
                found = ParametricSearches(start)
            kept = self.__dict__["_lr_of_functions_kept"] = (key, found)
        return kept[1]

    def _lr_further_in(
        self, params: npt.NDArray, inside: dict[int, float]
    ) -> npt.NDArray | None:
        """``params`` with those below their values ``inside`` moved there,
        or ``None`` where that is less likely by ``_LR_AS_LIKELY``."""
        at = np.array(params, dtype=float)
        for idx, value in inside.items():
            if idx not in self._user_fixed_idx() and params[idx] < value:
                at[idx] = value
        if np.array_equal(at, params):
            return None
        rise = self._lr_neg_ll(at) - self._lr_neg_ll(params)
        return at if rise <= _LR_AS_LIKELY else None

    def _lr_told_from_edge(
        self, params: npt.NDArray, inwards: dict[int, float]
    ) -> npt.NDArray | None:
        """``params`` with those moved to their values ``inwards`` that
        their coordinates do not tell from the edge of their space, or
        ``None`` where there is none or the likelihood is lower there."""
        at = np.array(params, dtype=float)
        coords = self._lr_coords()[0]
        for idx, value in inwards.items():
            if idx in self._user_fixed_idx() or not params[idx] < value:
                continue
            told = coords[idx].from_u(coords[idx].to_u(params[idx]))
            if told < self.dist._LR_LEAST[idx]:
                at[idx] = value
        if np.array_equal(at, params):
            return None
        rise = self._lr_neg_ll(at) - self._lr_neg_ll(params)
        return at if rise <= _LR_THE_SAME else None

    def _lr_on_limits(self, crit: float) -> list:
        """The parts of the region at ``crit`` that are on limits of the
        family (``dist._lr_limit_regions``), each of which gives the ranges
        of a function over it (``ranges``) and of a parameter
        (``ranges_of``). Kept for each level. No other family than the
        GeneralizedF has them."""
        find = getattr(self.dist, "_lr_limit_regions", None)
        if find is None or not crit > 0 or len(self._user_fixed_idx()):
            return []
        params = np.asarray(self.params, dtype=float)
        key = (params.tobytes(), id(self.surv_data), float(crit))
        kept = self.__dict__.setdefault("_lr_on_limits_kept", {})
        if key not in kept:
            with np.errstate(all="ignore"):
                kept[key] = find(
                    self._lr_raw_neg_ll,
                    self._lr_reference_nll() + crit / 2.0,
                    params,
                    self.surv_data,
                )
        return kept[key]

    def _lr_ranges_on_limits(
        self, idx: int, crit: float
    ) -> list[tuple[float, float]]:
        """The ranges of one of the first three parameters (``idx``) over
        the parts of the region on limits of the family (``_lr_on_limits``).
        Kept, as each side of a bound asks for them."""
        pieces = self._lr_on_limits(crit)
        params = np.asarray(self.params, dtype=float)
        key = (params.tobytes(), id(self.surv_data), float(crit), idx)
        kept = self.__dict__.setdefault("_lr_ranges_on_limits_kept", {})
        if key not in kept:
            with np.errstate(all="ignore"):
                kept[key] = [r for p in pieces for r in p.ranges_of(idx)]
        return kept[key]

    def _lr_endless(self, crit: float) -> tuple[int, ...]:
        """The parameters of which the level ``crit`` allows every value, in
        a limit of the family (``dist._lr_endless``): a side of one has no
        end, though a search from the fit can stop where the others are not
        in that limit. Kept for each level. No other family than the
        GeneralizedF has one."""
        find = getattr(self.dist, "_lr_endless", None)
        if find is None or not crit > 0 or len(self._user_fixed_idx()):
            return ()
        params = np.asarray(self.params, dtype=float)
        key = (params.tobytes(), id(self.surv_data), float(crit))
        kept = self.__dict__.setdefault("_lr_endless_kept", {})
        if key not in kept:
            with np.errstate(all="ignore"):
                kept[key] = find(
                    self._lr_raw_neg_ll,
                    self._lr_reference_nll() + crit / 2.0,
                    params,
                    self.surv_data,
                )
        return kept[key]

    def _lr_out_to_the_limits(
        self,
        psi_of: Callable[[npt.NDArray], float],
        crit: float,
        ends: tuple[float, float],
        found: tuple[float, float],
    ) -> tuple[float, float]:
        """The bounds ``found`` on ``psi_of``, taken out to its ranges over
        the family's limits (``_lr_on_limits``) where those go further. An
        end can only move outwards, to a value that a law in the region has,
        so it is short of the region's or on it, never past it."""
        if not np.isfinite(found).any():
            return found
        # (not of an inside search's budget)
        token = ON_STEP.set(None)
        try:
            pieces = self._lr_on_limits(crit)
            if not pieces:
                return found

            def psi(theta: npt.NDArray) -> float:
                return min(max(float(psi_of(theta)), ends[0]), ends[1])

            with np.errstate(all="ignore"):
                theirs = [r for p in pieces for r in p.ranges(psi)]
        finally:
            ON_STEP.reset(token)
        return _joined(found[0], 0, theirs), _joined(found[1], 1, theirs)

    def _cb_lr_psi_bounds(
        self,
        psi_of: Callable[[npt.NDArray], float],
        free: list[int],
        crit: float,
        want_lower: bool,
        want_upper: bool,
        ends: tuple[float, float],
        *region: Any,
        **options: Any,
    ) -> tuple[float, float]:
        """``EstimateAtOneHalf._cb_lr_psi_bounds``, taken out to the family's
        limits (``_lr_out_to_the_limits``)."""
        found = super()._cb_lr_psi_bounds(
            psi_of,
            free,
            crit,
            want_lower,
            want_upper,
            ends,
            *region,
            **options,
        )
        return self._lr_out_to_the_limits(psi_of, crit, ends, found)

    def _lr_lines(self, crit: float) -> tuple[Any, tuple[bool, bool]] | None:
        """Where the level allows an exponential law that the family tends to:
        what finds the ends of a quantile and of the survival along their
        lines (``_tail_region``), and whether the location, and with it every
        one of them, has no end below, and above (the corollary to Theorem 1
        of ``docs/proofs/truncated.rst``)."""
        if not (self._BY_LINES and crit > 0) or region_of(self) is None:
            return None
        if not allows_a_law(self, crit):
            return None
        best = self._lr_reference_nll()
        low, high = (
            self._lr_limit_inside(0, crit, d, best)
            and self._lr_param_side(0, crit, d)
            == self._lr_coords()[0][0].edge(d)
            for d in (-1.0, 1.0)
        )
        return region_of(self), (low, high)

    def _lr_by_lines(
        self,
        ends: list[list[float | None]],
        bound: str,
        ask: Callable[[list[int], list], npt.NDArray],
        unsettled: list[tuple[int, float]] | None,
    ) -> npt.NDArray:
        """The bounds ``ends`` (a lower and an upper one of each), those that
        are ``None`` as the shared search ``ask`` gives them, with its
        warnings."""
        sides = {"two-sided": (0, 1), "lower": (0,)}.get(bound, (1,))
        out = np.array(
            [[np.nan if e[k] is None else e[k] for k in sides] for e in ends],
            dtype=float,
        )
        left = [
            i for i, e in enumerate(ends) if any(e[k] is None for k in sides)
        ]
        if left:
            unsure: list[tuple[int, float]] = []
            found = np.reshape(ask(left, unsure), (len(left), len(sides)))
            for row, i in enumerate(left):
                for column, k in enumerate(sides):
                    if ends[i][k] is None:
                        out[i, column] = found[row, column]
                        side = -1.0 if k == 0 else 1.0
                        if unsettled is not None and (row, side) in unsure:
                            unsettled.append((i, side))
        return out if bound == "two-sided" else out[:, 0]

    def _cb_lr_at(
        self,
        t: Any,
        on: str,
        crit: float,
        bound: str,
        unsettled: list[tuple[int, float]] | None = None,
    ) -> Any:
        """The engine's; but where the region has no end, as the level allows
        a law that the family runs off to, the survival (and what is made of
        it) by its own lines (``_lr_lines``)."""
        survival = on in ("sf", "R", "ff", "F", "Hf")
        lines = self._lr_lines(crit) if survival else None
        if lines is None:
            return super()._cb_lr_at(t, on, crit, bound, unsettled)
        region, (low, high) = lines
        times = np.atleast_1d(np.asarray(t, dtype=float)).ravel()
        name = {"R": "sf", "F": "ff"}.get(on, on)
        ends: list[list[float | None]] = []
        for time in times:
            with np.errstate(all="ignore"):
                y = float(np.log(time)) if region.log else float(time)
            if not np.isfinite(y):
                ends.append([None, None])
                continue
            # (the survival rises with the location)
            pair = [
                (
                    region.function(self.dist, name, way * np.inf)
                    if opened
                    else region.share_end(y, crit, way)
                )
                for way, opened in ((1.0, low), (-1.0, high))
            ]
            for k, opened in enumerate((low, high)):
                if not opened and pair[k] is not None:
                    pair[k] = region.function(self.dist, name, pair[k])
            ends.append(pair if name == "sf" else pair[::-1])
        ask = super()._cb_lr_at
        return self._lr_by_lines(
            ends,
            bound,
            lambda left, unsure: ask(times[left], on, crit, bound, unsure),
            unsettled,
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
        """The engine's; but quantiles, and the mean of a law on the whole
        line (which is one of its quantiles), as in ``_cb_lr_at``."""
        lines = self._lr_lines(crit) if what in ("qf", "mean") else None
        if lines is None or (what == "mean" and lines[0].log):
            return super()._summary_cb_lr_at(
                fns, crit, bound, what, scale, unsettled
            )
        region, opened = lines
        ends: list[list[float | None]] = []
        for f in fns:
            with np.errstate(all="ignore"):
                z = float(f(region.theta(0.0, 0.0)))
                z = float(np.log(z)) if region.log else z
            pair: list[float | None] = [None, None]
            for k, way in enumerate((-1.0, 1.0)):
                end = way * np.inf if opened[k] else None
                if end is None and np.isfinite(z):
                    end = region.time_end(z, crit, way)
                    if end is not None and region.log:
                        # (an end past the last double is not "no end")
                        end = float(np.clip(end, LN_TINY, LN_MAX))
                if end is not None and region.log:
                    end = float(np.exp(end))
                pair[k] = end
            ends.append(pair)
        ask = super()._summary_cb_lr_at
        return self._lr_by_lines(
            ends,
            bound,
            lambda left, unsure: ask(
                [fns[i] for i in left], crit, bound, what, scale, unsure
            ),
            unsettled,
        )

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


class WalkedSearches(ParametricSearches):
    """The searches of ``ParametricSearches`` by the engine's walks alone, for
    the bounds that no line gives (``ParametricSearches._lr_walked``)."""

    _BY_LINES = False

    def __init__(self, asked: ParametricSearches) -> None:
        super().__init__(asked.model)
        #: The searches whose parameters' sides the region is taken within
        self._asked = asked

    def _lr_level_to_the_edge(
        self, idx: int, crit: float, direction: Any
    ) -> bool:
        """``ParametricSearches._lr_level_to_the_edge``, without the digits
        where the region's lines have the side already."""
        known = self._asked._lr_tail_side(idx, crit, direction)
        if known is None:
            return super()._lr_level_to_the_edge(idx, crit, direction)
        key = self._lr_key(idx, crit, direction)
        return (
            key in self.__dict__.get("_lr_rejected", {})
            and key in self.__dict__.get("_lr_open", {})
            and known == self._lr_coords()[0][idx].edge(np.sign(direction))
        )

    def _cb_lr_psi_bounds(
        self,
        psi_of: Callable[[npt.NDArray], float],
        free: list[int],
        crit: float,
        want_lower: bool,
        want_upper: bool,
        ends: tuple[float, float],
        *region: Any,
        **options: Any,
    ) -> tuple[float, float]:
        """``ParametricSearches._cb_lr_psi_bounds``, taken out to the extreme
        that the region's own look around has (``TailRegion.extreme``), as the
        walks do not reach all of its far corners: a GumbelLEV's lower hazard
        was 6e-11 for 0. A side can only move outwards, to a value that the
        level allows."""
        unsettled: set[float] = set()
        found = super()._cb_lr_psi_bounds(
            psi_of,
            free,
            crit,
            want_lower,
            want_upper,
            ends,
            *region,
            **{**options, "unsettled": unsettled},
        )
        around = region_of(self)
        out = list(found)
        if around is not None:
            corners = [
                around.of(
                    np.array(
                        [
                            self._asked._lr_param_side(j, crit, d)
                            for j in (0, 1)
                        ]
                    )
                )
                for d in (-1, 1)
            ]
            sides = [(min(v), max(v)) for v in zip(*corners)]
            for k, way in enumerate((-1.0, 1.0)):
                if not (want_lower, want_upper)[k]:
                    continue
                theirs = around.extreme(psi_of, crit, way, sides)
                if theirs is None:
                    continue
                value = min(max(theirs[0], ends[0]), ends[1])
                further = way * (value - out[k])
                same = _LR_THE_SAME * max(1.0, abs(value))
                if not further <= same:
                    out[k] = value
                    unsettled.discard(way)
                    if not theirs[1]:
                        unsettled.add(way)
                elif further >= -same:
                    # (two searches of different kinds agree)
                    unsettled.discard(way)
        if options.get("unsettled") is not None:
            options["unsettled"].update(unsettled)
        return out[0], out[1]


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

    def _lr_one_by_one(self) -> bool:
        """Where each likelihood is counted (``_within_budget``)."""
        return ON_STEP.get() is not None or super()._lr_one_by_one()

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
        ends: tuple[float, float],
        *region: Any,
        **options: Any,
    ) -> tuple[float, float]:
        """``ParametricSearches._cb_lr_psi_bounds``, each side within the
        budget, or ``nan``. The sides are searched one at a time where
        there is a budget, so that a side is the same whether the other is
        asked for or not."""
        ask = super(ParametricSearches, self)._cb_lr_psi_bounds
        region = (ends, *region)
        if self._budget is None:
            found = ask(
                psi_of, free, crit, want_lower, want_upper, *region, **options
            )
            return self._lr_out_to_the_limits(psi_of, crit, ends, found)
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
        return self._lr_out_to_the_limits(psi_of, crit, ends, (out[0], out[1]))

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


def _joined(end: float, side: int, ranges: list[tuple[float, float]]) -> float:
    """The ``end`` of a bound on ``side`` (0 lower, 1 upper), taken out to
    those of ``ranges``, of values that the level allows too, where the two
    meet and it is further by more than the searches' own precision."""
    sign = 1.0 if side else -1.0
    # (each from the nearest on: one can join the next)
    for pair in sorted(ranges, key=lambda pair: sign * pair[1 - side]):
        theirs, other = pair[side], pair[1 - side]
        if not (np.isfinite(end) and sign * (end - other) >= 0):
            continue
        if np.isinf(theirs) or sign * (theirs - end) > 1e-4 * abs(
            theirs - other
        ):
            end = float(theirs)
    return end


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


#: A bound that is a time is searched for in a larger unit where every age
#: is below this (``_lr_in_a_larger_unit``)
_SMALL_AGES = 1.0


def kind_is_solved(kind: str) -> bool:
    """Whether bounds of ``kind`` can be solved directly
    (``LikelihoodRatioMixin._lr_solved``): on a parameter, a quantile, and
    what rises or falls with the standard value alone."""
    return kind in ("param", "qf", "sf", "R", "ff", "F", "Hf")


class LikelihoodRatioMixin:
    """The likelihood-ratio bounds of a :class:`Parametric` model, which
    inherits this: each asks the model's searches (``_lr_searches``, or
    ``_lr_extended``'s for an offset, limited-failure, zero-inflated or
    hazard-ratio model, which ``_lr_searches`` hands on to)."""

    if TYPE_CHECKING:
        params: npt.NDArray
        _is_fixed_param: Callable[[str], bool]
        _user_fixed_idx: Callable[[], Any]
        _resolve_param_name: Callable[[str], tuple[bool, int]]
        param_map: dict[str, int]
        rescale_time: Callable[..., Any]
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

    def _lr_in_a_larger_unit(self, kind: str) -> tuple[Any, float] | None:
        """This model with its times divided by a power of two (so that the
        ages keep their digits), and that number, for the bounds of ``kind``
        that depend on the unit of time where every age is below
        ``_SMALL_AGES``; ``None`` elsewhere, and where nothing depends on it.

        The searches hold a bound that they look for on its own scale to
        parts of itself, and to parts of 1 where it is below 1. So on ages
        about 1e-6 they took places far from the end for the end (#2535).
        That is a quantile, the mean and a parameter that is a time, on the
        whole line, with an offset, or with ends of the support that are
        parameters: above a known start they are searched for in logs, which
        have no unit. So is all that depends on such a parameter: a survival
        with sigma held is walked along mu. And it is a density or a hazard of
        any family where a single parameter is searched along.

        Only for the package's own distributions, by their class: a
        distribution of the user's own that is made from one of them has its
        roles, but not its functions, and the model on another clock is
        rebuilt by its name."""
        from .fitters.concave import family_of

        if self.method != "MLE" or getattr(self.dist, "discrete", False):
            return None
        # (a PromotionTime is ours if the law in it is)
        laws = (self.dist, getattr(self.dist, "latency", self.dist))
        if not all(family_of(law) for law in laws):
            return None
        rate = kind in ("hf", "df")
        start = float(self.dist.support[0])
        if not (rate or self.offset or not np.isfinite(start)):
            return None
        if getattr(self.dist, "_time_roles", None) is None:
            return None
        self._ensure_surv_data()
        ages = np.abs(np.asarray(self.surv_data.x, dtype=float))
        largest = float(np.max(ages, where=np.isfinite(ages), initial=0.0))
        if not 0.0 < largest < _SMALL_AGES:
            return None
        params = np.asarray(self.params, dtype=float)
        key = (
            params.tobytes(),
            float(self.gamma),
            float(self.lfp_p),
            float(self.f0),
            self._lr_hr(),
            id(self.surv_data),
        )
        kept = self.__dict__.get("_lr_larger_unit")
        if kept is None or kept[0] != key:
            unit = float(2.0 ** np.floor(np.log2(largest)))
            model = self.rescale_time(unit)
            # (what its warnings say is in the unit of this one)
            model.__dict__["_lr_said_in"] = unit
            found = model, unit
            kept = self.__dict__["_lr_larger_unit"] = key, found
        return kept[1]

    def _lr_unit(self) -> float:
        """The unit of this model's times in those of the model that was
        asked: 1, but for one that ``_lr_in_a_larger_unit`` made."""
        return float(self.__dict__.get("_lr_said_in", 1.0))

    def _lr_in_the_callers_unit(self, name: str, value: float) -> float:
        """``value`` of the parameter ``name`` as the warnings say it: in
        the unit of the model that was asked (``_lr_unit``)."""
        unit = self._lr_unit()
        if unit == 1.0:
            return value
        roles = dict(zip(self.dist.param_map, self.dist._time_roles))
        role = "time" if name == "gamma" else roles.get(name, "shape")
        if role == "log_time":
            return value + float(np.log(unit))
        return value * {"time": unit, "rate": 1.0 / unit}.get(role, 1.0)

    def _lr_summary_in_a_larger_unit(
        self,
        kind: str,
        args: Any,
        alpha_ci: float,
        bound: str,
        scale: tuple | None,
    ) -> npt.NDArray | None:
        """``_lr_summary`` of the model in a larger unit
        (``_lr_in_a_larger_unit``), or ``None``."""
        larger = self._lr_in_a_larger_unit(kind)
        if larger is None:
            return None
        model, unit = larger
        if kind in ("mrl", "rmst"):
            args = np.asarray(args, dtype=float) / unit
        if kind == "rmst":
            # (the one time that it is asked at is the end of the scale)
            scale = model._rmst_scale(float(args[0]))
        found = model._lr_summary(kind, args, alpha_ci, bound, scale)
        return np.asarray(found) * unit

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

    def _lr_solved(
        self, kind: str, at: Any, alpha_ci: float, bound: str
    ) -> tuple[npt.NDArray, npt.NDArray]:
        """The likelihood-ratio bounds that are solved directly
        (``surpyval.univariate._direct_lr``), asked for as
        ``_lr_closed_form``'s are, and which of them are left to the
        searches (all of them where the fit is not one of those)."""
        from surpyval.univariate._direct_lr import filled, for_model
        from surpyval.univariate._direct_zeros import zeros_of_model

        from ._shape_bounds import for_model as by_shape

        at = np.atleast_1d(np.asarray(at, dtype=object)).reshape(-1)
        n = len(at)
        solvable = self.method == "MLE" and kind_is_solved(kind)
        if bound not in BOUNDS or not solvable:
            return np.zeros(0), np.ones(n, dtype=bool)
        self._ensure_surv_data()
        if getattr(self, "surv_data", None) is None:
            return np.zeros(0), np.ones(n, dtype=bool)
        # (a covariance of another shape is refused, as the searches do)
        self._lr_searches()._lr_wald_cov()
        params = np.append(np.asarray(self.params, dtype=float), self.f0)
        key = (params.tobytes(), id(self.surv_data))

        def make() -> Any:
            kept = self.__dict__.get("_lr_direct")
            if kept is None or kept[0] != key:
                found: Any = None
                extended = self._lr_extended() if self.zi else None
                if extended is not None:
                    full = extended._lr_full_neg_ll
                    found = zeros_of_model(self, extended.params, full)
                else:
                    full = self._lr_searches()._lr_full_neg_ll
                    found = for_model(self, full) or by_shape(self, full)
                kept = self.__dict__["_lr_direct"] = key, found
            return kept[1]

        alpha_ci, side = signed_side(alpha_ci, bound)
        want = (side in ("two-sided", "lower"), side in ("two-sided", "upper"))
        crit = critical_value(alpha_ci, side)

        def solved(direct: Any) -> Any:
            if kind == "param":
                found = direct.parameter(at[0], crit, want)
                return found and tuple(np.array([end]) for end in found)
            asked, none = at.astype(float), np.zeros((n, 0))
            if kind == "qf":
                return direct.quantiles(asked, none, crit, want)
            on = {"R": "sf", "F": "ff"}.get(kind, kind)
            return direct.band(asked, none, on, crit, want)

        lower, upper, left = filled(make, crit, want, n, solved)
        if side == "two-sided":
            return np.column_stack([lower, upper]), left
        return (lower if want[0] else upper), left

    def _lr_solved_and(
        self,
        kind: str,
        at: Any,
        alpha_ci: float,
        bound: str,
        search: Callable[[npt.NDArray], Any],
    ) -> npt.NDArray | None:
        """The bounds of ``_lr_solved``, and those of ``search`` for the sides
        that are not solved; ``None`` where none is."""
        at = np.atleast_1d(np.asarray(at)).reshape(-1)
        out, left = self._lr_solved(kind, at, alpha_ci, bound)
        if not out.size or np.isnan(out).all():
            return None
        if left.any():
            rest = np.asarray(search(at[left]), dtype=float)
            out[left] = np.where(np.isnan(out[left]), rest, out[left])
        return out

    def _param_cb_lr(
        self, name: str, alpha_ci: float, bound: str
    ) -> npt.NDArray:
        """The family's own bound (``_lr_closed_form``), or the one solved
        directly (``_lr_solved``), or
        ``LikelihoodRatioSearches._param_cb_lr``, whose warnings say to
        check the bound with ``bound_check``."""
        from ._bound_check import advice

        own = self._lr_closed_form("param", [name], alpha_ci, bound)
        if own is not None:
            return np.ravel(own)
        out, left = self._lr_solved("param", [name], alpha_ci, bound)
        if not left.any():
            return np.ravel(out)
        rest = self._lr_rest_with_a_gap(name, alpha_ci, bound)
        if rest is not None:
            return rest._param_cb_lr(name, alpha_ci, bound)
        larger = self._lr_in_a_larger_unit("param")
        idx = self.param_map.get(name, len(self.params))
        roles = getattr(self.dist, "_time_roles", None) or ()
        is_time = name == "gamma" or roles[idx : idx + 1] == ("time",)
        if larger is not None and is_time:
            model, unit = larger
            return model._param_cb_lr(name, alpha_ci, bound) * unit
        with bound_as_asked(instead=advice(self, name, alpha_ci, bound)):
            out = self._lr_searches()._param_cb_lr(name, alpha_ci, bound)
            out = self._lr_up_to_a_gap(out, name, alpha_ci, bound)
            self._warn_may_be_short(
                out, f"on '{name}'", alpha_ci, bound, function=False
            )
        return out

    def _cb_lr(
        self,
        t: Any,
        on: str,
        alpha_ci: float,
        bound: str,
        solve: bool = True,
    ) -> Any:
        """The family's own bounds (``_lr_closed_form``), or those solved
        directly (``_lr_solved``, but not without ``solve``), or
        ``LikelihoodRatioSearches._cb_lr``, whose warnings say to check
        the bound with ``bound_check``."""
        from ._bound_check import function_advice

        if on in CB_ON:
            own = self._lr_closed_form(on, t, alpha_ci, bound)
            if own is not None:
                return own
        if on in CB_ON and solve:
            out = self._lr_solved_and(
                on,
                np.asarray(t, dtype=float),
                alpha_ci,
                bound,
                lambda rest: self._cb_lr(rest, on, alpha_ci, bound, False),
            )
            if out is not None:
                return out
        larger = self._lr_in_a_larger_unit(on)
        if larger is not None:
            model, unit = larger
            ages = np.asarray(t, dtype=float) / unit
            # (the check to make is of this model, at its own times)
            instead = function_advice(self, on, t, alpha_ci, bound)
            with bound_as_asked(instead=instead):
                found = model._cb_lr(ages, on, alpha_ci, bound)
            return found / unit if on in ("hf", "df") else found
        instead = function_advice(self, on, t, alpha_ci, bound)
        with bound_as_asked(instead=instead):
            searches = self._lr_searches()._lr_of_functions()
            out = searches._cb_lr(t, on, alpha_ci, bound)
            out = self._lr_out_to_a_second_range(
                out,
                lambda searches, crit: searches._cb_lr_at(
                    t, on, crit, "two-sided"
                ),
                (on, t),
                alpha_ci,
                bound,
            )
            out = self._ends_at_an_edge(out, bound)
            # Up to where the lives start (time 0) the function is known
            start = np.nan if self.offset else float(self.dist.support[0])
            asked = ~(np.ravel(np.asarray(t, dtype=float)) <= start)
            most = 1.0 if on in ("sf", "R", "ff", "F") else np.inf
            self._warn_may_be_short(
                out[asked], f"on {on}", alpha_ci, bound, most
            )
            if asked.any() and region_of(self._lr_searches()) is not None:
                ages = np.ravel(np.asarray(t, dtype=float))[asked]
                with np.errstate(all="ignore"):
                    here = np.ravel(getattr(self, on)(ages))
                self._warn_no_bound(
                    out[asked], here, f"on {on}", alpha_ci, bound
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
        out = (
            self._lr_searches()
            ._lr_of_functions()
            ._summary_cb_lr(fns, alpha_ci, bound, what, *args, **kwargs)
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
        out = self._ends_at_an_edge(out, bound)
        self._warn_may_be_short(out, f"on {what}", alpha_ci, bound)
        if region_of(self._lr_searches()) is not None:
            with np.errstate(all="ignore"):
                here = np.array([float(f(self.params)) for f in fns])
            self._warn_no_bound(out, here, f"on {what}", alpha_ci, bound)
        return out

    def _warn_no_bound(
        self,
        out: Any,
        here: npt.NDArray,
        where: str,
        alpha_ci: float,
        bound: str,
    ) -> None:
        """Warn of a bound that cannot be one, whatever way it came: with the
        estimate ``here`` outside of it, an upper end of 0 for a function that
        is above 0, or a lower one of infinity. For the location and scale
        families on data truncated on one side, whose region can run out to
        where doubles do not reach."""
        ends = np.asarray(out, dtype=float).reshape(len(here), -1)
        nowhere = np.full(len(here), np.nan)
        lower = ends[:, 0] if bound != "upper" else nowhere
        upper = ends[:, -1] if bound != "lower" else nowhere
        level, _ = signed_side(alpha_ci, bound)
        room = _SAME_END * np.abs(np.where(np.isfinite(here), here, 0.0))
        with np.errstate(all="ignore"):
            wrong = (lower == np.inf) | (upper == -np.inf)
            if where not in ("on qf", "on mean"):
                wrong |= upper == 0
            if level == alpha_ci or bound == "two-sided":
                # (not of a one-sided bound past one half: it is on the
                # estimate's other side)
                wrong |= (lower > here + room) | (upper < here - room)
        if not wrong.any():
            return
        warnings.warn(
            f"The likelihood-ratio bound {where}{side_text(alpha_ci, bound)} "
            f"for {int(wrong.sum())} of {len(here)} value(s) cannot be right: "
            "it leaves out the estimate, or its upper end is 0 or its lower "
            "one infinite. The region that the data allow runs further out "
            "there than its search could follow. Do not use it: "
            "method='bootstrap' gives a bound in its place.",
            RuntimeWarning,
            stacklevel=caller_stacklevel(),
        )

    def _lr_up_to_a_gap(
        self, out: Any, name: str, alpha_ci: float, bound: str
    ) -> Any:
        """The bounds ``out`` on parameter ``name``, an end that went over
        values that the level rejects brought back to the first of them: the
        walk out from the estimate goes in steps, and can step over a gap to a
        second range, near a limit of the family. A warning says that there is
        one. A walk that stopped at the gap itself is left as it is, and says
        no more than it did (``ParametricSearches._lr_gap``)."""
        if (
            not hasattr(self.dist, "_lr_parameter_gap")
            or self._lr_extended() is not None
            or self._is_fixed_param(name)
        ):
            return out
        level, side = signed_side(alpha_ci, bound)
        crit = critical_value(level, side)
        sides = {"two-sided": (-1.0, 1.0), "lower": (-1.0,)}.get(side, (1.0,))
        _, idx = self._resolve_param_name(name)
        searches = self._lr_searches()
        ends = np.array(out, dtype=float)
        for k, way in enumerate(sides):
            found = searches._lr_gap(idx, crit, way, float(ends[k]))
            if found is None:
                continue
            ends[k], within = found
            if state_of_checks(self) in PASSED_CHECKS:
                self._warn_apart(name, within, alpha_ci, bound)
        return ends

    def _lr_rest_with_a_gap(
        self, name: str, alpha_ci: float, bound: str
    ) -> Parametric | None:
        """The fit of a zero-inflated model's lives without its zeros
        (``_lr_without_zeros``), where the interval on the family's
        parameter ``name`` has a gap that its walk steps over
        (``_lr_up_to_a_gap``); else ``None``. The interval is the same:
        the zeros' likelihood is one of the share ``f0`` alone."""
        rest = self._lr_without_zeros()
        if rest is None or name not in rest.param_map:
            return None
        level, side = signed_side(alpha_ci, bound)
        crit = critical_value(level, side)
        ends = {"two-sided": (0.0, np.inf), "lower": (0.0,)}
        searches, idx = rest._lr_searches(), rest.param_map[name]
        for end in ends.get(side, (np.inf,)):
            way = 1.0 if end else -1.0
            if searches._lr_gap(idx, crit, way, end) is None:
                continue
            end = float(searches._lr_param_side(idx, crit, way))
            if searches._lr_gap(idx, crit, way, end) is not None:
                return rest
        return None

    def _lr_without_zeros(self) -> Parametric | None:
        """The fit of the lives above 0 of a zero-inflated model of a
        family whose intervals can have a gap (``_lr_parameter_gap``),
        kept; ``None`` for any other model, where the likelihood is not
        that of the lives times that of the zeros (a life censored from the
        left or truncated can be a zero), and where the two fits are not
        one verified maximum."""
        if (
            not hasattr(self.dist, "_lr_parameter_gap")
            or not self.zi
            or self.offset
            or self.lfp
            or self._lr_hr() != 1
            or self._user_fixed_idx()
        ):
            return None
        kept = self._lr_extended().__dict__
        if "_lr_without_zeros_kept" not in kept:
            kept["_lr_without_zeros_kept"] = self._fit_the_rest()
        return kept["_lr_without_zeros_kept"]

    def _fit_the_rest(self) -> Parametric | None:
        from surpyval.utils.no_maximum import quiet_maximum_warnings
        from surpyval.utils.surpyval_data import SurpyvalData

        self._ensure_surv_data()
        data = self.surv_data
        lives = np.asarray(data.x) != 0
        c = np.asarray(data.c)
        if (
            state_of_checks(self) not in PASSED_CHECKS
            or np.ndim(data.x) != 1
            or not np.isin(c, (0, 1)).all()
            or np.isfinite(np.asarray(data.t, dtype=float)).any()
        ):
            return None
        try:
            with ignoring_warnings(), quiet_maximum_warnings():
                rest = self.dist._fit_from_surpyval_data(
                    SurpyvalData(data.x[lives], c[lives], data.n[lives])
                )
        except (ValueError, ArithmeticError):
            return None
        same = np.allclose(rest.params, self.params, rtol=1e-3)
        passed = state_of_checks(rest) in PASSED_CHECKS
        return rest if passed and same else None

    def _warn_apart(
        self, name: str, within: float, alpha_ci: float, bound: str
    ) -> None:
        """Warn that the level allows values of parameter ``name`` past its
        bound that are not joined to its range, ``within`` one of them."""
        side = "" if bound == "two-sided" else f", bound={bound!r}"
        within = self._lr_in_the_callers_unit(name, within)
        warnings.warn(
            f"The likelihood-ratio bound on '{name}'"
            f"{side_text(alpha_ci, bound)} is the end of the range of values "
            "around the estimate, and this level also allows a separate "
            f"range further out, with {within:.6g} in it, near a simpler "
            f"model that the family tends to; bound_check({name!r}, "
            f"alpha_ci={alpha_ci:g}{side}, values=[{within:.6g}]) shows it.",
            RuntimeWarning,
            stacklevel=caller_stacklevel(),
        )

    def _ends_at_an_edge(self, out: Any, bound: str) -> Any:
        """``out``, a bound on a function, with an upper end above 1e300 as
        infinite and a lower one below 1e-300 as 0, for a family whose
        functions are read just off the edges of its parameters
        (``dist._lr_off_the_edge``): the region is open there, and its end is
        the function's at the least rate a double holds."""
        if out is None or not hasattr(self.dist, "_lr_off_the_edge"):
            return out
        out = np.array(out, dtype=float)
        lower = out[..., 0] if bound == "two-sided" else out
        upper = out[..., 1] if bound == "two-sided" else out
        if bound != "upper":
            lower[(lower > 0) & (lower < 1e-300)] = 0.0
        if bound != "lower":
            upper[upper > 1e300] = np.inf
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
        if apart and state_of_checks(self) in PASSED_CHECKS:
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
        unit = self._lr_unit()
        if at is not None and kind != "qf":
            at = np.asarray(at, dtype=float) * unit
        times = {"hf": 1.0 / unit, "df": 1.0 / unit}
        times |= dict.fromkeys(("qf", "mean", "mrl", "rmst"), unit)
        size = times.get(kind, 1.0)
        apart = [(i, near * size, far * size) for i, near, far in apart]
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
        function: bool = True,
    ) -> None:
        """Warn that the likelihood-ratio bound ``where``, ``out``, can be
        short of its region with nothing else to say so, and how to check
        it, on a family known for it (its ``_lr_can_be_short`` says when)
        and on a fit that a limit of the family is better than, or that ran
        off to one (``_below_a_limit``): the check after a search looks
        near the bound and within the limits the search had, so it cannot
        see it. A family says by ``_lr_function_can_be_short`` where the
        bounds on a ``function`` alone can be short, by the fit's
        parameters, for a model with an offset, a limited failure
        population or zero inflation. An end at the edge of its space
        (``_short_of_its_edge``) is not one that can be short, nor is a
        one-sided bound at one half, the estimate."""
        from ._bootstrap import _fixed

        if (alpha_ci == 0.5 and bound != "two-sided") or not np.any(
            _short_of_its_edge(out, bound, most)
        ):
            return
        if where in ("on qf", "on mean") and self._far_below(out, bound):
            warnings.warn(
                f"The likelihood-ratio bound {where}"
                f"{side_text(alpha_ci, bound)} has a lower end more than "
                f"{_FAR_BELOW:,.0f} ranges of the data below them: it is "
                "where the search stopped, and the end may be minus "
                "infinity. On truncated data the likelihood of a model with "
                "an offset can level off as the offset falls, and the lives "
                "outside the window, which this bound is on too, fall with "
                "it. Fix the offset if you know it (fixed={'gamma': value}).",
                RuntimeWarning,
                stacklevel=caller_stacklevel(),
            )
            return
        how = "short of the region's extreme"
        says = getattr(self.dist, "_lr_can_be_short", None)
        why = None if says is None else says(_fixed(self))
        says = getattr(self.dist, "_lr_function_can_be_short", None)
        if (
            why is None
            and function
            and says is not None
            # (a plain model's search parts them: ``SplitStartSearch``)
            and self._lr_extended() is not None
        ):
            why = says(self.params)
        if why is None:
            how, why = self._below_a_limit(alpha_ci, bound, how)
        if why is not None:
            self._warn_doubt(where, alpha_ci, bound, how, why)

    def _far_below(self, out: Any, bound: str) -> bool:
        """Whether a lower end of the bound ``out`` on a time of an offset
        model of truncated lives is so far below them (``_FAR_BELOW``) that
        it can only be where the search stopped. As the offset falls such a
        model can tend to a simpler one on the window (a ``Rayleigh`` to an
        exponential decay), and a quantile or the mean, which are those of
        all lives and not of the ones in the window, fall with it."""
        if not self.offset or bound == "upper":
            return False
        data = self.surv_data
        x = np.asarray(data.x, dtype=float)
        x = x[np.isfinite(x)]
        t = np.asarray(data.t, dtype=float)
        if x.size == 0 or not np.isfinite(t[..., 0]).any():
            return False
        low = np.asarray(out, dtype=float)
        low = low[..., 0] if bound == "two-sided" else low
        limit = x.min() - _FAR_BELOW * max(np.ptp(x), np.finfo(float).tiny)
        return bool(np.any(np.isfinite(low) & (low < limit)))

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
        local = state_of_checks(self) == "local maximum"
        if local:
            fits_better += " (see the fit's warning)"
        fits_better += ", and the "
        if self._lr_extended() is not None:
            if not local:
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
