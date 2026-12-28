"""The likelihood-ratio bounds of an offset, limited-failure-population or
zero-inflated model.

``ExtendedLikelihoodRatio`` runs the searches of ``LikelihoodRatioSearches``
over every fitted parameter of such a model -- the offset ``gamma``, the
distribution's own, the limited-failure proportion ``lfp_p`` and the
zero-inflation fraction ``f0`` -- in the order of the model's
``param_map``. A :class:`Parametric` model with any of the three hands
its ``param_cb``, ``cb``, ``quantile_cb``, ``mean_cb`` and ``mrl_cb``
with ``method="lr"`` to one, so that the bounds profile the extra
parameters as well, and bound them.

Two things differ from a plain model's searches:

- ``lfp_p`` and ``f0`` have a closed edge (``lfp_p = 1``, every unit can
  fail; ``f0 = 0``, none is dead on arrival) at which the model is the
  plain one, and their estimates can sit on it. A side of the interval
  towards the edge is the edge itself wherever the profile deviance there
  is within the critical value (``_lr_param_side``); with the estimate on
  the edge the other side is walked out in the parameter itself, where
  the deviance has curvature, rather than in its logit, which maps the
  edge to infinity.
- A function of time is the model's own (``sf`` with the extra mass and
  the offset), and at a time before the estimated offset it is at the
  edge of its range at the estimate but not over the whole region: its
  bound is searched from a point of the region where the offset is below
  that time (``_lr_edge_start.EdgeStartSearch``, every family's search).
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from copy import copy
from types import FunctionType
from typing import Any, cast

import autograd.numpy as np
import numpy as onp
import numpy.typing as npt
from scipy.optimize import brentq, minimize, minimize_scalar
from scipy.special import lambertw, ndtr

from surpyval._likelihood_ratio.check import warn_unsettled
from surpyval._likelihood_ratio.search import LR_RESOLVED as _LR_RESOLVED
from surpyval._likelihood_ratio.search import LR_UNREACHABLE as _LR_UNREACHABLE
from surpyval._likelihood_ratio.search import LikelihoodProblem, LimitFit
from surpyval._likelihood_ratio.search import LRCoord as _LRCoord
from surpyval._likelihood_ratio.search import LRPath as _LRPath
from surpyval._likelihood_ratio.search import critical_value, signed_side
from surpyval.univariate._lr_one_half import EstimateAtOneHalf
from surpyval.univariate.parametric._at_many import (
    at_many,
    gives_many_at_once,
)
from surpyval.univariate.parametric._lr_other_fit import ByPlace, further_side
from surpyval.univariate.parametric._lr_share_start import ShareStartSearch
from surpyval.univariate.parametric._since_entry import is_huge
from surpyval.utils.no_maximum import state_of_checks
from surpyval.utils.rows_as_read import known_to_have_failed
from surpyval.utils.share_window import FEW_DIGITS, log_alive
from surpyval.utils.validation import BOUNDS, CB_ON, check_option
from surpyval.utils.warnings import (
    caller_stacklevel,
    collecting_warnings,
    ignoring_warnings,
)

#: A profile deviance at the closed edge of ``lfp_p`` or ``f0`` below this
#: means the estimate is on the edge (``ExtendedLikelihoodRatio``): the
#: side away from it is walked out in the parameter itself.
_LR_ON_EDGE = 1e-3

#: The most points ``ExtendedLikelihoodRatio._towards_limit`` solves on
#: the offset's profile, at ``spread * 10**k`` below its estimate.
_LR_LIMIT_RUNGS = 8

#: The most the deviance rises from the fit to ``lfp_p`` at 1, the others
#: held, for the searches to move it in its edge coordinate
#: (``ExtendedLikelihoodRatio._lr_edges``): the rise that sets the
#: coordinate's own scale, so 1 is within that scale of the estimate.
_LR_NEAR_EDGE = 1.0

#: The first step of that walk where the parameter has no Wald standard
#: error (an estimate on the edge has none).
_LR_EDGE_STEP = 1e-3

#: How much the log of the offset's gap to the first failure falls at each
#: step on the way there (``ExtendedLikelihoodRatio._lr_offset_pass``).
_LR_PASS_STEP = 1.0

#: How far below the first failure the search of a function takes the
#: offset, in ranges of the data (``_within_digits``).
_LR_FAR_OFFSET = 1e6

#: How far below the first failure an offset fit is far from the data, in
#: ranges of them (``_lr_near_start``).
_LR_FAR_FIT = 10.0

#: The most steps, each half as long again, of a side walked once more on
#: the lower fit (``_lr_lower_side``).
_LR_LOWER_STEPS = 14

#: The gaps to the first failure, in ranges of the data, at which an offset's
#: profile is read for its level far out, and how level it must be there
#: (``_lr_far_level``).
_LR_LEVEL_GAPS = (1e3, 1e4)
_LR_LEVEL = 0.05

#: How far below 1 the searches take the limited share.
_LR_SHARE_HAIR = 1e-9

#: The same on left-truncated data, whose likelihood is divided by the
#: survival at the entry, ``1 - p + p S(tl)``: about what a double can hold.
#: A share within ``_LR_SHARE_CELL`` of 1 stands there for the best share
#: from it to 1 (``ExtendedLikelihoodRatio._lr_near_one``), which is worked
#: out where the survival at an entry is below ``_LR_SHARE_FELT``.
_LR_SHARE_HAIR_TRUNCATED = 2.0**-51
_LR_SHARE_CELL = 2.0**-48
_LR_SHARE_FELT = 1e-6

#: The look for an end between a walk's last point and where a double cannot
#: follow the profile (``ExtendedLikelihoodRatio._end_before_the_guard``):
#: its first step, in the search coordinate, and the most of them.
_LR_GUARD_STEP = 0.05
_LR_GUARD_STEPS = 24

#: Below this a parameter is by the smallest double, and with the log of
#: the survival at an entry below the other the searches lose the ridge
#: (``ExtendedLikelihoodRatio._lr_off_the_doubles``).
_LR_LEAST = 1e-300
_LR_LEAST_LOG_SF = -1e4

#: The log of a survival below which its differences are lost in a double
#: (``ExtendedLikelihoodRatio._lr_near_one``).
_LR_LOST_LOG_SF = -1e10

#: The survival, with every unit able to fail, below which that hair can
#: show in a bound (``ExtendedLikelihoodRatio._lr_with_whole_share``), and
#: the least share of a bound that it is then moved by.
_LR_SMALL_SURVIVAL = 0.05
_LR_MOVED = 1e-6

#: How many times smaller a spread the searches that start from the limited
#: share that failed also start from: where fewer units fail, those that do
#: are closer together.
_LR_TIGHTER = 1.5

#: The gap to the first failure, in ranges of the data, past which the
#: offset's profile is solved on the family's ridge as well
#: (``_lr_offset_pass``).
_LR_ON_RIDGE = 0.3

#: The gaps to the first failure, in ranges of the data, that the limited
#: share's profile is also searched from, of an offset fit that ran far
#: below them (``ExtendedLikelihoodRatio._lr_share_near_the_data``).
_LR_SHARE_GAPS = (1.0, 0.1)

#: The way from where the share's walk crossed to its end by the data
#: (``ExtendedLikelihoodRatio._share_end_by_the_data``): the first step, in
#: the search coordinate, and the most of them.
_LR_SHARE_STEP = 0.02
_LR_SHARE_STEPS = 40

#: The look for a second fit of the other parameters
#: (``ExtendedLikelihoodRatio._lr_lower_branch``): its steps, in Wald
#: standard errors, the most of them each way, and how far above the
#: critical value the deviance rises before it stops.
_LR_ALONG_STEP = 0.35
_LR_ALONG_STEPS = 30
_LR_ALONG_RISE = 10.0


#: For each family that tends to a location-scale one as its offset runs
#: to minus infinity (``_offset_limit_family``): the size (the scale past
#: the offset) and the spread of its core parameters; the core parameters
#: at a size and a spread; and the size at which each has a value, the
#: spread held (``ExtendedLikelihoodRatio._lr_ridge_starts``).
_RIDGES: dict[str, tuple[Callable, Callable, tuple[Callable, Callable]]] = {
    "Gamma": (
        lambda k, rate: (k / rate, onp.sqrt(k) / rate),
        lambda size, sd: ((size / sd) ** 2, size / sd**2),
        (lambda k, sd: sd * onp.sqrt(k), lambda rate, sd: rate * sd**2),
    ),
    "LogNormal": (
        lambda mu, sigma: (onp.exp(mu), sigma * onp.exp(mu)),
        lambda size, sd: (onp.log(size), sd / size),
        (lambda mu, sd: onp.exp(mu), lambda sigma, sd: sd / sigma),
    ),
    **{
        name: (
            lambda alpha, beta: (alpha, alpha / beta),
            lambda size, sd: (size, size / sd),
            (lambda alpha, sd: alpha, lambda beta, sd: beta * sd),
        )
        for name in ("Weibull", "LogLogistic")
    },
}

#: The same for every family whose scale and shape say the place and the
#: spread of the lives; an ExpoWeibull's do with its third parameter held.
_PLACES = {**_RIDGES, "ExpoWeibull": _RIDGES["Weibull"]}

#: For each family whose density at its origin goes from 0 to infinity as a
#: shape falls: the parameter that says which, and its value, from the core
#: parameters, where the density there is finite and positive, as an
#: Exponential's (``ExtendedLikelihoodRatio._lr_finite_at_origin``).
_FINITE_AT_ORIGIN: dict[str, tuple[int, Callable[..., float]]] = {
    "Weibull": (1, lambda alpha, beta: 1.0),
    "LogLogistic": (1, lambda alpha, beta: 1.0),
    "Gamma": (0, lambda alpha, beta: 1.0),
    "ExpoWeibull": (2, lambda alpha, beta, mu: 1.0 / beta),
}


def _weibull_shape(alpha: float, size: float, index: float) -> float:
    """The shape of a Weibull of scale ``alpha`` whose hazard times the time
    is ``index`` at ``size``."""
    log_ratio = onp.log(size / alpha)
    return float(lambertw(index * log_ratio).real / log_ratio)


#: For each family with a power law among its limits, which left-truncated
#: data can allow (the law past the entry is then the limit's): for each core
#: parameter, the direction in which it runs off there; the member with that
#: parameter at a value whose hazard times the time is ``index`` at ``size``,
#: the two that settle on the way; and a value further out
#: and one nearer (``ExtendedLikelihoodRatio._lr_on_tail``).
_TAILS: dict[str, tuple[tuple[float, Callable, Callable, Callable], ...]] = {
    "LogNormal": (
        (
            -1.0,
            lambda mu, size, index: (
                mu,
                onp.sqrt((onp.log(size) - mu) / index),
            ),
            lambda mu: mu - 15.0 * abs(mu),
            lambda mu: mu / 16.0,
        ),
        (
            1.0,
            lambda sigma, size, index: (
                onp.log(size) - index * sigma**2,
                sigma,
            ),
            lambda sigma: 4.0 * sigma,
            lambda sigma: 0.25 * sigma,
        ),
    ),
    "Weibull": (
        (
            -1.0,
            lambda alpha, size, index: (
                alpha,
                _weibull_shape(alpha, size, index),
            ),
            lambda alpha: alpha**2 if alpha < 0.1 else 0.1 * alpha,
            lambda alpha: alpha**0.5 if alpha < 0.01 else 10.0 * alpha,
        ),
        (
            -1.0,
            lambda beta, size, index: (
                size * onp.exp(-onp.log(index / beta) / beta),
                beta,
            ),
            lambda beta: 0.25 * beta,
            lambda beta: 4.0 * beta,
        ),
    ),
}

#: The way to that limit (``ExtendedLikelihoodRatio._tail_side``): the most
#: steps out past a crossing, and back from it; the logs of the gaps to the
#: first entry that a search starts from, in ranges of the data; the most
#: that rounding may take of the likelihood; and how far below the critical
#: value a crossing is solved for it to be false.
_LR_TAIL_STEPS = 6
_LR_TAIL_BACK = 40
_LR_TAIL_GAPS = (-2.0, 0.0, 2.0, 5.0, 8.0)
_LR_TAIL_LOST = 1e-4
_LR_TAIL_BELOW = 0.01


def _untraced(fn: Any, made: dict[int, Any]) -> Any:
    """The formula ``fn`` as it runs on inputs that autograd is not
    tracing (``parametric_fitter._plain_numpy_clone``), with the package's
    helpers it calls taken so too: each is the same code with autograd's
    primitives unwrapped, so the values are the same to the bit. ``made``
    holds those done, by the function."""
    from .parametric_fitter import _plain_numpy_clone

    if id(fn) not in made:
        made[id(fn)] = clone = _plain_numpy_clone(fn)
        names = clone.__globals__
        for key in fn.__code__.co_names:
            helper = names.get(key)
            if (
                isinstance(helper, FunctionType)
                and helper.__module__.startswith("surpyval.")
                and helper.__closure__ is None
            ):
                names[key] = _untraced(helper, made)
    return made[id(fn)]


class _QuickLikelihood:
    """The log-likelihood of exact, right- and left-censored times under
    an offset or a limited failure population (or both), seen from the
    start or from an entry on, without the checks that cannot change its
    value.

    The searches take tens of thousands of likelihoods, and three
    quarters of each one's time went on wrappers: every function's look
    for missing times, for times outside the support and for autograd's
    boxes. This evaluates the terms of ``ParametricFitter.ll_observed``,
    ``ll_right_censored`` and ``ll_left_censored`` as they do, in the same
    order, by the functions inside those wrappers, so its value is theirs
    to the last bit. Where a check could matter (an exact time at or
    outside the support's edge once the offset is taken off, a parameter
    that is not a number) it gives ``None``, and the distribution's own
    likelihood is asked."""

    def __init__(self, dist: Any, data: Any) -> None:
        self.dist = dist
        self.low, self.high = (float(v) for v in dist.support)

        def term(x: Any, n: Any) -> tuple | None:
            x = onp.atleast_1d(onp.array(x))
            return None if x.size == 0 else (x, onp.asarray(n))

        self.exact = term(data.x_o, data.n_o)
        self.right = term(data.x_r, data.n_r)
        self.left = term(data.x_l, data.n_l)
        self.entries = term(data.tl_unique, data.n_t_unique)
        terms = [t for t in (self.exact, self.right, self.left) if t]
        self.last = max(float(x.max()) for x, _ in terms)
        self.first = onp.inf if not self.exact else float(self.exact[0].min())
        self.fns = {
            name: self._inside(dist, name)
            for name in ("log_df", "log_sf", "log_ff", "ff")
        }

    @staticmethod
    def _inside(dist: Any, name: str) -> Callable[..., Any]:
        """The function ``name`` of ``dist`` inside its checks, called as
        ``f(dist, x, *params)``."""
        own = getattr(type(dist), name)
        checked = getattr(own, "_unchecked", None)
        inside = None
        if checked is not None and checked[0] is own:
            inside = getattr(checked[1], "_inside", None)
        if inside is None:
            return own
        if getattr(inside, "_untraced_plain", False):
            return _untraced(inside.__wrapped__, {})
        return inside

    @classmethod
    def of(cls, searches: Any) -> _QuickLikelihood | None:
        """That of the model of ``searches``, or ``None`` where it has a
        hazard ratio, zero inflation, intervals or a window with an end, or a
        likelihood that is not ``ParametricFitter``'s own of a fixed
        support; and where the distribution is not one of the package's, or
        has a function of its own set on it."""
        from surpyval.utils.aliases import is_own

        from .parametric_fitter import ParametricFitter

        dist, data = searches.dist, searches.surv_data
        if (
            not isinstance(dist, ParametricFitter)
            or not is_own(dist)
            or any(callable(getattr(type(dist), k, None)) for k in vars(dist))
            or dist.discrete
            or searches.hr != 1
            or searches._f0_idx is not None
            or len(data.n_i)
            or onp.isfinite(data.tr_unique).any()
            or not onp.isfinite(data.tl_unique).all()
            or onp.isnan(onp.asarray(dist.support, dtype=float)).any()
            or any(
                getattr(getattr(dist, name), "__func__", None)
                is not getattr(ParametricFitter, name)
                for name in _LIKELIHOOD_PARTS
            )
        ):
            return None
        x = onp.concatenate(
            [
                onp.ravel(v).astype(float)
                for v in (data.x_o, data.x_r, data.x_l)
            ]
        )
        if x.size == 0 or not onp.isfinite(x).all():
            return None
        return cls(dist, data)

    def __call__(self, core: npt.NDArray, gamma: Any, p: Any) -> Any:
        if not (
            self.low < self.first - gamma
            and self.last - gamma <= self.high
            and onp.isfinite(core).all()
        ):
            return None
        dist, fns = self.dist, self.fns
        ll: Any = 0
        with onp.errstate(over="ignore", divide="ignore"):
            if self.exact is not None:
                x, n = self.exact
                total = (n * fns["log_df"](dist, x - gamma, *core)).sum()
                ll = total + 0 + onp.sum(n) * onp.log(p - 0.0)
            if self.right is not None:
                x, n = self.right
                x = self._held(x - gamma)
                if p == 1:
                    log_sf = fns["log_sf"](dist, x, *core)
                    ll = ll + onp.sum(n * (onp.log1p(-0.0) + log_sf))
                else:
                    alive = 1 - 0.0 - (p - 0.0) * fns["ff"](dist, x, *core)
                    ll = ll + onp.sum(n * self._log_alive(alive, x, core, p))
            if self.left is not None:
                x, n = self.left
                log_ff = fns["log_ff"](dist, self._held(x - gamma), *core)
                ll = ll + (onp.sum(n * log_ff) + n.sum() * onp.log(p))
            if self.entries is not None:
                entered = self._entered(core, gamma, p)
                if entered is None:
                    return None
                ll = ll + 0.0 - entered
        return ll

    def _entered(self, core: npt.NDArray, gamma: Any, p: Any) -> Any:
        """The log-likelihood of having entered alive, as
        ``ParametricFitter._window_log_probs`` works it out where no window
        ends; ``None`` where some have next to no chance."""
        assert self.entries is not None
        dist, fns = self.dist, self.fns
        xl, n = self.entries
        x = xl - gamma
        seen = x > self.low
        if not seen.any():
            return 0.0
        # (an entry before the support starts leaves nothing out)
        failed = fns["ff"](dist, onp.where(seen, x, x[seen][0]), *core)
        lower = 0.0 * (xl > 0) + (p - 0.0) * onp.where(seen, failed, 0.0)
        alive = onp.maximum(1.0 - lower, 0.0)
        few = alive < max(FEW_DIGITS, onp.finfo(float).tiny)
        if p != 1:
            if few.any():
                return None
            return onp.sum(n * onp.log(alive))
        late = lower > 0.5
        if not late.any():
            return onp.sum(n * onp.log(alive))
        at = onp.where(late, xl, float(xl[late][0])) - gamma
        tail = fns["log_sf"](dist, at, *core)
        body = onp.log(onp.where(late, 1.0, alive))
        out = onp.sum(n * onp.where(late, tail, body))
        return None if is_huge(out) else out

    def many(
        self, core: npt.NDArray, gamma: npt.NDArray, p: npt.NDArray
    ) -> tuple[npt.NDArray, npt.NDArray]:
        """The log-likelihood at each of many: a row of ``core``, and a row
        of the one column of ``gamma`` and ``p``, for each; and which are
        known (``at_many``). The others are to be asked for alone: those that
        this gives ``None`` for, and any whose survival has few digits
        left."""
        params = tuple(core[:, [j]] for j in range(core.shape[1]))
        known = onp.isfinite(core).all(axis=1)
        known &= (self.low < self.first - gamma)[:, 0]
        known &= (self.last - gamma < self.high)[:, 0]
        if not known.all():
            out, inside = onp.full(len(known), onp.nan), known.copy()
            if known.any():
                out[known], inside[known] = self.many(
                    core[known], gamma[known], p[known]
                )
            return out, inside
        whole = (p == 1)[:, 0]
        ll: Any = 0

        def value(name: str, x: npt.NDArray) -> npt.NDArray:
            nonlocal known
            (found,), ordinary = at_many(self.dist, (name,), x, params)
            known = known & ordinary
            return found

        with onp.errstate(all="ignore"):
            if self.exact is not None:
                x, n = self.exact
                total = (n * value("log_df", x - gamma)).sum(axis=-1)
                ll = total + 0 + onp.sum(n) * onp.log(p - 0.0)[:, 0]
            if self.right is not None:
                x, n = self.right
                if whole.all():
                    log_sf = value("log_sf", self._held(x - gamma))
                    ll = ll + onp.sum(n * (onp.log1p(-0.0) + log_sf), axis=-1)
                else:
                    alive = (
                        1
                        - 0.0
                        - (p - 0.0) * value("ff", self._held(x - gamma))
                    )
                    known &= ~whole & (alive >= FEW_DIGITS).all(axis=1)
                    ll = ll + onp.sum(n * onp.log(alive), axis=-1)
            if self.left is not None:
                x, n = self.left
                log_ff = value("log_ff", self._held(x - gamma))
                more = n.sum() * onp.log(p)[:, 0]
                ll = ll + (onp.sum(n * log_ff, axis=-1) + more)
        return ll, known

    def _log_alive(
        self, alive: npt.NDArray, x: npt.NDArray, core: npt.NDArray, p: Any
    ) -> npt.NDArray:
        """The log of ``alive``, the share of units alive at ``x``."""
        few = alive < FEW_DIGITS
        if not few.any():
            return onp.log(alive)

        def log_sf(at: npt.NDArray) -> npt.NDArray:
            return self.fns["log_sf"](self.dist, at, *core)

        return log_alive(alive, few, log_sf, x, False, 0.0, p)

    def _held(self, x: npt.NDArray) -> npt.NDArray:
        """A censored time held at the support's lower edge
        (``ParametricFitter._shifted_censored``)."""
        return onp.maximum(x, self.low) if onp.isfinite(self.low) else x


#: The parts of ``ParametricFitter``'s likelihood that ``_QuickLikelihood``
#: writes out: a family with its own of any keeps to its own.
_LIKELIHOOD_PARTS = (
    "_neg_ll_func",
    "_log_likelihood",
    "ll_observed",
    "ll_right_censored",
    "ll_left_censored",
    "_shifted_censored",
    "ll_interval_or_truncated",
    "_window_inputs",
    "_window_log_likelihood",
    "_window_log_probs",
    "_steep_windows",
)


class ExtendedProblem(LikelihoodProblem):
    """The likelihood an ``ExtendedLikelihoodRatio``'s searches move
    over: the model's, as a function of the vector ``phi`` of every
    fitted parameter (``gamma``, the core parameters, ``lfp_p``, ``f0``),
    with its known hazard ratio, within their declared bounds; and the
    model's own functions at ``phi`` for a band. Read from ``searches``
    as they are when asked."""

    def __init__(self, searches: ExtendedLikelihoodRatio) -> None:
        self.searches = searches

    @property
    def family(self) -> Any:
        return self.searches.dist

    def full_neg_ll(self, theta: npt.NDArray) -> float:
        e = self.searches
        core, gamma, p, f0 = e._split(np.asarray(theta, dtype=float))
        if e._lr_entries() is None:
            return self._neg_ll_at(core, gamma, p, f0)
        nll = e._lr_near_one(core, gamma, p)
        lost = nll is None and e._lr_share_guarded(core, gamma, p, f0)
        if nll is None:
            nll = self._neg_ll_at(core, gamma, p, f0)
        if lost or e._lr_off_the_doubles(core, gamma, p, f0, nll):
            self._share_guarded = self.__dict__.get("_share_guarded", 0) + 1
        return nll

    def _quickly(self) -> _QuickLikelihood | None:
        """The model's ``_QuickLikelihood``, kept for its data."""
        e = self.searches
        kept = self.__dict__.get("_quick")
        if kept is None or kept[0] is not e.surv_data:
            kept = (e.surv_data, _QuickLikelihood.of(e))
            self._quick = kept
        return kept[1]

    def gives_many(self) -> bool:
        e, quick = self.searches, self._quickly()
        return (
            e._lr_entries() is None
            and gives_many_at_once(e.dist)
            and quick is not None
            # (the entries are looked at for one member at a time)
            and quick.entries is None
        )

    def neg_ll_many(self, thetas: npt.NDArray) -> list[float | None]:
        e, quick = self.searches, self._quickly()
        assert quick is not None
        alike = onp.ones((len(thetas), 1))
        gamma, p = (
            alone * alike if idx is None else thetas[:, [idx]]
            for idx, alone in ((e._gamma_idx, 0.0), (e._p_idx, 1.0))
        )
        ll, known = quick.many(thetas[:, list(e._core_idx)], gamma, p)
        return [float(-v) if ok else None for v, ok in zip(ll, known)]

    def _neg_ll_at(
        self, core: npt.NDArray, gamma: Any, p: Any, f0: Any
    ) -> float:
        """The model's own negative log-likelihood."""
        e, quick = self.searches, self._quickly()
        if quick is not None:
            ll = quick(core, gamma, p)
            if ll is not None:
                return float(-ll)
        return float(
            e.dist._neg_ll_func(e.surv_data, *core, gamma, f0, p, hr=e.hr)
        )

    def guard_count(self) -> int | None:
        """How often the limited share, or a parameter that runs off to 0
        with it, was held short of the model's own by what a double can
        hold (``_lr_share_guarded``, ``_lr_off_the_doubles``)."""
        if self.searches._lr_entries() is None:
            return None
        return self.__dict__.get("_share_guarded", 0)

    def declared_bounds(self) -> list[tuple[Any, Any]]:
        return self.searches._bounds

    def mp_neg_ll(self) -> Callable[[list], Any] | None:
        """The likelihood at 50 digits of an offset model with no other
        extra parameter (no limited failure proportion, zero inflation or
        hazard ratio): the distribution's of the times less the offset
        (``neg_ll_at_50_digits``); ``None`` otherwise, or where
        the family gives no functions at 50 digits."""
        from ._likelihood_ratio import neg_ll_at_50_digits

        e = self.searches
        if (
            e._gamma_idx is None
            or e._p_idx is not None
            or e._f0_idx is not None
            or e.hr != 1.0
        ):
            return None
        base = neg_ll_at_50_digits(e.dist, e.surv_data)
        if base is None:
            return None
        g, core = e._gamma_idx, list(e._core_idx)

        def neg_ll(phi: list) -> Any:
            return base([phi[k] for k in core], phi[g])

        return neg_ll

    def limit_fits(self) -> list[LimitFit]:
        """The family an offset model tends to as its offset runs to
        minus infinity, fitted to the data (``_lr_offset_limit``), with
        the offset's lower side as its path and the sides of the core
        parameters that run to it (``family._offset_limit_sides``)."""
        e = self.searches
        fit = e._lr_offset_limit()
        if fit is None:
            return []
        assert e._gamma_idx is not None
        core = getattr(e.dist, "_offset_limit_sides", ())
        sides = tuple((e._core_idx[k], float(d)) for k, d in core)
        return [LimitFit(fit, (e._gamma_idx, -1.0), sides)]

    def limits(self) -> list[tuple[float, float]]:
        # The offset's upper bound is already the data's (``_offset_upper``)
        out = [
            (-np.inf if lo is None else lo, np.inf if hi is None else hi)
            for lo, hi in self.searches._bounds
        ]
        cap = self.searches.__dict__.get("_lr_offset_cap")
        if cap is not None:
            # At a level whose region ends before the offset's corner, the
            # offset stays on the estimate's side of it (``_at_level``)
            j = cast(int, self.searches._gamma_idx)
            out[j] = (out[j][0], cap)
        floor = self.searches.__dict__.get("_lr_offset_floor")
        if floor is not None:
            j = cast(int, self.searches._gamma_idx)
            out[j] = (floor, out[j][1])
        q = self.searches._p_idx
        if q is not None and self.searches._lr_edges()[q][1] is None:
            # The limited share moves in its logit, which is flat at 1: a
            # search there slid along it for ever, and its minimum was read
            # as unsettled (a bound of nan). A hair below 1 is an end, where
            # a minimum is settled; it costs the deviance about 1e-9 a unit.
            # (Not where the estimate is by 1: its edge coordinate is not
            # flat there, ``_lr_edges``.)
            out[q] = (out[q][0], 1.0 - self.searches._lr_share_hair())
        return out

    def profile_starts(self) -> Callable[..., list] | None:
        """The family's own starts for a profile search and, of a
        limited-failure model, the fit with ``lfp_p`` at the share of the
        units that failed (``_lr_failed_share``).

        With another parameter held, the likelihood can have two minima in
        ``lfp_p`` and the rest: at 1, where the model is the plain one with
        a later life, and inside, where the units that survived never
        fail. The searches start from the fit and from the walk's own
        points, so with the estimate at or near 1 they could all end at
        the first: a Weibull's 80% upper bound on ``beta`` came back open
        where it is 5.81. Without right truncation the best ``lfp_p`` is
        never below the share that failed, whatever the other parameters,
        so that share is the other end to start from.

        And, of an offset fit that ran far below the data, the member of
        the family at the fit's place and spread that has the held value
        (``_lr_ridge_starts``).

        And, of a fit that is itself out where the survival at an entry is
        lost, the best of a scan (``_lr_share_starts``)."""
        family = super().profile_starts()
        share = self.searches._lr_failed_share()
        far = self.searches._lr_ran_far() is not None
        out_there = (
            self.searches._lr_entries() is not None
            and self.searches._lr_logs()
            and self.searches._lr_least_near_one() > -onp.inf
        )
        if share is None and not far and not out_there:
            return family

        def starts(searches: Any, theta: npt.NDArray, idx: int) -> list:
            out = [] if family is None else list(family(searches, theta, idx))
            if far:
                out += searches._lr_ridge_starts(theta, idx)
            if out_there:
                out += searches._lr_share_starts(theta, idx)
            if share is not None and idx != searches._p_idx:
                at = onp.array(theta, dtype=float)
                at[searches._p_idx] = share
                out.append(at)
            return out

        return starts

    def function(self, name: str) -> Callable[..., Any]:
        """The model's own function ``name`` at ``phi``, ``f(x, *phi)``,
        of the time itself (``gamma`` is in ``phi``: the mixin's searches
        subtract the searches' ``gamma``, 0)."""
        e = self.searches

        def f(x: npt.NDArray, *phi: Any) -> Any:
            with np.errstate(all="ignore"):
                value = getattr(e._at(onp.asarray(phi)), name)(x)
                return onp.atleast_1d(onp.asarray(value, dtype=onp.float64))

        return f


#: Where the search along the offset itself starts
#: (``FarFitSearch._along_the_offset``), as shares of the way from its
#: upper bound to its lower one.
_LR_OFFSET_STARTS = (0.1, 0.5, 0.75)
#: How much further than the answer it had, of the answer beyond 1, what
#: that search finds must be to be taken.
_LR_FURTHER = 1e-7

#: The gaps to the first failure, in ranges of the data, that a bound not
#: confirmed is searched for again from, along the family's ridge
#: (``FarFitSearch._along_the_ridge``).
_LR_RIDGE_GAPS = (1.0, 16.0)

#: How far past the critical value a point found there may be, as the
#: searches allow (``settle`` takes it onto the boundary), and at how many
#: points the way to it from the fit is read.
_LR_RIDGE_NOISE = 1e-6
_LR_RIDGE_POINTS = 32


class FarFitSearch(ShareStartSearch):
    """``ShareStartSearch``, which for an offset fit that ran far below the
    data also searches from a point of the region near them
    (``ExtendedLikelihoodRatio._lr_near_start``), and keeps the further
    answer on each side.

    The region of such a fit is a long curved ridge, from the family's
    limit in to the data. A function can have an extreme at each end, and
    the searches from the fit stay at its own: a LogLogistic's 95% upper
    bound on a quantile was 39.05, beside the limit, where the region
    reaches 39.35 with the offset within the data's range of the first
    failure."""

    def run(
        self,
        want_lower: bool,
        want_upper: bool,
        seeds: list[list[npt.NDArray]],
        trace: list[npt.NDArray] | None,
    ) -> tuple[float, float]:
        first = super().run(want_lower, want_upper, seeds, trace)
        first = (
            self._along_the_offset(-1.0, first[0]),
            self._along_the_offset(1.0, first[1]),
        )
        for side, bound in zip((-1.0, 1.0), first, strict=True):
            if self._share_felt(bound):
                self.unsettled_sides.add(side)
        if not onp.array_equal(self.u_hat, self._u_fit()):
            return first
        lower, upper = self._from_near_start(
            first, want_lower, want_upper, seeds, trace
        )
        lower, upper = (
            self._along_the_ridge(-1.0, lower),
            self._along_the_ridge(1.0, upper),
        )
        return self._past_the_share(
            (lower, upper), want_lower, want_upper, seeds
        )

    def _share_felt(self, bound: float) -> bool:
        """Whether ``bound`` is out where the immune share is less than a
        double can hold beside 1 (``_lr_near_one``): the function is then
        read at a share that is not the point's own, and the likelihood
        region can go on."""
        model = self.model
        if model._lr_entries() is None or not onp.isfinite(bound):
            return False
        near = 1e-3 * max(1.0, abs(bound))
        points = [u for psi, u in self.known if abs(psi - bound) <= near]
        if not points and self.known:
            # (a bound read off the walk of the function's profile)
            points = [min(self.known, key=lambda k: abs(k[0] - bound))[1]]

        def lost(u: npt.NDArray) -> bool:
            core, gamma, p, _ = model._split(self.theta_of(u))
            return p >= 1.0 - _LR_SHARE_FELT and (
                model._lr_least_at_entry(core, gamma) < _LR_SHARE_HAIR
            )

        return bool(points) and all(lost(u) for u in points)

    def _from_near_start(
        self,
        first: tuple[float, float],
        want_lower: bool,
        want_upper: bool,
        seeds: list[list[npt.NDArray]],
        trace: list[npt.NDArray] | None,
    ) -> tuple[float, float]:
        """``first``, the bounds searched for from the fit, or on each side
        the further one searched for from the point near the data
        (``_lr_near_start``), where the fit has one."""
        start = self.model._lr_near_start(self.free, self.crit)
        if start is None:
            return first
        again = type(self)(
            self.model,
            self.psi_of,
            self.free,
            self.crit,
            self.ends,
            self.box,
        )
        again.u_hat = start
        second = again.run(want_lower, want_upper, seeds, trace)
        out = []
        for side, a, b in zip((-1.0, 1.0), first, second, strict=True):
            further = onp.isnan(a) or side * (b - a) > 0
            if onp.isnan(b) or not further:
                out.append(a)
                continue
            out.append(b)
            self.unsettled_sides.discard(side)
            if side in again.unsettled_sides:
                self.unsettled_sides.add(side)
        return out[0], out[1]

    def _past_the_share(
        self,
        found: tuple[float, float],
        want_lower: bool,
        want_upper: bool,
        seeds: list[list[npt.NDArray]],
    ) -> tuple[float, float]:
        """``found``, or on each side the further bound searched for beyond
        where the limited share's walk ended, with the offset by the data
        (``ExtendedLikelihoodRatio._lr_share_near_the_data``), where the
        region goes on there: the box the other searches are held in ends
        with that walk. A side that was not confirmed stays so."""
        model, q = self.model, self.model._p_idx
        if q is None or q not in self.free:
            return found
        k = self.free.index(q)
        end = self.box[k][1]
        if end is None:
            return found
        share = float(self.free_coords[k].from_u(end))
        if share > 1.0 - _LR_SHARE_FELT:
            return found
        kept = model.__dict__.setdefault("_lr_past_share", {})
        if (share, self.crit) not in kept:
            with model._at_level(self.crit):
                kept[share, self.crit] = model._lr_share_near_the_data(share)
        nll, others = kept[share, self.crit]
        below = 2.0 * (nll - model._lr_reference_nll())
        if others is None or not below < self.crit - _LR_RESOLVED:
            return found
        box = [*self.box[:k], (self.box[k][0], None), *self.box[k + 1 :]]
        again = type(self)(
            model, self.psi_of, self.free, self.crit, self.ends, box
        )
        again.u_hat = onp.insert(others, k, end)
        beyond = again.run(want_lower, want_upper, seeds, None)
        out = []
        for side, a, b in zip((-1.0, 1.0), found, beyond, strict=True):
            if onp.isnan(b) or not (onp.isnan(a) or side * (b - a) > 0):
                out.append(a)
                continue
            out.append(b)
            if side in again.unsettled_sides:
                self.unsettled_sides.add(side)
        return out[0], out[1]

    def _along_the_offset(self, side: float, answer: float) -> float:
        """``answer``, the bound on ``side``, or the further one found with
        the offset moved as it is; the answer as it is on a side that the
        check after the search confirmed.

        The searches move the log of the offset's distance to the first
        failure. Where the fit is at the first failure (an Exponential's
        always is) that log is without end there, and a search can stop
        with the region going on: the 99% lower bound on a median was
        10.0422, where the region reaches 10.0274 (#1926). What is found is
        a point of the region, joined to the estimate, and is checked as
        any other answer is."""
        from surpyval._likelihood_ratio.check import side_confirmed

        at = self.model._gamma_idx
        if (
            side not in self.unsettled_sides
            or at not in self.free
            or not onp.isfinite(answer)
        ):
            return answer
        k = self.free.index(at)
        offset, (low, high) = self.free_coords[k], self.box[k]
        if low is None or high is None:
            return answer
        near = offset.from_u(high)
        width = near - offset.from_u(low)
        if not (onp.isfinite(width) and width > 0):
            return answer
        others = onp.arange(len(self.free)) != k
        scale = 1.0 if self.scale is None else self.scale

        def to_u(z: npt.NDArray) -> npt.NDArray:
            u = self.u_hat + scale * z
            u[k] = offset.to_u(near - width * float(onp.clip(z[k], 0, 1)))
            return self.model._lr_start(u, self.box)

        best, best_u = answer, None
        for share in _LR_OFFSET_STARTS:
            start = onp.where(others, 0.0, share)
            found = minimize(
                lambda z: -side * self.psi_u(to_u(z)),
                start,
                method="SLSQP",
                bounds=[(None, None) if o else (0.0, 1.0) for o in others],
                constraints=[
                    {
                        "type": "ineq",
                        "fun": lambda z: self.crit - self.dev_u(to_u(z)),
                    }
                ],
                options={"ftol": 1e-12, "maxiter": 100},
            )
            u = to_u(found.x)
            if not self.dev_u(u) <= self.crit:
                back = self.onto_boundary(to_u(start), u, self.crit)
                u = u if back is None else back
            psi = self.psi_u(u)
            if (
                side * (psi - best) > _LR_FURTHER * max(1.0, abs(best))
                and self.dev_u(u) <= self.crit
                and self.joined(u, self.crit)
            ):
                best, best_u = psi, u
        if best_u is None:
            return answer
        self.known.append((best, best_u))
        best = self.settle(side, best)
        if side_confirmed(self, side, best):
            self.unsettled_sides.discard(side)
        return best

    def _along_the_ridge(self, side: float, answer: float) -> float:
        """``answer``, the bound on ``side``, or the one found with the
        family's place, its spread and the log of the offset's gap moved
        (``_RIDGES``), where the check after the search confirms that one
        and did not confirm the answer; otherwise the answer as it is.

        With the offset well below the data the scale and the shape follow
        it along a narrow ridge, on which the likelihood is nearly level.
        In the parameters' own coordinates the searches creep along it, and
        stop short of the region's extreme or run past where it is: a
        LogNormal's 99% lower bound on a quantile was 28.06107, found with
        the offset 370,000 ranges of the data below them, where the region
        reaches 28.06068 at 3.9 ranges. In the place and the spread the
        region is round."""
        from surpyval._likelihood_ratio.check import side_confirmed

        model = self.model
        at, core = model._gamma_idx, list(model._core_idx)
        ridge = _RIDGES.get(model.dist.name)
        if (
            side not in self.unsettled_sides
            or not onp.isfinite(answer)
            or ridge is None
            or not {at, *core} <= set(self.free)
        ):
            return answer
        to_size, from_size, _ = ridge
        fit = onp.array(self.theta_of(self.u_hat), dtype=float)
        size, spread = to_size(*fit[core])
        place = float(fit[at]) + size
        hi = float(model._bounds[at][1])
        x = onp.asarray(model.surv_data.x, dtype=float)
        width = float(onp.ptp(x[onp.isfinite(x)]))
        gap_hat = (hi - float(fit[at])) / width if width > 0 else 0.0
        if not gap_hat > 0:
            return answer
        moved = [self.free.index(i) for i in (*core, at)]
        others = [k for k in range(len(self.free)) if k not in moved]

        def to_u(z: npt.NDArray) -> npt.NDArray:
            offset = hi - width * onp.exp(z[2])
            values = [
                *from_size(
                    place + spread * z[0] - offset, spread * onp.exp(z[1])
                ),
                offset,
            ]
            u = onp.array(self.u_hat, dtype=float)
            for k, value in zip(moved, values, strict=True):
                u[k] = self.free_coords[k].to_u(value)
            u[others] += z[3:]
            return model._lr_start(u, self.box)

        z_hat = onp.zeros(3 + len(others))
        z_hat[2] = onp.log(gap_hat)
        most = self.crit + _LR_RIDGE_NOISE

        def joined(z: npt.NDArray) -> bool:
            # (``joined`` of the search, along the ridge, not across it)
            return all(
                self.dev_u(to_u(z_hat + f * (z - z_hat))) <= most
                for f in onp.linspace(0.0, 1.0, _LR_RIDGE_POINTS + 1)
            )

        best, best_u = answer, None
        for gap in _LR_RIDGE_GAPS:
            start = z_hat.copy()
            start[2] = onp.log(gap)
            with onp.errstate(all="ignore"), ignoring_warnings():
                found = minimize(
                    lambda z: -side * self.psi_u(to_u(z)),
                    start,
                    method="SLSQP",
                    constraints=[
                        {
                            "type": "ineq",
                            "fun": lambda z: self.crit - self.dev_u(to_u(z)),
                        }
                    ],
                    options={"ftol": 1e-14, "maxiter": 100},
                )
                u = to_u(found.x)
                psi = self.psi_u(u)
                if side * (psi - best) > 0 and joined(found.x):
                    best, best_u = psi, u
        if best_u is None:
            return answer
        self.known.append((best, best_u))
        best = self.settle(side, best)
        if not (
            side * (best - answer) > 0 and side_confirmed(self, side, best)
        ):
            return answer
        self.unsettled_sides.discard(side)
        return best

    def _u_fit(self) -> npt.NDArray:
        """The fit, in the search coordinates."""
        return onp.array(
            [self.coords[j].to_u(self.theta_hat[j]) for j in self.free]
        )


class ExtendedLikelihoodRatio(EstimateAtOneHalf):
    """The likelihood-ratio searches of a fitted offset, limited-failure
    or zero-inflated :class:`Parametric` model ``model``, over the vector
    ``phi`` of its fitted parameters in the order of ``model.param_map``:
    ``gamma`` first with an offset, the distribution's parameters, then
    ``lfp_p`` and ``f0``.

    ``held`` adds parameters (by position in ``phi``) to those the user
    fixed: the summary bounds of a limited-failure model with its
    proportion at 1 search the slice of the region where it stays there
    (see ``Parametric._lr_summary``).
    """

    method = "MLE"
    _psi_search_class = FarFitSearch
    # What the mixin's own entry points check: the extra parameters are
    # in ``phi`` here, and its functions of time take ``phi`` whole.
    offset = False
    lfp = False
    zi = False
    gamma = 0.0
    f0 = 0.0
    lfp_p = 1.0

    def __init__(self, model: Any, held: set[int] | None = None) -> None:
        self.model = model
        self.dist = model.dist
        self.surv_data = model.surv_data
        # A known hazard ratio enters the likelihood, held fixed
        self.hr = float(getattr(model, "hr", 1.0))
        pmap = model.param_map
        self.names = sorted(pmap, key=pmap.__getitem__)
        core_names = sorted(
            model.dist.param_map, key=model.dist.param_map.__getitem__
        )
        self._core_idx = [pmap[name] for name in core_names]
        self._gamma_idx = pmap.get("gamma") if model.offset else None
        self._p_idx = pmap.get(model.lfp_name) if model.lfp else None
        self._f0_idx = pmap.get("f0") if model.zi else None
        # An offset's profiles tend to a limiting model along narrow
        # valleys (a Gamma's to the Normal): ``_lr_follow_valley``
        self._follows_valleys = self._gamma_idx is not None
        phi = onp.empty(len(self.names))
        phi[self._core_idx] = onp.asarray(model.params, dtype=float)
        for idx, value in (
            (self._gamma_idx, model.gamma),
            (self._p_idx, model.lfp_p),
            (self._f0_idx, model.f0),
        ):
            if idx is not None:
                phi[idx] = float(value)
        self.params = phi
        self._bounds = [
            (lo, hi) for lo, hi in model.bounds  # gamma's upper: the data's
        ]
        # The closed edges: the plain model is there.
        self._closed_edges: dict[int, float] = {}
        if self._p_idx is not None:
            self._closed_edges[self._p_idx] = 1.0
        if self._f0_idx is not None:
            self._closed_edges[self._f0_idx] = 0.0
        self._held = set(model._user_fixed_idx()) | set(held or ())
        # A copy of the model whose parameters are set to the point a
        # function is evaluated at (``_at``): its own functions, with the
        # offset, the extra mass and their guards.
        self._scratch = copy(model)
        self.hess_inv = self._wald_covariance()

    # -- what the searches read --------------------------------------------
    def _user_fixed_idx(self) -> set:
        return self._held

    def _lr_extended(self) -> None:
        # These are the searches over every fitted parameter already (a
        # hazard ratio, ``self.hr``, is in their likelihood and functions)
        return None

    def _lr_problem(self) -> ExtendedProblem:
        """The likelihood the searches move over (``ExtendedProblem``),
        kept (dropped when the searches pickle, as every ``_lr_``
        attribute is). The mixin's hooks (``_lr_full_neg_ll``,
        ``_lr_lean_data``, ``_lr_declared_bounds``, ``_lr_limits``,
        ``_lr_plain``, ``_lr_function``) ask it."""
        kept = self.__dict__.get("_lr_problem_kept")
        if kept is None:
            kept = self.__dict__["_lr_problem_kept"] = ExtendedProblem(self)
        return kept

    def _lr_failed_share(self) -> float | None:
        """The share of the units that failed, where ``lfp_p`` is searched
        for and some did not; ``None`` otherwise."""
        if self._p_idx is None or self._p_idx in self._held:
            return None
        data = self.surv_data
        n = onp.asarray(data.n, dtype=float)
        failed = known_to_have_failed(data.c, data.t)
        share = float(n[failed].sum() / n.sum())
        return share if 0.0 < share < 1.0 else None

    def _split(self, phi: npt.NDArray) -> tuple[npt.NDArray, Any, Any, Any]:
        """``(core, gamma, p, f0)`` of the vector ``phi``."""
        core = phi[self._core_idx]
        gamma = 0.0 if self._gamma_idx is None else phi[self._gamma_idx]
        p = 1.0 if self._p_idx is None else phi[self._p_idx]
        f0 = 0.0 if self._f0_idx is None else phi[self._f0_idx]
        return core, gamma, p, f0

    def _at(self, phi: npt.NDArray) -> Any:
        """The model at ``phi`` (the copy ``_scratch``, set there)."""
        core, gamma, p, f0 = self._split(onp.asarray(phi, dtype=float))
        s = self._scratch
        s.params = onp.array(core, dtype=float)
        s.gamma = float(gamma)
        s.lfp_p = float(p)
        s.f0 = float(f0)
        # (``mean`` keeps what it computed)
        s.__dict__.pop("_mean", None)
        return s

    def _wald_covariance(self) -> npt.NDArray:
        """The scale the searches start from (``hess_inv``): the inverse
        of the likelihood's Hessian over the free parameters, the offset
        among them, taken in the search coordinates and carried to
        ``phi``; ``nan`` for a parameter on the closed edge of its space,
        or wherever the Hessian is not positive definite there (the
        offset's likelihood is not regular for a shape below 2), where
        the model's own covariance is used for the others. The searches
        go on without a scale where it is ``nan``."""
        k = len(self.params)
        out = onp.full((k, k), onp.nan)
        coords, _ = self._lr_coords()
        free = [
            j
            for j in range(k)
            if j not in self._held
            and onp.isfinite(coords[j].to_u(self.params[j]))
            and abs(coords[j].to_u(self.params[j])) < 30.0
        ]
        if free:
            u_hat = onp.array([coords[j].to_u(self.params[j]) for j in free])

            def nll_u(u: npt.NDArray) -> float:
                phi = onp.array(self.params, dtype=float)
                phi[free] = [coords[j].from_u(v) for j, v in zip(free, u)]
                return float(self._lr_full_neg_ll(phi))

            try:
                from numdifftools import Hessian  # type: ignore

                # (numdifftools warns where all of its steps are nan, as
                # for an f0 next to 1)
                with np.errstate(all="ignore"), ignoring_warnings():
                    hess = onp.asarray(Hessian(nll_u)(u_hat), dtype=float)
                    cov_u = onp.linalg.inv(hess)
                    onp.linalg.cholesky(cov_u)
                slopes = onp.array(
                    [coords[j].slope(self.params[j]) for j in free]
                )
                cov = cov_u * onp.outer(slopes, slopes)
                if onp.all(onp.isfinite(cov)):
                    out[onp.ix_(free, free)] = cov
                    return out
            except (onp.linalg.LinAlgError, ValueError, ArithmeticError):
                pass
        # The model's covariance (the distribution's parameters, lfp_p,
        # f0), without the offset's
        kept: Any = getattr(self.model, "_covariance", None)
        if kept is not None:
            cov = kept
            order = list(self._core_idx)
            for idx in (self._p_idx, self._f0_idx):
                if idx is not None:
                    order.append(idx)
            cov = onp.asarray(cov, dtype=float)
            if cov.shape == (len(order), len(order)):
                out[onp.ix_(order, order)] = cov
        for j, edge in self._closed_edges.items():
            if self.params[j] == edge:
                out[j, :] = onp.nan
                out[:, j] = onp.nan
        return out

    # -- the level -------------------------------------------------------
    @contextmanager
    def _at_level(self, crit: float) -> Iterator[None]:
        """The searches within it are those of the critical value ``crit``:
        where the region there ends before the corner at which an offset
        model's likelihood is unbounded, the offset's upper limit is the
        point between the two where its profile is highest
        (``_lr_offset_pass``).

        With another parameter held away from its estimate, the best fit
        of the rest can be in the corner while the region around the
        estimate does not reach it. A search that stepped over gave the
        parameter's edge, or a number set by how near the first failure a
        double can get (#2075). No point of the region is lost: beyond
        its own crossing the offset's profile stays above ``crit`` up to
        that point."""
        before = self.__dict__.get("_lr_offset_cap")
        cap = None
        if self._ends_before_corner(crit):
            # (the first of the profile's humps that is above the level)
            humps = self.__dict__["_lr_offset_humps"]
            cap = next(at for top, at in humps if top > crit)
        self.__dict__["_lr_offset_cap"] = cap
        try:
            yield
        finally:
            self.__dict__["_lr_offset_cap"] = before

    def _ends_before_corner(self, crit: float) -> bool:
        """Whether the region at ``crit`` is known to end before the
        offset's corner."""
        between = self._lr_offset_pass()
        return between is not None and crit < between[0]

    def _lr_key(self, idx: int, crit: float, direction: Any) -> tuple:
        """``LikelihoodRatioSearches._lr_key``, with whether the offset is
        kept from its corner: a profile solved with it kept is not the
        same one (the walks' points are shared between levels). And, of the
        limited share, whether it is walked for the region of a function,
        without the look by the data (``_lr_share_near_the_data``)."""
        key = super()._lr_key(idx, crit, direction)
        if idx == self._p_idx and self.__dict__.get("_lr_share_alone"):
            key = (*key, "alone")
        return (*key, self._ends_before_corner(crit))

    def _lr_offset_pass(self) -> tuple[float, float] | None:
        """The highest profile deviance of the offset on the way from its
        estimate to the first failure, and the offset there, kept: the
        lowest critical value whose region reaches the corner where the
        likelihood is unbounded (``_lr_corner``).

        Solved at gaps to the first failure that shrink by ``exp(-1)``,
        each from the ones before, until the deviance has fallen to half
        its highest, at a gap below the range of the data (further out, on
        the ridge of a fit that ran off, it is level but for noise), and is
        on the way to the corner (``_lr_unguarded``), or no double
        lies between. Each highest point before such a fall is refined, and
        kept (``_lr_offset_humps``). Where the doubles end first, the profile
        goes on rising to the height that ``_lr_finite_at_origin`` finds.
        ``None`` for a model with no such corner, or where a profile on the
        way could not be solved."""
        if "_lr_offset_pass_kept" not in self.__dict__:
            # (none while it is being found: ``_lr_key`` asks)
            self.__dict__["_lr_offset_pass_kept"] = None
            before = self.__dict__.get("_lr_offset_cap")
            self.__dict__["_lr_offset_cap"] = None
            try:
                found = self._find_offset_pass()
            finally:
                self.__dict__["_lr_offset_cap"] = before
            self.__dict__["_lr_offset_pass_kept"] = found
        return self.__dict__["_lr_offset_pass_kept"]

    def _find_offset_pass(self) -> tuple[float, float] | None:
        """``_lr_offset_pass``, found."""
        if not self._has_corner():
            return None
        j = cast(int, self._gamma_idx)
        hi = float(self._bounds[j][1])
        gap = hi - float(self.params[j])
        if not gap > 0:
            return None
        x = onp.asarray(self.surv_data.x, dtype=float)
        spread = float(onp.ptp(x[onp.isfinite(x)]))
        nll_hat = self._lr_reference_nll()
        ridge = self._lr_on_ridge()
        path = _LRPath()

        def deviance(log_gap: float) -> float:
            value = hi - float(onp.exp(log_gap))
            if not value < hi:
                return onp.nan
            with np.errstate(all="ignore"), ignoring_warnings():
                nll = self._profile_neg_ll(j, value, path=path)
            dev = 2.0 * (float(nll) - nll_hat)
            away = (hi - value) / spread
            if ridge is not None and away > _LR_ON_RIDGE:
                # Away from the first failure the profile is solved on the
                # ridge as well: a search that stuck, with a limited share
                # at 1, read 4.08 for 0.05 there, and that for the highest
                dev = float(onp.fmin(dev, ridge(away)))
            return dev

        steps = [float(onp.log(gap))]
        devs = [0.0]
        humps: list[tuple[float, float]] = []
        first = 0

        def hump() -> tuple[float, float] | None:
            """The highest deviance since the last hump, refined, and the
            offset there; ``None`` where it has not risen since."""
            k = first + int(onp.argmax(devs[first:]))
            if k == first:
                return None
            top, at = devs[k], steps[k]
            if k < len(steps) - 1:
                found = minimize_scalar(
                    lambda v: -deviance(float(v)),
                    bounds=(steps[k + 1], steps[k - 1]),
                    method="bounded",
                    options={"xatol": 1e-3},
                )
                if onp.isfinite(found.fun) and -found.fun > top:
                    top, at = float(-found.fun), float(found.x)
            return top, hi - float(onp.exp(at))

        while True:
            step = steps[-1] - _LR_PASS_STEP
            near = float(onp.exp(step))
            if near < 4.0 * float(onp.spacing(abs(hi))):
                last = hump()
                own = self._lr_unguarded(steps[-1], path)
                if own is not None and own[2]:
                    top = 2.0 * (self._lr_finite_at_origin(own[0]) - nll_hat)
                    if last is None or top > last[0]:
                        last = top, hi - float(onp.exp(steps[-1]))
                break
            dev = deviance(step)
            if dev == onp.inf:
                # Refused from every start: no fit there, or each of them
                # better than the reported one, on the way to the corner
                own = self._lr_unguarded(step, path)
                if own is not None:
                    dev = 2.0 * (own[1] - nll_hat)
            if onp.isnan(dev):
                return None
            steps.append(step)
            devs.append(dev)
            if near < spread and dev < 0.5 * max(devs[first:]):
                last = hump()
                own = self._lr_unguarded(step, path)
                if own is None or not own[2]:
                    if own is not None and last is None and not humps:
                        # Down to the corner from the estimate itself
                        last = 0.0, hi - near
                    break
                # (not on the way down to the corner: it rises again)
                if last is not None:
                    humps.append(last)
                first = len(devs) - 1
        if last is not None:
            humps.append(last)
        self.__dict__["_lr_offset_humps"] = humps
        return max(humps) if humps else None

    def _lr_unguarded(
        self, log_gap: float, path: _LRPath
    ) -> tuple[npt.NDArray, float, bool] | None:
        """The best fit with the offset ``exp(log_gap)`` below the first
        failure, by the model's own likelihood, with no guard above the
        fit's; its negative log-likelihood; and whether the density at the
        origin of its shape is 0: the likelihood is then not yet on the way
        up to the corner, where it is unbounded. ``None`` for a family not
        known here (``_FINITE_AT_ORIGIN``) or whose shape is held.

        A deviance that falls again on the way to the first failure need not
        be that way up: with lives entered late it has a hump next to the
        entry time (1.28 on 190 lives, and 5.7 further on)."""
        entry = _FINITE_AT_ORIGIN.get(self.dist.name)
        if entry is None:
            return None
        k, value = entry
        j, shape = cast(int, self._gamma_idx), self._core_idx[k]
        free = [
            i
            for i in range(len(self.params))
            if i != j and i not in self._held
        ]
        if shape not in free:
            return None
        coords, _ = self._lr_coords()
        phi = onp.array(self.params, dtype=float)
        if path.u:
            last = zip(free, path.u[-1], strict=True)
            phi[free] = [coords[i].from_u(u) for i, u in last]
        phi[j] = float(self._bounds[j][1]) - float(onp.exp(log_gap))
        found = []
        for times in (1.0, 0.8):
            start = phi.copy()
            if times < 1.0:
                start[shape] = times * value(*phi[self._core_idx])
            found.append(self._lr_solved_from(start, free))
        best, nll = min(found, key=lambda one: one[1])
        above = best[shape] > value(*best[self._core_idx])
        return best, nll, bool(above)

    def _lr_solved_from(
        self,
        start: npt.NDArray,
        free: list[int],
        held: Callable[[npt.NDArray], npt.NDArray] | None = None,
    ) -> tuple[npt.NDArray, float]:
        """The least negative log-likelihood, the model's own, over the
        parameters ``free``, searched for from ``start``, and where it is;
        ``held`` sets the others from a point."""
        coords, limits = self._lr_coords()
        full = self._lr_problem().full_neg_ll

        def at(u: npt.NDArray) -> npt.NDArray:
            phi = start.copy()
            phi[free] = [coords[i].from_u(v) for i, v in zip(free, u)]
            return phi if held is None else held(phi)

        def nll(u: npt.NDArray) -> float:
            found = float(full(at(u)))
            return found if onp.isfinite(found) else onp.inf

        u = onp.array([coords[i].to_u(start[i]) for i in free])
        with np.errstate(all="ignore"), ignoring_warnings():
            if not free:
                return at(u), nll(u)
            found = minimize(
                nll,
                u,
                method="Nelder-Mead",
                bounds=self._lr_box(
                    [coords[i] for i in free], [limits[i] for i in free]
                ),
                options={"xatol": 1e-7, "fatol": 1e-9, "maxiter": 4000},
            )
        return at(found.x), float(found.fun)

    def _lr_finite_at_origin(self, above: npt.NDArray) -> float:
        """The least negative log-likelihood with the offset on the first
        failure and a density there that is finite and positive (a Weibull
        of shape 1, an Exponential), searched for from ``above``, a fit whose
        shape is still above that one at the last double before the failure.

        The unbounded corner is past that shape. With a gap ``d`` to the
        first failure a shape of ``1 + e`` costs ``e * log(1 / d)``, so the
        profile's shape falls to 1 as ``d`` does, but with 190 failures not
        before a gap of about ``exp(-40)``, which no double holds. Its
        deviance rises until then: the last one read is short of the level
        that reaches the corner (3.82 for 3.90 on 190 lives, with 3.84 asked
        for, whose region was taken to be every shape and scale)."""
        k, value = _FINITE_AT_ORIGIN[self.dist.name]
        shape = self._core_idx[k]

        def through(phi: npt.NDArray) -> npt.NDArray:
            phi[shape] = value(*phi[self._core_idx])
            return phi

        free = [
            i
            for i in range(len(self.params))
            if i not in (self._gamma_idx, shape) and i not in self._held
        ]
        return self._lr_solved_from(above, free, through)[1]

    # -- the parameters' sides -------------------------------------------
    def _edge_deviance(self, idx: int) -> float:
        """The profile deviance with ``lfp_p`` or ``f0`` (``idx``) on its
        closed edge, kept (with the offset kept from its corner it is
        another one, as ``_lr_key`` says)."""
        kept = self.__dict__.setdefault("_lr_edge_dev", {})
        alone = bool(self.__dict__.get("_lr_share_alone"))
        key = (idx, self.__dict__.get("_lr_offset_cap") is not None, alone)
        if key not in kept:
            nll_hat = self._lr_neg_ll(onp.asarray(self.params, dtype=float))
            edge = self._closed_edges[idx]
            with np.errstate(all="ignore"):
                nll = self._profile_neg_ll(idx, edge)
                above = 2.0 * (nll - nll_hat) > _LR_ON_EDGE
                if idx == self._p_idx and above and not alone:
                    near = self._lr_share_near_the_data(edge)[0]
                    nll = float(onp.fmin(nll, near))
            dev = 2.0 * (nll - nll_hat)
            # A profile a hair below the estimate's is the estimate on the
            # edge, where the fit stopped short of it
            kept[key] = max(float(dev), 0.0) if not onp.isnan(dev) else dev
        return kept[key]

    def _lr_entries(self) -> tuple[npt.NDArray, float] | None:
        """The entry times of the units seen from then on, with no end to
        their window, and how many there are; ``None`` for a model with no
        such unit or no estimated limited share, whose likelihood is not
        divided by a survival that the share can be large against."""
        if "_lr_entries_kept" not in self.__dict__:
            out = None
            if self._p_idx is not None and self._p_idx not in self._held:
                data = self.surv_data
                tl = onp.asarray(data.x_tl, dtype=float)
                tr = onp.asarray(data.x_tr, dtype=float)
                open_ = onp.isfinite(tl) & (tr == onp.inf)
                if open_.any():
                    n = onp.asarray(data.n_t, dtype=float)[open_]
                    out = onp.unique(tl[open_]), float(n.sum())
            self.__dict__["_lr_entries_kept"] = out
        return self.__dict__["_lr_entries_kept"]

    def _lr_least_near_one(self) -> float:
        """The least that ``_lr_near_one`` is taken as: the fit's own
        negative log-likelihood where the fit is itself out where the
        survival at an entry is lost, else no limit. The share of such a fit
        is not the best there, as a double holds none closer to 1. With the
        best worked out the points about it are above it by a little (0.009
        of deviance on a LogNormal at ``mu`` = -382), and every side was
        read as open for that; they are as good as the fit instead."""
        if "_lr_least_kept" not in self.__dict__:
            least = -onp.inf
            core, gamma, p, f0 = self._split(
                onp.asarray(self.params, dtype=float)
            )
            if self._lr_least_at_entry(core, gamma) < _LR_SHARE_FELT:
                self.__dict__["_lr_least_kept"] = least
                # (at its own share, as exactly as the points about it are)
                own = None
                if 1.0 - p > _LR_SHARE_CELL:
                    own = self._lr_near_one(core, gamma, p)
                if own is None:
                    own = self._lr_problem()._neg_ll_at(core, gamma, p, f0)
                least = own
            self.__dict__["_lr_least_kept"] = least
        return self.__dict__["_lr_least_kept"]

    def _lr_share_hair(self) -> float:
        """How far below 1 the searches take the limited share."""
        if self._lr_entries() is None:
            return _LR_SHARE_HAIR
        return _LR_SHARE_HAIR_TRUNCATED

    def _lr_logs(self) -> bool:
        """Whether ``_lr_near_one`` can work the likelihood out: not with
        zero inflation, a hazard ratio, or an interval with no end."""
        return (
            self._f0_idx is None
            and self.hr == 1
            and bool(onp.isfinite(self.surv_data.x_ir).all())
        )

    def _lr_share_terms(
        self, core: npt.NDArray, gamma: Any
    ) -> tuple[float, npt.NDArray, npt.NDArray, float] | None:
        """What the likelihood is made of in the share: the negative
        log-likelihood with every unit able to fail; the log survivals at
        the entries and of the units censored, and how often each counts
        (the censored below 0); and how many units failed. ``None`` where
        one is not finite."""
        data, dist = self.surv_data, self.dist
        tl = onp.asarray(data.tl_unique, dtype=float)
        open_ = onp.isfinite(tl) & (data.tr_unique == onp.inf)
        with onp.errstate(all="ignore"):
            whole = float(dist._neg_ll_func(data, *core, gamma, 0.0, 1.0))
            log_s = onp.concatenate(
                [
                    onp.atleast_1d(dist.log_sf(v - gamma, *core))
                    for v in (tl[open_], onp.asarray(data.x_r, dtype=float))
                    if v.size
                ]
            )
        n = onp.r_[data.n_t_unique[open_], -onp.asarray(data.n_r, float)]
        if not (onp.isfinite(whole) and onp.isfinite(log_s).all()):
            return None
        failed = float(onp.sum(data.n_o) + onp.sum(data.n_l))
        return whole, log_s, n, failed + float(onp.sum(data.n_i))

    def _lr_share_starts(self, theta: npt.NDArray, idx: int) -> list:
        """A start for the profile of core parameter ``idx``, held at its
        value in ``theta``: the best of a scan of the other one, each with
        its best share.

        From a fit out where the survival at an entry is lost the share of
        immune units goes over many powers of ten with that survival, on
        the way to the ordinary models. A search from the fit's own share
        stays where the likelihood is flat in it: with a LogNormal's ``mu``
        at -20 the deviance was 31, for 0.03, and the walk took ``mu``'s
        upper side as open for that peak. With ``sigma`` held it stays by
        the fit's own ``mu`` as well, where the profile is nearly level, and
        a lower end was 4.77 for 1.37."""
        others = [j for j in self._core_idx if j != idx]
        if (
            idx not in self._core_idx
            or len(others) != 1
            or others[0] in self._held
        ):
            return []
        j = others[0]
        log_q = onp.linspace(onp.log(_LR_SHARE_CELL), onp.log(0.99), 97)
        log_p = onp.log1p(-onp.exp(log_q))
        best, start = onp.inf, None
        tl, _ = cast(tuple, self._lr_entries())
        entry = float(tl.max())
        if self._bounds[j][0] == 0:
            fit = max(float(theta[j]), _LR_LEAST)
            # (a scale by 0 goes back to the lives)
            top = max(onp.log(fit) + 4.0, onp.log(entry))
            values = onp.exp(onp.linspace(onp.log(fit) - 4.0, top, 41))
        else:
            # a location: the entry from 4 spreads below it to past where
            # it is at the fit. (On the way to the lives, a smaller spread:
            # on the way out the profile is level at the fit's own, and
            # what it had better than that by rounding ended the side.)
            if not theta[idx] < self.params[idx]:
                return []
            if self.dist.name == "LogNormal":
                entry = float(onp.log(entry))
            z = (entry - theta[j]) / float(self.params[idx])
            with onp.errstate(all="ignore"):
                values = entry - theta[idx] * onp.linspace(-4.0, z + 2.0, 41)
        for value in values:
            at = onp.array(theta, dtype=float)
            at[j] = value
            core, gamma, _, _ = self._split(at)
            terms = self._lr_share_terms(core, gamma)
            if terms is None:
                continue
            whole, log_s, n, failed = terms
            nll = whole - failed * log_p
            nll += onp.logaddexp(log_q[:, None] - log_s, log_p[:, None]) @ n
            k = int(onp.nanargmin(nll)) if onp.isfinite(nll).any() else 0
            if nll[k] < best:
                best, start = float(nll[k]), at
                start[cast(int, self._p_idx)] = 1.0 - onp.exp(log_q[k])
        return [] if start is None else [start]

    def _lr_near_one(
        self, core: npt.NDArray, gamma: Any, p: Any
    ) -> float | None:
        """The negative log-likelihood of left-truncated data at a limited
        share ``p`` near 1, where a survival at an entry is so small that
        ``1 - p`` is lost against it, or loses it, in a double; ``None``
        where it is not.

        From the model with every unit able to fail, which is exact however
        small its survivals are, and ``log(q + (1 - q) S)`` for the units
        censored and at each entry, in the log of ``q = 1 - p``. A share
        closer to 1 than a double can step is the best of those from it to
        1: out where ``S(tl)`` goes to 0 the best ``q`` goes with it (a
        LogNormal's was 0.46 of an ``S(tl)`` of e^-53)."""
        if (
            p <= 1.0 - _LR_SHARE_FELT
            or not self._lr_logs()
            or not (self._lr_least_at_entry(core, gamma) < _LR_SHARE_FELT)
        ):
            return None
        terms = self._lr_share_terms(core, gamma)
        if terms is None:
            return None
        whole, log_s, n, failed = terms
        if log_s.min() < _LR_LOST_LOG_SF:
            # (their differences are rounding, and no likelihood)
            return onp.inf

        def more(log_q: Any) -> Any:
            # (what a share of 1 - q adds to it)
            log_q = onp.asarray(log_q, dtype=float)
            added = onp.logaddexp(log_q[..., None] - log_s, 0.0) @ n
            return added + (failed - n.sum()) * onp.exp(log_q)

        least = self._lr_least_near_one()
        if 1.0 - p > _LR_SHARE_CELL:
            return max(whole + float(more(onp.log(1.0 - p))), least)
        end = float(onp.log(_LR_SHARE_CELL))
        grid = onp.linspace(min(float(log_s.min()), end) - 10.0, end, 65)
        at = more(grid)
        k = int(onp.argmin(at))
        found = minimize_scalar(
            more,
            bounds=(grid[max(k - 1, 0)], grid[min(k + 1, 64)]),
            method="bounded",
            options={"xatol": 1e-8},
        )
        # (0: no unit immune)
        best = whole + min(float(found.fun), float(at[k]), 0.0)
        return max(best, least)

    def _lr_off_the_doubles(
        self, core: npt.NDArray, gamma: Any, p: Any, f0: Any, nll: float
    ) -> bool:
        """Whether a core parameter whose least value is 0 is at the
        smallest a double holds: a Weibull's ``alpha``, which goes as
        exp(-1 / beta) along the ridge, was held at 1e-308 there, and the
        profile of ``beta`` crossed for that alone. (Not where what the
        likelihood ``nll`` gains on the way dies out, as a LogLogistic's does.)
        And whether the survival at an entry is past where the searches follow
        the ridge: a LogNormal's ``mu`` goes as the square of its ``sigma``,
        whose profile, level from 200 on, was read to cross at 188,000."""
        problem = self._lr_problem()
        for k, j in enumerate(self._core_idx):
            if core[k] < _LR_LEAST and self._bounds[j][0] == 0:
                # its log a third and two thirds of the way there
                back = onp.array(core, dtype=float)
                nlls = []
                for share in (1 / 3, 2 / 3):
                    back[k] = _LR_LEAST**share
                    was = self._lr_near_one(back, gamma, p)
                    if was is None:
                        was = problem._neg_ll_at(back, gamma, p, f0)
                    nlls.append(was)
                # (a point whose own likelihood is lost says nothing here)
                before, last = nlls[0] - nlls[1], nlls[1] - nll
                level = not onp.isfinite(last) or last <= 1e-6
                if not level and not (
                    before > last and last < 1e-4 * (before / last - 1.0)
                ):
                    return True
        if p <= 1.0 - _LR_SHARE_FELT:
            return False
        tl, _ = cast(tuple, self._lr_entries())
        with onp.errstate(all="ignore"):
            log_sf = self.dist.log_sf(tl - float(gamma), *core)
        return bool(onp.min(log_sf) < _LR_LEAST_LOG_SF)

    def _lr_share_guarded(
        self, core: npt.NDArray, gamma: Any, p: Any, f0: Any
    ) -> bool:
        """Whether the share ``p`` is held away from the 1 it would go to,
        that is felt in the likelihood, and ``_lr_near_one`` cannot work
        it out: a crossing read there is not the model's."""
        if not 1.0 > p >= 1.0 - _LR_SHARE_CELL:
            return False
        n = cast(tuple, self._lr_entries())[1]
        left = (p - f0) * self._lr_least_at_entry(core, gamma)
        return bool(n * _LR_SHARE_CELL > 1e-3 * left)

    def _lr_least_at_entry(self, core: npt.NDArray, gamma: Any) -> float:
        """The least survival, of the units able to fail, at an entry
        (``_lr_entries``)."""
        tl, _ = cast(tuple, self._lr_entries())
        with onp.errstate(all="ignore"):
            return float(onp.min(self.dist.sf(tl - float(gamma), *core)))

    def _profile_neg_ll(
        self, idx: int, value: float, *args: Any, **kwargs: Any
    ) -> float:
        # A parameter by the smallest double is held at ``_LR_LEAST``: past
        # it the profile is rounding, and a walk spent most of its time on
        # the crossings in that (28 s for 3 on a Weibull's ``alpha``)
        if (
            value < _LR_LEAST
            and idx in self._core_idx
            and self._bounds[idx][0] == 0
            and self._lr_entries() is not None
        ):
            value = _LR_LEAST
            self.__dict__["_lr_held"] = self.__dict__.get("_lr_held", 0) + 1
        return super()._profile_neg_ll(idx, value, *args, **kwargs)

    def _lr_open_at_the_least(self, idx: int) -> bool:
        """Whether the profile of core parameter ``idx`` is still moving
        where a double can hold it no smaller (``_lr_off_the_doubles``): its
        side is open and not the 0 it was held by."""
        path = _LRPath()
        nll = self._profile_neg_ll(idx, _LR_LEAST, path=path)
        if not path.u:
            return True
        fixed = self._user_fixed_idx()
        coords, _ = self._lr_coords()
        theta = onp.array(self.params, dtype=float)
        free = [j for j in range(len(theta)) if j != idx and j not in fixed]
        theta[free] = [coords[j].from_u(v) for j, v in zip(free, path.u[-1])]
        theta[idx] = 0.5 * _LR_LEAST
        return self._lr_off_the_doubles(*self._split(theta), nll)

    def _lr_minimum_guarded(
        self, idx: int, value: float, u: npt.NDArray | None
    ) -> bool:
        # (the share's own profile holds it where it is asked, not away
        # from where it would go, ``_lr_share_guarded``; so does that of a
        # parameter by the smallest double, ``_lr_off_the_doubles``)
        if idx == self._p_idx or (
            idx in self._core_idx
            and self._bounds[idx][0] == 0
            and value < _LR_LEAST
        ):
            return False
        return super()._lr_minimum_guarded(idx, value, u)

    def _lr_edges(self) -> list[tuple[float | None, float | None]]:
        """The edge coordinates' scales
        (``LikelihoodRatioSearches._lr_edges``), with one for ``lfp_p``
        wherever its closed edge, 1, is within that scale of the estimate
        (``_LR_NEAR_EDGE``).

        The searches moved ``lfp_p`` in its logit, scaled by the logit's
        Wald standard error. With the estimate at 1, where the fit stops a
        few millionths short, or a few thousandths below it, that is in
        the hundreds or thousands: a search from the estimate ran to the
        end of the logit, or did not move, and kept an ``lfp_p`` of 1
        where the deviance falls all the way in to 0.4. It read the plain
        model's profile for the limited-failure one's: a Weibull's 95%
        upper bound on ``beta`` was 4.44 for 6.05, with no warning
        (#2026)."""
        edges = super()._lr_edges()
        idx = self._p_idx
        if idx is None or idx in self._held or edges[idx][1] is not None:
            return edges
        theta = onp.asarray(self.params, dtype=float)
        key = theta.tobytes()
        kept = self.__dict__.get("_lr_p_edge_kept")
        if kept is None or kept[0] != key:
            at_one = theta.copy()
            at_one[idx] = 1.0
            scale = None
            with ignoring_warnings(), onp.errstate(all="ignore"):
                nll_hat = float(self._lr_neg_ll(theta))
                # (``_lr_raw_neg_ll``: 1 can be a little better than a fit
                # that stopped short of it, where ``_lr_neg_ll`` is nan)
                rise = 2.0 * (float(self._lr_raw_neg_ll(at_one)) - nll_hat)
                if rise <= _LR_NEAR_EDGE:
                    scale = self._lr_edge_scale(idx, 1.0, -1.0, 1.0, nll_hat)
            kept = self.__dict__["_lr_p_edge_kept"] = (key, scale)
        out = list(edges)
        out[idx] = (edges[idx][0], kept[1])
        return out

    def _lr_param_side(self, idx: int, crit: float, direction: Any) -> float:
        """One side of the likelihood-ratio interval on ``phi[idx]``; see
        ``LikelihoodRatioSearches._lr_param_side``.

        For ``lfp_p`` and ``f0`` a side towards their closed edge (1 and
        0) is the edge wherever the profile deviance there is within
        ``crit``: the plain model is not excluded. With the estimate on
        the edge (the deviance there below ``_LR_ON_EDGE``) the other side
        is walked out in the parameter itself (``_lr_side_from_edge``).

        A side not found with the offset kept near (``_short_of_rounding``)
        is walked once more without that, and what it then finds is warned
        of (``_warn_side_by_corner``)."""
        with self._at_level(crit):
            with self._short_of_rounding(idx):
                value = self._lr_extended_side(idx, crit, direction)
                kept_near = self.__dict__["_lr_offset_floor"] is not None
            key = self._lr_key(idx, crit, direction)
            twice = self.__dict__.setdefault("_lr_walked_twice", set())
            if not (kept_near and onp.isnan(value)) or key in twice:
                return value
            for kept in (
                "_lr_sides",
                "_lr_open",
                "_lr_rejected",
                "_lr_settled",
            ):
                self.__dict__.get(kept, {}).pop(key, None)
            twice.add(key)
            return self._lr_extended_side(idx, crit, direction)

    @contextmanager
    def _short_of_rounding(self, idx: int) -> Iterator[None]:
        """While a limited share or a zero-inflation fraction (``idx``) is
        walked, the offset is kept no further out than a function's search
        takes it (``_lr_offset_reach``): held away from the estimate, the
        best offset can be minus infinity, and a search on the way there
        ends in rounding, above the fit's own likelihood."""
        before = self.__dict__.get("_lr_offset_floor")
        floor = None
        if idx in self._closed_edges and self._gamma_idx is not None:
            if self._gamma_idx not in self._held:
                floor = self._lr_offset_reach()
        self.__dict__["_lr_offset_floor"] = floor
        try:
            yield
        finally:
            self.__dict__["_lr_offset_floor"] = before

    def _lr_offset_reach(self) -> float | None:
        """The furthest offset a search takes where it need not go further:
        ``_LR_FAR_OFFSET`` ranges of the data below the first failure, or ten
        of the fit's own gaps to it for a fit that far out."""
        j = cast(int, self._gamma_idx)
        if self._bounds[j][1] is None:
            return None
        x = onp.asarray(self.surv_data.x, dtype=float)
        hi = float(self._bounds[j][1])
        far = max(
            _LR_FAR_OFFSET * float(onp.ptp(x[onp.isfinite(x)])),
            10.0 * (hi - float(self.params[j])),
        )
        return hi - far if far > 0 else None

    def _lr_side_warnings(
        self, name: str, idx: int, crit: float, direction: Any, value: float
    ) -> None:
        """``LikelihoodRatioSearches._lr_side_warnings``, whose check of the
        side searches as at its level (``_at_level``)."""
        with self._at_level(crit):
            super()._lr_side_warnings(name, idx, crit, direction, value)
        self._warn_side_by_corner(name, idx, crit, direction, value)

    def _warn_side_by_corner(
        self, name: str, idx: int, crit: float, direction: Any, value: float
    ) -> None:
        """Warn of a side that nothing else warned of, at a level whose
        region reaches the first failure (``_lr_corner``), where it is a
        number and not the edge of the parameter's space: the likelihood is
        unbounded there, the searches refuse one above the fit's, and they
        can stop at that wall with the region going on. And of any side
        found only with the offset let far out (``_lr_param_side``), where
        the likelihood can be rounding. The offset's own sides are not
        warned of on a model with no limited share or zero inflation: held
        short of the first failure, it leaves a likelihood that is bounded,
        and the family's limit says whether the side is open."""
        if idx == self._gamma_idx and self._p_idx is self._f0_idx is None:
            return
        key = self._lr_key(idx, crit, direction)
        twice = key in self.__dict__.get("_lr_walked_twice", set())
        coord = self._lr_coords()[0][idx]
        at_edge = value in (coord.lo, coord.hi) or not onp.isfinite(value)
        if onp.isnan(value) or (at_edge and not twice):
            return
        if state_of_checks(self.model) == "local maximum":
            return  # ``_warn_may_be_short`` warns of every bound of the fit
        warned = (
            key in self.__dict__.get("_lr_above", {})
            or key in self.__dict__.get("_lr_open", {})
            or self.__dict__.get("_lr_param_checked", {}).get(key) is not None
        )
        if warned or not (twice or self._lr_corner(crit)):
            return
        side = "upper" if direction > 0 else "lower"
        self.model._warn_doubt(
            f"on '{name}'",
            None,
            side,
            f"short of the region's extreme at its {side} end",
            (
                "it was found only on a second search, with the offset let so "
                "far out that the likelihood can be lost in rounding"
                if twice
                else "the region at this level reaches the first failure with "
                "the offset, where the likelihood is unbounded"
            ),
        )

    def _lr_region(self, free: list[int], crit: float) -> tuple:
        """``LikelihoodRatioSearches._lr_region``, at its level
        (``_at_level``)."""
        before = self.__dict__.get("_lr_share_alone", False)
        self.__dict__["_lr_share_alone"] = True
        try:
            with self._at_level(crit):
                region = super()._lr_region(free, crit)
        finally:
            self.__dict__["_lr_share_alone"] = before
        return self._within_digits(free, region)

    def _lr_ran_far(self) -> tuple[float, float] | None:
        """The offset's gap to the first failure and the range of the data,
        of a fit whose gap is more than ``_LR_FAR_FIT`` ranges; ``None``
        for any other."""
        j = self._gamma_idx
        if j is None or j in self._held or self._bounds[j][1] is None:
            return None
        x = onp.asarray(self.surv_data.x, dtype=float)
        spread = float(onp.ptp(x[onp.isfinite(x)]))
        gap = float(self._bounds[j][1]) - float(self.params[j])
        return (gap, spread) if 0 < _LR_FAR_FIT * spread < gap else None

    def _lr_ridge_starts(self, theta: npt.NDArray, idx: int) -> list:
        """A start for the profile of parameter ``idx``, held at its value
        in ``theta``, of an offset fit that ran far below the data
        (``_lr_ran_far``): the member of the family with that value whose
        place (the offset and the scale past it) and spread are the fit's.

        Out there the offset, the scale and the shape move together, over
        orders of magnitude, along a ridge as narrow as the data make their
        spread. With one held away from the fit, a search from the fit's
        others, or from the last point walked, stayed off the ridge and
        read a crossing: a Weibull's 80% lower bound on its shape was
        16,552 where the region ends at 10.2."""
        ridge = _RIDGES.get(self.dist.name)
        if ridge is None or self._held:
            return []
        to_size, from_size, size_at = ridge
        j = cast(int, self._gamma_idx)
        size, spread = to_size(*self.params[self._core_idx])
        place = float(self.params[j]) + size
        with np.errstate(all="ignore"):
            if idx == j:
                size = place - float(theta[j])
            elif idx in self._core_idx:
                size = size_at[self._core_idx.index(idx)](theta[idx], spread)
            else:
                return []
            out = onp.array(theta, dtype=float)
            out[self._core_idx] = from_size(size, spread)
            out[j] = place - size
        # (nearer than the first failure allows, there is no such member)
        if not (onp.isfinite(out).all() and out[j] < self._bounds[j][1]):
            return []
        out[idx] = theta[idx]
        return [out]

    def _lr_members_there(
        self, theta: npt.NDArray, idx: int, free: list[int], coords: list
    ) -> list[npt.NDArray]:
        """The members of ``_lr_ridge_starts`` with parameter ``idx`` held
        at its value in ``theta``, in the search coordinates of ``free``:
        with the estimate's limited share, and with the share that failed
        where one is searched for."""
        if self._gamma_idx is None or self._gamma_idx in self._held:
            return []
        out = []
        share = self._lr_failed_share()
        for member in self._lr_ridge_starts(theta, idx):
            shares: list[float | None] = [None]
            if share is not None and idx != self._p_idx:
                shares.append(share)
            for value in shares:
                at = member.copy()
                if value is not None:
                    at[cast(int, self._p_idx)] = value
                out.append(onp.array([coords[j].to_u(at[j]) for j in free]))
        return out

    def _lr_share_near_the_data(
        self, share: float
    ) -> tuple[float, npt.NDArray | None]:
        """The least negative log-likelihood with the limited share held at
        ``share``, searched for from offsets by the data, of an offset fit
        that ran far below them (``_lr_ran_far``), and the others there in
        the search coordinates. ``nan`` and ``None`` for any other fit.

        With the share nearer 1 more of the units that did not fail are late
        ones, which a longer tail fits better: an offset near the first
        failure. That is a minimum of its own. The searches from the fit, and
        the walk's from its last points, stay at the far one: a LogLogistic's
        95% upper bound on ``lfp_p`` was 0.9365, where the region reaches 1.
        Searched from the family's members at the fit's place and spread with
        the offset at ``_LR_SHARE_GAPS``, in the place, the spread and the
        gap (``_RIDGES``), in which the likelihood is round: in the scale and
        the shape a solve that ran out along the ridge did not settle."""
        far, ridge = self._lr_ran_far(), _RIDGES.get(self.dist.name)
        if far is None or ridge is None or self._held:
            return onp.nan, None
        to_size, from_size, _ = ridge
        j, q = cast(int, self._gamma_idx), cast(int, self._p_idx)
        hi, width = float(self._bounds[j][1]), far[1]
        cap = self.__dict__.get("_lr_offset_cap")
        least = -onp.inf if cap is None else onp.log((hi - cap) / width)
        most = onp.log(max(_LR_LEVEL_GAPS[1], far[0] / width))
        size, spread = to_size(*self.params[self._core_idx])
        place = max(float(self.params[j]) + size, hi)

        def member(v: npt.NDArray) -> npt.NDArray:
            at = onp.array(self.params, dtype=float)
            at[q] = share
            at[j] = hi - width * onp.exp(v[2])
            at[self._core_idx] = from_size(
                place + width * v[0] - at[j], spread * onp.exp(v[1])
            )
            return at

        def neg_ll(v: npt.NDArray) -> float:
            if not least <= v[2] <= most:
                return onp.inf
            at = member(v)
            nll = float(self._lr_neg_ll(at)) if at[j] < hi else onp.inf
            return nll if onp.isfinite(nll) else onp.inf

        best, best_v = onp.inf, None
        with onp.errstate(all="ignore"), ignoring_warnings():
            for gap in _LR_SHARE_GAPS:
                v = onp.array([0.0, 0.0, onp.log(gap)])
                # (started again where it ended: it can stop short of there)
                for _ in range(2):
                    found = minimize(
                        neg_ll,
                        v,
                        method="Nelder-Mead",
                        options={
                            "xatol": 1e-8,
                            "fatol": 1e-10,
                            "maxiter": 2000,
                        },
                    )
                    v = found.x
                if found.fun < best:
                    best, best_v = float(found.fun), v
        if best_v is None:
            return onp.nan, None
        coords, _ = self._lr_coords()
        at = member(best_v)
        return best, onp.array(
            [coords[i].to_u(at[i]) for i in range(len(at)) if i != q]
        )

    def _lr_near_start(
        self, free: list[int], crit: float
    ) -> npt.NDArray | None:
        """A point of the region at ``crit`` with the offset near the data,
        in the search coordinates of ``free``, for a fit whose offset is
        more than ``_LR_FAR_FIT`` ranges of the data below the first
        failure: the best fit with the offset one range below it, or four
        times as far, and so on, the first inside the region. ``None`` for
        any other fit, or where there is none."""
        far = self._lr_ran_far()
        j = cast(int, self._gamma_idx)
        if far is None or j not in free:
            return None
        gap, spread = far
        hi = float(self._bounds[j][1])
        kept = self.__dict__.setdefault("_lr_near_starts", {})
        key = (tuple(free), float(crit))
        if key not in kept:
            kept[key] = None
            coords, _ = self._lr_coords()
            nll_hat = self._lr_reference_nll()
            others = [i for i in free if i != j]
            path = _LRPath()
            near = spread
            while near < gap:
                value = hi - near
                with np.errstate(all="ignore"), ignoring_warnings():
                    nll = self._profile_neg_ll(j, value, path=path)
                if path.w and 2.0 * (nll - nll_hat) < crit:
                    at = dict(zip(others, path.u[-1], strict=True))
                    at[j] = coords[j].to_u(value)
                    kept[key] = onp.array([at[i] for i in free])
                    break
                near *= 4.0
        return kept[key]

    def _within_digits(self, free: list[int], region: tuple) -> tuple:
        """``region`` (``_lr_region``) for the search of a function, with
        the offset no further out than ``_LR_FAR_OFFSET`` ranges of the
        data below the first failure (ten of the fit's own gaps to it, for
        a fit that far out).

        Where the offset's side is open its walk goes on to -1e18, where
        the times less the offset are all one double: the likelihood there
        is rounding, and passed for the region's. A search that started
        from such a point gave the ``sf`` its value for a shape of 0, and
        a quantile of 0. This side of it the family is within a millionth
        of its limit, which the search tries as a model of its own
        (``_lr_widen``)."""
        j = self._gamma_idx
        if j is None or j not in free or self._bounds[j][1] is None:
            return region
        box, seeds, trace = region
        reach = self._lr_offset_reach()
        if reach is None:
            return region
        k = free.index(j)
        coords, _ = self._lr_coords()
        floor = coords[j].to_u(reach)
        lo, up = box[k]
        if lo is not None and lo >= floor:
            return region
        box = [*box[:k], (floor, up), *box[k + 1 :]]
        seeds = [[u for u in walk if u[k] >= floor] for walk in seeds]
        if trace is not None:
            trace = [u for u in trace if u[k] >= floor]
        return box, seeds, trace

    def _open_side(self, idx: int, crit: float, direction: Any) -> float:
        """Side ``direction`` of parameter ``idx`` as open, with the search's
        warning of one, from the estimate: the walk's first step was already
        out where a double cannot follow the profile."""
        edge = self._side_is_edge(idx, crit, direction)
        self.__dict__.setdefault("_lr_open", {})[
            self._lr_key(idx, crit, direction)
        ] = float(self.params[idx]), float(self._lr_reference_deviance())
        return edge

    def _end_before_the_guard(
        self, idx: int, crit: float, direction: Any, value: float
    ) -> float:
        """The open side ``value``, or the crossing between the last point
        the walk solved and where a double cannot follow the profile
        (``_lr_minimum_guarded``), where there is one: a long step of the
        walk goes past both, and it stops there (a LogLogistic's 99% lower
        bound on ``beta`` is 0.1567, and was open).

        Only of a parameter whose least value is 0, and where the profile
        is climbing to ``crit`` already: one that is level by there (a
        Weibull's) rises next where ``alpha`` is held at the smallest
        double, and for that alone. Nor is a crossing on such a sudden rise
        taken."""
        if self._bounds[idx][0] != 0:
            return value
        key = self._lr_key(idx, crit, direction)
        nll_hat = self._lr_reference_nll()
        coord = self._lr_coords()[0][idx]
        w_hat = coord.to_u(float(self.params[idx]))
        near = coord.to_u(self.__dict__["_lr_open"][key][0])
        path = _LRPath()

        def deviance(w: float) -> float:
            at = coord.from_u(w)
            before = len(path.w)
            nll = self._profile_neg_ll(idx, at, path=path)
            u = path.u[-1] if len(path.w) > before else None
            if self._lr_minimum_guarded(idx, at, u):
                return onp.nan
            return 2.0 * (float(nll) - nll_hat)

        with onp.errstate(all="ignore"), ignoring_warnings():
            # (from the estimate, for the points to go on from)
            for w in onp.linspace(w_hat, near, 4)[1:]:
                if not deviance(float(w)) < crit:
                    return value
            step, past = _LR_GUARD_STEP, None
            rise = deviance(near) - deviance(near - direction * step)
            if not crit - deviance(near) <= 6.0 * rise / step:
                return value
            for _ in range(_LR_GUARD_STEPS):
                w = near + direction * step
                if past is not None:
                    w = 0.5 * (near + past)
                dev = deviance(w)
                if dev >= crit:
                    break
                if dev < crit:
                    near, step = w, 2.0 * step
                else:
                    past = w
            else:
                return value
            try:
                end = brentq(
                    lambda v: deviance(v) - crit,
                    near,
                    w,
                    xtol=1e-10,
                    rtol=1e-10,
                )
            except ValueError:  # (a double cannot follow it between the two)
                return value
            back = [
                deviance(end - direction * k * _LR_GUARD_STEP)
                for k in range(3)
            ]
            if not (
                abs(back[0] - crit) < _LR_RESOLVED
                and back[0] - back[1] <= 3.0 * (back[1] - back[2])
            ):
                return value
        out = float(coord.from_u(end))
        for kept in ("_lr_open", "_lr_unresolved", "_lr_rejected"):
            self.__dict__.get(kept, {}).pop(key, None)
        self.__dict__["_lr_sides"][key] = out
        self.__dict__["_lr_share_felt"].discard(key)
        return out

    def _lr_extended_side(
        self, idx: int, crit: float, direction: Any
    ) -> float:
        """``_lr_param_side``, at its level (``_at_level``)."""
        edge = self._closed_edges.get(idx)
        if edge is None:
            if self._corner_side(idx, crit, direction):
                coords, _ = self._lr_coords()
                return float(coords[idx].edge(direction))
            if self._limit_side(idx, crit, direction):
                return self._side_is_edge(idx, crit, direction)
            met = self.__dict__.get("_lr_guard_met", 0)
            held = self.__dict__.get("_lr_held", 0)
            value = super()._lr_param_side(idx, crit, direction)
            share_felt = self.__dict__.setdefault("_lr_share_felt", set())
            key = self._lr_key(idx, crit, direction)
            # (held at the least, the parameter may not meet the guard at all)
            at_0 = (
                value == 0
                and self.__dict__.get("_lr_held", 0) != held
                and key not in self.__dict__.get("_lr_open", {})
                and self._lr_open_at_the_least(idx)
            )
            if at_0 or self.__dict__.get("_lr_guard_met", 0) != met:
                share_felt.add(key)
                if at_0 or onp.isnan(value):
                    value = self._open_side(idx, crit, direction)
                if key in self.__dict__.get("_lr_open", {}):
                    value = self._end_before_the_guard(
                        idx, crit, direction, value
                    )
            value = self._offset_to_corner(idx, crit, direction, value)
            # An open side (no crossing found, ``_lr_param_side``) is
            # settled by the limit as one not found is: the edge, exactly,
            # where the profile converges on a limit inside the region
            key = self._lr_key(idx, crit, direction)
            opened = key in self.__dict__.get("_lr_open", {})
            limited = self._offset_to_limit(
                idx, crit, direction, onp.nan if opened else value
            )
            value = value if opened and onp.isnan(limited) else limited
            value = self._far_side(idx, crit, direction, value)
            settled = self.__dict__.setdefault("_lr_settled", {})
            if key in settled:
                # (what is left is not taken again: a side left open was
                # walked again each time it was asked for)
                return value
            if (
                key in self.__dict__.get("_lr_open", {}) or onp.isnan(value)
            ) and key not in share_felt:
                # (not where the share could not be followed: the lower fit
                # is lost there as this one is)
                value = self._lr_lower_side(idx, crit, direction, value)
            value = self._tail_side(idx, crit, direction, value)
            value = self._past_the_crossing(idx, crit, direction, value)
            # (only now: an interrupted call leaves it to the next)
            settled[key] = True
            return value
        key = self._lr_key(idx, crit, direction)
        cache = self.__dict__.setdefault("_lr_sides", {})
        if key in cache:
            return cache[key]
        d_edge = self._edge_deviance(idx)
        # (with the estimate on the edge itself, the side out of the space)
        out_of_it = 1.0 if edge == 1.0 else -1.0
        toward = float(onp.sign(direction)) == out_of_it
        if toward and d_edge <= crit:
            cache[key] = float(edge)
            self.__dict__.setdefault("_lr_points", {})[key] = []
            return float(edge)
        if not toward and d_edge < _LR_ON_EDGE:
            value = self._lr_side_from_edge(idx, crit, direction, key)
            cache[key] = value
        else:
            value = super()._lr_param_side(idx, crit, direction)
        if idx == self._p_idx and 0.0 < value < 1.0:
            if not self.__dict__.get("_lr_share_alone"):
                way = float(onp.sign(direction))
                value = self._share_end_by_the_data(crit, key, value, way)
        return value

    def _share_end_by_the_data(
        self, crit: float, key: tuple, value: float, way: float
    ) -> float:
        """The limited share's end up or down (``way``), whose walk crossed at
        ``value``: that, or the end further out with the offset by the data
        (``_lr_share_near_the_data``) where that is still below ``crit``
        there. (A share of 1 is not, ``_edge_deviance``.) Which of the two
        a walk had followed hung on the last digits of the fit: a LogLogistic's
        95% lower bound was 0.6885 or 0.6900 by the processor. Solved on that
        profile itself: a walk that went on from there took a step to where
        the least of the two did not settle, and gave ``nan``."""
        q = cast(int, self._p_idx)
        coords, _ = self._lr_coords()
        coord: _LRCoord = coords[q]
        nll_hat = self._lr_reference_nll()
        points = []

        def deviance(w: float) -> float:
            share = float(coord.from_u(w))
            nll, others = self._lr_share_near_the_data(share)
            dev = 2.0 * (nll - nll_hat)
            if others is not None and dev <= crit:
                theta = onp.array(self.params, dtype=float)
                rest = [i for i in range(len(theta)) if i != q]
                theta[q] = share
                theta[rest] = [
                    coords[i].from_u(u)
                    for i, u in zip(rest, others, strict=True)
                ]
                points.append(theta)
            return dev

        last = float(coord.to_u(value))
        if not deviance(last) < crit - _LR_RESOLVED:
            return value
        out, step = None, way * _LR_SHARE_STEP
        for _ in range(_LR_SHARE_STEPS):
            dev = deviance(last + step)
            if dev >= crit:
                out = last + step
                break
            if dev < crit:
                last, step = last + step, 2.0 * step
            else:
                step /= 4.0
        end = onp.nan
        if out is not None:
            try:
                end = brentq(
                    lambda w: deviance(w) - crit, last, out, xtol=1e-10
                )
            except ValueError:
                # (not solved on the way)
                pass
        self.__dict__.get("_lr_unresolved", {}).pop(key, None)
        self.__dict__.setdefault("_lr_points", {})[key] = points
        if onp.isnan(end):
            # The region goes on, to where is not known
            self.__dict__.setdefault("_lr_open", {})[key] = (
                float(coord.from_u(last)),
                deviance(last),
            )
            found = 1.0 if way > 0 else 0.0
        else:
            self.__dict__.get("_lr_open", {}).pop(key, None)
            found = float(coord.from_u(end))
        self.__dict__["_lr_sides"][key] = found
        return found

    def _lr_confirm_root(
        self,
        idx: int,
        coord: _LRCoord,
        path: _LRPath,
        w: float,
        crit: float,
    ) -> tuple[str, float, tuple | None]:
        """``LikelihoodRatioSearches._lr_confirm_root``, and where the
        crossing stands from every point the walk carried, whether another
        fit of the other parameters is below ``crit`` there
        (``_lr_lower_branch``)."""
        out = super()._lr_confirm_root(idx, coord, path, w, crit)
        if out[0] != "kept" or not path.w:
            return out
        k = int(onp.argmin(onp.abs(onp.asarray(path.w) - w)))
        low = self._lr_lower_branch(idx, coord.from_u(w), crit, path.u[k])
        return out if low is None else ("branch", low[0], low[1])

    def _lr_lower_branch(
        self, idx: int, value: float, crit: float, u_root: npt.NDArray
    ) -> tuple[float, tuple[npt.NDArray, float]] | None:
        """A fit of the other parameters with ``idx`` held at ``value``
        whose deviance is below ``crit``, where the walk's own, ``u_root``
        (in the search coordinates), is a crossing: its deviance, and the
        fit with its negative log-likelihood; ``None`` where there is none.

        With one parameter held, the rest of an offset or a limited-failure
        model can have two best fits: a low offset with a large shape and
        one near the first failure with a small one. The walk follows the
        one it is on, and can leave the region on it while the other, a
        better fit by then, is still inside: a 99% upper bound on
        ``lfp_p`` was 0.533 where the region ends at 0.565 (#2074). The
        two differ along one more parameter, the offset or else the
        distribution's last: it is held too, at steps out from the walk's
        fit both ways, the rest solved at each from the step before, and
        every low point of that profile is solved with it free again.

        The scan stops where the deviance has risen far, and the other fit
        can be beyond (a LogNormal's with the offset 40 below the first
        failure, from a walk 1e-5 below it), so the member of the family
        with the held value at the estimate's place and spread is a start
        of its own (``_lr_members_there``)."""
        coords, limits = self._lr_coords()
        free = [
            j for j in range(len(coords)) if j != idx and j not in self._held
        ]
        order = [self._gamma_idx, *reversed(self._core_idx), self._p_idx]
        along = next((j for j in order if j in free), None)
        if along is None or len(free) < 2:
            return None
        k = free.index(along)
        rest = [i for i in range(len(free)) if i != k]
        box = self._lr_box(
            [coords[j] for j in free], [limits[j] for j in free]
        )
        cap = self._lr_offset_pass() if along == self._gamma_idx else None
        if cap is not None:
            # (at any level: beyond it is the corner, not another fit)
            box[k] = (box[k][0], coords[along].to_u(cap[1]))
        nll_hat = self._lr_reference_nll()
        best, lowest = None, crit - _LR_RESOLVED
        theta = onp.array(self.params, dtype=float)
        theta[idx] = value

        def deviance(u: npt.NDArray) -> float:
            point = theta.copy()
            point[free] = [coords[j].from_u(v) for j, v in zip(free, u)]
            nll = float(self._lr_neg_ll(point))
            return 2.0 * (nll - nll_hat) if onp.isfinite(nll) else onp.inf

        # (a search from a share at 1 stays there, its logit flat: it is
        # started from the share that failed as well)
        share = self._lr_failed_share()
        q = free.index(self._p_idx) if self._p_idx in free else None
        if share is None or q is None or q == k:
            u_share = None
        else:
            u_share = coords[free[q]].to_u(share)

        def near_one(v: float) -> bool:
            at = coords[free[cast(int, q)]].from_u(v)
            return at > 1.0 - 0.1 * (1.0 - cast(float, share))

        def solve(u: npt.NDArray) -> tuple[float, npt.NDArray]:
            best = solve_from(u)
            if u_share is not None and near_one(float(best[1][q])):
                at = u.copy()
                at[q] = u_share
                for start in (at, tighter(at)):
                    best = min(
                        best, solve_from(start), key=lambda found: found[0]
                    )
            return best

        def tighter(u: npt.NDArray) -> npt.NDArray:
            """``u`` with two thirds of the spread: where fewer units fail,
            those that do are closer together."""
            ridge = _RIDGES.get(self.dist.name)
            if ridge is None:
                return u
            point = theta.copy()
            point[free] = [coords[j].from_u(v) for j, v in zip(free, u)]
            size, sd = ridge[0](*point[self._core_idx])
            point[self._core_idx] = ridge[1](size, sd / _LR_TIGHTER)
            out = onp.array([coords[j].to_u(point[j]) for j in free])
            return out if onp.isfinite(out).all() else u

        def solve_from(u: npt.NDArray) -> tuple[float, npt.NDArray]:
            def of_rest(v: npt.NDArray) -> float:
                at = u.copy()
                at[rest] = v
                return deviance(at)

            res = minimize(
                of_rest,
                u[rest],
                method="L-BFGS-B",
                jac="3-point",
                bounds=[box[i] for i in rest],
                options={"ftol": 1e-9, "maxiter": 50},
            )
            out = u.copy()
            out[rest] = res.x
            return float(res.fun), out

        sd = self._lr_wald_sd_u(coords, [along], self.params)
        step = 0.0 if sd is None else float(sd[0])
        if not (onp.isfinite(step) and step > 0):
            step = 1.0
        step = float(onp.clip(_LR_ALONG_STEP * step, 0.02, 0.5))
        start = self._lr_start(onp.asarray(u_root, dtype=float), box)
        with np.errstate(all="ignore"), ignoring_warnings():
            sides = []
            for sign in (-1.0, 1.0):
                points = []
                u = start
                for _ in range(_LR_ALONG_STEPS):
                    u = u.copy()
                    u[k] += sign * step
                    lo, hi = box[k]
                    if (lo is not None and u[k] < lo) or (
                        hi is not None and u[k] > hi
                    ):
                        break
                    dev, u = solve(u)
                    if not dev < crit + _LR_ALONG_RISE:
                        break
                    points.append((dev, u))
                sides.append(points)
            line = [*reversed(sides[0]), (crit, start), *sides[1]]
            lows = [
                line[i]
                for i in range(len(line))
                if line[i][1] is not start
                and all(
                    line[i][0] <= line[m][0]
                    for m in (i - 1, i + 1)
                    if 0 <= m < len(line)
                )
            ]
            starts = [u for _, u in sorted(lows, key=lambda p: p[0])]
            for u in self._lr_members_there(theta, idx, free, coords) + starts:
                found = _LRPath()
                nll = self._profile_neg_ll(idx, value, path=found, only=[u])
                dev = float(2.0 * (nll - nll_hat))
                if found.w and 0.0 <= dev < lowest:
                    # (the lowest of them: the walk goes on from it, and has
                    # only so many restarts)
                    lowest = dev
                    best = dev, (found.u[-1], found.f[-1])
        return best

    def _lr_lower_side(
        self, idx: int, crit: float, direction: Any, value: float
    ) -> float:
        """A side the shared walk left open or could not find (``value``),
        walked once more on the lower of the two fits the other parameters
        can have (``_lr_lower_branch``) at every point: the first crossing,
        or ``value`` where none is found.

        The walk's own profile comes from starts beside its last points, so
        where the two fits are near in deviance it read the one at one step
        and the other at the next, and its root-finder met a jump: a
        LogLogistic's upper bound on its scale was left open at 15.17 where
        the region ends at 18.53.

        It goes no further than where the likelihood is rounding
        (``_lr_is_rounding``): no crossing can be shown there. A
        zero-inflated LogNormal's ``sigma`` of 2e7 goes with a ``mu`` of
        -5e14, and most of a minute went on a root in that, which was not
        kept. (That another parameter has run off is no reason to stop: a
        Weibull's ``alpha`` of 3e13 has all its digits.)"""
        coords, _ = self._lr_coords()
        coord: _LRCoord = coords[idx]
        nll_hat = self._lr_reference_nll()
        at_fit = float(self._lr_neg_ll(onp.asarray(self.params, dtype=float)))
        if not 2.0 * (at_fit - nll_hat) < crit:
            return value  # the level leaves the fit out: no way out from it
        path = _LRPath()

        def deviance(w: float) -> float:
            at = coord.from_u(w)
            nll = self._profile_neg_ll(idx, at, path=path)
            dev = float(2.0 * (nll - nll_hat))
            if onp.isfinite(dev) and path.w:
                if self._lr_is_rounding(idx, path):
                    return onp.nan
                low = self._lr_lower_branch(idx, at, dev, path.u[-1])
                if low is not None:
                    path.add(w, *low[1])
                    dev = low[0]
            return dev

        w = coord.to_u(float(self.params[idx]))
        step = self._lr_first_step(idx, coords, coord, float(self.params[idx]))
        with np.errstate(all="ignore"), ignoring_warnings():
            for _ in range(_LR_LOWER_STEPS):
                ahead = w + direction * step
                if not coord.ends[0] < ahead < coord.ends[1]:
                    return value
                if self._past_digits(idx, direction, coord.from_u(ahead)):
                    return value
                dev = deviance(ahead)
                if not onp.isfinite(dev):
                    return value
                if dev >= crit:
                    break
                w, step = ahead, 1.5 * step
            else:
                return value
            try:
                root = brentq(
                    lambda v: deviance(v) - crit,
                    *sorted((w, ahead)),
                    xtol=1e-9,
                )
            except (
                ValueError
            ):  # (an end solved again on the other fit, or nan)
                return value
            if abs(deviance(root) - crit) > _LR_RESOLVED:
                return value
            if self._lr_past_the_doubles(idx, path):
                return value
            again = 2.0 * (self._lr_refit_by_size(idx, path) - nll_hat)
            if again < crit - _LR_RESOLVED:
                # (not the profile's least: no end of it)
                return value
        key = self._lr_key(idx, crit, direction)
        found = float(coord.from_u(root))
        for kept in ("_lr_open", "_lr_unresolved", "_lr_rejected"):
            self.__dict__.get(kept, {}).pop(key, None)
        self.__dict__.get("_lr_rejected_why", {}).pop(key, None)
        self.__dict__.setdefault("_lr_sides", {})[key] = found
        self._lr_keep_points(idx, key, coord, path, crit, nll_hat)
        return found

    def _lr_is_rounding(self, idx: int, path: _LRPath) -> bool:
        """Whether the likelihood at the last point of ``path``, a profile
        of parameter ``idx``, is rounding: a few units in the last place of
        one of the distribution's own parameters move the deviance by more
        than a crossing is solved to."""
        coords, _ = self._lr_coords()
        free = [
            j for j in range(len(coords)) if j != idx and j not in self._held
        ]
        theta = onp.array(self.params, dtype=float)
        theta[idx] = coords[idx].from_u(path.w[-1])
        theta[free] = [coords[j].from_u(v) for j, v in zip(free, path.u[-1])]
        here = float(self._lr_neg_ll(theta))
        for j in self._core_idx:
            for units in (-4.0, 4.0):
                moved = theta.copy()
                moved[j] += units * onp.spacing(abs(theta[j]))
                by = 2.0 * abs(float(self._lr_neg_ll(moved)) - here)
                if not by <= _LR_RESOLVED:
                    return True
        return False

    def _lr_refit_by_size(self, idx: int, path: _LRPath) -> float:
        """The negative log-likelihood at the last point of ``path``, a
        profile of parameter ``idx``, with the others fitted again, each of
        the distribution's own as a multiple of what it is there.

        Out on a ridge a location goes as the square of its spread: at a
        LogNormal's ``sigma`` of 262,482 the best ``mu`` is 1.228
        ``sigma ** 2``, 1.5e10 from the 1.0045 it had stopped at. In steps
        of ``mu`` that is level, and the deviance, 3.842 there for 3.5016,
        was taken for a crossing of 3.841."""
        coords, _ = self._lr_coords()
        free = [
            j for j in range(len(coords)) if j != idx and j not in self._held
        ]
        at, best = path.u[-1], float(path.f[-1])
        theta = onp.array(self.params, dtype=float)
        theta[idx] = coords[idx].from_u(path.w[-1])
        by_size = [j in self._core_idx for j in free]

        def neg_ll(v: npt.NDArray) -> float:
            point = theta.copy()
            for j, start, sized, step in zip(free, at, by_size, v):
                if sized:
                    point[j] = coords[j].from_u(start) * onp.exp(step)
                else:
                    point[j] = coords[j].from_u(start + step)
            nll = float(self._lr_neg_ll(point))
            return nll if onp.isfinite(nll) else onp.inf

        if not free:
            return best
        for size in (0.2, -0.2):
            start = onp.zeros(len(free))
            found = minimize(
                neg_ll,
                start,
                method="Nelder-Mead",
                options={
                    "initial_simplex": onp.vstack(
                        [start, size * onp.eye(len(free))]
                    ),
                    "xatol": 1e-6,
                    "fatol": 1e-7,
                    "maxiter": 200 * len(free),
                },
            )
            best = min(best, float(found.fun))
        return best

    def _lr_past_the_doubles(self, idx: int, path: _LRPath) -> bool:
        """Whether another parameter at the last point of ``path``, a
        profile of parameter ``idx``, is held by the smallest a double holds,
        short of what it would go to: a share, or one of the distribution's
        own whose least value is 0. (Not by the largest: a Weibull's lower
        end of ``beta`` was right with ``alpha`` at 7e301, the likelihood
        level in it by then.)

        The deviance rises there for that alone, and was taken for the end,
        with no warning. With right truncation the share of zeros goes to 0
        with the probability of the window: a LogNormal's was 3.5e-305 at
        ``sigma`` = 60 and is e^-1661 at 92.5, where the deviance, level at
        4.57, had risen to 6.63. An ExpoWeibull's ``alpha`` is e^-1150 on
        the way to ``beta`` = 0, and ``beta`` ended at 0.0038."""
        coords, _ = self._lr_coords()
        free = [
            j for j in range(len(coords)) if j != idx and j not in self._held
        ]
        for j, u in zip(free, path.u[-1]):
            value = float(coords[j].from_u(u))
            if j in self._core_idx and self._bounds[j][0] == 0:
                if value < _LR_LEAST:
                    return True
            elif j in (self._f0_idx, self._p_idx) and 0 < value < _LR_LEAST:
                return True
        return False

    def _offset_to_corner(
        self, idx: int, crit: float, direction: Any, value: float
    ) -> float:
        """The offset's upper side where its walk ran into noise a hair
        below the first failure: the first failure. Near the corner the
        searches stop at whichever wall the refused likelihood leaves
        them (``_corner_side``), and the deviance there is noise
        (``_lr_walk``'s *Resolution*); the walk had got within the corner
        gap of ``_lr_corner`` before it, which is where the offset's
        interval ends. And wherever it ends short of there at a level whose
        region is known to reach the corner (``_lr_offset_pass``): a wall
        that it took for a crossing, at 80% and not at 95%, or on one
        processor and not on the next."""
        if idx != self._gamma_idx or not direction > 0:
            return value
        hi = self._bounds[idx][1]
        key = self._lr_key(idx, crit, direction)
        between = self._lr_offset_pass()
        if between is not None and crit >= between[0] and value < hi:
            nll = self._lr_unguarded(float(onp.log(hi - value)), _LRPath())
            if nll is not None and nll[1] < self._lr_reference_nll():
                self.__dict__.setdefault("_lr_above", {})[key] = float(value)
            for kept in ("_lr_unresolved", "_lr_open"):
                self.__dict__.get(kept, {}).pop(key, None)
            self.__dict__["_lr_sides"][key] = float(hi)
            return float(hi)
        if not onp.isnan(value):
            return value
        unresolved = self.__dict__.get("_lr_unresolved", {})
        beyond = unresolved.get(key)
        if hi is None or beyond is None:
            return value
        if float(hi) - beyond > 1e-6 * (float(hi) - float(self.params[idx])):
            return value
        del unresolved[key]
        self.__dict__["_lr_sides"][key] = float(hi)
        return float(hi)

    def _lr_offset_limit(self) -> Any:
        """The family's limit as the offset runs to -inf
        (``fitters.mle.offset_limit_fit``), fitted to the data, kept;
        ``None`` where there is no such limit (see ``_limit_deviance``)."""
        if "_lr_offset_limit_kept" not in self.__dict__:
            fit = None
            if self._gamma_idx is not None and not self._held:
                from .fitters.mle import offset_limit_fit

                fit = offset_limit_fit(self.model)()
                if fit is not None and not onp.isfinite(fit._neg_ll):
                    fit = None
            self.__dict__["_lr_offset_limit_kept"] = fit
        return self.__dict__["_lr_offset_limit_kept"]

    def _lr_limit_nll(self) -> float | None:
        """The negative log-likelihood of the family's limit as the offset
        runs to -inf (``_lr_offset_limit``); ``None`` where there is no
        such limit (see ``_limit_deviance``)."""
        fit = self._lr_offset_limit()
        return None if fit is None else float(fit._neg_ll)

    def _lr_supremum_nll(self) -> float | None:
        """The family's limit as the offset runs to -inf
        (``_lr_limit_nll``) where it fits the data better than the fit:
        the likelihood's supremum is then there, not at the fit (which
        has run off towards it, or stopped at a lower local maximum), and
        the deviances of the likelihood-ratio bounds are measured from it
        (``_lr_reference_nll``). An offset LogNormal of 40 near-Normal
        values stopped at gamma = -68.1, its deviance from the Normal
        0.375: its bounds were measured from that point, and too wide."""
        return self._lr_limit_nll()

    def _limit_deviance(self) -> float | None:
        """The deviance of the family's limit as the offset runs to -inf
        (the Normal for a Gamma or a LogNormal, the Logistic for a
        LogLogistic, the smallest extreme value distribution for a
        Weibull; ``fitters.mle.offset_limit``) against the fit, kept;
        ``None`` where there is no such limit (no offset, a limited
        failure population, zero inflation, a hazard ratio, a family
        without one, or a parameter held fixed, which the limit cannot
        follow) or its own fit is not a verified maximum."""
        if "_lr_limit_dev" not in self.__dict__:
            dev = None
            if self._gamma_idx is not None and not self._held:
                nll = self._lr_limit_nll()
                if nll is not None:
                    nll_hat = self._lr_neg_ll(
                        onp.asarray(self.params, dtype=float)
                    )
                    dev = 2.0 * (nll - nll_hat)
                    dev = float(dev) if onp.isfinite(dev) else None
            self.__dict__["_lr_limit_dev"] = dev
        return self.__dict__["_lr_limit_dev"]

    def _towards_limit(self, d_lim: float) -> list[float]:
        """The profile deviance of the offset at ``gamma_hat - spread *
        10**k``, ``k = 0, 1, ...`` (``spread`` the range of the data),
        while the searches settle it (``_profile_neg_ll`` gives ``nan``
        where they cannot) and it stays within ``_LR_RESOLVED`` of the
        limit's deviance ``d_lim`` or below it, kept."""
        if "_lr_towards_limit" not in self.__dict__:
            idx = self._gamma_idx
            assert idx is not None
            theta_hat = float(self.params[idx])
            nll_hat = self._lr_neg_ll(onp.asarray(self.params, dtype=float))
            x = onp.asarray(self.surv_data.x, dtype=float)
            x = x[onp.isfinite(x)]
            spread = float(x.max() - x.min()) if x.size else 0.0
            spread = spread if spread > 0 else max(1.0, abs(theta_hat))
            devs: list[float] = []
            for k in range(_LR_LIMIT_RUNGS):
                with np.errstate(all="ignore"):
                    nll = self._profile_neg_ll(
                        idx, theta_hat - spread * 10.0**k
                    )
                dev = 2.0 * (nll - nll_hat)
                if not onp.isfinite(dev) or dev > d_lim + _LR_RESOLVED:
                    break
                devs.append(float(dev))
            self.__dict__["_lr_towards_limit"] = devs
        return self.__dict__["_lr_towards_limit"]

    def _lr_edge_limit(
        self, idx: int, direction: Any, nll_hat: float
    ) -> float | None:
        """The offset's lower side runs to the family's limit as the
        offset runs to -inf: its deviance there is the limit's
        (``_limit_deviance``), from ``nll_hat``."""
        if idx == self._gamma_idx and direction < 0:
            nll = self._lr_limit_nll()
            if self._limit_deviance() is None or nll is None:
                return None
            return float(2.0 * (nll - nll_hat))
        return super()._lr_edge_limit(idx, direction, nll_hat)

    def _limit_side(self, idx: int, crit: float, direction: Any) -> bool:
        """Whether the offset's lower side is minus infinity because the
        family's limit as the offset runs to -inf (``_limit_deviance``)
        fits the data at least as well as the offset fit (its deviance
        at most ``_LR_RESOLVED``, and below ``crit``).

        The likelihood's supremum is then at the limit (or the fit has
        run off towards it), not at a finite offset, so no offset down to
        -inf is excluded. The walk is not run: far out it reads noise as
        a crossing (an offset LogNormal of 40 near-Normal values, limit
        deviance -0.34, gave -3.4e14 at 99%; LogLogistic fits run off to
        offsets of -4e4 gave -2.8e8) or gives up (``nan``)."""
        if not (idx == self._gamma_idx and direction < 0):
            return False
        d_lim = self._limit_deviance()
        return d_lim is not None and d_lim <= min(_LR_RESOLVED, crit)

    def _offset_to_limit(
        self, idx: int, crit: float, direction: Any, value: float
    ) -> float:
        """The offset's lower side where its walk could not settle the
        profile (``value`` nan): minus infinity where the family's limit
        as the offset runs to -inf is inside the region.

        As the offset runs to -inf the profile deviance tends to the
        limit's (``_limit_deviance``), along a valley the searches lose
        far out (a Weibull's shape and scale run to infinity together,
        and its likelihood loses its last digits there), so the walk gave
        up before the edge. The bound is the edge where the limit's
        deviance is below ``crit``, and the profile on the way to it
        (``_towards_limit``) stays below ``crit``, rising at each of at
        least three settled points, the last within a quarter of the gap
        between the limit's deviance and ``crit`` of the limit's. Then
        the profile is converging on a limit inside the region. Otherwise
        ``value`` (``nan``, with the warning) stands: the bound is not
        determined."""
        if not (onp.isnan(value) and idx == self._gamma_idx and direction < 0):
            return value
        d_lim = self._limit_deviance()
        if d_lim is None or d_lim + _LR_RESOLVED >= crit:
            return value
        devs = self._towards_limit(d_lim)
        rising = all(b > a for a, b in zip(devs, devs[1:]))
        if not (
            len(devs) >= 3
            and rising
            and max(devs) < crit
            and d_lim - devs[-1] <= 0.25 * (crit - d_lim)
        ):
            return value
        return self._side_is_edge(idx, crit, direction)

    def _side_is_edge(self, idx: int, crit: float, direction: Any) -> float:
        """Keep the edge of parameter ``idx``'s space as its side
        ``direction`` at ``crit``, and return it."""
        coords, _ = self._lr_coords()
        edge = float(coords[idx].edge(direction))
        key = self._lr_key(idx, crit, direction)
        self.__dict__.get("_lr_unresolved", {}).pop(key, None)
        self.__dict__.get("_lr_open", {}).pop(key, None)
        self.__dict__.setdefault("_lr_sides", {})[key] = edge
        self.__dict__.setdefault("_lr_points", {}).setdefault(key, [])
        return edge

    def _far_side(
        self, idx: int, crit: float, direction: Any, value: float
    ) -> float:
        """A side that runs off with the offset, whose walk ended where the
        times less the offset have lost their digits: a crossing more than
        ``_LR_LEVEL_GAPS`` ranges of the data out, or none found
        (``value`` nan).

        Such a side is the edge of its space where the profile has levelled
        off below ``crit`` before that (``_lr_far_level``): what a walk
        reads beyond is rounding. It gave ``nan`` or a number like 85,307
        for a Weibull's shape that has no upper end. Otherwise ``value``
        stands."""
        opened = self._lr_key(idx, crit, direction) in self.__dict__.get(
            "_lr_open", {}
        )
        if idx == self._gamma_idx and value == -onp.inf and not opened:
            return self._late_crossing(crit, value)
        if onp.isfinite(value) and value != 0 or onp.isnan(value) or opened:
            if self._past_digits(idx, direction, value):
                level = self._lr_far_level()
                if level is not None and level < crit - _LR_RESOLVED:
                    return self._side_is_edge(idx, crit, direction)
        return value

    def _past_the_crossing(
        self, idx: int, crit: float, direction: Any, value: float
    ) -> float:
        """A side that ends on a crossing ``value``, or further out where
        another fit of the other parameters is still in the region past it
        (``_lr_other_fit``): a limited-failure LogNormal's offset ended at
        15.70, for minus infinity, and an ExpoWeibull's shape at 90,500, for
        infinity, lost to rounding.

        Not the sides of the scale and the shape where the region reaches
        the corner, which are told by that. On the way to a power law past
        the entry (``_TAILS``) the location runs off with the square of the
        spread, and a double has no share close enough to 1: a side there
        that goes on past its crossing is left open."""
        coords, _ = self._lr_coords()
        ridge = _PLACES.get(self.dist.name)
        if (
            ridge is None
            or self._gamma_idx is None
            or self._held
            or idx not in (self._gamma_idx, *self._core_idx[:2])
            or (idx == self._gamma_idx and direction > 0)
            or not onp.isfinite(value)
            or value == coords[idx].edge(direction)
            or self._lr_offset_reach() is None
            or (idx != self._gamma_idx and self._lr_corner(crit))
        ):
            return value
        tail = _TAILS.get(self.dist.name)
        on_tail = (
            tail is not None
            and idx != self._gamma_idx
            and direction * tail[self._core_idx.index(idx)][0] > 0
            and bool(onp.isfinite(onp.asarray(self.surv_data.tl)).any())
        )
        end, points, reached = further_side(
            ByPlace(self, idx, ridge),
            crit,
            float(direction),
            float(value),
            _LR_LEVEL_GAPS[1],
            _LR_RESOLVED,
            ends=not on_tail,
        )
        if end is None:
            return value
        key = self._lr_key(idx, crit, direction)
        for kept in (
            "_lr_open",
            "_lr_unresolved",
            "_lr_rejected",
            "_lr_rejected_why",
            "_lr_param_checked",
        ):
            self.__dict__.get(kept, {}).pop(key, None)
        self.__dict__.setdefault("_lr_sides", {})[key] = end
        self.__dict__.setdefault("_lr_points", {}).setdefault(key, []).extend(
            points
        )
        if reached is not None:
            self.__dict__.setdefault("_lr_open", {})[key] = reached
        return end

    def _tail_side(
        self, idx: int, crit: float, direction: Any, value: float
    ) -> float:
        """A side of left-truncated data along which the family runs to a
        power law past the entry (``_TAILS``), where the profile solved
        again on the way there (``_lr_on_tail``) is below ``crit`` at the
        crossing ``value``: the crossing further out, or the edge of the
        parameter's space, open, where there is none.

        On that way the location moves with the square of a LogNormal's
        sigma and the offset runs off as well. The walk's searches, from
        beside its last points, were left behind, and it read a crossing
        wherever one was left far enough: a sigma of 27,963 or of 3,692,
        by the steps it took, where the region has no end (#2043)."""
        coords, _ = self._lr_coords()
        if not onp.isfinite(value) or value == coords[idx].edge(direction):
            return value
        least = self._lr_on_tail(idx, direction)
        if least is None:
            return value
        further, nearer = _TAILS[self.dist.name][self._core_idx.index(idx)][2:]
        last = value
        if not least(value) < crit - _LR_TAIL_BELOW:
            level = self._tail_levels(idx, direction, value, least, nearer)
            if level is None or not least(level) < crit - _LR_TAIL_BELOW:
                return value
            last = level
        key = self._lr_key(idx, crit, direction)
        self.__dict__.get("_lr_param_checked", {}).pop(key, None)
        # (with a share the solve is a little high far out, and could read a
        # crossing of its own: the side is left open)
        out = last == value and self._p_idx is None
        for _ in range(_LR_TAIL_STEPS if out else 0):
            ahead = further(last)
            dev = least(ahead)
            if dev >= crit:
                # (what the last digits kept out of reach could take off it)
                if not 2.0 * dev - least(ahead, 0.1 * _LR_TAIL_LOST) >= crit:
                    break
                coord = coords[idx]
                root = brentq(
                    lambda u: least(coord.from_u(u)) - crit,
                    *sorted((coord.to_u(last), coord.to_u(ahead))),
                    xtol=1e-9,
                )
                found = float(coord.from_u(root))
                self.__dict__.setdefault("_lr_sides", {})[key] = found
                return found
            last = ahead
        reached = last, least(last)
        edge = self._side_is_edge(idx, crit, direction)
        self.__dict__.setdefault("_lr_open", {})[key] = reached
        return edge

    def _tail_levels(
        self,
        idx: int,
        direction: Any,
        value: float,
        least: Callable[..., float],
        nearer: Callable[[float], float],
    ) -> float | None:
        """For a crossing ``value`` so far out that the likelihood lacks
        the digits to solve it there (``_lr_on_tail``), the furthest value
        short of it that is solved, where the profile has levelled off;
        ``None`` where it has not, or where it is solved at ``value``."""

        def settled(at: float) -> bool:
            # (a tenth of the rounding is three times less of the way out)
            away = least(at, 0.1 * _LR_TAIL_LOST) - least(at)
            return bool(away < _LR_TAIL_BELOW)

        # (with a share a solve that got nowhere can look settled)
        if self._p_idx is None and settled(value):
            return None
        for _ in range(_LR_TAIL_BACK):
            value = nearer(value)
            before = nearer(value)
            if not direction * (before - float(self.params[idx])) > 0:
                return None
            if settled(value):
                # (with a share the solve is a little high out there)
                change = abs(least(value) - least(before))
                if self._p_idx is not None:
                    if change < _LR_LEVEL:
                        return value
                else:
                    return value if change < _LR_TAIL_BELOW else None
        return None

    def _lr_on_tail(
        self, idx: int, direction: Any
    ) -> Callable[..., float] | None:
        """The profile deviance of parameter ``idx`` held at a value on its
        way to the power law past the entry (``_TAILS``), solved over the
        offset's gap to the first entry and the rate of failure at the
        middle of the times, which settle there, where the likelihood has
        its digits (rounding takes less than ``most`` of it). ``None`` for
        a side with no such way: another family or side, a model with zero
        inflation, a parameter held, or a row with no entry.

        A limited share goes to 1 there, as the survival at the entry goes
        to 0: what settles is the odds of an immune unit against that
        survival, and the search is over those (the likelihood keeps them
        where a double has no share so close to 1, ``_lr_near_one``)."""
        tail = _TAILS.get(self.dist.name)
        j = self._gamma_idx
        if (
            tail is None
            or j is None
            or idx not in self._core_idx
            or self._held
            or self._f0_idx is not None
        ):
            return None
        q = self._p_idx
        if q is not None and not (
            self._lr_logs() and onp.all(self.surv_data.tr == onp.inf)
        ):
            return None
        k = self._core_idx.index(idx)
        sign, member = tail[k][:2]
        data = self.surv_data
        entry = onp.asarray(data.tl, dtype=float)
        if direction * sign < 0 or not onp.isfinite(entry).all():
            return None
        x = onp.asarray(data.x, dtype=float)
        x = x if x.ndim == 1 else x.mean(axis=1)
        first, middle = float(entry.min()), float(onp.median(x))
        if not middle > first:
            return None
        spread = float(onp.ptp(onp.append(x, first)))
        n = onp.asarray(data.n, dtype=float)
        failed = float(n[known_to_have_failed(data.c, data.t)].sum())
        rate = onp.log(max(failed, 1.0) / float(onp.sum(n * (x - entry))))
        nll_hat = self._lr_reference_nll()
        share: list[tuple] = [()] if q is None else [(-3.0,), (0.0,), (3.0,)]

        def least(value: float, most: float = _LR_TAIL_LOST) -> float:
            def theta(v: npt.NDArray) -> npt.NDArray:
                out = onp.array(self.params, dtype=float)
                out[j] = first - spread * onp.exp(v[0])
                size = middle - out[j]
                out[self._core_idx] = member(value, size, onp.exp(v[1]) * size)
                if q is not None:
                    past = self.dist.sf(first - out[j], *out[self._core_idx])
                    out[q] = 1.0 / (1.0 + onp.exp(v[2]) * float(past))
                return out

            def lost(at: npt.NDArray) -> float:
                log_sf = self.dist.log_sf(x - at[j], *at[self._core_idx])
                return onp.finfo(float).eps * float(onp.sum(n * abs(log_sf)))

            def deviance(v: npt.NDArray) -> float:
                at = theta(v)
                if not onp.isfinite(at).all():
                    return onp.inf
                # (a scale of 2e-323 has two binary digits: the members next
                # to it are far apart, and none may be near the best)
                size = abs(at[self._core_idx])
                if ((size > 0) & (size < onp.finfo(float).tiny)).any():
                    return onp.inf
                if not lost(at) < most:
                    return onp.inf
                nll = float(self._lr_neg_ll(at))
                return 2.0 * (nll - nll_hat) if onp.isfinite(nll) else onp.inf

            def solve(start: Any) -> Any:
                return minimize(
                    deviance,
                    start,
                    method="Nelder-Mead",
                    options={"xatol": 1e-5, "fatol": 1e-7},
                )

            with np.errstate(all="ignore"), ignoring_warnings():
                starts = [
                    onp.array([gap, rate, *odds])
                    for gap in _LR_TAIL_GAPS
                    for odds in share
                ]
                if q is not None:
                    starts = sorted(starts, key=deviance)[:3]
                found = min(map(solve, starts), key=lambda res: float(res.fun))
            return float(found.fun)

        return least

    def _past_digits(self, idx: int, direction: Any, value: float) -> bool:
        """Whether ``value``, on a side that runs off with the offset, is
        more than ``_LR_LEVEL_GAPS`` ranges of the data out (as ``nan``, and
        the edge itself, are)."""
        ridge = _RIDGES.get(self.dist.name)
        if ridge is None or self._gamma_idx is None:
            return False
        if idx == self._gamma_idx:
            if direction > 0:
                return False
            size = float(self.params[idx]) - value
        elif idx in self._core_idx:
            k = self._core_idx.index(idx)
            runs = getattr(self.dist, "_offset_limit_sides", ())
            if (k, float(onp.sign(direction))) not in runs:
                return False
            spread = ridge[0](*self.params[self._core_idx])[1]
            with np.errstate(all="ignore"):
                size = float(ridge[2][k](onp.float64(value), spread))
        else:
            return False
        x = onp.asarray(self.surv_data.x, dtype=float)
        reach = float(onp.ptp(x[onp.isfinite(x)]))
        return not size <= _LR_LEVEL_GAPS[0] * reach

    def _late_crossing(self, crit: float, value: float) -> float:
        """The offset's lower side where its walk read the profile as level
        and gave the edge (``value``), though it levels off above ``crit``
        (``_lr_far_level``): the crossing, solved on the ridge. A LogNormal's
        profile that levels at 3.863 crosses 3.841 at an offset of -906."""
        level, least = self._lr_far_level(), self._lr_on_ridge()
        out = _LR_LEVEL_GAPS[1]
        if level is None or least is None or least(out) <= crit + _LR_RESOLVED:
            return value
        j = cast(int, self._gamma_idx)
        x = onp.asarray(self.surv_data.x, dtype=float)
        spread = float(onp.ptp(x[onp.isfinite(x)]))
        hi = float(self._bounds[j][1])
        # (the first crossing, going out from the estimate)
        inner = onp.log((hi - float(self.params[j])) / spread)
        steps = onp.linspace(inner, onp.log(out), 25)
        last = steps[0]
        for step in steps[1:]:
            if least(float(onp.exp(step))) > crit:
                root = brentq(
                    lambda u: least(float(onp.exp(u))) - crit, last, step
                )
                return hi - spread * float(onp.exp(root))
            last = step
        return value

    def _lr_far_level(self) -> float | None:
        """The deviance at which the offset's profile levels off as the
        offset runs to minus infinity, kept, for ``_far_side``.

        The offset is held at gaps to the first failure of
        ``_LR_LEVEL_GAPS`` ranges of the data, and the rest solved in the
        place and the log spread of the family's members there
        (``_RIDGES``), in which the likelihood is round: in the scale and
        the shape it is a valley a ten thousandth wide. Each deviance is a
        point's, so one below a critical value shows the region that far
        out. The level is the last, and as much again as it changed from
        the one before; ``None`` where that is more than ``_LR_LEVEL``."""
        if "_lr_far_level_kept" not in self.__dict__:
            self.__dict__["_lr_far_level_kept"] = self._find_far_level()
        return self.__dict__["_lr_far_level_kept"]

    def _find_far_level(self) -> float | None:
        """``_lr_far_level``, found."""
        least = self._lr_on_ridge()
        if least is None:
            return None
        near, far = (least(g) for g in _LR_LEVEL_GAPS)
        change = abs(far - near)
        return far + change if change < _LR_LEVEL else None

    def _lr_on_ridge(self) -> Callable[[float], float] | None:
        """The offset's profile deviance, a function of its gap to the first
        failure in ranges of the data, solved as ``_lr_far_level`` says;
        ``None`` for a family with no members to place there."""
        ridge = _RIDGES.get(self.dist.name)
        if ridge is None or self._held:
            return None
        to_size, from_size, _ = ridge
        j = cast(int, self._gamma_idx)
        coords, _ = self._lr_coords()
        extra = [k for k in (self._p_idx, self._f0_idx) if k is not None]
        size, sd = to_size(*self.params[self._core_idx])
        place = float(self.params[j]) + size
        x = onp.asarray(self.surv_data.x, dtype=float)
        spread = float(onp.ptp(x[onp.isfinite(x)]))
        nll_hat = self._lr_reference_nll()

        hi = float(self._bounds[j][1])

        def least(gap: float) -> float:
            offset = hi - gap * spread

            def deviance(v: npt.NDArray) -> float:
                theta = onp.array(self.params, dtype=float)
                theta[j] = offset
                theta[self._core_idx] = from_size(
                    place + v[0] * spread - offset, sd * onp.exp(v[1])
                )
                theta[extra] = [
                    coords[k].from_u(u) for k, u in zip(extra, v[2:])
                ]
                nll = float(self._lr_neg_ll(theta))
                return 2.0 * (nll - nll_hat) if onp.isfinite(nll) else onp.inf

            at = [coords[k].to_u(float(self.params[k])) for k in extra]
            starts = [onp.array([0.0, 0.0, *at])]
            share = self._lr_failed_share()
            if share is not None:
                # (and closer together, as in ``_lr_lower_branch``: from the
                # fit's spread the share can go back to 1)
                for shift in (0.0, -float(onp.log(_LR_TIGHTER))):
                    start = starts[0].copy()
                    start[1:3] = shift, coords[extra[0]].to_u(share)
                    starts.append(start)
            with np.errstate(all="ignore"), ignoring_warnings():
                found = [
                    minimize(
                        deviance,
                        start,
                        method="Nelder-Mead",
                        options={
                            "xatol": 1e-6,
                            "fatol": 1e-7,
                            "maxiter": 2000,
                        },
                    ).fun
                    for start in starts
                ]
            return float(min(found))

        return least

    def _lr_side_from_edge(
        self, idx: int, crit: float, direction: Any, key: tuple
    ) -> float:
        """The side ``direction`` of the interval on ``lfp_p`` or ``f0``
        (``idx``) whose estimate is on its closed edge, walked out in the
        parameter itself: steps doubling from its Wald standard error
        (``_LR_EDGE_STEP`` without one) to the first that reaches
        ``crit``, that step walked again in eight, and the crossing solved
        by ``brentq``; the far edge of the space where the deviance stays
        below ``crit`` to it (it cannot: there the data have no
        likelihood); ``nan`` where the deviance is not finite.

        In the logit, which the other parameters' walks move in, the edge
        is at infinity, and the deviance rises by about 1e-8 per unit
        there: the walk took that for a profile levelling off below the
        critical value, and the bound for the far edge."""
        coords, _ = self._lr_coords()
        coord: _LRCoord = coords[idx]
        far = coord.lo if direction < 0 else coord.hi
        theta_hat = float(self.params[idx])
        nll_hat = self._lr_neg_ll(onp.asarray(self.params, dtype=float))
        path = _LRPath()
        solved: dict[float, float] = {}

        def dev(v: float) -> float:
            v = float(v)
            if v not in solved:
                nll = self._profile_neg_ll(idx, v, path=path)
                solved[v] = 2.0 * (nll - nll_hat)
            return solved[v]

        def f(v: float) -> float:
            d = dev(v)
            return (_LR_UNREACHABLE if d == np.inf else d) - crit

        # Always a matrix here: these searches set their own
        # (``_wald_covariance``, ``nan`` where it has no scale)
        cov = cast(npt.NDArray, self._lr_wald_cov())
        var = cov[idx, idx]
        step = float(onp.sqrt(var)) if onp.isfinite(var) and var > 0 else 0.0
        step = step if step > 0 else _LR_EDGE_STEP
        prev = theta_hat
        value = onp.nan
        with np.errstate(all="ignore"):
            for _ in range(80):
                v = theta_hat + direction * step
                step *= 2.0
                at_far = direction * (v - far) >= 0
                if at_far:
                    v = float(far)
                if dev(v) >= crit:
                    for s in onp.linspace(prev, v, 9)[1:]:
                        if dev(s) >= crit:
                            a, b = sorted((prev, float(s)))
                            try:
                                value = float(
                                    brentq(f, a, b, xtol=1e-12, rtol=1e-10)
                                )
                            except ValueError:
                                value = onp.nan
                            break
                        if not onp.isfinite(dev(s)):
                            break
                        prev = float(s)
                    break
                if not onp.isfinite(dev(v)):
                    break
                if at_far:
                    value = float(far)
                    break
                prev = v
        self._lr_keep_points(idx, key, coord, path, crit, nll_hat)
        return value

    def _ensure_surv_data(self) -> None:
        # (the model's, which it made available)
        return None

    # -- an offset fit on the first failure ---------------------------------
    def _lr_unbounded_fit(self) -> bool:
        """Whether the offset fit is not a maximum because the likelihood
        is unbounded as the offset approaches the first failure: its own
        likelihood is not finite; or it rises towards the first failure
        (the deviance with the offset moved half its gap there, the other
        parameters held, is below 0, or no double lies between) and the
        base density at its origin is not finite and positive, so that
        it rises without bound (infinite for a Weibull, Gamma or
        LogLogistic shape below 1; the LogNormal's along a path; Smith,
        1985; Cheng and Amin, 1983, as at the corner, ``_lr_corner``).
        There is then no maximum-likelihood estimate. An Exponential's
        density is finite and positive at its origin: its likelihood
        rises to a genuine maximum on the first failure."""
        j = self._gamma_idx
        if j is None or j in self._held:
            return False
        hi = self._bounds[j][1]
        if hi is None:
            return False
        theta = onp.asarray(self.params, dtype=float)
        with np.errstate(all="ignore"), ignoring_warnings():
            nll_hat = float(self._lr_raw_neg_ll(theta))
            if not onp.isfinite(nll_hat):
                return True
            origin = onp.ravel(
                onp.asarray(
                    self.dist.df(onp.array([0.0]), *theta[self._core_idx]),
                    float,
                )
            )[0]
            if onp.isfinite(origin) and origin > 0:
                return False
            half = theta.copy()
            half[j] = theta[j] + 0.5 * (float(hi) - theta[j])
            if half[j] in (theta[j], float(hi)):
                return True
            nll_half = float(self._lr_raw_neg_ll(half))
        return bool(onp.isfinite(nll_half) and nll_half < nll_hat)

    def _lr_rises_to_edge(self, theta: npt.NDArray) -> bool:
        """Whether the likelihood at ``theta`` keeps rising as the offset
        moves towards the first failure, the rest held, at every halving
        of its gap down to the last double: unbounded there (a
        LogNormal's), not a maximum short of it. A likelihood that is not
        finite at ``theta`` counts as rising."""
        j = cast(int, self._gamma_idx)
        hi = float(self._bounds[j][1])
        with np.errstate(all="ignore"), ignoring_warnings():
            last = float(self._lr_raw_neg_ll(theta))
            if not onp.isfinite(last):
                return True
            point = theta.copy()
            while True:
                nxt = point[j] + 0.5 * (hi - point[j])
                if nxt in (point[j], hi):
                    return True
                point[j] = nxt
                nll = float(self._lr_raw_neg_ll(point))
                if not (onp.isfinite(nll) and nll < last):
                    return False
                last = nll

    def _refuse_unbounded_fit(self) -> None:
        """A likelihood-ratio bound of an offset fit whose likelihood is
        unbounded at the first failure (``_lr_unbounded_fit``) is
        refused: the interval is defined from the maximum, and there is
        none."""
        j = self._gamma_idx
        if j is None or not self._lr_unbounded_fit():
            return
        hi = float(self._bounds[j][1])
        theta = onp.asarray(self.params, dtype=float)
        with np.errstate(all="ignore"):
            origin = onp.ravel(
                onp.asarray(
                    self.dist.df(onp.array([0.0]), *theta[self._core_idx]),
                    float,
                )
            )[0]
        # A family whose theory has its likelihood unbounded for all data
        # (the LogNormal's, along a path: Hill 1963) is unbounded whatever
        # the probe with the rest held finds.
        theory = getattr(self.dist, "_offset_unbounded", None)
        if (
            theory is None
            and not onp.isposinf(origin)
            and not self._lr_rises_to_edge(theta)
        ):
            # The density at the offset is 0 (a Weibull shape above 1):
            # the likelihood rises towards the first failure from the fit
            # and turns down before it, so the fit is short of a maximum
            # inside
            raise ValueError(
                "method='lr': this offset fit is not the maximum of the "
                "likelihood, which still rises as the offset moves towards "
                f"the first failure ({hi:.6g}) and has its maximum short of "
                "it. Refit (from another start, init=...), or fix the "
                "offset with fixed={'gamma': value}."
            )
        why = (
            "the density at the offset is infinite, or grows without "
            "bound, as a shape below 1 makes it"
            if theory is None
            else "for every sample, along a path to it"
        )
        # (spacings are not offered with a limited-failure share or zero
        # inflation)
        use = (
            "Fix the offset with fixed={'gamma': value}."
            if self.model.lfp or self.model.zi
            else "Fit with how='MPS' (maximum product of spacings, Cheng and "
            "Amin 1983) and use method='bootstrap', or fix the offset with "
            "fixed={'gamma': value}."
        )
        raise ValueError(
            "method='lr': the likelihood of this offset fit is unbounded "
            f"as the offset approaches the first failure ({hi:.6g}; {why}), "
            "so there is no maximum-likelihood estimate and no "
            f"likelihood-ratio interval ({theory or 'Smith 1985'}). {use}"
        )

    # -- the offset's corner ------------------------------------------------
    def _lr_corner(self, crit: float) -> bool:
        """Whether the likelihood region at ``crit`` reaches the corner of
        an offset model where the likelihood is unbounded: the offset on
        the first failure, with a base density at its origin that is not
        finite and positive (a Weibull, Gamma or LogLogistic shape below
        1 makes it infinite; the LogNormal reaches it along a path on
        which the likelihood grows without bound; Smith, 1985, Hill,
        1963). The offset's interval then runs up to the first failure
        (its profile deviance stays below ``crit`` there), and the region
        holds points of any likelihood: the extreme of a function over it
        is not defined. An Exponential's density is finite and positive
        at its origin, and its maximum on the first failure is genuine.
        """
        if not self._has_corner():
            return False
        between = self._lr_offset_pass()
        if between is not None:
            return crit >= between[0]
        j = cast(int, self._gamma_idx)
        hi = self._bounds[j][1]
        # Reached at a lower level, it is reached at this one: the region
        # grows with the level (the walk there can stop a hair short of
        # the first failure, where its searches lose the narrow valley)
        reached = self.__dict__.setdefault("_lr_corner_at", set())
        if any(c <= crit for c in reached):
            return True
        gap = float(hi) - self._lr_param_side(j, crit, 1.0)
        if gap <= 1e-6 * (float(hi) - float(self.params[j])):
            reached.add(float(crit))
            return True
        return False

    def _has_corner(self) -> bool:
        """Whether the model has an offset to estimate, a base density at
        its origin that is not finite and positive (``_lr_corner``), and a
        failure seen exactly at the offset's limit. A first failure known
        to an interval, or to be before a time, has a probability there and
        not a density: the likelihood is bounded, and the region ends as
        any other does."""
        j = self._gamma_idx
        if j is None or j in self._held or self._bounds[j][1] is None:
            return False
        x = onp.asarray(self.surv_data.x, dtype=float)
        exact = x[onp.asarray(self.surv_data.c) == 0]
        if not exact.size or float(exact.min()) > float(self._bounds[j][1]):
            return False
        core = onp.asarray(self.params[self._core_idx], dtype=float)
        with np.errstate(all="ignore"):
            origin = onp.ravel(
                onp.asarray(self.dist.df(onp.array([0.0]), *core), float)
            )[0]
        return not (onp.isfinite(origin) and origin > 0)

    def _infinite_at_origin(self, core: npt.NDArray) -> bool:
        """Whether the base density at its origin is infinite at the core
        parameters ``core`` (a Weibull, Gamma or LogLogistic shape below
        1): with the offset on the first failure the likelihood there is
        unbounded."""
        with np.errstate(all="ignore"):
            origin = onp.ravel(
                onp.asarray(self.dist.df(onp.array([0.0]), *core), float)
            )[0]
        return bool(onp.isposinf(origin))

    def _corner_side(self, idx: int, crit: float, direction: Any) -> bool:
        """Whether the side ``direction`` of the interval on the core
        parameter ``idx`` is the edge of its space because the region at
        ``crit`` reaches the offset's corner (``_lr_corner``).

        There the region holds every core point whose base density at its
        origin is infinite, with the offset a hair below the first
        failure: the likelihood is unbounded at each, so no such point is
        excluded at any level, and those points are joined to one another
        through the corner. Where values of ``idx`` towards its edge have
        such points (a Gamma ``alpha`` below 1 and every ``beta``, with the
        shape below 1), the side is that edge. The profile walk cannot find
        it: the searches' likelihood above the fit's maximum is refused
        (``_lr_neg_ll``), and the minimum they report near the corner is
        whichever wall they stop at, which changed with the last bits of
        the arithmetic (a 95% bound of 0.081 on a Gamma ``alpha`` whose 80%
        bound was 0, on Linux x86-64 only)."""
        if idx not in self._core_idx:
            return False
        if not self._lr_corner(crit):
            return False
        coords, _ = self._lr_coords()
        k = self._core_idx.index(idx)
        core_hat = onp.asarray(self.params[self._core_idx], dtype=float)
        others = [
            (i, j)
            for i, j in enumerate(self._core_idx)
            if j != idx and j not in self._held
        ]
        coord = coords[idx]
        lo_u, hi_u = coord.ends
        w_hat = float(
            onp.clip(coord.to_u(float(self.params[idx])), lo_u, hi_u)
        )
        grid = onp.linspace(-20.0, 20.0, 81)

        def has_corner_point(value: float) -> bool:
            core = core_hat.copy()
            core[k] = value
            if self._infinite_at_origin(core):
                return True
            for i, j in others:
                u_j = coords[j].to_u(float(self.params[j]))
                lo_j, hi_j = coords[j].ends
                for u in onp.clip(u_j + grid, lo_j, hi_j):
                    trial = core.copy()
                    trial[i] = coords[j].from_u(float(u))
                    if self._infinite_at_origin(trial):
                        return True
            return False

        # Values ever nearer the edge (10, 20 and 40 units of the search
        # coordinate out from the estimate) must each have a corner point.
        steps = (10.0, 20.0, 40.0)
        with np.errstate(all="ignore"):
            for s in steps:
                u = float(onp.clip(w_hat + direction * s, lo_u, hi_u))
                if not has_corner_point(coord.from_u(u)):
                    return False
        return True

    def _warn_corner(self, what: str) -> None:
        warnings.warn(
            f"The likelihood-ratio region of this offset model at this "
            f"level reaches the first failure with its offset, where the "
            f"likelihood is unbounded (the density at the offset is not "
            f"finite and positive, and a smaller shape makes it "
            f"infinite): the data cannot rule out that degenerate fit at "
            f"this level, and the extreme of {what} over the region is "
            f"not defined, so nan is returned. The interval on the offset "
            f"itself, param_cb('gamma', method='lr'), runs up to the first "
            f"failure. A larger alpha_ci, more failures, or "
            f"method='bootstrap' gives a bound.",
            RuntimeWarning,
            stacklevel=caller_stacklevel(),
        )

    def _cb_lr(self, t: Any, on: str, alpha_ci: float, bound: str) -> Any:
        check_option("bound", bound, BOUNDS)
        check_option("on", on, CB_ON)
        asked = alpha_ci, bound
        alpha_ci, bound = signed_side(alpha_ci, bound)
        crit = critical_value(alpha_ci, bound)
        if self._lr_corner(crit):
            self._warn_corner(f"{on} at each time")
            t = onp.atleast_1d(t)
            shape = (t.size, 2) if bound == "two-sided" else (t.size,)
            return onp.full(shape, onp.nan)
        with self._at_level(crit):
            out = super()._cb_lr(t, on, alpha_ci, bound)
        if on == "df":
            # (the density is the share times the lives' own)
            return out
        return self._lr_with_whole_share(out, t, on, alpha_ci, bound, asked)

    def _lr_with_whole_share(
        self,
        out: npt.NDArray,
        t: Any,
        on: str,
        alpha_ci: float,
        bound: str,
        asked: tuple[float, str],
    ) -> npt.NDArray:
        """The band ``out`` taken out to the one with a limited share of 1,
        where that is within the level.

        The searches hold the share ``p`` at most ``_LR_SHARE_HAIR`` below
        1, which adds as much to a survival of ``1 - p + p S(t)``: a lower
        bound of 4.5e-10 was 1.45e-9. The models with ``p`` = 1 are those
        without a limited share, whose own band at what their best fit
        leaves of the critical value is the region's there. Asked only of
        times at which their survival is small enough for it to show. An end
        of theirs that is not confirmed is taken where it is further out, and
        warned of, at the level and side ``asked``."""
        whole = self._lr_whole_share()
        crit = critical_value(alpha_ci, bound)
        if whole is None or not whole[1] < crit:
            return out
        model, d = whole
        t = onp.atleast_1d(onp.asarray(t, dtype=float))
        with np.errstate(all="ignore"):
            small = onp.asarray(model.sf(t), float) < _LR_SMALL_SURVIVAL
        if not small.any():
            return out
        if self._lr_param_side(cast(int, self._p_idx), crit, 1.0) != 1.0:
            # (that model is not in the part of the region that holds the fit)
            return out
        left = crit - max(d, 0.0)
        theirs = model._lr_extended()
        unsure: list[tuple[int, float]] = []
        with ignoring_warnings(), np.errstate(all="ignore"):
            if theirs is None:
                theirs = model._lr_searches()
                found = theirs._cb_lr_at(t[small], on, left, bound, unsure)
            elif theirs._lr_corner(left):
                return out
            else:
                with theirs._at_level(left):
                    found = theirs._cb_lr_at(t[small], on, left, bound, unsure)
        ends = onp.array(out, dtype=float)
        rows = ends.reshape(len(ends), -1)
        found = onp.reshape(found, (int(small.sum()), -1))
        signs = {"two-sided": (-1.0, 1.0), "lower": (-1.0,)}.get(bound, (1.0,))
        moved = False
        short: set[float] = set()
        for k, sign in enumerate(signs):
            a, b = rows[small, k], found[:, k]
            with np.errstate(invalid="ignore"):
                further = sign * (b - a) > _LR_MOVED * onp.abs(a)
            short |= {
                float(t[small][i])
                for i, side in unsure
                if side == sign and further[i]
            }
            rows[small, k] = onp.where(further, b, a)
            moved = moved or bool(further.any())
        if short:
            warn_unsettled(
                f"at t = {sorted(short)}", *asked, self._lr_instead()
            )
        return ends if moved else out

    def _summary_with_whole_share(
        self,
        out: npt.NDArray,
        alpha_ci: float,
        bound: str,
        what: str,
        small: Callable[[Any], npt.NDArray],
        theirs: Callable[[Any, npt.NDArray, float, str], npt.NDArray],
    ) -> npt.NDArray:
        """``_lr_with_whole_share`` for the bounds ``out`` on another
        function (one row, or one value, for each query): on the hazard
        over a window, or a quantile. ``small(model)`` says at which
        queries the model without a limited share has little enough
        survival left, and ``theirs(model, which, alpha_ci, bound)`` is
        that model's own bounds at them, at a level of its own: the one
        whose critical value is what its fit leaves. Where they warn, each
        query and side is asked for on its own, and one that is not
        confirmed is taken where it is further out, and warned of."""
        asked_alpha, asked = alpha_ci, bound
        alpha_ci, bound = signed_side(alpha_ci, bound)
        whole = self._lr_whole_share()
        crit = critical_value(alpha_ci, bound)
        if whole is None or not whole[1] < crit:
            return out
        model, d = whole
        with np.errstate(all="ignore"):
            which = small(model)
        if not which.any() or (
            self._lr_param_side(cast(int, self._p_idx), crit, 1.0) != 1.0
        ):
            return out
        tail = float(ndtr(-onp.sqrt(crit - max(d, 0.0))))
        level = 2 * tail if bound == "two-sided" else tail
        signs = {"two-sided": (-1.0, 1.0), "lower": (-1.0,)}.get(bound, (1.0,))
        with collecting_warnings() as said:
            found = theirs(model, which, level, bound)
        found = onp.reshape(found, (int(which.sum()), -1))
        unsure = onp.full(found.shape, bool(said))
        if said and found.size > 1:
            for (i, k), _ in onp.ndenumerate(found):
                one = onp.zeros(which.size, dtype=bool)
                one[onp.flatnonzero(which)[i]] = True
                side = "lower" if signs[k] < 0 else "upper"
                with collecting_warnings() as said:
                    found[i, k] = float(
                        onp.ravel(theirs(model, one, tail, side))[0]
                    )
                unsure[i, k] = bool(said)
        ends = onp.array(out, dtype=float)
        rows = ends.reshape(len(ends), -1)
        warned = onp.zeros(len(found), dtype=bool)
        for k, sign in enumerate(signs):
            a, b = rows[which, k], found[:, k]
            with np.errstate(invalid="ignore"):
                further = sign * (b - a) > _LR_MOVED * onp.abs(a)
            # (a quantile that no share short of 1 reaches)
            further |= (a == -sign * onp.inf) & onp.isfinite(b)
            rows[which, k] = onp.where(further, b, a)
            missed = onp.isnan(b) & ~onp.isnan(a)
            warned |= unsure[:, k] & (further | missed)
        if warned.any():
            warn_unsettled(
                f"on {what} for {int(warned.sum())} of {len(rows)} value(s)",
                asked_alpha,
                asked,
                self._lr_instead(),
            )
        return ends

    def _lr_whole_share(self) -> tuple[Any, float] | None:
        """The fit with every unit able to fail (a limited share of 1), and
        its deviance from the reference, kept; ``None`` for a model with no
        estimated share, or whose estimate is by 1: the searches reach 1
        itself there (``_lr_edges``)."""
        if "_lr_whole_share_kept" not in self.__dict__:
            self.__dict__["_lr_whole_share_kept"] = self._fit_whole_share()
        return self.__dict__["_lr_whole_share_kept"]

    def _fit_whole_share(self) -> tuple[Any, float] | None:
        q = self._p_idx
        if q is None or q in self._held or self._lr_edges()[q][1] is not None:
            return None
        model = self.model
        fixed = {self.names[j]: float(self.params[j]) for j in self._held}
        try:
            with ignoring_warnings(), np.errstate(all="ignore"):
                fit = model.dist._fit_from_surpyval_data(
                    self.surv_data,
                    offset=model.offset,
                    zi=model.zi,
                    fixed=fixed or None,
                    hr=None if self.hr == 1 else self.hr,
                )
                fit._ensure_surv_data()
                d = 2.0 * (float(fit.neg_ll()) - self._lr_reference_nll())
        except (ValueError, ArithmeticError, onp.linalg.LinAlgError):
            return None
        return (fit, d) if onp.isfinite(d) else None

    def _summary_cb_lr(
        self,
        fns: list,
        alpha_ci: float,
        bound: str,
        what: str,
        scale: tuple | None = None,
        limit_fns: Callable[[Any], list] | None = None,
    ) -> npt.NDArray:
        alpha_ci, bound = signed_side(alpha_ci, bound)
        crit = critical_value(alpha_ci, bound)
        if self._lr_corner(crit):
            self._warn_corner(what)
            n = len(fns)
            shape = (n, 2) if bound == "two-sided" else (n,)
            return onp.full(shape, onp.nan)
        with self._at_level(crit):
            return super()._summary_cb_lr(
                fns, alpha_ci, bound, what, scale, limit_fns
            )
