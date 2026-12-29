"""The estimation machinery of the fittable parametric distributions.

:class:`OptimisedFitMixin` holds ``fit`` and everything it needs; the
checks of its inputs and its initial guesses are in ``_fit_inputs``
(``FitInputsMixin``, which it inherits).
"""

from __future__ import annotations

import contextlib
import functools
import itertools
import warnings
from collections.abc import Callable, Sequence
from numbers import Number
from typing import TYPE_CHECKING, Any

import numpy.typing as npt
from autograd.tracer import getval

import surpyval.utils.boxed_numpy as np
from surpyval.utils.aliases import family_name, is_own
from surpyval.utils.no_maximum import (
    PASSED_CHECKS,
    STOPPED_SHORT,
    NoFiniteMaximumError,
    ask_first,
    asking_first,
    estimates_only_active,
    fitted_anyway,
    forget_no_maximum,
    maximum_warnings_quiet,
    no_maximum_said,
    none_only_if,
    quiet_maximum_warnings,
    reached,
    warn_local_maximum,
    warn_nearly_level,
    warn_no_maximum,
    warn_unverified,
)
from surpyval.utils.own_law import known_class
from surpyval.utils.removed_names import RemovedName
from surpyval.utils.surpyval_data import (
    SurpyvalData,
    accepts_surpyval_data,
    refuses_what_fit_cannot_take,
)
from surpyval.utils.units import takes_unit
from surpyval.utils.warnings import caller_stacklevel, ignoring_warnings
from surpyval.utils.weights import as_weighted

from ._fit_inputs import FitInputsMixin, normalise_how
from ._maximum_exists import read_data
from ._other_peaks import keep_peaks, warn_of_a_near_one
from ._solve import refuse_a_search, solved_fit, tell_besides
from ._start_stop import joined_rows
from ._weighted import searched_neg_ll
from .fitters import bounds_convert, direct_uniform
from .fitters._truncated_maximum import far_out, likelihood_at
from .fitters.closed_form import (
    at_an_end_results,
    closed_form_results,
    exact_results,
)
from .fitters.direct_shape import start_of
from .fitters.mle import (
    MLE_FAILED,
    asked_for,
    better_offset_limit,
    mle,
    mle_without_a_start,
    offset_limit_fits,
    one_fit,
)
from .fitters.mom import mom
from .fitters.mpp import mpp, mpp_from_ecfd
from .fitters.mps import mps
from .fitters.mps import offset_start as mps_offset_start
from .fitters.mse import mse
from .fitters.no_ceiling import offset_has_no_ceiling, support_has_no_ceiling
from .fitters.offset_formula import a_peak_is_in_sight, formula_peak
from .fitters.offset_verdict import no_peak_refusal
from .fitters.ordinary_peak import is_ordinary_peak
from .fitters.windowed_check import share_cancels
from .parametric import Parametric


def _within(
    init: npt.ArrayLike,
    bounds: tuple[tuple[float | None, float | None], ...],
) -> npt.NDArray:
    """``init`` with each parameter that is not inside its range moved into
    it: to the middle, or 1 from the end that a range with one has."""
    start = np.array(np.atleast_1d(init), dtype=float)
    if len(start) != len(bounds):
        return start
    for i, (low, high) in enumerate(bounds):
        if (low is None or start[i] > low) and (
            high is None or start[i] < high
        ):
            continue
        if low is not None and high is not None:
            start[i] = (low + high) / 2
        elif low is not None:
            start[i] = low + 1
        elif high is not None:
            start[i] = high - 1
    return start


def _search_units(
    init: npt.NDArray,
    bounds: tuple[tuple[float | None, float | None], ...],
    fixed_idx: list[int] | tuple[int, ...] = (),
) -> list[float]:
    """Per-parameter ``units`` for ``bounds_convert``.

    A parameter with one bound is searched as the log of its distance
    from the bound below one unit, and linearly above it. With a unit of
    1 the switch sits at a fixed *value*, so which half a parameter is
    searched in depends on the data's units: a Weibull scale is searched
    as a log for data in thousandths and linearly for data in thousands.
    The search is then a different one at every scale. For most fits
    both routes lead to the same optimum (to about 1e-6 of a quantile on
    40 points), but an offset fit has a ridge
    along which the offset, scale and shape trade off, and there they do
    not: an ExpoWeibull MSE fit to data in ten-thousandths wandered for
    800 iterations and ended 13% of the data's spread from the fit to
    the same data in its own units, and a LogLogistic scale that started
    several times too large was stepped so far into the log half, in
    data units of thousands, that it underflowed.

    Each one-sided parameter's unit is therefore its own starting
    distance from its bound -- for the offset, the step below the
    smallest observation (see ``_offset_start``). Every such parameter
    starts at the switch, a searched value of 0, and the search in them
    is the same whatever the data's units: a scale's start and its unit
    both scale with the data, a shape's are both unchanged. A parameter
    that starts on its bound (or at a non-finite value) keeps a unit of
    1; the other kinds of bound ignore the unit, and so does a fixed
    parameter (``fixed_idx``), which is not searched: in its own unit its
    value went through the map and back as 1.9999999999999998 for a fixed
    2.

    Offset fits used this first; every fit does now (#366), so that the
    search is one search in any units (principle 6). That moved the fits
    without an offset in their last digits only.
    """
    units = [1.0] * len(bounds)
    for i, (low, upp) in enumerate(bounds):
        if (low is None) == (upp is None) or i in fixed_idx:
            continue
        if upp is None:
            assert low is not None
            distance = float(init[i]) - float(low)
        else:
            distance = float(upp) - float(init[i])
        if np.isfinite(distance) and distance > 0:
            units[i] = distance
    return units


def _search_scale(
    start: npt.ArrayLike,
    bounds: Any,
    param_map: dict[str, int],
    fixed: dict[str, float] | None,
) -> dict[str, Any]:
    """The maps between the parameters and the scale they are searched on,
    and the ``start`` on that scale, as ``fitting_info`` holds them."""
    init: npt.NDArray = np.atleast_1d(start)
    _, _, _, _, not_fixed = bounds_convert(None, bounds, fixed, param_map)
    if fixed and len(init) == len(not_fixed):
        # The initial guess covers only the free parameters;
        # merge it with the fixed values to get the full vector
        full_init = np.zeros(len(param_map))
        full_init[not_fixed] = init
        for name, value in fixed.items():
            full_init[param_map[name]] = value
        init = full_init

    # Every parameter with one bound is searched in units of its
    # own starting distance from that bound (see ``_search_units``;
    # #366: fits without an offset used units of 1).
    units = _search_units(
        init, bounds, [param_map[name] for name in (fixed or {})]
    )
    transform, inv_trans, const, fixed_idx, not_fixed = bounds_convert(
        None, bounds, fixed, param_map, units
    )
    return {
        "transform": transform,
        "inv_trans": inv_trans,
        "const": const,
        "fixed_idx": fixed_idx,
        "init": transform(init)[not_fixed],
    }


def _optimizer_label(how: str, res: Any) -> str:
    """What found a non-MLE fit's answer, for ``model.optimizer``."""
    if how == "MPP":
        return "least squares"
    if res is None:
        # MOM solved in closed form (``_mom``), or with nothing to solve
        return "closed-form"
    return str(getattr(res, "optimizer", "BFGS"))


METHOD_FUNC_DICT = {"MPP": mpp, "MOM": mom, "MLE": mle, "MPS": mps, "MSE": mse}

#: The options of ``fit`` that only probability plotting (``how="MPP"``)
#: reads, each with its default.
MPP_ONLY_OPTIONS: dict[str, Any] = {
    "heuristic": "Fleming-Harrington",
    "rr": "y",
    "on_d_is_0": False,
    "turnbull_estimator": "Fleming-Harrington",
}

#: The default of ``heuristic`` before v0.37. Code that names it with another
#: method asked for nothing but the default, and is still accepted.
_FORMER_HEURISTIC = "Nelson-Aalen"


def refuse_mpp_only_options(name: str, how: str, **given: Any) -> None:
    """Refuse, with a ``ValueError``, ``fit`` given an option only
    ``how="MPP"`` reads (:data:`MPP_ONLY_OPTIONS`) with another method:
    the option would change nothing, so the call would not do what it
    says. (v0.30 warned and fitted without it; v0.31 refuses.) An option
    left at its default (given or not) is not reported, nor is the default
    of ``heuristic`` before v0.37, ``"Nelson-Aalen"``.

    Examples
    --------
    >>> from surpyval.univariate.parametric.optimised_fit import (
    ...     refuse_mpp_only_options,
    ... )
    >>> refuse_mpp_only_options("Weibull", "MLE", rr="y", on_d_is_0=False)
    >>> refuse_mpp_only_options("Weibull", "MLE", rr="x")
    Traceback (most recent call last):
    ...
    ValueError: Weibull.fit: rr='x' is read only by how='MPP' (probability plotting), and how='MLE' would ignore it: drop rr, or fit with how='MPP'.
    """  # noqa: E501
    if how == "MPP":
        return
    from ..nonparametric._heuristics import canonical_heuristic

    ignored = []
    for option, value in given.items():
        default = MPP_ONLY_OPTIONS[option]
        if option == "heuristic":
            same = canonical_heuristic(value) in (default, _FORMER_HEURISTIC)
        else:
            same = value == default
        if not same:
            ignored.append((option, value))
    if not ignored:
        return
    shown = ", ".join(f"{option}={value!r}" for option, value in ignored)
    names = [option for option, _ in ignored]
    dropped = (
        names[0]
        if len(names) == 1
        else ", ".join(names[:-1]) + " and " + names[-1]
    )
    verb = "is" if len(ignored) == 1 else "are"
    pronoun = "it" if len(ignored) == 1 else "them"
    raise ValueError(
        f"{name}.fit: {shown} {verb} read only by how='MPP' (probability "
        f"plotting), and how='{how}' would ignore {pronoun}: drop "
        f"{dropped}, or fit with how='MPP'."
    )


#: What is said of an answer that the checks at it take for a maximum,
#: where the likelihood is concave and the proof of one fails
#: (``fitters.concave``).
_UNPROVEN = (
    "for this family and these data a maximum can be proven where there "
    "is one, and here it could not be"
)


#: How far an ECDF given to ``fit_from_ecdf`` may fall between neighbouring
#: points (floating-point rounding) before it is refused as not a CDF.
_ECDF_FALL_TOLERANCE = 1e-12


def _offset_is_out_of_sight(x: npt.ArrayLike, gamma: float) -> bool:
    """Whether the offset ``gamma`` is so far below the values ``x`` that
    their distances from it have lost the values' differences: fewer than
    three digits of their range are left.

    A search running its offset to -inf that got so far sees a likelihood
    that is flat to rounding, and verified it: a Rayleigh of left- and
    right-censored rows between 3 and 12 stopped at gamma = -9.8e15
    (#2043). (The distance, not ``gamma``: values far from 0 keep theirs
    from an offset beside them.)"""
    seen = np.asarray(x, dtype=float)
    seen = seen[np.isfinite(seen)]
    if seen.size == 0:
        return False
    width = float(np.max(seen) - np.min(seen))
    distance = float(np.min(seen)) - float(gamma)
    return width > 0 and bool(np.spacing(abs(distance)) > 1e-3 * width)


#: The families whose fits can end at a limit of theirs, no better than it,
#: with a maximum elsewhere.
_ASKED_FOR_A_PROOF = ("GeneralizedGamma_", "GeneralizedF_", "ExpoWeibull_")


def _shown_to_have_none(
    dist: Any, surv_data: SurpyvalData, options: tuple, hr: float
) -> bool:
    """Whether a fit with ``options`` (an offset, a limited share, zeros and
    the parameters held) is proven to have no maximum."""
    offset, lfp, zi, fixed = options
    if offset and offset_has_no_ceiling(dist, surv_data, fixed, zi):
        return True
    answer = read_data(dist, surv_data, offset, lfp, zi, fixed, hr)
    if answer is None and not any(options) and hr == 1:
        # (not worked out before a fit that is made whatever the answer)
        from ._maximum_on_request import has_one

        return has_one(dist, surv_data) is False
    return bool(answer and answer.refusal and not answer.level)


#: The same, of a search that ran off where there is a maximum.
_STOPPED_SHORT = (
    "These data are proven to have a maximum, and the search stopped short of "
    "it, where the likelihood is nearly level towards a limit of the family"
)


def _ran_off_all_the_same(results: dict) -> bool:
    """Whether the search says that a parameter ran off, which is then taken
    out of its ``results``."""
    names = ("_runaway", "_falling_to_0", "_placed", "_runaway_limits")
    found = any([bool(results.pop(name, False)) for name in names])
    results.pop("_runaway_by_limit", None)
    return found


def _running_off(
    results: dict, x: npt.ArrayLike, free_offset: bool
) -> tuple[list, list]:
    """The parameters that a fit's search found running off, and those it
    found on their way to 0, taken out of its ``results``. An offset that
    was free (``free_offset``) and ended out of sight of the values ``x``
    ran off too, where the search names no other."""
    falling = results.pop("_falling_to_0", [])
    runaway = results.pop("_runaway", []) or falling
    if (
        free_offset
        and not runaway
        and _offset_is_out_of_sight(x, results["gamma"])
    ):
        runaway = ["gamma"]
    return runaway, falling


class _BestExists:
    """Whether the likelihood of a search that ended with ``results`` is
    shown to have a highest value (``utils.maximum_check.asked``), worked out
    where it is first asked."""

    def __init__(self, model: Parametric, results: dict) -> None:
        self.model, self.results = model, results
        self.answer: bool | None = None

    def __call__(self) -> bool:
        if self.answer is None:
            from surpyval.utils.maximum_check import asked

            for name in ("params", "gamma", "lfp_p", "f0", "_neg_ll"):
                setattr(self.model, name, self.results[name])
            # (a model's own is with the weights as given, the search's with
            # their mean taken out, and what is asked takes it out itself)
            data = self.model.surv_data
            self.model._neg_ll = as_weighted(
                self.model._neg_ll, data.n, data.w
            )
            try:
                self.answer = asked(self.model, "likelihood").exists is True
            except (ValueError, ArithmeticError):
                self.answer = False
        return self.answer

    def is_asked_first(self, seeks: bool) -> None:
        """Ask it before a warning says that there is none, of a fit that
        ``seeks`` its answer."""
        if seeks and not maximum_warnings_quiet():
            # (a refit whose caller reads its label is left as it ends)
            ask_first(self)

    @property
    def known(self) -> bool:
        """Whether it was asked, and is so."""
        return self.answer is True


def _starts_elsewhere(
    params: npt.NDArray, bounds: Any, x: npt.ArrayLike
) -> list[npt.NDArray]:
    """Starts well away from ``params``, one parameter at a time: a tenth of
    it and ten times it, of one with an end at 0, and the data's spread to
    each side of it, or its opposite, of one without ends."""
    ages = np.asarray(x, dtype=float)
    ages = ages[np.isfinite(ages)]
    spread = float(np.ptp(ages)) or 1.0
    out = []
    for i, (value, (low, high)) in enumerate(zip(params, bounds)):
        if low is None and high is None:
            values = [value - spread, value + spread, -value]
        elif low is not None and high is not None:
            values = [low + f * (high - low) for f in (0.1, 0.5, 0.9)]
        else:
            values = [value / 10, value * 10]
        for other in values:
            start = params.copy()
            start[i] = other
            out.append(start)
    return out


#: How many other starts are searched from, at most: the most likely
_OTHER_STARTS = 5


def _ranks_by_the_limit(model: Parametric, *found: dict) -> list[int] | None:
    """Of each answer in ``found`` for a fit with a limited share, 2 where it
    is above the law that the rows say it has to beat, 1 at an ordinary peak
    below it, else 0. ``None`` where the rows name none."""
    if not getattr(model, "lfp", False):
        return None
    if model.method != "MLE" or model.fitting_info.get("fixed_idx", ()):
        return None
    options = {
        "offset": bool(model.offset),
        "lfp": True,
        "zi": bool(model.zi),
        "hr": float(model.hr),
    }
    ranks = []
    for results in found:
        if not np.isfinite(results.get("_neg_ll", np.inf)):
            ranks.append(0)
            continue
        answer, at_a_peak = model.dist._limit_above(
            model.surv_data, results, options
        )
        ranks.append(2 if answer is None else int(at_a_peak))
    return ranks


def _kept_below(model: Parametric, results: dict, ran_off: dict) -> bool:
    """Whether ``results``, an answer that passed its checks, is kept over a
    search on which a parameter ran off. It is, whatever their likelihoods,
    but with a limited share: there, where ``ran_off`` is more likely, only an
    ordinary peak is, and it keeps what is above it (``_ran_off_above``)."""
    if not model.lfp or model.offset or model.method != "MLE":
        return True
    if model.fitting_info.get("fixed_idx", ()):
        return True
    at = -float(results["_neg_ll"])
    higher = -float(ran_off.get("_neg_ll", np.inf))
    if not (np.isfinite(higher) and higher > at + 1e-6):
        return True
    f0, share = float(results.get("f0", 0.0)), float(results["lfp_p"])
    fit = (model.dist, model.surv_data, results["params"], f0, share)
    if not is_ordinary_peak(*fit, higher - at):
        return False
    results["_ran_off_above"] = higher, list(ran_off["_runaway"])
    return True


class OptimisedFitMixin(FitInputsMixin):
    """The estimation machinery: ``fit`` and everything it needs.

    Separated from :class:`ParametricFitter` so that the distributions
    which do *not* have it are not claiming to. ``Bernoulli``,
    ``Binomial`` and ``ExactEventTime`` estimate their parameters in
    closed form; they take ``x`` and at most ``c``, ``n`` and ``t``, and
    have no use for ``how``, ``offset``, ``zi``, ``lfp``, ``fixed`` or
    the truncation arguments. While this lived on the base class those
    three overrode ``fit`` with a narrower signature, which is a Liskov
    violation mypy reports and, more to the point, a real one:
    ``Bernoulli.fit(x, c=...)`` raises TypeError, so code written
    against a ``ParametricFitter`` breaks on exactly those three.

    Every distribution is still a ``ParametricFitter`` -- that is what
    the ``isinstance`` gates in the model, mixture, regression, frailty
    and renewal code check, and what carries the distribution functions
    and the likelihood. This mixin adds the estimation methods on top,
    for the 22 that have them.

    Declare a parameter as ``OptimisedFitMixin`` when it must be
    fittable by a chosen method; declare it as ``ParametricFitter`` when
    only the distribution functions are needed.
    """

    #: The parameters that run off with an offset, each with the side it
    #: runs to, where ``_offset_limit_family`` has a law (its
    #: ``_core_idx`` place, 1 up or -1 down).
    _offset_limit_sides: tuple[tuple[int, float], ...] = ()

    @classmethod
    def _general_methods(cls) -> "tuple[type, ...]":
        from .parametric_fitter import ParametricFitter

        # (this mixin's first, as in the families)
        return (OptimisedFitMixin, *ParametricFitter._methods_of_any(cls))

    if TYPE_CHECKING:
        # Supplied by ParametricFitter, which every user of this mixin
        # also inherits. Declared rather than defined so the methods
        # below type check without the mixin pretending to own them.
        name: str
        k: int
        bounds: tuple[tuple[int | float | None, int | float | None], ...]
        support: tuple[int | float, int | float]
        parameter_names: list[str]
        param_map: dict[str, int]
        discrete: bool
        supports_mpp: bool
        support_param_index: tuple[int, int]

        # Every implementation returns a 1-D float array. It used to
        # be a tuple in nine, an array in six, a list in one and a
        # fitted model's .params in five -- and a bare scalar in
        # Rayleigh, which made the seed 0-dimensional and broke the
        # lfp and zi paths outright.
        def _parameter_initialiser(
            self, data: SurpyvalData, offset: bool = False
        ) -> npt.NDArray: ...

        def _neg_ll_func(
            self, data: Any, *params: Any, hr: float = 1.0
        ) -> Any: ...

        def _log_likelihood(
            self, data: Any, *params: Any, hr: float = 1.0
        ) -> Any: ...

        def _moment(self, n: Any, *p: Any, offset: bool = False) -> Any: ...
        def _set_support(self, model: Any, offset: Any) -> Any: ...
        def sf(self, x: Any, *params: Any) -> Any: ...
        def ff(self, x: Any, *params: Any) -> Any: ...
        def df(self, x: Any, *params: Any) -> Any: ...
        def hf(self, x: Any, *params: Any) -> Any: ...
        def Hf(self, x: Any, *params: Any) -> Any: ...
        def qf(self, u: Any, *params: Any) -> Any: ...
        def _formula(self, name: str) -> Any: ...
        def _own_law(self) -> bool: ...
        def _whole(self) -> None: ...
        def mpp_x_transform(self, x: Any, *args: Any) -> Any: ...
        def mpp_y_transform(self, y: Any, *params: Any) -> Any: ...
        def mpp_inv_y_transform(self, y: Any, *params: Any) -> Any: ...

    def neg_mean_D(
        self, x: npt.NDArray, c: Any, n: Any, tl: Any, tr: Any, *params: Any
    ) -> Any:
        r"""The maximum-product-of-spacings objective that ``how='MPS'``
        minimises: minus the mean log spacing, with the tie, censoring
        and truncation terms described in :doc:`/Parametric Estimation`.

        ``x`` must be sorted, ``c`` and ``n`` are the matching censoring
        flags and counts, and ``tl`` and ``tr`` are the single truncation
        window shared by every observation (``-inf`` and ``inf`` when
        there is none). Returns ``inf`` where the window has no
        probability.
        """
        mask = c == 0
        x_obs = x[mask]
        n_obs = n[mask]

        # Assumes already ordered
        if np.isfinite(tl):
            F_tl = self.ff(tl, *params)
        else:
            F_tl = 0.0

        if np.isfinite(tr):
            F_tr = self.ff(tr, *params)
        else:
            F_tr = 1.0

        F = self.ff(x_obs, *params)

        all_F = np.hstack([F_tl, F, F_tr])
        denom = F_tr - F_tl
        if denom < np.finfo(float).eps:
            return np.inf
        D_0_1_normed = (all_F - F_tl) / denom
        D = np.diff(D_0_1_normed)

        # Censored contributions, conditioned on the truncation window:
        # under truncation the sample comes from the conditional
        # distribution, so survivor/CDF terms are renormalised exactly
        # like the spacings (previously they were left unconditioned,
        # biasing every truncated + censored fit, #268).
        #
        # An offset can lie above the age of a unit still running, whose
        # shifted age is then below the support: its chance of failure is
        # 0. ``ff`` gives that for a number, but in autograd's trace an
        # Exponential's or a Rayleigh's (or a custom distribution's) is
        # the formula carried on below the support, and the search
        # followed its value and its slope.
        def by(at: Any) -> Any:
            below = getval(at) < self.support[0]
            if not np.any(below):
                return self.ff(at, *params)
            inside = np.where(below, np.max(getval(x_obs)), at)
            return np.where(below, 0.0, self.ff(inside, *params))

        Dr = (F_tr - by(x[c == 1])) / denom
        Dl = (by(x[c == -1]) - F_tl) / denom

        # Cheng-Amin sum form: one log-spacing per distinct observed
        # value (plus the two boundary spacings), (n - 1) conditional
        # density terms for ties, and one conditional survivor/CDF term
        # per censored unit -- all in a single sum. The previous form
        # divided the spacings block and the censored/ties block by
        # different counts, which made the estimator inconsistent for
        # censored or tied data (#268); dividing the single sum by the
        # total count only scales the objective.
        obj = np.sum(np.log(D))
        if (n_obs > 1).any():
            # Evaluate the tie densities only at genuinely tied points:
            # untied points contribute 0 * log(0) = NaN when the density
            # underflows, poisoning the objective where a clean inf
            # penalty is wanted (#289).
            tied = n_obs > 1
            Df = self.df(x_obs[tied], *params) / denom
            obj = obj + np.sum((n_obs[tied] - 1) * np.log(Df))
        if (c == 1).any():
            obj = obj + np.sum(n[c == 1] * np.log(Dr))
        if (c == -1).any():
            obj = obj + np.sum(n[c == -1] * np.log(Dl))
        return -obj / n.sum()

    def mom_moment_gen(
        self, *params: Any, offset: bool = False, k: int | None = None
    ) -> Any:
        """The first ``k`` raw moments at ``params`` (leading with the
        offset when ``offset``). ``k`` defaults to one per parameter; the
        method of moments passes the number of *free* parameters, since a
        fixed parameter needs no equation of its own."""
        if k is None:
            k = self.k + 1 if offset else self.k
        moments = np.zeros(k)
        for i in range(0, k):
            n = i + 1
            moments[i] = self._moment(n, *params, offset=offset)
        return moments

    @takes_unit
    @accepts_surpyval_data
    def fit(
        self,
        x: npt.ArrayLike | None = None,
        c: npt.ArrayLike | None = None,
        n: npt.ArrayLike | None = None,
        t: npt.ArrayLike | None = None,
        how: str = "MLE",
        offset: bool = False,
        zi: bool = False,
        lfp: bool = False,
        tl: npt.ArrayLike | Number | None = None,
        tr: npt.ArrayLike | Number | None = None,
        xl: npt.ArrayLike | None = None,
        xr: npt.ArrayLike | None = None,
        fixed: dict[str, float] | None = None,
        heuristic: str = "Fleming-Harrington",
        init: npt.ArrayLike = [],
        rr: str = "y",
        on_d_is_0: bool = False,
        turnbull_estimator: str = "Fleming-Harrington",
        w: npt.ArrayLike | Number | None = None,
        hr: float | None = None,
        *,
        solve: bool = False,
    ) -> Parametric:
        """

        Fit the distribution to data and return the fitted model.

        This is the central call of SurPyval. Pass as many or as few of the
        arguments as the data needs: the event times ``x`` (or ``xl`` and
        ``xr``) are the only required input, and any mix of censoring,
        counts and truncation can be added to them.

        Parameters
        ----------

        x : array like, optional
            Array of observations of the random variables. If x is
            :code:`None`, xl and xr must be provided.
        c : array like, optional
            Array of censoring flags. 0 is observed (the event, such as a
            failure, a death or a relapse, happened at ``x``), 1 is right
            censored (no event by ``x``), -1 is left censored (the event was
            before ``x``) and 2 is interval censored. A status column in which
            1 marks the event is the reverse: pass ``1 - status``. If not
            provided will assume all values are observed.
        n : array like, optional
            Array of counts for each x. If data is provided as counts, then
            this can be provided. If :code:`None` will assume each
            observation is 1.
        t : 2D-array like, optional
            2D array like of the left and right values at which the
            respective observation was truncated. If not provided it assumes
            that no truncation occurs.
        how : {'MLE', 'MPP', 'MOM', 'MSE', 'MPS'}, optional
            Method to estimate parameters, these are:

                - MLE, Maximum Likelihood Estimation (the default)
                - MPP, Method of Probability Plotting
                - MOM, Method of Moments
                - MSE, Mean Square Error between the fitted CDF and a
                  non-parametric estimate
                - MPS, Maximum Product Spacing

            Only MLE supports every kind of censoring and truncation, and
            only MLE can fit ``zi`` and ``lfp`` models; MOM and MSE do not
            support truncation.

            Only MPP reads ``heuristic``, ``rr``, ``on_d_is_0`` and
            ``turnbull_estimator``: given (other than at its default) with
            another method, each is refused (since v0.31; v0.30 ignored it
            with a ``FutureWarning``).

        offset : boolean, optional
            If :code:`True` finds the shifted distribution. If not provided
            assumes not a shifted distribution. Only works with continuous
            distributions that are supported on the half-real line.

        zi : boolean, optional
            If :code:`True` fits a zero-inflated model: an extra parameter
            ``f0``, the proportion of the population that fails at time 0.
            MLE only, and only for distributions supported from 0. Defaults
            to :code:`False`.

        lfp : boolean, optional
            If :code:`True` fits a limited-failure-population model: an
            extra parameter ``lfp_p``, the proportion of the population that
            will ever fail (``1 - lfp_p`` never fails). MLE only. Defaults to
            :code:`False`.

        tl : array like or scalar, optional
            Values of left truncation for observations. If it is a scalar
            value assumes each observation is left truncated at the value.
            If an array, it is the respective 'late entry' of the observation

        tr : array like or scalar, optional
            Values of right truncation for observations. If it is a scalar
            value assumes each observation is right truncated at the value.
            If an array, it is the respective right truncation value for each
            observation

        xl : array like, optional
            Array like of the left array for 2-dimensional input of x. This
            is useful for data that is all intervally censored. Must be used
            with the :code:`xr` input.

        xr : array like, optional
            Array like of the right array for 2-dimensional input of x. This
            is useful for data that is all intervally censored. Must be used
            with the :code:`xl` input.

        fixed : dict, optional
            Dictionary of parameters and their values to fix. Fixes parameter
            by name.

        heuristic : str, optional
            Plotting method to use, if using the probability plotting,
            MPP, method. One of the heuristics accepted by
            ``plotting_positions`` (``"Blom"``, ``"Median"``,
            ``"Kaplan-Meier"``, ``"Turnbull"``, ...). Defaults to
            ``"Fleming-Harrington"`` (``"Nelson-Aalen"`` before v0.37;
            the two are the same without tied failures).

        init : array like, optional
            initial guess of parameters. Instead of finding an initial guess
            for the optimization you can provide one. Can be useful to see if
            optimization is failing due to poor initial guess. For MLE the
            default start is tried as well and the better likelihood kept,
            so a poor guess cannot give a worse fit than none.

        rr : {'y', 'x'}, str, optional
            The dimension on which to minimise the spacing between the line
            and the observation. If 'y' the mean square error between the
            line and vertical distance to each point is minimised. If 'x' the
            mean square error between the line and horizontal distance to each
            point is minimised.

        on_d_is_0 : boolean, optional
            For MPP: whether to keep the points at which nothing failed (a
            time with only censored units, such as a right-censored highest
            value) in the regression. If :code:`False` (the default), every
            point where there are 0 deaths is excluded from the regression;
            if :code:`True` all points are included, whether or not there
            was a death there.

        turnbull_estimator : str, optional
            If using the Turnbull heuristic, the estimator used with the
            Turnbull estimates of r and d: ``'Fleming-Harrington'`` (the
            default), ``'Nelson-Aalen'`` or ``'Kaplan-Meier'``.

        w : array like or scalar, optional
            Sampling, propensity or censoring weights, one positive number
            per row (beside its count ``n``): how many units of the
            population each unit stands for. The fit maximises the
            weighted (pseudo) likelihood, and ``covariance()`` -- and with
            it every Wald bound -- is the robust (sandwich) covariance, as
            R's ``survreg(..., weights = w, robust = TRUE)``. MLE only;
            the likelihood-ratio bounds, ``aic``, ``bic`` and ``aic_c``
            refuse, and the bootstrap bounds resample the units with
            their weights (see :doc:`/Weighted Data`).

        hr : float, optional
            A known hazard ratio of the data: the data come from the
            model whose hazard is ``hr`` times the fitted distribution's
            (with its offset, ``lfp_p`` and ``f0``), and the fitted model
            carries it. It is never estimated (it is confounded with the
            scale). MLE only. See :doc:`/Hazard Ratio`.

        solve : bool, optional
            Whether the answer is to be worked out, and not searched for.
            With units found failed, intervals and windows a likelihood can
            have several peaks, and a search ends at one of them. For a
            ``Weibull``, a ``Gumbel``, a ``GumbelLEV`` and a ``Gompertz``
            fitted by maximum likelihood with no other option,
            ``solve=True`` finds the best of them without a start, however
            many there are, and shows that nothing is higher
            (:doc:`/proofs/solved_many_peaks`, :doc:`/proofs/solved_gompertz`):
            ``model.maximum`` is ``"verified"``, and peaks of the same
            height are all in ``model.solution.optima``. (Lower ones are
            listed as they are seen, and more can be there.) The same goes
            for an ``ExpoWeibull`` and a ``GeneralizedGamma`` on data without
            truncation or weights that differ
            (:doc:`/proofs/larger_families`). It is refused,
            with a ``ValueError``, where only a search finds the answer: for
            another distribution, option or ``how`` whose fit is not worked
            out anyway, and for a failure at the very age at which its own
            window opens (at which it closes, for a ``GumbelLEV``). It takes
            longer than a search on most data, a few tenths of a second for
            up to 200 different rows and about 2 ms for each one more. After
            about half a minute it stops, and it stops where rounding hides
            the rest (counts of 1e9, or an age scale far wider than the
            ages): the best answer found is then ``"not proven"``, and a
            warning says how much higher another can be, or that nothing is
            shown. (An ``ExpoWeibull`` and a ``GeneralizedGamma`` are proven
            on up to about 100,000 different ages, in 20 to 45 s, and on far
            fewer with many intervals, each of which takes as long as about
            16 other ages: with a fifth in intervals 10,000 are, and 20,000
            not always.) It is never worse than a search: where no member is
            above the best law that the family only comes near to, the fit is
            that of the search, with what it says, and one sentence more. A
            bootstrap refits by a search. Without it (the default) nothing
            changes.

        Returns
        -------

        Parametric
            A parametric model with the fitted parameters and methods for
            all functions of the distribution using the fitted parameters.

        Examples
        --------
        >>> from surpyval import Weibull
        >>> import numpy as np
        >>> np.random.seed(1)
        >>> x = Weibull.random(100, 10, 4)
        >>> model = Weibull.fit(x)
        >>> print(model)
        Parametric SurPyval Model
        =========================
        Distribution        : Weibull
        Fitted by           : MLE
        Data                : 100 units: 100 events at 100 unique times
        Parameters          :
             alpha: 9.815018791049368
              beta: 3.798740470368033
        >>> Weibull.fit(x, how='MPS', fixed={'alpha' : 10})
        Parametric SurPyval Model
        =========================
        Distribution        : Weibull
        Fitted by           : MPS
        Data                : 100 units: 100 events at 100 unique times
        Parameters          :
             alpha: 10.0
              beta: 3.670796510564323
        >>> Weibull.fit(xl=np.floor(x), xr=np.ceil(x), how='MPP',
        ...             heuristic='Turnbull').params
        array([9.83444573, 3.26027701])
        >>> c = np.zeros_like(x)
        >>> c[x > 13] = 1
        >>> x[x > 13] = 13
        >>> c = c[x > 6]
        >>> x = x[x > 6]
        >>> Weibull.fit(x=x, c=c, tl=6)
        Parametric SurPyval Model
        =========================
        Distribution        : Weibull
        Fitted by           : MLE
        Data                : 86 units: 80 events at 80 unique times,
                              6 right censored; 86 left truncated
        Parameters          :
             alpha: 9.893584496413128
              beta: 3.78688602908912
        """

        surv_data = SurpyvalData(
            x=x, c=c, n=n, t=t, tl=tl, tr=tr, xl=xl, xr=xr, w=w
        )
        with asked_for():
            model = self._fit_from_surpyval_data(
                surv_data,
                how=how,
                offset=offset,
                zi=zi,
                lfp=lfp,
                fixed=fixed,
                heuristic=heuristic,
                init=init,
                rr=rr,
                on_d_is_0=on_d_is_0,
                turnbull_estimator=turnbull_estimator,
                hr=hr,
                solve=solve,
            )
        warn_of_a_near_one(model)
        return model

    def _checked_fit_hr(self, hr: Any, how: str) -> float:
        """The known hazard ratio of a fit (1 without one), refused for a
        method other than maximum likelihood, which alone has the
        likelihood it enters."""
        if hr is None:
            return 1.0
        from ._hazard_ratio import checked_hr

        hr = checked_hr(hr)
        if hr != 1 and how != "MLE":
            raise ValueError(
                f"hr is a known factor of the likelihood, which how='{how}' "
                "does not use: fit with how='MLE', or fit without hr and "
                "give the hazard ratio to the fitted model with "
                "model.with_params(model.params, hr=...)."
            )
        return hr

    def fit_from_ecdf(self, x: npt.ArrayLike, F: npt.ArrayLike) -> Parametric:
        r"""
        Fit the distribution to points of an empirical CDF by probability
        plotting.

        The points ``(x, F)`` are transformed to the distribution's
        probability-plot axes and a straight line is fitted through them
        by least squares (the ``how='MPP'`` regression with ``rr='y'``,
        but on the CDF values given rather than on plotting positions
        computed from data). Points with ``F`` equal to 0 or 1 cannot be
        transformed and are left out. Only distributions that support
        ``how='MPP'`` can be fitted this way.

        Parameters
        ----------
        x : array like
            The values at which the CDF is known.
        F : array like
            The CDF at each ``x``, between 0 and 1, of the same length as
            ``x``.

        Returns
        -------
        Parametric
            A model whose ``method`` is ``'given ecdf'``. It holds no
            data, so it has no likelihood, information criteria or
            confidence bounds.

        Raises
        ------
        ValueError
            If ``x`` and ``F`` differ in length, an ``F`` is NaN or
            outside [0, 1], or ``F`` falls as ``x`` rises (a survival
            curve ``R`` passed in its place: pass ``1 - R``).

        Examples
        --------
        >>> from surpyval import Weibull
        >>> model = Weibull.fit_from_ecdf([1, 2, 3, 4], [0.1, 0.3, 0.6, 0.9])
        >>> model.params
        array([2.96150944, 2.1761779 ])
        """
        # The regression needs the distribution's linearising transforms
        # and the map from the fitted line back to its parameters
        # (``unpack_rr``); without them the call died with an IndexError,
        # AttributeError or TypeError depending on the distribution.
        if not (self.supports_mpp and hasattr(self, "unpack_rr")):
            raise ValueError(
                f"{self.name} cannot be fitted to an ECDF: it has no "
                "straight-line probability plot to regress the points on. "
                "Fit it to the data instead (how='MLE')."
            )
        # A value outside [0, 1] or NaN was dropped by the transform's
        # NaN without a word (F = [0.1, 0.3, 1.2, 0.9] fitted alpha 2.886
        # to the other three), and unequal lengths died in an IndexError.
        x_arr = np.asarray(x, dtype=float).ravel()
        F_arr = np.asarray(F, dtype=float).ravel()
        if x_arr.size != F_arr.size:
            raise ValueError(
                f"x and F must have the same length: x has {x_arr.size} "
                f"values and F has {F_arr.size}."
            )
        bad = ~((F_arr >= 0) & (F_arr <= 1))
        if bad.any():
            raise ValueError(
                "F must lie in [0, 1]: got "
                f"{F_arr[bad].tolist()} at x = {x_arr[bad].tolist()}."
            )
        # A CDF cannot fall. A survival curve passed in its place (R
        # where F belongs, as NonParametric.fit_from_ecdf takes) fitted
        # silently, to a negative shape (Weibull beta -2.05 on
        # R = [0.9, 0.7, 0.4, 0.1]). The points are taken in order of x
        # (they may come in any order); a fall larger than floating-point
        # rounding is refused. 1 - R of every non-parametric estimate
        # rises exactly, so the tolerance only absorbs arithmetic.
        order = np.lexsort((F_arr, x_arr))
        steps = np.diff(F_arr[order])
        falls = np.flatnonzero(steps < -_ECDF_FALL_TOLERANCE)
        if falls.size:
            at = falls[0]
            x_from, x_to = x_arr[order][at], x_arr[order][at + 1]
            F_from, F_to = F_arr[order][at], F_arr[order][at + 1]
            raise ValueError(
                "F must rise with x; if you have a survival curve R, pass "
                f"F = 1 - R. F falls from {F_from:g} at x = {x_from:g} to "
                f"{F_to:g} at x = {x_to:g}"
                + (
                    ", and falls overall, as a survival curve does."
                    if F_arr[order][-1] < F_arr[order][0]
                    else f" ({falls.size} fall(s) in all)."
                )
            )
        model = Parametric(self, "given ecdf", None, False, False, False)
        res = mpp_from_ecfd(self, x_arr, F_arr)
        model.params = np.array(res["params"])
        model.support = self.support

        return model

    def fit_from_non_parametric(self, non_parametric_model: Any) -> Parametric:
        r"""
        Fit the distribution to a fitted non-parametric model by
        probability plotting.

        Equivalent to :meth:`fit_from_ecdf` with ``x`` the model's
        failure times (those with a death, ``d > 0``) and ``F = 1 - R``
        its estimate there, so a Kaplan-Meier model gives the same
        parameters as ``fit(x, c, n, t, how='MPP',
        heuristic='Kaplan-Meier')`` on its data, censored or not.

        Parameters
        ----------
        non_parametric_model : NonParametric
            A fitted ``KaplanMeier``, ``NelsonAalen``,
            ``FlemingHarrington`` or ``Turnbull`` model.

        Returns
        -------
        Parametric
            A model whose ``method`` is ``'given ecdf'`` (see
            :meth:`fit_from_ecdf`).

        Examples
        --------
        >>> from surpyval import KaplanMeier, Weibull
        >>> km = KaplanMeier.fit([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
        >>> Weibull.fit_from_non_parametric(km).params
        array([5.9544901 , 1.35505406])
        """
        # Only the times with a failure are plotted, as ``how='MPP'``
        # does by default (``on_d_is_0=False``): the censored times kept
        # the step of R before them and pulled the line (alpha 10.711
        # where the documented equivalent gives 10.597, #438).
        x = np.asarray(non_parametric_model.x, dtype=float)
        F = 1 - np.asarray(non_parametric_model.R, dtype=float)
        keep = (np.asarray(non_parametric_model.d) > 0) & np.isfinite(x)
        return self.fit_from_ecdf(x[keep], F[keep])

    def _other_starts(
        self,
        model: Parametric,
        results: dict,
        init: npt.ArrayLike | None,
        fixed: dict[str, float] | None,
        options: tuple[bool, bool, bool],
        heuristic: str,
    ) -> list:
        """The starts a likelihood is searched from again, after ``results``
        from the first, which are not proven to be the maximum (nothing is
        left to look for once they are: ``fitters.concave``); ``options``
        are the fit's ``offset``, ``zi`` and ``lfp``.

        Some likelihoods have more than one optimum, and the default start
        can lead to the worse one: a limited failure population (p and the
        failure distribution trade off), or a custom distribution whose
        default start is a grid choice. With a default start, the optimiser is
        also run from the alternatives each offers, and the best likelihood
        is kept.

        A start the user gave is followed by the default start (``[]``), so
        a poor ``init`` cannot hand back a worse model than no ``init``
        would have: from a start far from the maximum the search can stall
        on a plateau where the likelihood only looks level (#427) -- a
        NegativeBinomial started at r = 4e6 stops in the Poisson limit, 1.2
        below the maximum, at a point with a zero gradient. Where that is
        still not a verified maximum (see ``mle``), the default's
        alternatives are tried too."""
        from surpyval.utils.refits import warm_starts_on

        user_init = init is not None and len(np.atleast_1d(init)) > 0
        verified = results.get("_verified", False)
        starts: list = []
        # A warm start (``utils.refits.warm_starts``) that reached a
        # verified maximum is not searched from the default too.
        if user_init and not (warm_starts_on() and verified):
            starts = [[]]
        if not user_init or not verified:
            starts += self._with_fixed(
                self._alternative_starts(model.surv_data, *options, heuristic),
                model,
                fixed,
            )
        return starts

    #: Removed in v0.30: ``fit`` takes the data object itself.
    fit_from_surpyval_data = RemovedName("call fit(data)", "0.30")

    @asking_first
    @refuses_what_fit_cannot_take
    def _fit_from_surpyval_data(
        self,
        surv_data: SurpyvalData,
        how: str = "MLE",
        offset: bool = False,
        zi: bool = False,
        lfp: bool = False,
        fixed: dict[str, float] | None = None,
        heuristic: str = "Fleming-Harrington",
        init: npt.ArrayLike = [],
        rr: str = "y",
        on_d_is_0: bool = False,
        turnbull_estimator: str = "Fleming-Harrington",
        hr: float | None = None,
        solve: bool = False,
    ) -> Parametric:
        """

        Fit the distribution to data already held in a
        :class:`~surpyval.utils.surpyval_data.SurpyvalData` object.

        :meth:`fit` builds a ``SurpyvalData`` from its arrays (or takes the
        one it is given, ``fit(data)``) and calls this method.

        Parameters
        ----------

        surv_data : SurpyvalData
            Survival data in the SurpyvalData class.
        how, offset, zi, lfp, fixed, heuristic, init, rr, on_d_is_0, \
turnbull_estimator, hr, solve
            As for :meth:`fit`.

        Returns
        -------

        Parametric
            A parametric model with the fitted parameters and methods for
            all functions of the distribution using the fitted parameters.

        Examples
        --------
        >>> from surpyval import Weibull, SurpyvalData
        >>> data = SurpyvalData(x=[1, 3, 4, 7, 9], c=[0, 0, 0, 0, 1])
        >>> model = Weibull.fit(data)
        >>> model.params.round(3)
        array([6.022, 1.351])
        """
        self._whole()
        how = normalise_how(how)
        refuse_mpp_only_options(
            self.name,
            how,
            heuristic=heuristic,
            rr=rr,
            on_d_is_0=on_d_is_0,
            turnbull_estimator=turnbull_estimator,
        )
        hr = self._checked_fit_hr(hr, how)
        if surv_data.weighted:
            from ._weighted import check_weighted_fit

            check_weighted_fit(surv_data, how, family_name(self) != "Uniform")
        x, c, n, t = surv_data.x, surv_data.c, surv_data.n, surv_data.t
        joined = joined_rows(self, surv_data, offset) if how == "MLE" else None
        if joined is not None:
            # Start-stop rows: the same likelihood, without a window. The
            # model keeps the data as given.
            model = self._fit_from_surpyval_data(
                joined,
                how,
                offset,
                zi,
                lfp,
                fixed,
                heuristic,
                init,
                rr,
                on_d_is_0,
                turnbull_estimator,
                hr,
                solve,
            )
            model.data = {"x": x, "c": c, "n": n, "t": t}
            model.surv_data = surv_data
            return model
        # Clamp the truncation values to the (possibly finite) support edges
        tl, tr = self._clamp_truncation_to_support(t, offset)

        # Validate inputs
        heuristic = self._validate_fit_inputs(
            surv_data,
            how,
            offset,
            lfp,
            zi,
            fixed,
            heuristic,
            turnbull_estimator,
            hr,
        )

        # Passed checks
        data = {"x": x, "c": c, "n": n, "t": t}
        if surv_data.w is not None:
            data["w"] = surv_data.w

        model = Parametric(self, how, data, offset, lfp, zi)
        model.hr = hr
        model.surv_data = surv_data
        self._check_fixed_and_init(model, fixed, init, how)
        fitting_info: dict = {}

        # An exact analytic MLE, where one exists for this distribution and
        # this data, is attempted *before* the initial guess and bounds
        # machinery below -- both of which exist only to seed and run the
        # optimiser. Returns None whenever the closed form does not apply,
        # and the numerical path proceeds untouched.
        results = self._try_closed_form_mle(
            surv_data, how, offset, lfp, zi, fixed, hr
        )

        shown = None
        if solve and results is None:
            start = functools.partial(
                self._default_scale,
                surv_data,
                (offset, zi, lfp),
                heuristic,
                (model.bounds, model.param_map),
            )
            searched = functools.partial(
                self._fit_from_surpyval_data,
                surv_data,
                how,
                offset,
                zi,
                lfp,
                fixed,
                heuristic,
                init,
                rr,
                on_d_is_0,
                turnbull_estimator,
                hr,
            )
            results, shown = solved_fit(
                model, how, (offset, lfp, zi), fixed, start, searched
            )

        options = {"offset": offset, "lfp": lfp, "zi": zi, "hr": hr}
        # (what a family's proof keeps across the starts of this fit, and
        # no longer: ``fitters.mle.one_fit``)
        with one_fit():
            if results is None:
                results = self._fit_numerically(
                    model,
                    fitting_info,
                    surv_data,
                    tl,
                    tr,
                    how,
                    offset,
                    zi,
                    lfp,
                    fixed,
                    heuristic,
                    init,
                    rr,
                    on_d_is_0,
                    turnbull_estimator,
                )
                proven = results.get("_proven", False)
                starts: list = []
                if how == "MLE" and not proven:
                    starts = self._other_starts(
                        model,
                        results,
                        init,
                        fixed,
                        (offset, zi, lfp),
                        heuristic,
                    )

                def from_start(start: Any) -> tuple[dict, dict]:
                    alt_model = Parametric(self, how, data, offset, lfp, zi)
                    alt_model.hr = hr
                    alt_model.surv_data = surv_data
                    alt_info: dict = {}
                    alt = self._fit_numerically(
                        alt_model,
                        alt_info,
                        surv_data,
                        tl,
                        tr,
                        how,
                        offset,
                        zi,
                        lfp,
                        fixed,
                        heuristic,
                        start,
                        rr,
                        on_d_is_0,
                        turnbull_estimator,
                    )
                    return alt, alt_info

                results = self._from_each_start(
                    model, results, starts, from_start
                )
                results = self._from_above(
                    model,
                    results,
                    (offset, zi, lfp, fixed),
                    from_start if how == "MLE" and not proven else None,
                )
                results = self._searched_again(
                    model, results, fixed, from_start
                )
                results = self._from_a_better_member(
                    model, results, from_start, (offset, zi, lfp, fixed)
                )
                results = self._from_the_peak_without_a_share(
                    model, results, options, from_start
                )
            else:
                if lfp or fixed:
                    # (what is held, and the scale that bounds are searched
                    # on, as a search from the default start has them)
                    with ignoring_warnings(), np.errstate(all="ignore"):
                        guess = self._initial_guess(
                            surv_data, offset, zi, lfp, heuristic, how
                        )
                    fitting_info.update(
                        _search_scale(
                            guess, model.bounds, model.param_map, fixed
                        )
                    )
                model.fitting_info = fitting_info

        self._refuse_without_a_peak(surv_data, results.pop("_no_peak", None))
        self._ends_of_a_law_of_ones_own(
            surv_data, results, how, (offset, zi, lfp, fixed)
        )

        # Only the answer kept speaks: a start that failed and was beaten
        # by another says nothing. A maximum-likelihood answer that is not
        # verifiably a maximum is never returned in silence (principle 13).
        # A family whose only parameters are its support's end points (the
        # Uniform) has its maximum on the data's extremes, an edge where
        # the gradient does not vanish: there is nothing to verify. Its
        # support is declared data-dependent (NaN): ``support_param_index``
        # alone defaults to (0, 1) for every family, and so exempted every
        # two-parameter family (the Weibull, the Gamma, ...) from this
        # warning.
        warning = results.pop("_warning", None)
        reason = results.pop("_unverified_reason", None)
        edges_only = bool(
            (is_own(self) or family_name(self) != "Uniform")
            and np.isnan(np.asarray(self.support, dtype=float)).all()
        ) and getattr(self, "support_param_index", None) == tuple(
            range(self.k)
        )
        unverified = (
            warning is None
            and not results.pop("_verified", True)
            and not edges_only
        )
        results.pop("_verified", None)
        results.pop("_off_bound", None)
        results.pop("_higher_peak", None)
        # What the fit reached, recorded as ``model.maximum`` so that a
        # caller (``fit_best``) need not read it from the warnings; it
        # follows them exactly. An answer with nothing to verify (a closed
        # form, a Uniform's extreme observations) is a maximum.
        maximum = reached(
            warning is None and not unverified,
            proven=results.get("maximum_gap") is not None,
        )
        # None of what follows is asked of an answer proven to be the
        # maximum (``fitters.concave``): the likelihood has one, there.
        seeks = how == "MLE" and not results.pop("_proven", False)
        forget_no_maximum()
        exists = _BestExists(model, results)
        exists.is_asked_first(seeks)
        if how == "MLE" and not seeks and maximum == "verified":
            # (a proven maximum can still be all but level along a line)
            self._warn_if_nearly_level(results)
        unproven = results.pop("_unproven", False)
        ran_off_above = results.pop("_ran_off_above", None)
        plain = seeks and not (offset or zi or lfp or fixed)
        none_above = self._refuse_unless_at_a_peak(
            surv_data, results, maximum, plain and hr == 1
        )
        # (a search that ran off on data proven to have a maximum did not
        # find that there is none: it stopped short of it)
        has_one = self._proven_to_have_one(surv_data, plain and hr == 1)
        short = has_one and _ran_off_all_the_same(results)
        warning, unverified, reason = (
            (None, True, _STOPPED_SHORT)
            if short
            else (warning, unverified, reason)
        )
        # A peak below a limit of the family is kept, as a local maximum;
        # data proven to have no maximum are refused where there is none
        reached_one = {**results, "_verified": maximum in PASSED_CHECKS}
        above = (
            self._refuse_share_without_a_peak(surv_data, reached_one, options)
            if seeks and not fixed
            else None
        )
        # A family whose likelihood can be highest in a limit of its
        # parameters says so instead (one warning per fit).
        if (
            seeks
            and not has_one
            and above is None
            and (not fixed or self._limit_takes_fixed)
            # (with the hazard ratio known at fit time, which a family
            # comparing the fit with a limit must hold too)
            and self._said_at_limit(
                surv_data,
                {**results, "hr": hr, "offset": offset, "fixed": fixed or {}},
                zi,
                lfp,
            )
        ):
            warning = None
            unverified = False
            maximum = "no finite maximum"
        # So do data whose intervals only meet at one time (abutting
        # intervals), where the likelihood rises along a flat ridge
        # towards a spike there, which a search can stop on and verify.
        if (
            seeks
            and not fixed
            and maximum != "no finite maximum"
            and self._warn_if_abutting(surv_data, results, offset, zi, lfp)
        ):
            warning = None
            unverified = False
            maximum = "no finite maximum"
        # So does an offset fit that ran its offset onto the first
        # failure, whatever the family (#487).
        if (
            seeks
            and offset
            and self._warn_if_offset_at_limit(
                surv_data,
                results,
                # (no search went anywhere in a direct solution)
                model.fitting_info if "res" in results else {},
                zi,
                lfp,
            )
        ):
            warning = None
            unverified = False
            maximum = "no finite maximum"
        # So does one that ran a parameter to where the likelihood is
        # level in it, at a limit of the family (#2043).
        if results.pop("_placed", False) and maximum != "no finite maximum":
            self._warn_of_level(results, fixed or {})
            warning = None
            unverified = False
            maximum = "no finite maximum"
        # And any search that found a parameter running off (``mle``,
        # #584), where the family has not said so in its own words above.
        # Or that ended, verified, with one on its way to 0 (#2098).
        runaway, falling = _running_off(
            results, surv_data.x, how == "MLE" and bool(offset) and not fixed
        )
        limits = results.pop("_runaway_limits", {})
        by_limit = results.pop("_runaway_by_limit", False)
        runaway, warning, unverified, maximum = self._unless_proven(
            surv_data,
            results,
            plain and hr == 1,
            (runaway, warning, unverified, maximum),
        )
        self._refuse_too_few_without_peak(
            surv_data,
            {**results, "hr": hr},
            how == "MLE" and not (offset or zi or lfp or fixed),
            "no finite maximum" if runaway else maximum,
        )
        if runaway and maximum != "no finite maximum":
            # (nothing is said in a bootstrap's refits, nor worked out)
            fits = not maximum_warnings_quiet() and (
                by_limit
                or (
                    bool(offset)
                    and not falling
                    and offset_limit_fits(model, results["_neg_ll"])
                )
            )
            told = {**results, "falling": bool(falling), "limit_fits": fits}
            told["without_share"] = bool(lfp) and results["lfp_p"] == 1
            told["hr"], told["fixed"] = hr, fixed or {}
            others = lfp or zi or fixed or hr != 1
            told["plain"] = bool(offset) and not others
            self._say_runaway(surv_data, runaway, told, offset, by_limit)
            warning = None
            unverified = False
            maximum = "no finite maximum"
        # Where a best answer is shown to exist all the same, it is looked
        # for from other starts, and nobody is told that there is none
        higher, maximum = self._unless_one_exists(
            model,
            results,
            maximum,
            exists,
            (offset, zi, lfp),
            fixed,
            heuristic,
            hr,
        )
        if higher is not None:
            return higher
        # A maximum the search verified can be a lower one, with a limit
        # of the family above it.
        if (
            seeks
            and not fixed
            and maximum in PASSED_CHECKS
            and (
                self._warn_if_below_a_limit(surv_data, {**results, "hr": hr})
                or self._warn_if_below_offset_limit(model, results)
                or self._warn_of_a_proven_limit(none_above)
                or self._warn_of_a_limit_above(above, results)
                or self._warn_of_a_run_off_above(ran_off_above, results)
                or self._warn_if_below_a_step(surv_data, results, options)
            )
        ):
            maximum = "local maximum"
        # A distribution of the user's own is told what is known of ours
        # (whether a search so near a limit passes its checks can hang on the
        # last digits: one that did not has its own warning, and this in its
        # place only where it stopped level with the limit. A search that came
        # to nothing, and is back at its start, says only that: it has both)
        passed = maximum in PASSED_CHECKS and warning is None
        alone = not passed and warning != MLE_FAILED
        if (
            how == "MLE"
            and (passed or maximum == "unverified")
            and self._warn_as_of_ours(
                surv_data, results, offset, lfp, zi, fixed, hr, alone
            )
        ):
            warning = None
            unverified = False
            maximum = "no finite maximum"
        # Where the likelihood is concave a maximum can be proven, so an
        # answer without a proof is not called one, whatever its gradient
        denied = unproven and maximum in PASSED_CHECKS
        unverified = unverified or denied
        maximum, reason = (
            ("unverified", _UNPROVEN) if denied else (maximum, reason)
        )
        # With an offset, or a support that is estimated, the likelihood can
        # have no highest point, whatever the data: the peak found is the
        # estimate, and a local maximum
        passed = maximum in PASSED_CHECKS
        model._no_highest_point = (
            how == "MLE"
            and passed
            and (
                offset_has_no_ceiling(self, surv_data, fixed, zi)
                if offset
                else plain
                and hr == 1
                and support_has_no_ceiling(self, surv_data)
            )
        )
        maximum = "local maximum" if model._no_highest_point else maximum
        self._refuse_few_without_a_peak(
            surv_data, how, maximum, (offset, lfp, zi, fixed)
        )
        if warning is not None and not maximum_warnings_quiet():
            warnings.warn(warning, stacklevel=caller_stacklevel())
        if unverified or (plain and passed and not warning):
            self._warn_of_search(surv_data, results, unverified, reason, plain)
        self._warn_if_share_cancels(surv_data, results, how, lfp, zi, fixed)
        # Only maximum likelihood seeks a maximum of the likelihood; one of
        # the product of spacings is said where it is proven
        gap = results.get("maximum_gap")
        of_spacings = how == "MPS" and gap is not None
        model.maximum = (
            maximum if how == "MLE" or of_spacings else "not applicable"
        )
        # (nothing is proven of an answer that is not the maximum)
        results["maximum_gap"] = gap if model.maximum == "verified" else None
        keep_peaks(self, model, results)
        # The parameters the search found running off, each nan
        # (``fitters.mle._runaway_limits``): a bootstrap reads such a
        # refit's parameters there (#1684).
        model._runaway = (
            dict(limits)
            if model.maximum == "no finite maximum" or model._stopped_short
            else {}
        )
        model._no_maximum_said = no_maximum_said()

        for k, v in results.items():
            setattr(model, k, v)

        # Every fit says how its answer was found, not only MLE and the
        # closed forms: ``optimizer`` was missing after MPP, MOM, MPS and
        # MSE fits.
        found_by = _optimizer_label(how, results.get("res"))
        model.optimizer = getattr(model, "optimizer", found_by)

        refuse_a_search(self, how, model.optimizer, solve and how != "MLE")

        self._refuse_what_is_not_finite(model)

        # Only maximum likelihood and the closed forms report a
        # log-likelihood, because only they compute one on the way to
        # the answer. That left ``neg_ll``, ``aic``, ``bic`` and
        # ``aic_c`` raising AttributeError for every MPS, MSE, MOM and
        # MPP fit -- so the usual way of choosing between distributions
        # was unavailable for four of the five methods.
        #
        # The log-likelihood is a property of the parameters and the
        # data, not of the search that found them, so evaluate it here.
        # Guarded by ``hasattr`` so the methods that already report one
        # keep theirs untouched: maximum likelihood's is the optimiser's
        # own final objective, which on its fallback path is deliberately
        # taken at the initial guess rather than at the failed result
        # (#261), and recomputing would quietly undo that.
        if not hasattr(model, "_neg_ll"):
            with np.errstate(all="ignore"):
                model._neg_ll = float(
                    self._neg_ll_func(
                        surv_data,
                        *model.params,
                        model.gamma,
                        model.f0,
                        model.lfp_p,
                        hr=model.hr,
                    )
                )

        # Expose each fitted parameter by name (e.g. ``model.alpha``), but
        # never overwrite the reserved offset / limited-failure /
        # zero-inflation attributes, which the survival functions rely on.
        # A distribution may legitimately name a parameter ``p`` (e.g.
        # ``Geometric``, ``NegativeBinomial``), which the model's ``p``
        # property gives (#608).
        reserved = {"gamma", "p", "lfp_p", "f0"}
        for k, v in zip(self.parameter_names, model.params):
            if k not in reserved:
                setattr(model, k, v)

        self._set_support(model, offset)
        if surv_data.weighted:
            from ._weighted import make_robust

            make_robust(model)

        tell_besides(model, shown)
        return model

    def _starts_by_data(self, surv_data: SurpyvalData) -> list[npt.NDArray]:
        """Starts spread about the one that a fit takes from the data: a
        fifth of each parameter and five times it, and for one without ends
        the ages' spread to each side. None where the data give no start."""
        try:
            seed = self._initial_guess(
                surv_data, False, False, False, "Nelson-Aalen"
            )
        except (ValueError, ArithmeticError):
            return []
        ages = np.asarray(surv_data.x, dtype=float)
        spread = float(np.ptp(ages[np.isfinite(ages)])) or 1.0
        around = [
            (
                (value - spread, value, value + spread)
                if low is None and high is None
                else (value / 5, value, value * 5)
            )
            for value, (low, high) in zip(seed, self.bounds)
        ]
        return [
            np.array(start)
            for start in itertools.product(*around)
            if all(
                (low is None or v > low) and (high is None or v < high)
                for v, (low, high) in zip(start, self.bounds)
            )
        ]

    def _refuse_what_is_not_finite(self, model: Parametric) -> None:
        """Raise ``ValueError`` for a model with a parameter that is not a
        finite number."""
        # A fit must never hand back a non-finite parameter. When the
        # optimiser fails, the reported parameters are the initial guess
        # (#261), so any initialiser that produced a nan or an inf had
        # it laundered into what looked like a fitted model: an offset
        # Gamma on a tied sample returned ``(inf, inf)`` in silence. The
        # initialisers that could do that are fixed, but this is the
        # backstop, since a non-finite parameter is never a valid answer
        # whatever produced it.
        _params = np.atleast_1d(np.asarray(model.params, dtype=float))
        _extra = [
            getattr(model, name, None) for name in ("gamma", "lfp_p", "f0")
        ]
        _extra = [float(v) for v in _extra if v is not None]
        if not (np.isfinite(_params).all() and np.isfinite(_extra).all()):
            raise ValueError(
                f"{self.name} fit produced non-finite parameters "
                f"({np.asarray(model.params)}). The optimiser did not "
                f"reach a valid solution; check the data for degenerate "
                f"or extreme values."
            )

    def _unless_one_exists(
        self,
        model: Parametric,
        results: dict,
        maximum: str,
        exists: _BestExists,
        options: tuple[bool, bool, bool],
        fixed: dict[str, float] | None,
        heuristic: str,
        hr: float,
    ) -> tuple[Parametric | None, str]:
        """For a search that ended with ``"no finite maximum"`` where a best
        answer is shown to exist: the better fit from another start that
        passes its checks (:meth:`_from_elsewhere`), or ``None`` and
        ``"unverified"``, with a warning that the search stopped short. For
        any other, ``None`` and its ``maximum``."""
        if maximum != "no finite maximum" or not exists.known:
            return None, maximum
        looked, higher, near = self._from_elsewhere(
            model.surv_data, results, options, fixed, heuristic, hr
        )
        if higher is not None and higher.maximum in PASSED_CHECKS:
            return higher, higher.maximum
        advice = "try another `init`, or compare a simpler distribution"
        if higher is not None:
            start = ", ".join(f"{v:.6g}" for v in near)
            advice = f"a higher point is near init=[{start}]"
        elif not looked:
            advice = "try another `init`"
        unbeaten = looked and higher is None
        model._stopped_short = "unbeaten" if unbeaten else "short"
        known = STOPPED_SHORT[model._stopped_short]
        plain = not (any(options) or fixed or hr != 1)
        if plain:
            # (a family can know what it is short of, and that a higher point
            # leads only to the next)
            known, advice = self._known_of_the_best(model.surv_data) or (
                known,
                advice,
            )
        warn_unverified(
            "The maximum-likelihood search", known=known, advice=advice
        )
        return None, "unverified"

    def _from_elsewhere(
        self,
        surv_data: SurpyvalData,
        results: dict,
        options: tuple[bool, bool, bool],
        fixed: dict[str, float] | None,
        heuristic: str,
        hr: float,
    ) -> tuple[bool, Parametric | None, list[float]]:
        """Whether a better fit was looked for, and what was found: the first
        from another start that is higher than ``results`` and passes its
        checks, else the highest, with the ``init`` that is at it.
        ``results`` ended at a limit of the family though there is shown to
        be a best answer. (Seen
        through windows the likelihood of a law far from the data can be
        rounding alone. It is worked out with care,
        ``_truncated_maximum.likelihood_at``, and nothing is looked for where
        that does not know the family.)"""
        offset, zi, lfp = options
        fit = functools.partial(
            self._fit_from_surpyval_data,
            surv_data,
            how="MLE",
            offset=offset,
            zi=zi,
            lfp=lfp,
            fixed=fixed,
            heuristic=heuristic,
            hr=hr,
        )
        params = np.atleast_1d(np.asarray(results["params"], dtype=float))
        before = [results["gamma"]] if offset else []
        after = [results["lfp_p"]] * lfp + [results["f0"]] * zi

        plain = not (offset or zi or lfp)
        windows = bool(np.any(np.isfinite(surv_data.t)))

        def height(params: Any, neg_ll: float) -> float:
            if not windows:
                return -neg_ll
            return likelihood_at(self, surv_data, params, hr)

        def at_start(p: npt.NDArray) -> float:
            if windows:
                return height(p, np.nan)
            return -float(self._neg_ll_func(surv_data, *p, 0, 0, 1, hr=hr))

        near: list[float] = []
        best, found = height(params, results["_neg_ll"]), None
        if windows and not (plain and np.isfinite(best)):
            return False, None, []
        best += 1e-7 * max(1.0, abs(best))
        with ignoring_warnings(), quiet_maximum_warnings():
            starts = _starts_elsewhere(params, self.bounds, surv_data.x)
            if not offset:
                # (where the search ended can be far from anything the data
                # say. No offset, none that failed at 0, and all can fail)
                starts += self._starts_by_data(surv_data)
                heights = np.array([at_start(start) for start in starts])
                order = np.argsort(-heights, kind="stable")
                starts = [starts[k] for k in order if np.isfinite(heights[k])]
            starts = starts[:_OTHER_STARTS]
            for start in starts:
                try:
                    other = fit(init=[*before, *start, *after])
                except (ValueError, ArithmeticError):
                    continue
                ended = height(other.params, searched_neg_ll(other))
                if ended > best:
                    best, found = ended, other
                    at = [other.gamma] * offset + [*other.params]
                    at += [other.lfp_p] * lfp + [other.f0] * zi
                    near = at
                    if other.maximum in PASSED_CHECKS:
                        break
        return True, found, near

    def _from_each_start(
        self,
        model: Parametric,
        results: dict,
        starts: list,
        from_start: Callable[[Any], tuple[dict, dict]],
    ) -> dict:
        """The best of ``results`` and of the searches from ``starts``."""
        for start in starts:
            results = self._better_fit(model, results, *from_start(start))
        return results

    def _from_above(
        self,
        model: Parametric,
        results: dict,
        options: tuple,
        from_start: Callable[[Any], tuple[dict, dict]] | None,
    ) -> dict:
        """``results``, or those of a search from a member the family knows
        to be more likely (``_start_above_fit``), where that ends higher;
        none without ``from_start`` (not maximum likelihood, or an answer
        proven to be the maximum)."""
        if from_start is None:
            return results
        above = self._start_above_fit(model.surv_data, results, options)
        if above is None:
            return results
        with ignoring_warnings():
            try:
                found = from_start(above)
            except (ValueError, ArithmeticError, RuntimeError):
                # (the search that was there is kept)
                return results
        return self._better_fit(model, results, *found)

    def _unless_proven(
        self, surv_data: SurpyvalData, results: dict, plain: bool, said: tuple
    ) -> tuple:
        """What is ``said`` of a search that ran off, or stopped where the
        checks could not verify it (which parameters ran, the warning, whether
        it is unverified, and the maximum), unless a ceiling proves of a
        ``plain`` fit that it is at the top of a long ridge."""
        gap = None
        if (said[0] or said[2]) and plain:
            gap = self._gap_where_it_ran(surv_data, results)
        if gap is not None:
            results["maximum_gap"] = gap
            return [], None, False, "verified"
        return said

    def _searched_again(
        self,
        model: Parametric,
        results: dict,
        fixed: dict | None,
        from_start: Callable[[Any], tuple[dict, dict]],
    ) -> dict:
        """``results``, or those of one more search from where a
        maximum-likelihood fit itself says that the likelihood is higher.

        A parameter left on a bound of its range (a ``p`` of 1) where the
        likelihood rises off it is searched from the middle of its range
        (``_OnBounds.off``): in its own units the search cannot leave the
        bound, where the parameter no longer moves the likelihood (#579).

        An offset fit on lives entered late is searched from a member that
        is more likely, with its offset on the other side of an entry time:
        the likelihood can have a peak on each (``fitters._offset_peaks``,
        #2043)."""
        for name in ("_off_bound", "_higher_peak"):
            start = results.get(name)
            if start is None or (fixed and name == "_off_bound"):
                continue
            # (numpy's own say nothing of the answer; the fit's come with it)
            with ignoring_warnings():
                found = from_start(start)
            results = self._better_fit(model, results, *found)
        return results

    def _from_the_peak_without_a_share(
        self,
        model: Parametric,
        results: dict,
        options: dict,
        from_start: Callable[[Any], tuple[dict, dict]],
    ) -> dict:
        """``results``, or the ordinary peak that a search from where the
        likelihood without a limited share is highest ends at, where a law
        that the family can run to is above ``results`` and they are at no
        such peak. (Only by maximum likelihood, with a limited share
        and nothing held.)"""
        if model.method != "MLE" or not model.lfp or model._user_fixed_idx():
            return results
        data = model.surv_data
        answer, at_a_peak = self._limit_above(data, results, options)
        if answer is None or at_a_peak or options["zi"]:
            return results
        with ignoring_warnings():
            for start in self._starts_without_a_share(data):
                found, info = from_start(np.append(start, 1.0 - 1e-6))
                if self._limit_above(data, found, options)[1]:
                    model.fitting_info = info
                    return found
        return results

    def _starts_without_a_share(
        self, surv_data: SurpyvalData
    ) -> list[npt.NDArray]:
        """Where else the likelihood without a limited share can have a peak,
        besides where the family's own fit ends, which every fit with one is
        started from (``_lfp_whole_start``); nowhere by default."""
        return []

    @staticmethod
    def _with_fixed(
        starts: list, model: Parametric, fixed: dict | None
    ) -> list:
        """The alternative ``starts`` (full vectors) with each fixed
        parameter at its fixed value, for a fit with ``fixed``
        parameters. They were skipped for such fits, and a limited-failure
        fit with ``lfp_p`` fixed at 0.5 stopped on the infant-mortality
        mode (shape 0.96) 11.3 log-likelihood units below the wear-out one
        the start from the failures alone reaches (#649)."""
        if not fixed:
            return starts
        out = []
        for start in starts:
            vector = np.array(start, dtype=float)
            if vector.size != len(model.param_map):
                continue
            for name, value in fixed.items():
                vector[model.param_map[name]] = value
            out.append(vector)
        return out

    def _from_a_better_member(
        self,
        model: Parametric,
        results: dict,
        from_start: Callable[[Any], tuple[dict, dict]],
        options: tuple,
    ) -> dict:
        """``results`` of a maximum-likelihood fit without ``options``, or
        those of one more search from a member that is more likely than they
        are: the likelihood of a family with a shape beside its place and
        spread can have more than one peak. (Not in a bootstrap's refits,
        which start from the fit.)"""
        from ._maximum_on_request import better_start

        reached = float(results.get("_neg_ll", np.inf))
        plain = model.method == "MLE" and model.hr == 1 and not any(options)
        if (
            not plain
            or results.get("_proven")
            or estimates_only_active()
            or not np.isfinite(reached)
        ):
            return results
        start = better_start(self, model.surv_data, -reached)
        if start is None:
            return results
        with ignoring_warnings():
            found, info = from_start(start)
        if not float(found.get("_neg_ll", np.inf)) < reached:
            return results
        self._still_runs_off(results, found)
        return self._better_fit(model, results, found, info)

    #: The shapes, positive numbers without a unit, in which a search that
    #: goes on from one that ran off can be told to have gone further
    #: (:meth:`_still_runs_off`): none by default.
    _RUNS_OFF_IN: tuple[str, ...] = ()

    def _still_runs_off(self, results: dict, found: dict) -> None:
        """Say of ``found`` that the parameters ran off that did in
        ``results``, where it is a search that did not arrive and has them
        further out on the same side of 1: it stopped higher on the same
        slope. (Of a parameter with a unit no value says how far out it
        is.)"""
        names = results.get("_runaway") or []
        if not names or found.get("_verified") or found.get("_runaway"):
            return
        if not set(names) <= set(self._RUNS_OFF_IN):
            return
        at = [self.parameter_names.index(name) for name in names]
        first, second = (
            np.log(np.asarray(ended["params"], dtype=float)[at])
            for ended in (results, found)
        )
        same_side = first * second > 0
        if np.all(same_side & (np.abs(second) > np.abs(first))):
            for key in ("_runaway", "_runaway_limits", "_runaway_by_limit"):
                if key in results:
                    found[key] = results[key]

    def _said_at_limit(
        self, surv_data: SurpyvalData, results: dict, zi: bool, lfp: bool
    ) -> bool:
        """:meth:`_warn_if_at_limit`, saying no more than is shown."""
        options = (bool(results["offset"]), lfp, zi, results["fixed"])
        with self._none_only_if_shown(surv_data, options, results["hr"]):
            return self._warn_if_at_limit(surv_data, results, zi, lfp)

    def _say_runaway(
        self,
        surv_data: SurpyvalData,
        runaway: list[str],
        told: dict,
        offset: bool,
        by_limit: bool,
    ) -> None:
        """:meth:`_warn_runaway`, saying no more than is shown."""
        shares = told["lfp_p"] != 1 or told["without_share"], told["f0"] != 0
        options = (bool(offset), *shares, told["fixed"])
        with self._none_only_if_shown(surv_data, options, told["hr"]):
            self._warn_runaway(surv_data, runaway, told, offset, by_limit)

    def _none_only_if_shown(
        self, surv_data: SurpyvalData, options: tuple, hr: float
    ) -> Any:
        """The block in which a fit's warning claims that there is no maximum
        only on a proof, for the families that ``_shown_to_have_none`` asks
        about."""
        # (or a ``Discretize`` of one)
        base = getattr(self, "dist", self)
        if known_class(base) not in _ASKED_FOR_A_PROOF:
            return contextlib.nullcontext()
        return none_only_if(
            lambda: _shown_to_have_none(self, surv_data, options, hr)
        )

    def _proven_to_have_one(
        self, surv_data: SurpyvalData, plain: bool
    ) -> bool:
        """Whether data are proven to have a maximum, for a ``plain`` fit, with
        every parameter free (not worked out for a bootstrap's refits)."""
        from ._maximum_on_request import has_one

        if not plain or estimates_only_active():
            return False
        return has_one(self, surv_data) is True

    @staticmethod
    def _better_fit(
        model: Parametric, results: dict, alt: dict, alt_info: dict
    ) -> dict:
        """``alt``, the results of a fit from another start (with its
        ``fitting_info``, ``alt_info``), where its likelihood is higher
        than that of ``results`` beyond rounding; else ``results``. The
        model takes the ``fitting_info`` of the results kept.

        A verified maximum is kept over a search that found a parameter
        running off (``_runaway``), whatever their likelihoods: a runaway's
        likelihood is a value on the way to a supremum, which can be
        infinite (an offset run onto the first failure, #622), and the
        maximum-likelihood estimate is the maximum where there is one. For
        the same reason an answer proven to be the maximum is kept. (With a
        limited share, see ``_kept_below``.)

        Of a limited share whose rows name the law that the fit has to beat, an
        ordinary peak below it is kept over any other answer below it, and of
        two others the more likely (``_ranks_by_the_limit``): one that passed
        its checks where the likelihood is level is no maximum."""
        if alt.get("_proven") and not results.get("_proven"):
            model.fitting_info = alt_info
            return alt
        ranks = _ranks_by_the_limit(model, results, alt)
        if ranks is not None and ranks[0] != ranks[1]:
            if ranks[0] > ranks[1]:
                return results
            model.fitting_info = alt_info
            return alt
        by_checks = ranks is None or ranks[0] == 2
        if by_checks and (
            bool(results.get("_runaway")) != bool(alt.get("_runaway"))
        ):
            verified, other = results, alt
            if results.get("_runaway"):
                verified, other = alt, results
            if verified.get("_verified", False) and _kept_below(
                model, verified, other
            ):
                if verified is alt:
                    model.fitting_info = alt_info
                return verified
        best = results.get("_neg_ll", np.inf)
        value = alt.get("_neg_ll", np.inf)
        margin = 1e-9 * max(1.0, abs(value))
        if (
            results.get("_falling_to_0")
            and alt.get("_verified", False)
            and not alt.get("_falling_to_0")
        ):
            # The other search says that no member is as likely as a limit,
            # and one that is as likely shows that it is not so.
            margin = -margin
        if np.isfinite(value) and value < best - margin:
            model.fitting_info = alt_info
            if "_ran_off_above" in results:
                alt.setdefault("_ran_off_above", results["_ran_off_above"])
            return alt
        return results

    def _off_level(
        self, params: npt.NDArray, n: float, held: Sequence[int]
    ) -> npt.NDArray | None:
        """``params`` moved to where the likelihood of ``n`` units still
        depends on each of them, or ``None`` where it does: next to a
        limit of the family it can be level in one (a GeneralizedF's P
        next to 0). None of the positions ``held`` is moved."""
        return None

    def _warn_of_search(
        self,
        surv_data: SurpyvalData,
        results: dict,
        unverified: bool,
        reason: str | None,
        plain: bool,
    ) -> None:
        """Warn of an answer that did not pass the checks of a maximum
        (``unverified``, for ``reason``), and of one that did far from the
        maximum that the rows are known to have, which only a ``plain`` fit
        is asked for (``_truncated_maximum.far_out``)."""
        search = "The maximum-likelihood search"
        if unverified and reason == _STOPPED_SHORT:
            warn_unverified(search, known=reason)
            return
        if unverified:
            known = far_out(self, surv_data) if plain else {}
            warn_unverified(search, reason, **known)
            return
        known = far_out(self, surv_data, -float(results["_neg_ll"]))
        if known:
            warn_nearly_level(search, **known)

    def _warn_if_share_cancels(
        self,
        surv_data: SurpyvalData,
        results: dict,
        how: str,
        lfp: bool,
        zi: bool,
        fixed: dict | None,
    ) -> None:
        """Say that the data tell nothing of the share that ever fails,
        where every unit is in them because it failed: the likelihood is the
        same at every share (``windowed_check.share_cancels``)."""
        fitted = lfp and not zi and "lfp_p" not in (fixed or {})
        if how != "MLE" or not fitted:
            return
        if maximum_warnings_quiet() or not share_cancels(self, surv_data):
            return
        warnings.warn(
            f"Every unit has a tr, so it is in the data only because it "
            f"failed, and they say nothing of the share that ever fails: "
            f"every lfp_p is equally likely, and the reported "
            f"{float(results['lfp_p']):.3g} is where the search began. The "
            f"other parameters are those of a fit without lfp=True. To "
            f"estimate the share, give units that were followed whether they "
            f"failed or not (without a tr); if it is known, give it with "
            f"`fixed={{'lfp_p': ...}}`.",
            stacklevel=caller_stacklevel(),
        )

    def _warn_of_level(self, results: dict, fixed: dict) -> None:
        """Say that a fit was moved by ``_off_level``."""

    #: Whether the likelihood can be nearly level at its maximum, so that a
    #: fit is taken all the way to the top (``fitters.mle._to_the_top``).
    _can_be_level = False

    #: Whether ``_warn_if_at_limit`` is asked of a fit with parameters held
    #: too, which its ``results`` then give as ``fixed``.
    _limit_takes_fixed = False

    def _ends_of_a_law_of_ones_own(
        self, surv_data: SurpyvalData, results: dict, how: str, options: tuple
    ) -> None:
        """Of a law of the user's own that is built on a Uniform, whose
        parameters are the ends of its support: put each of the ``results``
        on the first or the last age of the data where that is more likely
        (a search stops short of a maximum at which nothing is level), and
        take their covariance from them, as there is no curvature to give
        one. ``options`` are the fit's ``(offset, zi, lfp, fixed)``."""
        if how != "MLE" or family_name(self) != "Uniform" or is_own(self):
            return
        results["_covariance"] = results["hess_inv"] = None
        offset, zi, _, fixed = options
        x = np.asarray(surv_data.x, dtype=float)
        ages = x[np.isfinite(x)]
        if offset or zi or not ages.size:
            return
        share = float(results["lfp_p"])
        for i, end in enumerate((float(ages.min()), float(ages.max()))):
            if self.parameter_names[i] in (fixed or {}):
                continue
            there = np.array(results["params"], dtype=float)
            there[i] = end
            with np.errstate(all="ignore"):
                neg_ll = float(
                    self._neg_ll_func(surv_data, *there, 0.0, 0.0, share)
                )
            if neg_ll < results["_neg_ll"]:
                results["params"] = there
                results["_neg_ll"] = neg_ll
                results["log_likelihood"] = -neg_ll

    def _warn_if_at_limit(
        self,
        surv_data: SurpyvalData,
        results: dict,
        zi: bool,
        lfp: bool,
    ) -> bool:
        """Warn, and return ``True``, when a maximum-likelihood fit's
        ``results`` sit in a limit of the family where its likelihood has
        no finite maximum (#392): here, data that bound no failure from
        one side (``_warn_if_one_sided``, #559). A family that contains
        another as a limit overrides this (see ``BetaGeometric``)."""
        return self._warn_if_one_sided(surv_data, results, zi, lfp)

    def _warn_if_below_a_limit(
        self, surv_data: SurpyvalData, results: dict
    ) -> bool:
        """Warn, and return ``True``, when the maximum a search verified
        (``results``) is a local one: a limit of the family, which none of
        its members reaches, has a higher likelihood. By default a family
        has no such limit (see ``ExpoWeibull``)."""
        return False

    def _warn_if_below_offset_limit(self, model: Any, results: dict) -> bool:
        """Warn, and return ``True``, when a fit with an offset stopped at a
        peak that is lower than the law its family tends to as the offset
        runs to minus infinity (``_offset_limit_family``): on lives past a
        window's start, a LogLogistic's beside the first failure was up to
        1.2 below the Logistic, and said "verified". (A bootstrap's refits
        are not asked: their estimates are used whatever they reached.)"""
        if not model.offset or estimates_only_active():
            return False
        limit = better_offset_limit(model, results["_neg_ll"])
        if limit is None:
            return False
        name = limit.dist.name
        warn_local_maximum(
            f"the {self.name} likelihood is higher in its limit as the "
            f"offset runs to minus infinity, a {name}, which no {self.name} "
            f"reaches (log-likelihood {-searched_neg_ll(limit):.7g} against "
            f"{-results['_neg_ll']:.7g})",
            "The standard errors and the Wald bounds describe the "
            "likelihood around the reported parameters only, and a "
            "likelihood-ratio bound can leave out values that the limit "
            "allows",
            f"compare the fit with that of surpyval.{name}, or fit without "
            "the offset",
        )
        return True

    def _at_unbounded_edge(
        self, surv_data: SurpyvalData, values: dict
    ) -> list[str]:
        """The names of the parameters that, at ``values`` (each
        parameter's value, by name), sit on an edge where the likelihood
        is unbounded nearby, for a maximum-likelihood search to stop at
        (``fitters.mle``, #584); none by default. A family that has such
        edges (``Beta4``) says where. (An offset run onto the first
        failure is such an edge for every family; the search checks it
        itself, with ``_offset_corner``.)"""
        return []

    @staticmethod
    def _first_failure_gap(
        surv_data: SurpyvalData, zi: bool = False
    ) -> tuple[float, float] | None:
        """``(x1, close)``: the smallest exact observation, and how close
        to it an offset is on it (``sqrt(eps)`` of the data's spread, half
        the digits; see ``_warn_if_offset_at_limit``); ``None`` for data
        with no exact observation, or with intervals. The zeros of a
        zero-inflated fit (``zi``) are the share ``f0``'s, and do not hold
        the offset back: the first failure is the smallest of the others
        (below 0, with a negative offset)."""
        x = np.asarray(surv_data.x, dtype=float)
        c = np.asarray(surv_data.c)
        if x.ndim != 1 or not np.any(c == 0):
            return None
        failed = x[c == 0]
        if zi and np.any(failed != 0):
            failed = failed[failed != 0]
        x1 = float(failed.min())
        finite = x[np.isfinite(x)]
        spread = float(np.ptp(finite)) if finite.size else 0.0
        if spread <= 0:
            spread = max(abs(x1), 1.0)
        return x1, float(np.sqrt(np.finfo(float).eps) * spread)

    def _offset_corner(
        self,
        surv_data: SurpyvalData,
        gamma: float,
        core: npt.NDArray,
        zi: bool = False,
    ) -> str | None:
        """Whether an offset ``gamma`` (with the distribution's parameters
        ``core``) has run onto the smallest exact observation, where the
        density at its origin is not finite and positive: ``"infinite"``
        or ``"zero"``, as that density is, else ``None`` (see
        ``_warn_if_offset_at_limit``).

        The likelihood is unbounded there, and a maximum-likelihood search
        that reaches it stops (``fitters.mle``, #622), as the end of the
        fit then says (``_warn_if_offset_at_limit``), rather than run the
        rest of its ladder into the corner: 15,000 likelihood evaluations
        and 7 s for a Weibull of shape 0.8 on ten points."""
        gap = self._first_failure_gap(surv_data, zi)
        if gap is None:
            return None
        if not (np.isfinite(gamma) and np.all(np.isfinite(core))):
            return None
        x1, close = gap
        if not 0 <= x1 - gamma <= close:
            return None
        with np.errstate(all="ignore"):
            f0 = float(np.asarray(self.df(np.array([0.0]), *core))[0])
        if np.isfinite(f0) and f0 > 0:
            return None
        return "infinite" if f0 > 0 else "zero"

    def _warn_runaway(
        self,
        surv_data: SurpyvalData,
        runaway: list[str],
        results: dict,
        offset: bool = False,
        by_limit: bool = False,
    ) -> None:
        """Warn that the maximum-likelihood search found the parameters
        ``runaway`` running off (``fitters.mle._runaway``, #584): the
        likelihood keeps increasing towards a limit of the family that
        none of its members reaches, so it has no finite maximum.
        ``offset`` says whether the fit has one, and ``by_limit`` whether
        the runaway was found by the family's limit fitting the data at
        least as well as anything the search reached, rather than by
        Newton's test (#616). ``results`` says too whether they fall to 0
        at a verified point (``falling``, #2098), and whether the family's
        limit as its offset runs to -inf fits the data as well
        (``limit_fits``): it is named only where it does. On truncated
        data an offset fit can run off to another limit (#2043)."""
        values = dict(
            zip(self.parameter_names, np.atleast_1d(results["params"]))
        )
        values.update(
            gamma=results["gamma"], lfp_p=results["lfp_p"], f0=results["f0"]
        )
        named = ", ".join(f"{name} ({values[name]:.4g})" for name in runaway)
        one = len(runaway) == 1
        falls = results.get("falling", False) and not by_limit
        goes = f"run{'s' if one else ''} on"
        towards = ""
        if falls:
            goes = f"fall{'s' if one else ''} to 0"
            towards = self._limit_at_0(runaway)
        how_found = (
            "the data are fitted no worse at a thousandth of "
            f"{'it' if one else 'each'}, the others as they are"
            if falls
            else (
                f"no {self.name} the search reached fits the data better than "
                "that limit"
                if by_limit
                else "Newton's method cannot "
                f"converge along {'its' if one else 'their'} "
                f"profile{'' if one else 's'} where the search stopped"
            )
        )
        family = self._offset_limit_family() if offset else None
        limit = family if results.get("limit_fits", True) else None
        if results.get("without_share", False):
            how_found += (
                " (the limited share lfp_p is 1 there, so this is the fit "
                "without `lfp=True`)"
            )
        if family is not None:
            # The likelihood-ratio bounds are measured from the limit's
            # fit where it is the supremum (``ExtendedLikelihoodRatio
            # ._lr_supremum_nll``), so only the Wald ones mean nothing
            level = (
                "this fit"
                if limit is None
                else f"the {limit.name} fit, the best the {self.name} "
                "approaches"
            )
            consequence = (
                "The reported parameters are where the search stopped, not "
                "a maximum, and their standard errors and Wald bounds are "
                "meaningless (likelihood-ratio bounds are measured from "
                f"{level}, and those on a function, such as cb and "
                "quantile_cb, can be short)"
            )
        else:
            consequence = (
                "The reported parameters are where the search stopped, and "
                "their standard errors and bounds are meaningless"
            )
        problem = (
            f"the {self.name} likelihood keeps increasing as {named} "
            f"{goes}, towards a limit of the family that none of its "
            f"members reaches{towards}: {how_found}"
        )
        if results.get("plain") and self._best_is_farther_out(surv_data):
            # (the search is not to be believed against the data)
            warn_no_maximum(
                f"none was reached. The search ran off along {named} and "
                f"stopped short of a peak of the {self.name} likelihood that "
                "these data are proven to have, farther out, where the "
                "likelihood is nearly level",
                consequence,
                "the data hardly support an offset: compare a fit without "
                "`offset=True`"
                + (f", or surpyval.{family.name}" if family else ""),
            )
            return
        warn_no_maximum(
            problem,
            consequence,
            self._runaway_advice(
                runaway, values, offset and limit is not None
            ),
        )

    def _refuse_without_a_peak(
        self, surv_data: SurpyvalData, no_peak: Any
    ) -> None:
        """Refuse data proven to leave an offset fit no peak at all (after
        the search, as the proof can take longer than one that finds a
        peak)."""
        if no_peak is None or maximum_warnings_quiet() or fitted_anyway():
            return
        raise NoFiniteMaximumError(no_peak_refusal(self, surv_data, no_peak))

    def _best_is_farther_out(self, surv_data: SurpyvalData) -> bool:
        """Whether the likelihood of a Gamma or an InverseGaussian with an
        offset, and no other option, is proven to have a peak, whatever a
        search that ran off says (``fitters.offset_formula``)."""
        with ignoring_warnings():
            if a_peak_is_in_sight(self, surv_data):
                return True
            found = formula_peak(self, surv_data)
        return found is not None and found.peaks > 0

    def _limit_at_0(self, falling: list[str]) -> str:
        """What the family tends to as its parameters ``falling`` fall to
        0, for :meth:`_warn_runaway`, after a comma; empty by default."""
        return ""

    def _runaway_advice(
        self, runaway: list[str], values: dict, offset: bool = False
    ) -> str:
        """What to do instead of a fit whose parameters ``runaway`` run
        off (their ``values`` where the search stopped; ``offset`` whether
        the fit has one and the family's limit as it runs to -inf fits the
        data as well), for :meth:`_warn_runaway`; a family that knows
        its limit says so."""
        limit = self._offset_limit_family()
        if offset and limit is not None:
            # An offset fit runs off only towards the family's limit: the
            # offset towards -inf (towards the first failure its range
            # ends; see ``fitters.mle._Judge.keep``) or the shape that
            # makes up for it
            return (
                "the data do not support an offset: "
                f"as gamma runs to -inf the {self.name} approaches a "
                f"{limit.name} distribution, which fits these data at least "
                f"as well as any {self.name} the search reached: fit "
                f"surpyval.{limit.name} instead"
            )
        return (
            "a simpler family, or one that contains the limit, may describe "
            "the data: compare their fits (surpyval.fit_best)"
        )

    def _offset_limit_family(self) -> Any:
        """The family this distribution tends to as its offset runs to
        -inf, with its shape making up for it (``None`` by default): a
        fit whose offset runs that way is running off towards it where
        the limit fits the data at least as well (``fitters.mle``,
        #599). The LogNormal and the Gamma tend to the Normal, the
        Weibull to the smallest extreme value distribution (``Gumbel``)
        and the LogLogistic to the ``Logistic``."""
        return None

    def _warn_if_offset_at_limit(
        self,
        surv_data: SurpyvalData,
        results: dict,
        fitting_info: dict,
        zi: bool,
        lfp: bool,
    ) -> bool:
        """Warn, and return ``True``, when an offset maximum-likelihood fit
        ran its offset onto the smallest exact observation, where the
        likelihood has no finite maximum (#487, #392).

        As the offset ``gamma`` approaches the first failure ``x(1)``, that
        failure's density term is the base density at ``x(1) - gamma -> 0``.
        Where the density is infinite at its origin -- a Weibull, Gamma,
        LogLogistic or ExpoWeibull shape below 1 -- the likelihood grows
        without bound (Smith, 1985); where it is 0 at the origin (the
        LogNormal, a shape above 1) the fit only gets there along a path on
        which the likelihood also grows without bound (Hill, 1963). Either
        way the "estimate" is where the search stopped. A density finite and
        positive at its origin (the Exponential, a Weibull shape of exactly
        1) gives a genuine maximum at ``gamma = x(1)``, which is not
        flagged.

        The criterion is the offset resting on ``x(1)`` to half the digits
        of the data's spread (``sqrt(eps)`` of it, as ``Beta4`` uses for its
        support ends), which an interior maximum -- where the density of
        the first failure is finite and positive -- does not reach, and a
        base density at its origin that is not finite and positive. It is
        checked at the answer and, when the search failed and the answer is
        its start, at the point the search reached; that point is then the
        answer, as it is whenever the search stops in that corner (with no
        covariance: its Hessian there is not computed, and would be
        meaningless). Maximum product of spacings has no such corner: a
        spacing of zero scores minus infinity (Cheng and Amin, 1983).
        """
        from surpyval.utils.no_maximum import warn_no_maximum

        gap = self._first_failure_gap(surv_data, zi)
        if gap is None:
            return False
        x1 = gap[0]

        def at_corner(gamma: float, core: npt.NDArray) -> str | None:
            return self._offset_corner(surv_data, gamma, core, zi)

        k = len(np.atleast_1d(results.get("params", [])))
        core = np.asarray(results.get("params", []), dtype=float)
        gamma = float(results.get("gamma", np.nan))
        origin = at_corner(gamma, core)
        res = results.get("res")
        if origin is None and res is not None and "inv_trans" in fitting_info:
            # The search failed and the answer is its start: check where
            # the search itself went.
            with np.errstate(all="ignore"):
                try:
                    reached = np.asarray(
                        fitting_info["inv_trans"](
                            fitting_info["const"](np.asarray(res.x))
                        ),
                        dtype=float,
                    )
                    neg_ll = float(res.fun)
                except Exception:
                    return False
            origin = at_corner(float(reached[0]), reached[1 : 1 + k])
            if origin is None:
                return False
            gamma, core = float(reached[0]), reached[1 : 1 + k]
            rest = list(reached[1 + k :])
            results["gamma"] = gamma
            results["params"] = core
            if zi:
                results["f0"] = rest.pop()
            if lfp:
                results["lfp_p"] = rest.pop()
            results["_neg_ll"] = neg_ll
            results["log_likelihood"] = -neg_ll
            results["_covariance"] = None
            results["hess_inv"] = None
        if origin is None:
            return False
        shape = ", ".join(
            f"{name} = {value:.4g}"
            for name, value in zip(self.parameter_names, core)
        )
        warn_no_maximum(
            f"the offset gamma = {gamma:.6g} ran onto the smallest "
            f"observation{' other than 0,' if zi else ''} {x1:.6g} "
            f"({shape}), where the {self.name} "
            f"density is {origin} at its origin: the likelihood of an "
            "offset fit grows without bound as gamma approaches the first "
            "failure, and this data has no interior maximum short of it",
            "The reported gamma and parameters are where the search stopped, "
            "and their standard errors and bounds are meaningless",
            (
                "fix the offset, fixed={'gamma': value}, or fit without one"
                if lfp or zi
                else "fit with how='MPS' (maximum product of spacings, the "
                "standard remedy for an offset fit), or without an offset"
            ),
        )
        return True

    def _try_closed_form_mle(
        self,
        surv_data: SurpyvalData,
        how: str,
        offset: bool,
        lfp: bool,
        zi: bool,
        fixed: dict[str, float] | None,
        hr: float = 1.0,
    ) -> dict | None:
        """An exact analytic MLE, or ``None`` to use the optimiser.

        Two conditions have to hold, and they live in different places
        because they are different kinds of question.

        The *structural* ones are checked here: an offset ``gamma``, a
        limited-failure ``p``, zero-inflation ``f0`` or any user-fixed
        parameter each adds structure the analytic solutions do not
        solve for. These are properties of the requested model rather
        than of the data, and they are identical for every distribution.

        The *data-shape* condition is left to the distribution's own
        ``_closed_form_mle``, which alone knows what it can solve -- the
        Exponential accepts right censoring and left truncation, the
        Normal needs complete data -- and which signals inapplicability
        by returning ``None``.
        """
        if how != "MLE":
            return None
        exact = self._formula("_exact_mle")
        if exact is not None and not (offset or zi) and hr == 1:
            if lfp or fixed or surv_data.w is not None:
                found = exact(surv_data, lfp, fixed)
                if found is not None:
                    results = exact_results(self, surv_data, *found)
                    # (a share that rounds to 1 while a unit still runs has
                    # no likelihood: left to the search)
                    if np.isfinite(results["_neg_ll"]):
                        return results
        if direct_uniform.is_solved(
            self, surv_data, how, (offset, lfp, zi, fixed), hr
        ):
            return direct_uniform.results_for(self, surv_data)
        if offset or lfp or zi or fixed:
            return None
        end = self._mle_at_an_end(surv_data)
        if end is not None:
            # (certain data stay certain at any hazard ratio)
            return at_an_end_results(self, surv_data, end)
        # The others are the likelihood's without a hazard ratio
        if hr != 1:
            return None
        # A closed form reads the counts of the data, not its weights
        if getattr(surv_data, "w", None) is not None:
            return None

        solver = self._formula("_closed_form_mle")
        if solver is None:
            return None

        params = solver(surv_data)
        if params is None:
            return None

        # A distribution whose "closed form" is, for some data, a
        # dedicated search reports that search as the optimiser.
        label = getattr(self, "_closed_form_optimizer", None)
        optimizer = "closed-form" if label is None else label(surv_data)
        return closed_form_results(self, surv_data, params, optimizer)

    def _default_scale(
        self,
        surv_data: SurpyvalData,
        options: tuple[bool, bool, bool],
        heuristic: str,
        parameters: tuple[Any, dict[str, int]],
    ) -> dict:
        """The ``fitting_info`` of a maximum-likelihood fit from its default
        start, with every parameter free. It is asked for of fits that were
        solved without one, which are plain (:func:`start_of`)."""
        with (
            np.errstate(all="ignore"),
            ignoring_warnings(),
            start_of(True),
        ):
            init = self._initial_guess(surv_data, *options, heuristic, "MLE")
            return _search_scale(init, *parameters, None)

    def _fit_numerically(
        self,
        model: Any,
        fitting_info: Any,
        surv_data: SurpyvalData,
        tl: Any,
        tr: Any,
        how: str,
        offset: bool,
        zi: bool,
        lfp: bool,
        fixed: dict[str, float] | None,
        heuristic: str,
        init: Any,
        rr: str,
        on_d_is_0: bool,
        turnbull_estimator: str,
    ) -> dict:
        """Seed an initial guess, convert bounds and run the estimator."""
        if how == "MPS":
            # Need to set the scalar truncation values
            # if the MPS method is used.
            # since it has already been checked that they are all the same
            # we need only get the first item of each truncation array.
            model.tl = tl[0]
            model.tr = tr[0]

        if how != "MPP":
            # ``len``-based check: comparing an ndarray to ``[]`` raises a
            # broadcast error (#261).
            own_start = init is None or len(np.atleast_1d(init)) == 0
            if own_start and how == "MLE" and not fixed:
                results = mle_without_a_start(
                    model,
                    functools.partial(
                        self._default_scale,
                        surv_data,
                        (offset, zi, lfp),
                        heuristic,
                        (model.bounds, model.param_map),
                    ),
                )
                if results is not None:
                    return results
            if own_start:
                plain = how == "MLE" and not (offset or lfp or fixed)
                plain = plain and not np.any(np.isfinite(surv_data.t))
                with start_of(plain):
                    init = self._initial_guess(
                        surv_data, offset, zi, lfp, heuristic, how
                    )
                if how == "MPS" and offset and not fixed:
                    # One at which the spacings are not all 0 (#616)
                    init = mps_offset_start(
                        self, surv_data, tl[0], tr[0], init
                    )
                if self._own_law():
                    # (the family's guess knows its own ranges only)
                    init = _within(init, model.bounds)
            fitting_info.update(
                _search_scale(init, model.bounds, model.param_map, fixed)
            )
        else:
            # Probability plotting method does not need an initial estimate
            fitting_info["rr"] = rr
            fitting_info["heuristic"] = heuristic
            fitting_info["on_d_is_0"] = on_d_is_0
            fitting_info["turnbull_estimator"] = turnbull_estimator
            fitting_info["init"] = None

        model.fitting_info = fitting_info

        return METHOD_FUNC_DICT[how](model)
