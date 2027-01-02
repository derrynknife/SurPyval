import warnings
from collections.abc import Callable
from dataclasses import replace
from typing import TYPE_CHECKING, Any, NamedTuple

if TYPE_CHECKING:
    from ..parametric import Parametric

import numpy.typing as npt
from autograd import hessian
from scipy.optimize import OptimizeResult

import surpyval.utils.boxed_numpy as np
from surpyval.univariate.parametric.fitters.direct_shape import by_a_search
from surpyval.utils.aliases import is_own
from surpyval.utils.maximum_check import MaximumCheck
from surpyval.utils.no_maximum import (
    NoFiniteMaximumError,
    estimates_only_active,
    maximum_warnings_quiet,
    quiet_maximum_warnings,
    warn_no_maximum,
)
from surpyval.utils.silent_rows import says_nothing
from surpyval.utils.warnings import caller_stacklevel, ignoring_warnings

from . import (
    OPTIMUM_GTOL,
    Gradient,
    fallback_minimize,
    is_local_minimum,
    nothing_to_search,
    results_of,
    search_floor,
)
from ._far_offset import FALLS, far_offset
from ._least_squares_starts import laws_over
from .concave import family_of
from .direct_moments_and_spacings import same_chances, solve_spacings
from .direct_shape import DIRECT
from .offset_spacings import FEW_AGES, Verdict, best_offset, too_few_ages
from .offset_spacings_windows import is_taken, nearest_best
from .spacings_in_a_window import (
    Measured,
    Windowed,
    best_uniform,
    is_its_own,
    level_law,
    log_product,
    measured,
    solve_in_a_window,
)
from .spacings_proof import (
    Spacings,
    best_exists,
    prove_best,
    spacings_of,
)


def offset_start(
    dist: Any, spaced: Measured, init: npt.NDArray
) -> npt.NDArray:
    """A start for an offset MPS fit, ``(gamma, *params)``, at which the
    objective is finite: ``init`` where it is, else the distribution's
    own initialiser on the data shifted by ``init``'s ``gamma``.

    A distribution's offset start seeds its shape and scale from a
    probability-plot fit with its own offset (the Weibull's) and then has
    that offset replaced by one just below the data (``_offset_start``):
    on data with a value far below the rest (-1 below 9 to 22) the seeds
    were a scale of 8.5e4 and a shape of 1.5e4, under which every spacing
    is 0 at the replaced offset. The objective was infinite at the start,
    every rung failed there, and the fit returned it (#616)."""
    init = np.asarray(init, dtype=float)
    gamma, params = init[0], init[1:]
    with np.errstate(all="ignore"):
        if np.isfinite(spaced.objective(dist, params, gamma)):
            return init
        from surpyval.utils.surpyval_data import SurpyvalData

        shifted = SurpyvalData(
            spaced.x - gamma, spaced.c, spaced.n, group_and_sort=False
        )
        try:
            base = np.atleast_1d(dist._parameter_initialiser(shifted))
        except (ValueError, ArithmeticError):
            return init
    start = np.concatenate([[gamma], np.asarray(base, dtype=float)])
    return start if np.all(np.isfinite(start)) else init


def _finite_start(
    model: "Parametric", args: tuple[Any, ...], init: npt.NDArray
) -> npt.NDArray:
    """``init``, or, where the spacings' product is 0 there, the best start
    found at which it is not.

    A start with a spacing that rounds to 0 leaves the search no slope, and
    each rung failed there: a Gompertz started with a hazard that rises, on
    failures that thin out with age (the last at five times the age of the
    one before), was returned at its start with "MPS FAILED". The laws that
    a least-squares fit starts from (``_least_squares_starts``) are laid
    over the whole range of the data, the flattest of them with room for
    every spacing. For a family without them it is the maximum-likelihood
    fit."""
    with np.errstate(all="ignore"), ignoring_warnings():
        if np.isfinite(mps_fun(init, *args)):
            return init
        info = model.fitting_info
        transform, inv_trans = info["transform"], info["inv_trans"]
        free = np.delete(np.arange(len(model.bounds)), info["fixed_idx"])
        x, share = _steps(model)
        rows = laws_over(model, x, share, inv_trans(info["const"](init)))
        if not len(rows):
            rows = _likelihood_fit(model)
        starts = [transform(row)[free] for row in rows]
        values = np.array([mps_fun(start, *args) for start in starts])
    values = np.where(np.isfinite(values), values, np.inf)
    if not np.any(np.isfinite(values)):
        return init
    return starts[int(np.argmin(values))]


def _inside_the_windows(
    model: "Parametric", args: tuple[Any, ...], init: npt.NDArray
) -> npt.NDArray:
    """``init``, or for a Uniform in windows, with one end held, the start
    with each end nearer the ages than the nearest end of a window, where that
    spaces them better: beyond every window the product is level."""
    info = model.fitting_info
    spaced = info["spaced"]
    if family_of(model.dist) != "Uniform_" or spaced.seen_whole:
        return init
    ages = np.ravel(spaced.x)
    first, last = np.min(ages), np.max(ages)
    low, high = spaced.t[spaced.t < first], spaced.t[spaced.t > last]
    ends = np.array(info["inv_trans"](info["const"](init)), dtype=float)
    if np.any(np.isfinite(low)):
        ends[0] = max(ends[0], 0.5 * (first + np.max(low)))
    if np.any(np.isfinite(high)):
        ends[1] = min(ends[1], 0.5 * (last + np.min(high)))
    nearer = np.delete(info["transform"](ends), info["fixed_idx"])
    with np.errstate(all="ignore"), ignoring_warnings():
        better = mps_fun(nearer, *args) < mps_fun(init, *args)
    return nearer if better else init


def _steps(model: "Parametric") -> "tuple[npt.NDArray, npt.NDArray]":
    """The ages of the failures, a unit found failed between two ages at the
    middle of them, and the middle of each one's step among all of the
    units."""
    data = model.data
    x, c, n = np.asarray(data["x"], dtype=float), data["c"], data["n"]
    failed = (c == 0) | (c == 2)
    at, many = x[failed], n[failed]
    if x.ndim == 2:
        at = np.mean(at, axis=1)
        order = np.argsort(at, kind="stable")
        at, many = at[order], many[order]
        at, many = at[np.isfinite(at)], many[np.isfinite(at)]
    return at, (np.cumsum(many) - 0.5 * many) / np.sum(n)


def _likelihood_fit(model: "Parametric") -> npt.NDArray:
    """The maximum-likelihood fit to the same data with the same options, as
    one row; no rows where there is none."""
    fixed = getattr(model.fitting_info["const"], "fixed", None)
    try:
        with ignoring_warnings(), quiet_maximum_warnings(), by_a_search():
            fit = model.dist._fit_from_surpyval_data(
                model.surv_data, how="MLE", offset=model.offset, fixed=fixed
            )
    except (ValueError, ArithmeticError):
        return np.empty((0, len(model.bounds)))
    params = np.asarray(fit.params, dtype=float)
    if model.offset:
        params = np.concatenate([[fit.gamma], params])
    return params[None, :]


def mps_fun(
    params: npt.NDArray,
    dist: Any,
    spaced: Measured,
    inv_trans: Callable[..., Any],
    const: Callable[..., Any],
    offset: bool,
) -> Any:
    """Minus the mean log spacing (:meth:`Measured.objective`) at a point of
    the search."""
    values = inv_trans(const(params))
    if offset:
        return spaced.objective(dist, values[1:], values[0])
    return spaced.objective(dist, values)


class _TowardLimit:
    """Whether an offset MPS search that stopped short of an optimum has
    run its offset towards the family's limit as it goes to -inf
    (``_offset_limit_family``: the Normal for a LogNormal or a Gamma, the
    Logistic for a LogLogistic, the smallest extreme value ``Gumbel`` for
    a Weibull), as the maximum-likelihood fit checks its own (#599).

    It has where the offset has moved down from its start and the limit's
    own MPS fit spaces the data at least as well as the point reached
    (its objective no higher): the family only approaches its limit, so
    its product of spacings has no finite maximum along the way, and on
    data with a long left tail (a value at -1 below the rest at 9 to 22)
    the search ran on for 12 s and ended "MPS FAILED" (#616). Called on a
    search's result; :meth:`warn` then says so.
    """

    def __init__(self, model: "Parametric", init: npt.NDArray) -> None:
        self.model = model
        self.start = self._gamma(init)
        family = getattr(model.dist, "_offset_limit_family", None)
        self.family: Any = family() if family is not None else None
        self._limit: list = []

    def _gamma(self, u: npt.NDArray) -> float:
        info = self.model.fitting_info
        with np.errstate(all="ignore"):
            return float(info["inv_trans"](info["const"](u))[0])

    def limit(self) -> "float | None":
        """The limit's MPS objective on the data, fitted when first asked
        for; ``None`` where its search failed."""
        if not self._limit:
            self._limit.append(None)
            with ignoring_warnings(), quiet_maximum_warnings():
                try:
                    fit = self.family._fit_from_surpyval_data(
                        self.model.surv_data, how="MPS"
                    )
                except (ValueError, ArithmeticError):
                    return None
            if fit.res.success and np.isfinite(fit.res.fun):
                self._limit[0] = float(fit.res.fun)
        return self._limit[0]

    def __call__(self, res: Any) -> bool:
        return not res.success and self.reached(res)

    def reached(self, res: Any) -> bool:
        """The check, whatever the search reported: BFGS can report
        success on the flat objective along the way (#630)."""
        if self.family is None:
            return False
        if not (np.all(np.isfinite(res.x)) and np.isfinite(res.fun)):
            return False
        if not self._gamma(res.x) < self.start:
            return False
        limit = self.limit()
        return limit is not None and limit <= float(res.fun)

    def warn(self, params: npt.NDArray) -> None:
        name, limit = self.model.dist.name, self.family.name
        warn_no_maximum(
            f"the {name}'s product of spacings keeps increasing as gamma "
            f"({float(params[0]):.4g}) runs on to -inf, towards a {limit} "
            "distribution that none of its members reaches: no "
            f"{name} the search reached spaces the data better than "
            "that limit",
            "The reported parameters are where the search stopped and are "
            "meaningless",
            # (a limit that is no model of the package's says how to fit it)
            getattr(
                self.family, "offset_advice", f"fit surpyval.{limit} instead"
            ),
        )


def _hessian_or_nan(hess: Callable[..., Any]) -> Callable[..., Any]:
    """``hess``, NaN where autograd cannot take it: on a truncated
    LogLogistic's objective it raises ``TypeError('first operand must be
    array')`` from inside its backward pass. ``is_local_minimum`` then
    takes the Hessian from central differences of the gradient."""

    def safe(u: npt.NDArray, *args: Any) -> Any:
        try:
            return hess(u, *args)
        except TypeError:
            size = np.size(u)
            return np.full((size, size), np.nan)

    return safe


def _usable(res: Any) -> bool:
    """A result with finite parameters and a finite objective."""
    return bool(np.all(np.isfinite(res.x)) and np.isfinite(res.fun))


class _RunsOff:
    """Whether an MPS search that stopped short of a verified optimum has
    parameters running off, along which the product of spacings has no
    finite maximum (#630): Newton's method cannot converge along their
    profiles, the profile is flat to the verification's tolerance, and it
    rises towards an infinite end of the parameter's range. The check
    maximum likelihood makes of its own searches (``mle._runaway``).

    Asked of a BFGS result that failed (``fallback_minimize``'s
    ``give_up``), it ends the search there rather than escalate. A BFGS
    search that diverged (a non-finite objective where it stopped) goes
    straight to the derivative-free rung from the start, whose result is
    then :attr:`result`: Newton-CG from the same cold start follows the
    same derivatives at the price of the Hessian, and on an offset
    ExpoWeibull on the #599 data, whose spacings run off with no limit
    family to compare with, it spent 32 s of a 34 s fit before ending
    "MPS FAILED" anyway.
    """

    def __init__(
        self,
        model: "Parametric",
        args: tuple,
        init: npt.NDArray,
        floor: Any,
    ) -> None:
        self.model = model
        self.args = args
        self.init = np.asarray(init, dtype=float)
        self.floor = floor
        self.found: tuple = ()
        self.result: Any = None

    def check(self, x: npt.NDArray) -> tuple:
        """The positions in the search vector of the parameters running
        off at ``x`` (empty for none)."""
        from .mle import _runaway, _space

        x = np.asarray(x, dtype=float)
        if not np.all(np.isfinite(x)):
            return ()
        natural, bounds, free = _space(self.model)[:3]
        size = np.maximum(np.abs(x), np.asarray(self.floor, dtype=float))

        def keep(j: int, slope: float) -> bool:
            if not abs(slope) * size[j] < OPTIMUM_GTOL:
                return False
            ahead = np.array(x, dtype=float)
            ahead[j] -= np.sign(slope) * size[j]
            with np.errstate(all="ignore"):
                now = float(natural(x)[free[j]])
                then = float(natural(ahead)[free[j]])
            low, high = bounds[free[j]]
            if then > now:
                return high is None or not np.isfinite(high)
            if then < now:
                return low is None or not np.isfinite(low)
            return False

        with np.errstate(all="ignore"), ignoring_warnings():
            try:
                found = _runaway(
                    mps_fun,
                    self.args,
                    x,
                    self.init,
                    floor=self.floor,
                    keep=keep,
                )
            except (ValueError, ArithmeticError, TypeError):
                # (TypeError: autograd's second derivative of some
                # truncated objectives, see ``_hessian_or_nan``)
                found = ()
        return tuple(found)

    def __call__(self, res: Any) -> bool:
        from scipy.optimize import minimize

        if _usable(res):
            self.found = self.check(res.x)
            if self.found:
                return True
            # Where BFGS lost precision short of the run-off, before the
            # profiles show it, the derivative-free rung is run from
            # there, as for a divergence, and the search ends if it shows
            # it. Which of the two BFGS does depends on how numpy rounds:
            # on the #599 offset ExpoWeibull it diverged with AVX-512
            # kernels and stopped at a finite point (offset -6e4, scaled
            # gradient 0.5) with AVX2 ones, and Newton-CG then took 19 of
            # 21 s before the same "no finite maximum". Where it does not
            # show one, the ladder goes on to Newton-CG as before.
            with np.errstate(all="ignore"), ignoring_warnings():
                nm = minimize(
                    mps_fun, res.x, method="Nelder-Mead", args=self.args
                )
            found = self.check(nm.x) if _usable(nm) else ()
            if found and nm.fun <= res.fun:
                nm.optimizer = "Nelder-Mead"
                self.result = nm
                self.found = found
                return True
            return False
        with np.errstate(all="ignore"), ignoring_warnings():
            nm = minimize(
                mps_fun, self.init, method="Nelder-Mead", args=self.args
            )
        nm.optimizer = "Nelder-Mead"
        self.result = nm
        self.found = self.check(nm.x) if _usable(nm) else ()
        return True

    def by_a_far_offset(self, res: Any, params: npt.NDArray) -> str:
        """What is wrong with the offset of the answer ``res``
        (``_far_offset``), though it passed for a peak: far out the product is
        all but level, and what was found to run off on the way there was then
        not said."""
        if not self.model.offset or not _usable(res):
            return ""
        found = far_offset(self.model, float(params[0]), float(res.fun))
        if found == FALLS:
            self.found = self.found or (0,)
        elif found:
            self.found = ()
        return found

    def warn(self, params: npt.NDArray) -> None:
        from .mle import _runaway_names

        names = _runaway_names(self.model, self.found)
        values = dict(
            zip(
                sorted(
                    self.model.param_map, key=self.model.param_map.__getitem__
                ),
                params,
            )
        )
        running = " and ".join(
            (f"{name} ({float(values[name]):.4g})" if name in values else name)
            for name in names
        )
        what = "runs" if len(names) == 1 else "run"
        warn_no_maximum(
            f"the {self.model.dist.name}'s product of spacings keeps "
            f"increasing as {running} {what} on, towards a limit of the "
            "family that none of its members reaches",
            "The reported parameters are where the search stopped and are "
            "meaningless",
            "fit by maximum likelihood (how='MLE'), or with a family that "
            "contains the limit",
        )


def _prove(
    model: "Parametric", args: tuple, res: Any
) -> "tuple[Any, float | None]":
    """``res`` with its answer proven to have the highest product of
    spacings of its family, and how far below the highest its log can be at
    most (``fitters.spacings_proof``); as it is, and ``None``, where there
    is no proof. An answer that is more than ``PROVEN_WITHIN`` short is
    taken the rest of the way by Newton's method first."""
    from .mle import held_values

    if not np.all(np.isfinite(res.x)):
        return res, None
    info = model.fitting_info
    with np.errstate(all="ignore"):
        proven = prove_best(
            model.dist,
            _rows_of(model),
            info["inv_trans"](info["const"](res.x)),
            bool(model.offset),
            held_values(model),
            info["spaced"].window,
        )
        if proven is None or not proven[0].holds:
            return res, None
        proof, params = proven
        if proof.moved:
            free = np.delete(np.arange(len(params)), info["fixed_idx"])
            at = np.asarray(info["transform"](params), dtype=float)[free]
            value = float(mps_fun(at, *args))
            if not value <= res.fun + 1e-12 * abs(res.fun):
                # (it is not of this measure)
                return res, None
            res.x, res.fun = at, value
    res.success = True
    return res, proof.short_by


def _rows_of(model: "Parametric") -> Spacings:
    """The made up rows whose likelihood is the fit's product of spacings,
    where the units were not seen through windows."""
    spaced = model.fitting_info["spaced"]
    return spacings_of(
        spaced.x, spaced.c, spaced.n, model.dist, bool(model.offset)
    )


def _no_best(model: "Parametric") -> "str | None":
    """The law that the product of spacings keeps rising towards, where it
    is proven from the data that no member has the highest
    (``spacings_proof.best_exists``)."""
    from .mle import held_values

    exists, law = best_exists(
        model.dist,
        _rows_of(model),
        bool(model.offset),
        held_values(model),
        model.fitting_info["spaced"].window,
    )
    return law if exists is False else None


#: The median age above which a search that did not settle is made again at a
#: scale of 1. It is for the Gompertz, which can stop short at large ages: of
#: 30 samples none at a median of about 1e-4 to 100, 4 at 1000 and 11 at 10000.
#: So whether there is a second search depends on the unit of the ages. An
#: ExpoWeibull can stop short at any scale, by some 1e-5 in the mean log
#: spacing, and warns; a second search there doubles its time for that
_SCALE_TO_SEARCH_AGAIN = 100.0


def _at_a_scale_of_1(model: "Parametric") -> "tuple[npt.NDArray, bool] | None":
    """The parameters of the same fit made to the ages divided by their
    median, and whether they are a verified peak there; ``None`` where the fit
    has more to it than ages, or where their median is 100 or less
    (:data:`_SCALE_TO_SEARCH_AGAIN`). The spacings are chances, the same in any
    unit, and the density at a tied failure is a constant times what it was:
    the best answer is the same law. But a Gompertz of ages in the ten
    thousands has a rate of 1e-5, and the search stopped short of the best
    there."""
    data = model.surv_data
    middle = float(np.median(np.abs(data.x[np.isfinite(data.x)])))
    if not (np.isfinite(middle) and middle > _SCALE_TO_SEARCH_AGAIN):
        return None
    if model.offset or len(model.fitting_info["fixed_idx"]):
        return None
    if not model.fitting_info["spaced"].seen_whole:
        return None
    from surpyval.utils.surpyval_data import SurpyvalData

    try:
        scaled = SurpyvalData(data.x / middle, data.c, data.n)
        with ignoring_warnings(), quiet_maximum_warnings():
            fit = model.dist._fit_from_surpyval_data(scaled, how="MPS")
            back = fit.rescale_time(1.0 / middle)
    except (ValueError, ArithmeticError, TypeError):
        return None
    peak = bool(fit.res.get("verified_peak", False))
    return np.asarray(back.params, dtype=float), peak


def _has_corners(model: "Parametric") -> bool:
    """Whether the offset can pass the earlier age of a range, or the age of a
    unit still running: the product has a corner there, which can be the best
    offset, and a search by slopes settles at none (``offset_spacings``). Not
    asked in a bootstrap's refits."""
    if estimates_only_active() or len(model.fitting_info["fixed_idx"]):
        return False
    rows = _rows_of(model)
    end = np.min(np.r_[rows.ages, rows.found])
    return bool(np.any(np.concatenate([rows.low, rows.right]) < end))


class _Over(NamedTuple):
    """What the ceiling over every offset (``offset_spacings``) says of a fit:
    its answer, or a better one, as a search's result; whether there is a best
    one; whether the offset can be said to run off, which it cannot where there
    is a best one or where the ceiling did not settle it (it is said as before
    where there is no such ceiling); and how far below the best the answer can
    be, where that is known."""

    res: Any
    there_is: "bool | None" = None
    runs: bool = True
    gap: "float | None" = None


def _offset_after_all(
    model: "Parametric", args: tuple, res: Any, params: npt.NDArray
) -> _Over:
    """What the ceiling over every offset says of an answer whose offset seems
    to fall without end, or can be at a corner. A search that meets the long
    ridge towards the limit law can stop on it though a best offset is there.
    """
    info = model.fitting_info
    if len(info["fixed_idx"]) or not info["spaced"].seen_whole:
        return _Over(res)
    rows = _rows_of(model)
    found = best_offset(model.dist, rows, params)
    if found is None:
        return _Over(res)
    if found.better is not None:
        at = np.asarray(info["transform"](found.better), dtype=float)
        value = float(mps_fun(at, *args)) if np.all(np.isfinite(at)) else None
        res.success = value is not None and value <= res.fun
        gap = None
        if res.success:
            res.x, res.fun = at, value
            again = best_offset(model.dist, rows, found.better)
            gap = None if again is None else again.short_by
        return _Over(res, True, False, gap)
    if found.exists:
        # (within 1e-6 of the best, or there is one and more is not known)
        res.success = found.short_by is not None
    return _Over(res, found.exists, found.exists is False, found.short_by)


#: How far out an offset, or a scale, is asked of again in windows though the
#: search ended at a peak, in ranges of the ages: the product is all but level
#: there
_FAR_IN_WINDOWS = 10.0


def _nearest_in_windows(
    model: "Parametric",
    args: tuple,
    res: Any,
    params: npt.NDArray,
    ended: bool,
    none: "str | None",
) -> "tuple[Any, str | None] | None":
    """The answer of a Weibull with an offset on units seen through windows,
    as a search's result, and the limit that the product rises towards, if
    any; ``None`` where the search's answer stands as it is, as where there is
    ``none``. Asked where the search ended at no peak, far out, or at a shape
    below 1, beside which a higher peak can be (``offset_spacings_windows``).
    Not in the fits that others make on their way."""
    from .mle import asked_by_a_user

    info, dist = model.fitting_info, model.dist
    spaced = info["spaced"]
    if none is not None or not model.offset or len(info["fixed_idx"]):
        return None
    if not _usable(res):
        return None
    if not asked_by_a_user() or estimates_only_active():
        return None
    if not is_taken(dist, spaced):
        return None
    ages = spaced.ages
    out = max(float(np.min(ages)) - params[0], params[1])
    if ended and params[2] >= 1 and out <= _FAR_IN_WINDOWS * np.ptp(ages):
        return None
    found = nearest_best(dist, spaced, np.asarray(params, dtype=float))
    if found.params is None:
        return None if found.towards is None else (res, found.towards)
    at = np.asarray(info["transform"](found.params), dtype=float)
    value = float(mps_fun(at, *args)) if np.all(np.isfinite(at)) else np.inf
    if not value < res.fun:
        return None
    new = OptimizeResult(res)
    new.x, new.fun, new.success = at, value, True
    return new, None


#: What a proof of an answer that has the highest product of spacings rests on
_CONCAVE = "the product of spacings is concave, with one highest point"
_EVERY_OFFSET = "by a ceiling over every offset"
_HIGHEST = (
    "the product of spacings is the likelihood of rows seen in the {}, "
    "and the fit was found to be its maximum"
)


def _without_a_search(model: "Parametric") -> "dict | None":
    """What a plain fit returns where the product of spacings has a direct
    solution (``fitters.direct_moments_and_spacings``), with how far below the
    highest its log can be; ``None`` for any other fit, and where the family's
    own product of spacings is not what the solution says: some function of
    the family was replaced."""
    info, dist = model.fitting_info, model.dist
    spaced = info["spaced"]
    if model.offset or not spaced.seen_whole or len(info["fixed_idx"]):
        return None
    x, c, n = spaced.x, spaced.c, spaced.n
    # (in a bootstrap's refits only the estimates are used)
    found = solve_spacings(dist, x, c, n, proven=not estimates_only_active())
    if found is None:
        return None
    total = spaced.total
    with np.errstate(all="ignore"):
        at = np.asarray(info["transform"](found.params), dtype=float)
        own = -total * float(spaced.objective(dist, found.params))
    if not np.all(np.isfinite(at)):
        return None
    size = max(abs(found.log_product), total)
    off = abs(own - found.log_product)
    # (its chances are differences, which can round to 0 between ages that all
    # but agree, and far out in a tail)
    if found.rounding > 0.1:
        same = same_chances(dist, found.params, spaced.ages)
    else:
        same = off <= 1e-8 * size + found.rounding
    if not same:
        return None
    res = OptimizeResult(
        x=at,
        success=True,
        status=0,
        fun=-found.log_product / total,
        message="The one highest product of spacings was found.",
        nit=found.evaluations - 1,
        nfev=found.evaluations,
        optimizer=DIRECT,
    )
    results = {
        **results_of(res, found.params, False),
        "maximum_gap": found.gap,
    }
    if found.gap is not None:
        proof = MaximumCheck.proven(found.gap, _CONCAVE)
        results["_proof"] = _by_theorem(model, proof, False)
    return results


def _best_uniform(model: "Parametric") -> "dict | _Highest | None":
    """What a plain fit of a Uniform returns on censored data and in windows,
    by the search over every Uniform (``best_uniform``): the product is level
    wherever both ends are beyond a window, and a search from there stays
    there. Where the product keeps rising towards a limit, that limit, for the
    search to be told of; ``None`` for any other fit, for failures alone in no
    window, which have a formula (``spacings_proof``), and where the family's
    own product is not that of the answer."""
    info, dist = model.fitting_info, model.dist
    spaced = info["spaced"]
    if family_of(dist) != "Uniform_" or len(info["fixed_idx"]):
        return None
    if spaced.seen_whole and np.all(spaced.c == 0):
        return None
    ends = np.reshape(spaced.x, (len(spaced.c), -1))
    if np.isinf(ends).all(axis=1).any():
        # (a unit that runs for ever, which no Uniform has)
        return None
    rows = spaced.rows
    with np.errstate(all="ignore"):
        found = best_uniform(rows)
    if found is None or not found.ended:
        return None
    if found.towards is not None:
        far = Windowed(found.params, found.log_product, towards=found.towards)
        return _Highest(far, None, lambda p: log_product(dist, rows, p))
    with np.errstate(all="ignore"):
        at = np.asarray(info["transform"](found.params), dtype=float)
        own = -spaced.total * float(spaced.objective(dist, found.params))
    size = max(abs(found.log_product), spaced.total)
    if not (
        np.all(np.isfinite(at)) and abs(own - found.log_product) <= 1e-6 * size
    ):
        return None
    if found.many and not (
        maximum_warnings_quiet() or estimates_only_active()
    ):
        a, b = found.params
        warnings.warn(
            "Many Uniforms have the same product of spacings on these data, "
            f"and it is the highest: the one from {a:.6g} to {b:.6g}, which "
            "is returned, is one of them. "
            + (
                "Give units that failed at more ages."
                if spaced.seen_whole
                else "The data do not tell where an end is that lies beyond "
                "the windows (tl, tr): use the fit inside them alone, or "
                "give units that were seen for longer."
            ),
            UserWarning,
            stacklevel=caller_stacklevel(),
        )
    res = OptimizeResult(
        x=at,
        success=True,
        status=0,
        fun=-found.log_product / spaced.total,
        message="The highest product of spacings was found.",
        optimizer="every peak",
    )
    return results_of(res, found.params, False)


class _Highest(NamedTuple):
    """What was ``found`` of the highest peak in a window, that peak as a
    search's result (``None`` where there is none), and the log of the product
    of spacings at any parameters, by the made up rows."""

    found: Windowed
    res: Any
    product: Callable[[npt.NDArray], float]

    def is_met_by(self, params: npt.NDArray) -> bool:
        """Whether there is a peak, and ``params`` are at it, near enough."""
        off = self.product(params) - self.found.log_product
        return self.res is not None and abs(off) <= 1e-6

    def is_better(self, params: npt.NDArray, verified: bool) -> bool:
        """Whether the peak is to be taken in the place of ``params``, where a
        search ended: it is above them by more than two searches for one peak
        differ, or the search ended there without its checks (``verified``).
        """
        if self.res is None:
            return False
        level = self.found.log_product
        above = self.product(params) < level - 1e-9 * max(1.0, abs(level))
        return above or (not verified and self.is_met_by(params))

    def others(self, params: npt.NDArray) -> tuple:
        """The other peaks, where ``params`` are at the highest."""
        return self.found.other_peaks if self.is_met_by(params) else ()

    def towards(self, params: npt.NDArray) -> "str | None":
        """The law that the product rises towards, where there is no highest
        point and ``params`` are not above that law."""
        level = self.found.log_product
        if self.product(params) > level + 1e-9 * max(1.0, abs(level)):
            return None
        return self.found.towards


def _highest_in_a_window(model: "Parametric") -> "_Highest | None":
    """The highest peak found of the product of spacings of a plain fit in a
    window (``fitters.spacings_in_a_window``); ``None`` for any other fit, and
    where it is not a peak of the family's own product of spacings. Not in the
    fits that others make on their way, a bootstrap's among them: they only
    search, as before."""
    from .mle import asked_by_a_user

    info, dist = model.fitting_info, model.dist
    spaced = info["spaced"]
    if model.offset or len(info["fixed_idx"]) or spaced.seen_whole:
        return None
    if not asked_by_a_user() or estimates_only_active():
        return None
    rows = spaced.rows
    found = solve_in_a_window(dist, rows)
    if found is None:
        return None

    def product(params: npt.NDArray) -> float:
        return log_product(dist, rows, params)

    if found.towards is not None:
        return _Highest(found, None, product)
    with np.errstate(all="ignore"):
        at = np.asarray(info["transform"](found.params), dtype=float)
    if not np.all(np.isfinite(at)):
        return None
    if not is_its_own(dist, spaced, found):
        return None
    res = OptimizeResult(
        x=at,
        success=True,
        status=0,
        fun=-found.log_product / spaced.total,
        message="The highest peak of the product of spacings was found.",
        optimizer="every peak",
    )
    return _Highest(found, res, product)


def _towards_no_hazard(
    model: "Parametric", params: npt.NDArray
) -> "str | None":
    """The law that an Exponential or a Rayleigh in windows tends to at an end
    of its hazard (``level_law``), where that spaces the data as well as
    ``params`` do, at which the search ended: it is as level there as at a
    peak, and ended in silence."""
    spaced = model.fitting_info["spaced"]
    if model.offset or spaced.seen_whole:
        return None
    law = level_law(model.dist, spaced.rows)
    if law is None:
        return None
    own = log_product(model.dist, spaced.rows, params)
    return law[0] if own <= law[1] + 1e-9 * max(1.0, abs(law[1])) else None


def _proven_in_a_window(
    model: "Parametric",
    highest: _Highest,
    gap: float,
    search: Callable[..., Any],
) -> dict:
    """What a fit returns whose answer is proven the highest peak, the best
    within ``gap``."""
    info, found, res = model.fitting_info, highest.found, highest.res
    params, total = found.params, info["spaced"].total
    # (shown to be within 1e-6 of the highest, it can still be short of it by
    # more than a search leaves)
    with ignoring_warnings():
        near = search(res.x)
    if _usable(near):
        there = info["inv_trans"](info["const"](near.x))
        value = highest.product(there)
        if value > found.log_product:
            params, res.x, res.fun = there, near.x, -value / total
    of = "window" if info["spaced"].shared else "units' windows"
    proof = MaximumCheck.proven(gap, _HIGHEST.format(of))
    proof = replace(
        proof, theorem=found.theorem, exists_theorem=found.exists_theorem
    )
    return {
        **results_of(res, params, False),
        "maximum_gap": gap,
        "_other_peaks": found.other_peaks,
        "_proof": proof,
    }


class _Found(NamedTuple):
    """What a search by spacings found out of its answer."""

    verified: bool
    #: Whether a parameter runs off, and what has seen it
    runs: bool
    toward_limit: "_TowardLimit | None"
    runs_off: "_RunsOff"
    #: The law that the product keeps rising towards, where that is proven
    none: "str | None"
    #: Why no offset is best, on ages that are too few
    few: "Verdict | None"
    #: The law that it rises towards in a window, or with no hazard
    towards: "str | None"
    #: The age at which all ranges meet
    gathers: "float | None"


def _warn_of_what_is_wrong(
    model: "Parametric", res: Any, params: npt.NDArray, found: _Found
) -> None:
    """Warn of the one thing that is wrong with the answer, if any is."""
    dist, offset = model.dist, model.offset
    toward_limit, runs_off = found.toward_limit, found.runs_off
    if found.none is not None:
        warn_no_maximum(
            f"on these data the {dist.name}'s product of spacings keeps "
            f"increasing towards {found.none}, which none of its members "
            "reaches",
            "The reported parameters are where the search stopped and are "
            "meaningless",
            (
                "give the units that failed at that age as found failed "
                "between two ages (xl and xr, c=2), or hold the offset, "
                "fixed={'gamma': value}"
                if offset
                else "provide more distinct failure times"
            ),
        )
    elif found.few is not None:
        _warn_of_few_ages(found.few)
    elif (
        not found.verified
        and found.runs
        and toward_limit is not None
        and toward_limit.reached(res)
    ):
        toward_limit.warn(params)
    elif not found.verified and found.runs and runs_off.found:
        runs_off.warn(params)
    elif found.towards is not None:
        # (whatever the search made of it: far out the product is all but
        # level, and passes for a peak)
        warn_no_maximum(
            f"the {dist.name}'s product of spacings keeps increasing towards "
            f"{found.towards}, which none of its members reaches",
            "The reported parameters are where the search stopped and are "
            "meaningless",
            (
                "fit surpyval.Gumbel instead"
                if found.towards.startswith("a Gumbel")
                else "the data do not tell the distribution from that law, "
                "seen through their window: it needs more failures, or a "
                "wider window"
            ),
        )
    elif found.gathers is not None:
        warn_no_maximum(
            "every unit failed in a range of ages that ends at "
            f"{found.gathers:g}, starts there or contains it, so the "
            f"{dist.name}'s product of spacings keeps increasing towards "
            "the law with all of its mass there, which none of its members "
            "reaches",
            "The reported parameters are where the search stopped and are "
            "meaningless",
            "a fit needs a unit whose age at failure is known, or ranges that "
            "do not all meet at one age",
        )
    elif (res.success is False) or (np.isnan(res.x).any()):
        from surpyval.utils.warnings import caller_stacklevel

        reason = str(res.get("message", "")).rstrip(".")
        warnings.warn(
            "MPS FAILED: the maximum product of spacings search found no "
            "optimum{}; the parameters returned are where it stopped. Try "
            "alternate estimation method (how='MLE').".format(
                f" ({reason})" if reason else ""
            ),
            UserWarning,
            stacklevel=caller_stacklevel(),
        )
    elif not found.verified:
        from surpyval.utils.warnings import caller_stacklevel

        warnings.warn(
            "The maximum product of spacings search did not reach a "
            "verified optimum of its objective (a point where the "
            "gradient is zero and the product of spacings curves down in "
            "every direction); the parameters returned are the best point "
            "it found: check the fit, or use another method (how='MLE').",
            UserWarning,
            stacklevel=caller_stacklevel(),
        )


def _before_a_search(model: "Parametric", args: tuple) -> Any:
    """The fit's results where every parameter is held, or a Uniform's ends
    are known by their formula; else the highest that the looks over the whole
    of the shapes found (``None`` where there is no such look)."""
    init = model.fitting_info["init"]
    if len(init) == 0:
        res = nothing_to_search(mps_fun, init, args)
        params = args[2](args[3](res.x))
        return results_of(res, params, model.offset)
    return _best_uniform(model) or _highest_in_a_window(model)


def mps(model: "Parametric") -> Any:
    """
    MPS: Maximum Product Spacing

    This is the method to get the largest (geometric) average distance
    between all points. This method works really well when all points are
    unique. Some complication comes in when using repeated data. This method
    is quite good for offset distributions.

    Where the measure is concave the answer is proven to be the best there
    is (``spacings_proof``). Otherwise it is checked as maximum likelihood
    checks its own: a point that is not verifiably an optimum warns, as "No
    finite maximum" where a parameter runs off (#630).
    """

    model.fitting_info["spaced"] = measured(
        model.dist, model.data, bool(model.offset)
    )
    _refuse_empty_windows(model)
    direct = _without_a_search(model)
    if direct is not None:
        return direct

    dist = model.dist
    const = model.fitting_info["const"]
    inv_trans = model.fitting_info["inv_trans"]
    init = model.fitting_info["init"]
    offset = model.offset

    jac = Gradient(mps_fun)
    hess = hessian(mps_fun)

    args = (dist, model.fitting_info["spaced"], inv_trans, const, offset)
    highest = _before_a_search(model, args)
    if isinstance(highest, dict):
        return highest
    if highest is not None and highest.found.gap is not None:
        return _proven_in_a_window(
            model,
            highest,
            highest.found.gap,
            lambda at: fallback_minimize(
                mps_fun, at, args, jac, hess, floor=search_floor(model)
            ),
        )

    init = _inside_the_windows(model, args, init)
    init = _finite_start(model, args, init)
    floor = search_floor(model)
    toward_limit = _TowardLimit(model, init) if offset else None
    runs_off = _RunsOff(model, args, init, floor)

    def give_up(res: Any) -> bool:
        if toward_limit is not None and toward_limit(res):
            return True
        return runs_off(res)

    # (far out the product does not change: autograd says so, and what is told
    # of the answer is told below)
    with ignoring_warnings(message="Output seems independent"):
        res = fallback_minimize(
            mps_fun,
            init,
            args,
            jac,
            hess,
            newton_tol=1e-15,
            floor=floor,
            give_up=give_up,
        )
    if runs_off.result is not None:
        res = runs_off.result
    res, gap = _prove(model, args, res)

    params = inv_trans(const(res.x))

    # An optimiser's success is not an optimum: BFGS reports success on a
    # flat objective, and an offset run far down ended there in silence
    # (#630). The answer is checked as maximum likelihood checks its own.
    def is_a_peak(res: Any) -> bool:
        return _usable(res) and is_local_minimum(
            mps_fun, jac, _hessian_or_nan(hess), res.x, args, floor=floor
        )

    verified = gap is not None or is_a_peak(res)
    towards, others = None, ()
    if highest is not None:
        if highest.is_better(params, verified):
            res, params = highest.res, highest.found.params
            verified = highest.found.passed or is_a_peak(res)
            runs_off.found = ()
        towards, others = highest.towards(params), highest.others(params)
    elif _usable(res):
        towards = _towards_no_hazard(model, params)
    none = _no_best(model) if gap is None else None
    if not (verified or runs_off.found or none) and _usable(res):
        runs_off.found = runs_off.check(res.x)
    # (a parameter that runs off here does so in any unit: a search that ends
    # in silence at another scale has only stopped before it was seen)
    settled = verified or none is not None or bool(runs_off.found)
    if not settled and _usable(res):
        again = _at_a_scale_of_1(model)
        if again is not None:
            at = np.asarray(
                model.fitting_info["transform"](again[0]), dtype=float
            )
            value = float(mps_fun(at, *args))
            if value < res.fun:
                # It takes the warning away only as a peak, verified at its
                # own scale, that no parameter runs off from here, and higher
                res.x, res.fun, params = at, value, again[0]
                runs_off.found = runs_off.check(at)
                res.success = verified = again[1] and not runs_off.found
    # (a search that a runaway offset ended, or that corners can have)
    over = _Over(res)
    if toward_limit is not None and none is None and _usable(res):
        ran = not verified and (toward_limit.reached(res) or runs_off.found)
        if ran or _has_corners(model):
            was = verified
            over = _offset_after_all(model, args, res, params)
            res = over.res
            params = inv_trans(const(res.x))
            verified = bool(over.there_is and res.success)
            if was and over.there_is is not False:
                # (a peak, which the ceiling did not settle)
                res.success = verified = True
    ended = verified and not runs_off.found
    near = _nearest_in_windows(model, args, res, params, ended, none)
    if near is not None:
        res, towards = near
        params = inv_trans(const(res.x))
        verified = towards is None and is_a_peak(res)
        toward_limit, runs_off.found = None, ()
    gathers = _gathers(model)
    settled = none is not None or gathers is not None
    few = None if settled else _too_few_for_an_offset(model)
    if few is not None:
        over = over._replace(there_is=None, gap=None)
    # (one that is not verified is warned of below in any case)
    passes = verified and gap is None and not over.there_is
    wrong = runs_off.by_a_far_offset(res, params) if passes else ""
    verified, runs = verified and not wrong, over.runs or wrong == FALLS
    _warn_of_what_is_wrong(
        model,
        res,
        params,
        _Found(
            verified, runs, toward_limit, runs_off, none, few, towards, gathers
        ),
    )

    # (what ``_at_a_scale_of_1`` asks of the search that it makes)
    res.verified_peak = bool(verified)
    results = results_of(res, params, offset)
    if verified and over.gap is not None:
        gap = over.gap
    if gap is not None:
        # (the fit says so itself, as one that needs no search does)
        results["maximum_gap"] = gap
    proof = _what_is_proven(gap, none, over)
    if proof is not None:
        by_ceiling = over.there_is is False
        results["_proof"] = _by_theorem(model, proof, by_ceiling)
    if few is not None and few.exists is False:
        from ..._other_theorems import of_few_ages

        results["_proof"] = replace(
            MaximumCheck.none(few.reason), theorem=of_few_ages(dist)
        )
    if towards is not None or gathers is not None:
        results["maximum"] = "no finite maximum"
    results["_other_peaks"] = others
    return results


def _refuse_empty_windows(model: "Parametric") -> None:
    """Refuse units whose every spacing is the whole of their window, as that
    of one failure at the very end of its: its chance is 1 under every law."""
    spaced = model.fitting_info["spaced"]
    if spaced.seen_whole:
        return
    rows = spaced.rows
    x, c, n, t = rows.to_xcnt()
    if np.all(says_nothing(x, c, t, model.dist, bool(model.offset))):
        raise NoFiniteMaximumError(
            "These data say nothing about the parameters: the spacing of "
            "each unit is as wide as its window (tl, tr), as that of one "
            "failure at the very end of it is, so its chance is 1 under "
            f"every {model.dist.name}. Give a window that ends after the "
            "last failure, or failures at more ages"
        )


def _too_few_for_an_offset(model: "Parametric") -> "Verdict | None":
    """What is known of the best offset where there are too few different ages
    for one (``offset_spacings.too_few_ages``)."""
    if not model.offset or len(model.fitting_info["fixed_idx"]):
        return None
    if not model.fitting_info["spaced"].seen_whole:
        return None
    return too_few_ages(model.dist, _rows_of(model))


def _warn_of_few_ages(few: Verdict) -> None:
    advice = FEW_AGES[0].lower() + FEW_AGES[1:]
    if few.exists is False:
        warn_no_maximum(
            few.reason,
            "The reported parameters are where the search stopped and are "
            "meaningless",
            advice,
        )
        return
    from surpyval.utils.warnings import caller_stacklevel

    warnings.warn(
        f"The data do not settle an offset: {few.reason}. The parameters "
        f"returned are where the search stopped; {advice}.",
        UserWarning,
        stacklevel=caller_stacklevel(),
    )


def _gathers(model: "Parametric") -> "float | None":
    """The age that every row's range of ages reaches or contains, where no
    unit's age at failure is known and the offset is free: the product is the
    likelihood of the rows, and it rises for ever as the law gathers there, as
    the fit by maximum likelihood says (``_abutting_limit``). (Without an
    offset such data are refused before the fit.)"""
    dist, spaced = model.dist, model.fitting_info["spaced"]
    if not model.offset or len(model.fitting_info["fixed_idx"]):
        return None
    if not (spaced.seen_whole and is_own(dist)) or np.any(spaced.c == 0):
        return None
    found = dist._abutting_limit(model.surv_data, True)
    return None if found is None else float(found[0])


def _what_is_proven(
    gap: "float | None", none: "str | None", over: _Over
) -> "MaximumCheck | None":
    """That the answer is within ``gap`` of the best, or that there is no best
    one: it keeps rising towards the law ``none``, or by the ceiling over
    every offset."""
    if gap is not None:
        why = _CONCAVE if over.gap is None else _EVERY_OFFSET
        return MaximumCheck.proven(gap, why)
    if none is not None:
        return MaximumCheck.none(f"it keeps rising towards {none}")
    if over.there_is is False:
        return MaximumCheck.none(
            "by a ceiling over every offset: no member is above the law that "
            "the family tends to as the offset falls without bound"
        )
    return None


def _by_theorem(
    model: "Parametric", proof: MaximumCheck, by_ceiling: bool
) -> MaximumCheck:
    """``proof`` with the written theorems that it rests on."""
    from ..._other_theorems import named, of_spacings
    from .mle import held_values

    rows, window = _rows_of(model), model.fitting_info["spaced"].window
    held = bool(held_values(model))
    exists, fit = of_spacings(
        model.dist, rows, bool(model.offset), held, window
    )
    if proof.status == "proven":
        return replace(proof, theorem=fit, exists_theorem=exists)
    if by_ceiling and exists == named(12):
        exists = named(14, 15)
    return replace(proof, theorem=exists)
