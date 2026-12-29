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
from surpyval.utils.maximum_check import MaximumCheck
from surpyval.utils.no_maximum import (
    estimates_only_active,
    quiet_maximum_warnings,
    warn_no_maximum,
)
from surpyval.utils.warnings import ignoring_warnings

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
from .direct_moments_and_spacings import same_chances, solve_spacings
from .direct_shape import DIRECT
from .offset_spacings import best_offset
from .spacings_in_a_window import (
    Windowed,
    is_its_own,
    log_product,
    made_up_rows,
    solve_in_a_window,
)
from .spacings_proof import (
    Spacings,
    best_exists,
    prove_best,
    spacings_of,
    windowed,
)


def _shifted_window(dist: Any, tl: Any, tr: Any, gamma: Any) -> tuple:
    """The truncation window ``(tl, tr)`` of an offset fit, on the scale
    of ``x - gamma``.

    The truncation bounds live on the same (observed) timescale as x, so
    they must be shifted with it; leaving them unshifted evaluated F(tl)
    on the unshifted distribution and made the objective infinite at the
    true parameters (#268). Infinite bounds are unaffected by the shift.
    A shifted left bound at or below the base distribution's support
    carries F = 0 exactly -- evaluate it as -inf rather than feeding a
    negative time to the base CDF (NaN for e.g. Weibull, which fails the
    whole fit)."""
    s0 = dist.support[0]
    tl = tl - gamma
    tr = tr - gamma
    if np.isfinite(tl) and tl <= s0:
        tl = -np.inf
    if np.isfinite(tr) and tr <= s0:
        # The whole window sits below the support: F(tr) = 0 makes the
        # spacings denominator collapse, which neg_mean_D reports as an
        # infinite objective.
        tr = s0
    return tl, tr


def offset_start(
    dist: Any, data: Any, tl: float, tr: float, init: npt.NDArray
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
    x, c, n = data.x, data.c, data.n
    with np.errstate(all="ignore"):
        window = _shifted_window(dist, tl, tr, gamma)
        if np.isfinite(dist.neg_mean_D(x - gamma, c, n, *window, *params)):
            return init
        from surpyval.utils.surpyval_data import SurpyvalData

        shifted = SurpyvalData(x - gamma, c, n, group_and_sort=False)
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
        x, c, n = model.data["x"], model.data["c"], model.data["n"]
        failed = c == 0
        # The middle of each failure's step, among all of the units
        share = (np.cumsum(n[failed]) - 0.5 * n[failed]) / np.sum(n)
        rows = laws_over(
            model, x[failed], share, inv_trans(info["const"](init))
        )
        if not len(rows):
            rows = _likelihood_fit(model)
        starts = [transform(row)[free] for row in rows]
        values = np.array([mps_fun(start, *args) for start in starts])
    values = np.where(np.isfinite(values), values, np.inf)
    if not np.any(np.isfinite(values)):
        return init
    return starts[int(np.argmin(values))]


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
    x: npt.NDArray,
    inv_trans: Callable[..., Any],
    const: Callable[..., Any],
    c: npt.NDArray | None,
    n: npt.NDArray,
    tl: npt.NDArray | None,
    tr: npt.NDArray | None,
    offset: bool,
) -> Any:
    if offset:
        gamma = inv_trans(const(params))[0]
        x_new = x - gamma
        tl, tr = _shifted_window(dist, tl, tr, gamma)
        params = inv_trans(const(params))[1:]
    else:
        params = inv_trans(const(params))
        x_new = x.copy()
        # The same for an unshifted fit. With no truncation the left
        # bound arrives here as the support's edge -- ``fit`` clamps
        # -inf onto it -- and F there is 0 whatever the parameters, but
        # evaluating the CDF *at* the edge taped a nan derivative for
        # every distribution with a singular derivative there (the
        # LogNormal's log(0), the ExpoWeibull's t**mu at mu < 1). The
        # objective was right, the gradient was nan, and BFGS handed
        # over to Nelder-Mead, whose absolute tolerances are neither
        # tight nor scale free: a censored ExpoWeibull MPS fit came back
        # 1% short of its optimum.
        s0, s1 = dist.support
        if np.isfinite(tl) and tl <= s0:
            tl = -np.inf
        if np.isfinite(tr) and tr >= s1:
            tr = np.inf
    D = dist.neg_mean_D(x_new, c, n, tl, tr, *params)
    return D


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
    info, data = model.fitting_info, model.data
    x, c, n = data["x"], data["c"], data["n"]
    with np.errstate(all="ignore"):
        proven = prove_best(
            model.dist,
            spacings_of(x, c, n, model.dist, model.offset),
            info["inv_trans"](info["const"](res.x)),
            bool(model.offset),
            held_values(model),
            (model.tl, model.tr),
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
    """The made up rows whose likelihood is the fit's product of spacings."""
    data = model.data
    return spacings_of(
        data["x"], data["c"], data["n"], model.dist, bool(model.offset)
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
        (model.tl, model.tr),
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
    if windowed(model.dist, model.tl, model.tr, False):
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


def _offset_after_all(
    model: "Parametric", args: tuple, res: Any, params: npt.NDArray
) -> "tuple[Any, bool | None, bool]":
    """What a fit whose offset seems to fall without end has: ``res``, or a
    better answer, and whether there is a best one, by the ceiling over every
    offset (``offset_spacings``); and whether it can be said to run off: not
    where there is a best one, or where the ceiling did not settle it. (Said as
    before where there is no such ceiling.) A search that meets the long ridge
    towards the limit law can stop on it though a best offset is there."""
    info = model.fitting_info
    if len(info["fixed_idx"]) or np.any(np.isfinite([model.tl, model.tr])):
        return res, None, True
    rows = _rows_of(model)
    found = best_offset(model.dist, rows, params)
    if found is None:
        return res, None, True
    if found.better is not None:
        at = np.asarray(info["transform"](found.better), dtype=float)
        value = float(mps_fun(at, *args)) if np.all(np.isfinite(at)) else None
        res.success = value is not None and value <= res.fun
        if res.success:
            res.x, res.fun = at, value
        return res, True, False
    if found.exists:
        # (within 1e-6 of the best, or there is one and more is not known)
        res.success = found.short_by is not None
    return res, found.exists, found.exists is False


#: What a proof of an answer that has the highest product of spacings rests on
_CONCAVE = "the product of spacings is concave, with one highest point"
_HIGHEST = (
    "the product of spacings is the likelihood of rows seen in the window, "
    "and the fit was found to be its maximum"
)


def _without_a_search(model: "Parametric") -> "dict | None":
    """What a plain fit returns where the product of spacings has a direct
    solution (``fitters.direct_moments_and_spacings``), with how far below the
    highest its log can be; ``None`` for any other fit, and where the family's
    own product of spacings is not what the solution says: some function of
    the family was replaced."""
    info, dist = model.fitting_info, model.dist
    s0, s1 = dist.support
    window = model.tl > s0 or model.tr < s1
    if model.offset or window or len(info["fixed_idx"]):
        return None
    x, c, n = model.data["x"], model.data["c"], model.data["n"]
    # (in a bootstrap's refits only the estimates are used)
    found = solve_spacings(dist, x, c, n, proven=not estimates_only_active())
    if found is None:
        return None
    total = float(np.sum(n))
    with np.errstate(all="ignore"):
        at = np.asarray(info["transform"](found.params), dtype=float)
        own = -total * float(
            dist.neg_mean_D(x, c, n, -np.inf, np.inf, *found.params)
        )
    if not np.all(np.isfinite(at)):
        return None
    size = max(abs(found.log_product), total)
    off = abs(own - found.log_product)
    # (its chances are differences, which can round to 0 between ages that all
    # but agree, and far out in a tail)
    if found.rounding > 0.1:
        same = same_chances(dist, found.params, x)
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
    s0, s1 = dist.support
    window = (
        model.tl if model.tl > s0 else -np.inf,
        model.tr if model.tr < s1 else np.inf,
    )
    x, c, n = model.data["x"], model.data["c"], model.data["n"]
    plain = not (model.offset or len(info["fixed_idx"]))
    if not (plain and np.any(np.isfinite(window)) and np.any(c == 0)):
        return None
    if not asked_by_a_user() or estimates_only_active():
        return None
    if np.any(x[c == 0] >= window[1]):
        # (the last spacing is 0 for every law)
        return None
    rows = made_up_rows(x, c, n, window)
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
    if not is_its_own(dist, x, c, n, window, found):
        return None
    res = OptimizeResult(
        x=at,
        success=True,
        status=0,
        fun=-found.log_product / float(np.sum(n)),
        message="The highest peak of the product of spacings was found.",
        optimizer="every peak",
    )
    return _Highest(found, res, product)


def _proven_in_a_window(
    model: "Parametric",
    highest: _Highest,
    gap: float,
    search: Callable[..., Any],
) -> dict:
    """What a fit returns whose answer is proven the highest peak, the best
    within ``gap``."""
    info, found, res = model.fitting_info, highest.found, highest.res
    params, total = found.params, float(np.sum(model.data["n"]))
    # (shown to be within 1e-6 of the highest, it can still be short of it by
    # more than a search leaves)
    with ignoring_warnings():
        near = search(res.x)
    if _usable(near):
        there = info["inv_trans"](info["const"](near.x))
        value = highest.product(there)
        if value > found.log_product:
            params, res.x, res.fun = there, near.x, -value / total
    proof = MaximumCheck.proven(gap, _HIGHEST)
    proof = replace(
        proof, theorem=found.theorem, exists_theorem=found.exists_theorem
    )
    return {
        **results_of(res, params, False),
        "maximum_gap": gap,
        "_other_peaks": found.other_peaks,
        "_proof": proof,
    }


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

    direct = _without_a_search(model)
    if direct is not None:
        return direct

    dist = model.dist
    x, c, n = model.data["x"], model.data["c"], model.data["n"]
    const = model.fitting_info["const"]
    inv_trans = model.fitting_info["inv_trans"]
    init = model.fitting_info["init"]
    offset = model.offset
    tl = model.tl
    tr = model.tr

    jac = Gradient(mps_fun)
    hess = hessian(mps_fun)

    args = (dist, x, inv_trans, const, c, n, tl, tr, offset)
    if len(init) == 0:
        # Every parameter is fixed
        res = nothing_to_search(mps_fun, init, args)
        return results_of(res, inv_trans(const(res.x)), offset)
    highest = _highest_in_a_window(model)
    if highest is not None and highest.found.gap is not None:
        return _proven_in_a_window(
            model,
            highest,
            highest.found.gap,
            lambda at: fallback_minimize(
                mps_fun, at, args, jac, hess, floor=search_floor(model)
            ),
        )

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
    none = _no_best(model) if gap is None and not offset else None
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
    # (a search that a runaway offset ended)
    there_is, runs = None, True
    if not verified and toward_limit is not None and _usable(res):
        if toward_limit.reached(res) or runs_off.found:
            res, there_is, runs = _offset_after_all(model, args, res, params)
            params = inv_trans(const(res.x))
            verified = bool(there_is and res.success)
    # (one that is not verified is warned of below in any case)
    passes = verified and gap is None and not there_is
    wrong = runs_off.by_a_far_offset(res, params) if passes else ""
    verified, runs = verified and not wrong, runs or wrong == FALLS
    if none is not None:
        warn_no_maximum(
            f"on these data the {dist.name}'s product of spacings keeps "
            f"increasing towards {none}, which none of its members reaches",
            "The reported parameters are where the search stopped and are "
            "meaningless",
            "provide more distinct failure times",
        )
    elif (
        not verified
        and runs
        and toward_limit is not None
        and toward_limit.reached(res)
    ):
        toward_limit.warn(params)
    elif not verified and runs and runs_off.found:
        runs_off.warn(params)
    elif towards is not None:
        # (whatever the search made of it: far out the product is all but
        # level, and passes for a peak)
        warn_no_maximum(
            f"the {dist.name}'s product of spacings keeps increasing towards "
            f"{towards}, which none of its members reaches",
            "The reported parameters are where the search stopped and are "
            "meaningless",
            "the data do not tell the distribution from that law, seen "
            "through their window: it needs more failures, or a wider window",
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
    elif not verified:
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

    # (what ``_at_a_scale_of_1`` asks of the search that it makes)
    res.verified_peak = bool(verified)
    results = results_of(res, params, offset)
    if gap is not None:
        # (the fit says so itself, as one that needs no search does)
        results["maximum_gap"] = gap
    proof = _what_is_proven(gap, none, there_is)
    if proof is not None:
        results["_proof"] = _by_theorem(model, proof, there_is is False)
    if towards is not None:
        results["maximum"] = "no finite maximum"
    results["_other_peaks"] = others
    return results


def _what_is_proven(
    gap: "float | None", none: "str | None", there_is: "bool | None"
) -> "MaximumCheck | None":
    """That the answer is within ``gap`` of the best, or that there is no best
    one: it keeps rising towards the law ``none``, or by the ceiling over
    every offset."""
    if gap is not None:
        return MaximumCheck.proven(gap, _CONCAVE)
    if none is not None:
        return MaximumCheck.none(f"it keeps rising towards {none}")
    if there_is is False:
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

    rows = _rows_of(model)
    window = (model.tl, model.tr)
    held = bool(held_values(model))
    exists, fit = of_spacings(
        model.dist, rows, bool(model.offset), held, window
    )
    if proof.status == "proven":
        return replace(proof, theorem=fit, exists_theorem=exists)
    if by_ceiling and exists == named(12):
        exists = named(14, 15)
    return replace(proof, theorem=exists)
