import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from copy import copy
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from surpyval.utils.warnings import caller_stacklevel, ignoring_warnings

if TYPE_CHECKING:
    from ..parametric import Parametric

import numpy.typing as npt
from scipy.optimize import minimize, minimize_scalar

import surpyval.utils.boxed_numpy as np
from surpyval.univariate.nonparametric.plotting_positions import (
    plotting_positions,
)
from surpyval.univariate.parametric.fitters import offset_step
from surpyval.univariate.parametric.fitters.plot_proof import straightest
from surpyval.utils.maximum_check import MaximumCheck
from surpyval.utils.no_maximum import (
    NoFiniteMaximumError,
    maximum_warnings_quiet,
)
from surpyval.utils.rows_as_read import rows_as_read
from surpyval.utils.silent_rows import rows_that_tell
from surpyval.utils.validation import check_option

#: Set while another fit reads its starting point off a probability plot.
_STARTING_POINT: ContextVar[bool] = ContextVar(
    "surpyval_mpp_starting_point", default=False
)


@contextmanager
def starting_point() -> Iterator[None]:
    """While another method's fit takes its starting point from a
    probability plot (``_parameter_initialiser``): a plot of too few
    points to fix the line then gives the fallback of :func:`_rr_fit`, a
    usable place to start from, where the user's own ``how="MPP"`` fit is
    refused (:func:`_refuse_too_few_points`).

    Examples
    --------
    >>> from surpyval import Weibull
    >>> from surpyval.univariate.parametric.fitters.mpp import starting_point
    >>> with starting_point():
    ...     start = Weibull.fit(
    ...         [10, 10, 10], how="MPP", heuristic="Nelson-Aalen"
    ...     )
    >>> start.params
    array([10.,  1.])
    """
    token = _STARTING_POINT.set(True)
    try:
        yield
    finally:
        _STARTING_POINT.reset(token)


def _refuse_too_few_points(
    dist: Any,
    plotted: npt.ArrayLike,
    offset: bool = False,
    failures: int = 0,
    heuristic: str | None = None,
) -> None:
    """Refuse a probability plot with fewer distinct times ``plotted``
    than the parameters it is to give (the offset is one). A line through
    one point has any slope, and with an offset to choose as well a
    two-parameter family's plot is exactly straight for every offset
    below two points, so the parameters would be made up: a single
    failure time gave a Weibull a shape of 1 without a word. ``failures``
    is the number of distinct failure times, some of which ``heuristic``
    may have put at a probability of 0 or 1, which the plot cannot show."""
    if _STARTING_POINT.get():
        return
    times = np.unique(np.asarray(plotted, dtype=float))
    needed = dist.k + int(bool(offset))
    if times.size >= needed:
        return
    names = [*dist.parameter_names, *(["gamma"] if offset else [])]
    where = ", ".join(f"{t:g}" for t in times)
    message = (
        f"A probability plot cannot fit {dist.name}'s {needed} parameters "
        f"({', '.join(map(str, names))}): it needs failures at {needed} or "
        f"more distinct times, and has {times.size or 'none'}"
        + (f" (at {where})" if times.size else "")
        + ", through which many lines pass equally well. "
    )
    if failures >= needed:
        message += (
            f"The data have {failures} distinct failure times, but "
            f"heuristic={heuristic!r} puts the others at a probability of "
            "0 or 1, which the plot cannot show: use another, such as the "
            "default 'Fleming-Harrington'."
        )
    else:
        message += "Provide failures at more distinct times, " + (
            "fit without the offset, " if offset else ""
        )
        message += "or hold a parameter with how='MLE' and `fixed=`."
    raise NoFiniteMaximumError(message)


def _rr_fit(a: npt.NDArray, b: npt.NDArray) -> Any:
    """
    Least-squares line of ``b`` on ``a``, guarding the degenerate case.

    A probability plot needs at least two distinct abscissae to have a
    slope. The user's own fit is refused with fewer
    (:func:`_refuse_too_few_points`); what follows is for the plots that
    other fits start from (:func:`starting_point`).

    With fewer -- a single observation, or a sample whose values
    are all tied -- ``polyfit`` is rank deficient and returns a nan
    slope. That nan is not caught anywhere: it becomes the seed for the
    maximum likelihood fit, which then starts at nan, produces a nan
    hessian, and finally dies inside numdifftools with an ``IndexError``
    from an empty list of finite difference steps. The cause is four
    steps removed from the symptom.

    The fallback is a unit slope through the centroid. A *zero* slope
    would be the more literal reading of "no information", but every
    ``unpack_rr`` divides by the slope to recover a scale -- Weibull
    takes ``alpha = exp(-intercept / slope)`` -- so zero merely moves the
    nan one step later. Unit slope keeps each distribution's own
    ``unpack_rr`` in charge of turning the line into correctly typed
    parameters, and lands on a usable seed: three tied observations at 10
    give ``alpha = 11.2, beta = 1`` rather than ``nan``.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    finite = np.isfinite(a) & np.isfinite(b)
    if finite.sum() >= 2 and np.unique(a[finite]).size >= 2:
        params = np.polyfit(a[finite], b[finite], 1)
        if np.isfinite(params).all():
            return params
    if finite.any():
        intercept = float(np.mean(b[finite]) - np.mean(a[finite]))
    else:
        intercept = 0.0
    return np.array([1.0, intercept])


def _offset_cap(x: npt.NDArray, c: npt.NDArray, t: Any = None) -> float:
    """The value an MPP offset must stay below.

    Every row whose failure has been seen -- exact, left censored, or an
    interval -- must lie above the offset, or the fitted model gives it no
    probability (a density or window probability of zero, an infinite
    negative log-likelihood). A right-censored row may sit below it, unless
    it is known to fail by its right truncation.
    """
    _, upper, c = rows_as_read(x, c, t)
    seen = upper[(c != 1) & np.isfinite(upper)]
    return float(np.min(seen)) if seen.size else np.inf


def mpp_from_ecfd(
    dist: Any, x: npt.ArrayLike, F: npt.ArrayLike
) -> dict[str, Any]:
    x_pp = np.asarray(copy(x))
    y_pp = np.asarray(copy(F))

    mask = (y_pp != 0) & (y_pp != 1)
    y_pp = y_pp[mask]
    x_pp = x_pp[mask]

    with np.errstate(all="ignore"):
        y_pp = dist.mpp_y_transform(y_pp)
        x_ = x_pp
        x_pp = dist.mpp_x_transform(x_)
        _refuse_too_few_points(dist, x_[np.isfinite(x_pp)])
        params = _rr_fit(x_pp, y_pp)

    params = np.array(dist.unpack_rr(params, "y"))

    results = {}
    results["params"] = params
    return results


#: What is known of a line by least squares through points at two ages or more
_EXACT = replace(
    MaximumCheck.proven(0.0, "a line by least squares is exact"),
    theorem="proofs/other_measures: Theorem 1",
)
_WITH_OFFSET = "proofs/other_measures: Theorem 2"
_AT_THE_FIT = "proofs/other_measures: Theorem 3"


def _best_offset(
    dist: Any, x: npt.NDArray, y: npt.NDArray, gamma: float, cap: float
) -> "tuple[float, MaximumCheck | None]":
    """The offset with the straightest plot, and what is proven of it:
    ``gamma``, or the better one that a look over every offset meets
    (``plot_proof``). Where no plot is as straight as that of the ages
    themselves there is none, which is said."""
    found = straightest(dist, x, y, gamma, cap)
    if found is not None and found.exists and found.better is not None:
        gamma = found.better
        found = straightest(dist, x, y, gamma, cap)
    if found is None or found.exists is None:
        return gamma, None
    if found.exists is False:
        _warn_no_best_offset(dist, gamma)
        none = MaximumCheck.none(found.reason)
        return gamma, replace(none, theorem=_AT_THE_FIT)
    if found.short_by is None or found.better is not None:
        # (a second look that still meets a better one settles nothing)
        said = MaximumCheck.exists(found.reason)
        return gamma, replace(said, theorem=_WITH_OFFSET)
    why = (
        "no offset gives a plot whose correlation is higher than the fit's by "
        "more than the gap, by a ceiling on it over every offset"
    )
    return gamma, replace(
        MaximumCheck.proven(found.short_by, why),
        theorem=_AT_THE_FIT,
        exists_theorem=_WITH_OFFSET,
    )


def _warn_no_best_offset(dist: Any, gamma: float) -> None:
    if _STARTING_POINT.get() or maximum_warnings_quiet():
        return
    limit = dist._offset_limit_family()
    advice = getattr(
        limit, "offset_advice", f"fit surpyval.{limit.name} instead"
    )
    warnings.warn(
        f"No best probability plot was found: the {dist.name}'s plot is "
        f"never as straight as that of a {limit.name}, which it only comes "
        "nearer to as gamma falls further below the data. The reported gamma "
        f"({gamma:.4g}) and the other parameters are where the search "
        f"stopped; {advice}, or fit without the offset.",
        UserWarning,
        stacklevel=caller_stacklevel(),
    )


def _ranked(model: "Parametric") -> tuple:
    """The rows ``(x, c, n, t)`` of a fit's probability plot. Each unit counts
    in the ranks, so one that says nothing is left out."""
    data = model.data
    return rows_that_tell(
        model.dist,
        (data["x"], data["c"], data["n"], data["t"]),
        model.offset,
        model.zi,
    )


def _positions(model: "Parametric") -> tuple:
    """The ages, units at risk, failures and chances of the plot."""
    x, c, n, t = _ranked(model)
    return plotting_positions(
        x=x,
        c=c,
        n=n,
        t=t,
        heuristic=model.fitting_info["heuristic"],
        turnbull_estimator=model.fitting_info["turnbull_estimator"],
    )


def plotted_points(
    model: "Parametric",
) -> "tuple[npt.NDArray, npt.NDArray, npt.NDArray]":
    """The ages of the failures of a fit's probability plot, and of those
    that the paper can show (at a chance other than 0 and 1) the ages and the
    chances on the family's scale."""
    info = model.fitting_info
    x_, _, d, F = _positions(model)
    keep = np.isfinite(x_)
    if not info["on_d_is_0"]:
        keep = keep & (d > 0)
    x_, F = x_[keep], F[keep]
    mask = (F != 0) & (F != 1)
    return x_, x_[mask], model.dist.mpp_y_transform(F[mask])


def _refuse_a_level_plot(model: "Parametric") -> None:
    """Refuse a plot with ``on_d_is_0`` whose failures are at one age, for a
    family with two numbers to find. The ages of the units still running are
    plotted too, all at the chance of failure of the one failure. The line
    through them is level, which is no member (a Normal came back with a sigma
    of -5e15), or, for ``rr="x"``, any line is as good."""
    info = model.fitting_info
    if not info["on_d_is_0"] or model.dist.k + int(bool(model.offset)) < 2:
        return
    x, _, d, F = _positions(model)
    failed = np.isfinite(x) & (d > 0)
    shown = np.unique(x[failed & (F > 0) & (F < 1)])
    if shown.size < 2:
        _refuse_too_few_points(
            model.dist,
            shown,
            bool(model.offset),
            np.unique(x[failed]).size,
            info["heuristic"],
        )


def _refuse_an_unsettled_curve(model: "Parametric") -> None:
    """Refuse a plot through Turnbull's estimate (``heuristic="Turnbull"``) of
    data that settle no such curve: there is none that is the best, or many
    are, and the line would be drawn through the one at which a search
    stopped. (Asked of the curve that maximises the likelihood, which the
    ``turnbull_estimator`` starts from.)"""
    from surpyval.univariate.nonparametric.turnbull import curve_fault

    info = model.fitting_info
    asked = info.get("heuristic_asked", info["heuristic"])
    if asked != "Turnbull" or _STARTING_POINT.get():
        return
    fault = curve_fault(*_ranked(model))
    if fault is None:
        return
    exists, why = fault
    what = "no best curve" if not exists else "many best curves"
    raise (ValueError if exists else NoFiniteMaximumError)(
        "Probability plotting with heuristic='Turnbull' draws its line "
        f"through Turnbull's estimate, and there "
        f"{'are' if exists else 'is'} {what} for these data: {why}. Use "
        "how='MLE', which needs no such curve"
        + (
            ", or solve=True, which gives the range of the line's parameters "
            "over all of them."
            if exists
            else "."
        )
    )


def _over_all_curves(model: "Parametric") -> "dict[str, Any] | None":
    """What ``solve=True`` ends with where the data settle no curve for
    ``heuristic="Turnbull"``, many being the best; ``None`` where the plot is
    to be drawn as without it."""
    info = model.fitting_info
    asked = info.get("heuristic_asked", info["heuristic"])
    if not getattr(model, "_solve", False) or asked != "Turnbull":
        return None
    if model.offset or _STARTING_POINT.get():
        return None
    from surpyval.univariate.parametric.fitters.line_range import best_lines

    try:
        found = best_lines(model, _ranked(model))
    except NoFiniteMaximumError:
        # (there is no best curve, which the plot says)
        return None
    if found is not None and "_few" in found:
        _refuse_too_few_points(model.dist, found["_few"])
    return found


def mpp(model: "Parametric") -> dict[str, Any]:
    """
    MPP: Method of Probability Plotting

    This is the classic probability plotting paper method. This method
    creates the plotting points, transforms it to Weibull scale and then fits
    the line of best fit.
    """
    dist = model.dist
    x, c, n, t = _ranked(model)

    heuristic = model.fitting_info["heuristic"]
    on_d_is_0 = model.fitting_info["on_d_is_0"]
    offset = model.offset
    rr = model.fitting_info["rr"]

    check_option("rr", rr, ("x", "y"))
    over_all = _over_all_curves(model)
    if over_all is not None:
        return over_all
    _refuse_an_unsettled_curve(model)
    _refuse_a_level_plot(model)

    if hasattr(dist, "mpp"):
        if offset:
            x_, _, d, _ = plotting_positions(
                x=x, c=c, n=n, t=t, heuristic=heuristic
            )
            seen = x_[np.isfinite(x_) & (on_d_is_0 | (d > 0))]
            _refuse_too_few_points(dist, seen, offset)
        results = dist.mpp(
            x,
            c,
            n,
            t=t,
            heuristic=heuristic,
            rr=rr,
            on_d_is_0=on_d_is_0,
            offset=offset,
        )
        results["params"] = np.atleast_1d(results["params"])
        results.setdefault("gamma", 0.0)
        results["_proof"] = _EXACT
        cap = _offset_cap(x, c, t)
        if offset and not results["gamma"] < cap:
            # The regression intercept alone places the offset, and it
            # can land past the first failure (an Exponential fit to data
            # starting at 5.001 put it at 5.355), leaving that failure
            # outside the support. The best line with the offset in the
            # support has it at the edge, so the offset is set just below
            # the first failure and the rest refitted with it held there.
            finite = np.asarray(x, dtype=float)
            finite = finite[np.isfinite(finite)]
            spread = float(np.ptp(finite)) if finite.size else 0.0
            gamma = cap - 1e-6 * (spread if spread > 0 else max(abs(cap), 1))
            t_shift = None if t is None else np.asarray(t, dtype=float) - gamma
            refit = dist.mpp(
                np.asarray(x, dtype=float) - gamma,
                c,
                n,
                t=t_shift,
                heuristic=heuristic,
                rr=rr,
                on_d_is_0=on_d_is_0,
                offset=False,
            )
            # (the best is at the edge itself, which no offset reaches)
            results = {
                "params": np.atleast_1d(refit["params"]),
                "gamma": gamma,
            }
        return results

    x_, x_pp, y_pp = plotted_points(model)
    proof: MaximumCheck | None = _EXACT

    with np.errstate(all="ignore"):
        shown = bool(offset) | np.isfinite(dist.mpp_x_transform(x_pp))
    _refuse_too_few_points(
        dist, x_pp[shown], offset, np.unique(x_).size, heuristic
    )

    if offset:
        # Below the first plotted failure, and below every other seen
        # failure too (see ``_offset_cap``).
        x_min = min(np.min(x_pp), _offset_cap(x, c, t))
        # The offset is searched as ``u``, the log of its distance below
        # ``x_min`` in the data's own unit (see ``offset_step``). It was
        # the log of the distance in absolute units, so the search always
        # began one unit below the data: a hair below it for data in the
        # hundreds of thousands, where the correlation is flat in ``u``
        # and the search stopped where it began (a Weibull fit put the
        # offset at -8.4e9 for data starting at 5e5), and a thousand
        # spreads below it for data in thousandths. Measured in the
        # data's unit the correlation is the same function of ``u``
        # whatever the units, so the search is too.
        step = offset_step(x)

        def fun(u: npt.NDArray) -> Any:
            from scipy.stats import pearsonr

            g = x_min - step * np.exp(-u[0])
            # Far below the data the transformed times are constant to
            # rounding, and scipy says so of every correlation the search
            # takes there: the fit's own words are enough (principle 22).
            # A smallest extreme value sample sent an offset Weibull's
            # search there (#616).
            with ignoring_warnings(
                message="An input array is (nearly )?constant"
            ):
                out = -pearsonr(dist.mpp_x_transform(x_pp - g), y_pp)[0]
            return out

        with np.errstate(over="ignore", invalid="ignore"):
            # (a search that runs off is spoken of once, below)
            res = minimize(fun, np.zeros(1))
        u = float(res.x[0])
        # The correlation is very flat near its peak, and BFGS's stopping
        # test -- an absolute gradient of 1e-5 -- is met while ``u`` is
        # still 1e-4 away from it: offsets 5e-5 short, differing between
        # otherwise identical fits from the last digits of the finite
        # differences. A bounded Brent search in a unit either side
        # polishes that to the peak; it is derivative free, so it cannot
        # stop early on a flat gradient, and the bracket keeps it from
        # running off to either limit when the peak is at one of them.
        # The polish is kept only if it improves the correlation.
        if np.isfinite(u) and np.isfinite(res.fun):
            polish = minimize_scalar(
                lambda v: fun(np.array([v])),
                bounds=(u - 1.0, u + 1.0),
                method="bounded",
                options={"xatol": 1e-10},
            )
            if np.isfinite(polish.fun) and polish.fun < res.fun:
                u = float(polish.x)
        gamma = x_min - step * np.exp(-u)
        gamma, proof = _best_offset(dist, x_pp, y_pp, float(gamma), x_min)
        x_pp = x_pp - gamma

    x_pp = dist.mpp_x_transform(x_pp)

    if rr == "y":
        params = _rr_fit(x_pp, y_pp)
    elif rr == "x":
        params = _rr_fit(y_pp, x_pp)

    params = np.array(dist.unpack_rr(params, rr))

    results = {}

    if offset:
        results["gamma"] = gamma
    else:
        results["gamma"] = 0.0

    results["params"] = params
    if proof is not None:
        results["_proof"] = proof

    return results
