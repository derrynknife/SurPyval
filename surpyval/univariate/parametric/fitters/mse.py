import warnings
from collections.abc import Callable
from dataclasses import replace
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ..parametric import Parametric

import numpy as onp
import numpy.typing as npt
from autograd import hessian
from autograd.tracer import getval
from scipy.optimize import OptimizeResult

import surpyval.utils.boxed_numpy as np
from surpyval.utils.maximum_check import MaximumCheck
from surpyval.utils.no_maximum import (
    estimates_only_active,
    maximum_warnings_quiet,
    quiet_maximum_warnings,
)
from surpyval.utils.warnings import caller_stacklevel, ignoring_warnings

from .._edge_laws import least_squares_limit
from . import (
    Gradient,
    fallback_minimize,
    nothing_to_search,
    offset_squares_windows,
    results_of,
    search_floor,
)
from ._far_offset import FALLS, far_offset
from ._least_squares_starts import deeper_start, limit_family
from .offset_squares import (
    FAR,
    IN_A_FIT,
    NEAR,
    Look,
    best_offset,
    towards,
)
from .squares_in_a_window import Seen, curve, seen_points, windowed_fun
from .squares_proof import best_exists, is_the_least, least_squares_ceiling
from .windowed_edges import nearest_edge
from .windowed_squares_proof import (
    _NOTHING,
    Answer,
    _nearest_limit,
    answer,
    bottom_near,
    windowed_points,
)


def mse_fun(
    params: npt.NDArray,
    dist: Any,
    x: npt.NDArray,
    F: npt.NDArray,
    inv_trans: Callable[..., Any],
    const: Callable[..., Any],
    offset: bool,
) -> Any:
    params = inv_trans(const(params))
    if not offset:
        return np.sum((dist.ff(x, *params) - F) ** 2)
    x = x - params[0]
    # An offset can lie above the age of a unit still running. The chance
    # of failure is 0 there, whatever the parameters, and is not asked of
    # ``ff``: a number gets the 0, but autograd's trace gets the formula
    # carried on below the support, and the search followed its slope
    at = getval(x)
    below = at <= dist.support[0]
    ff = dist.ff(np.where(below, onp.max(at), x), *params[1:])
    return np.sum((np.where(below, 0.0, ff) - F) ** 2)


def _likelihood_start(model: "Parametric") -> "npt.NDArray | None":
    """The maximum-likelihood fit to the same data, as a start for the
    least-squares search; ``None`` where there is none."""
    try:
        with ignoring_warnings(), quiet_maximum_warnings():
            fit = model.dist._fit_from_surpyval_data(
                model.surv_data, how="MLE"
            )
    except (ValueError, ArithmeticError, IndexError):
        # (the last from numdifftools, where no step gives a number: two ages
        # that are all but the same, and a likelihood that rises without end)
        return None
    start = model.fitting_info["transform"](np.asarray(fit.params))
    return start if np.all(np.isfinite(start)) else None


#: A law that a family tends to and does not reach: its sum of squares, what
#: it is, and what to do where no member's sum is below it
_Limit = tuple[float, str, str]


def _lowest_limit(
    model: "Parametric", x: npt.NDArray, ff: npt.NDArray
) -> "_Limit | None":
    """The limit of the family with the least sum of squares; ``None``
    where none is known, and with a parameter fixed, which keeps a family
    from its limits."""
    if len(model.fitting_info["fixed_idx"]):
        return None
    dist = model.dist
    found = []
    law = least_squares_limit(dist, x, ff)
    if law is not None:
        found.append((*law, _ADVICE.format(name=dist.name)))
    family = limit_family(dist, model.offset, x, ff)
    if family is not None:
        found.append(family)
    return min(found) if found else None


def _warn_of_limit(
    model: "Parametric", params: Any, limit: _Limit, reached: float
) -> None:
    """Say that a limit of the family fits the points at least as well as
    the member the search reached."""
    if maximum_warnings_quiet():
        return
    squares, what, advice = limit
    name = model.dist.name
    names = ["gamma"] * bool(model.offset) + list(model.dist.parameter_names)
    values = ", ".join(
        f"{parameter} = {float(value):.4g}"
        for parameter, value in zip(names, params)
    )
    warnings.warn(
        f"No best least-squares fit was found: the {name}'s sum of squares "
        f"({reached:.6g}) is not below that of the limit in which {what} "
        f"({squares:.6g}), which no {name} reaches. The reported {values} "
        f"are where the search stopped; {advice}.",
        UserWarning,
        stacklevel=caller_stacklevel(),
    )


def _warn_of_a_far_offset(
    model: "Parametric", params: Any, reached: float
) -> None:
    """Say so where the offset falls without bound, though no limit is known
    that this could be told by, or where the search stopped short far below the
    data (``_far_offset``)."""
    found = far_offset(model, float(params[0]), reached)
    if not found:
        return
    name, gamma = model.dist.name, f"gamma ({float(params[0]):.4g})"
    if found == FALLS:
        what = (
            f"No best least-squares fit was found: the {name}'s sum of "
            f"squares keeps falling as {gamma} falls without bound. The "
            "reported parameters are where the search stopped and are "
            "meaningless"
        )
    else:
        what = (
            f"No best least-squares fit was found: the search for the {name} "
            f"stopped short, with {gamma} far below the data, and one near "
            "them has a smaller sum of squares. The reported parameters are "
            "where it stopped"
        )
    warnings.warn(
        f"{what}; fit without the offset, or use how='MLE', which says "
        f"whether these data have a best {name}.",
        UserWarning,
        stacklevel=caller_stacklevel(),
    )


def plotted_points(
    x: npt.NDArray, c: npt.NDArray, n: npt.NDArray, t: npt.NDArray
) -> "tuple[npt.NDArray, npt.NDArray]":
    """The ages that a least-squares fit is made to, and the non-parametric
    chance of failure by each, of units seen from the start."""
    return curve(x, c, n, t)


def _prove(
    model: "Parametric", x: npt.NDArray, ff: npt.NDArray, res: Any, args: tuple
) -> "tuple[Any, float | None]":
    """``res`` with its answer proven to have the least sum of squares of its
    family, and the most that it can be above the least; or as it is, and
    ``None``, where that is not proven (``squares_proof``). Where a member is
    lower, it is that one."""
    info = model.fitting_info
    if model.offset or len(info["fixed_idx"]) or x.size > _MOST_PROVEN:
        return res, None
    at, value = res.x, float(res.fun)
    for _ in range(2):
        params = info["inv_trans"](info["const"](at))
        found = least_squares_ceiling(model.dist, x, ff, params)
        if found is None or found.short_by is None:
            break
        if found.better is None:
            if not is_the_least(found, value):
                break
            if best_exists(model.dist, x, ff, value) != (True, ""):
                # (none, not known, or not reached)
                break
            if at is not res.x:
                res.x, res.fun, res.success = at, value, True
            return res, found.short_by
        at = info["transform"](found.better)
        there = float(mse_fun(at, *args)) if np.all(np.isfinite(at)) else None
        if there is None or not there < value:
            break
        value = there
    return res, None


def _over_every_offset(model: "Parametric", seen: Seen) -> "Look | None":
    """What a look over every Weibull with an offset found of these points
    (``offset_squares``, and ``offset_squares_windows`` of units seen through
    windows); ``None`` of another family, or with a parameter held. In the
    fits that others make on their way it is only the lowest answer that is
    met."""
    from .mle import asked_by_a_user

    held = len(model.fitting_info["fixed_idx"])
    if not model.offset or held or seen.x.size > _MOST_PROVEN:
        return None
    alone = asked_by_a_user() and not estimates_only_active()
    first = model.bounds[0][1]
    if seen.windowed:
        most = offset_squares_windows.IN_A_FIT if alone else 0
        return offset_squares_windows.best_offset(
            model.dist, seen, first, most=most
        )
    most = IN_A_FIT if alone else 0
    return best_offset(model.dist, seen.x, seen.p, first, most=most)


def _by_a_look(
    model: "Parametric",
    found: "Answer | Look",
    theorems: "tuple[str, str]",
) -> Any:
    """The results of a fit whose answer a look over every member found."""
    params, short_by = found.params, found.short_by
    assert params is not None and short_by is not None
    res = OptimizeResult(
        x=np.asarray(model.fitting_info["transform"](params)),
        success=True,
        status=0,
        fun=found.squares,
        message="Every member of the family was looked at.",
        optimizer="a look over every member",
    )
    results = results_of(res, params, model.offset)
    proof = MaximumCheck.proven(
        short_by, "by a bound on every member of the family"
    )
    exists_by, fit_by = theorems
    results["_proof"] = replace(
        proof, theorem=fit_by, exists_theorem=exists_by
    )
    return results


def _limit_of_offsets(
    model: "Parametric", found: Look, windowed: bool = False
) -> _Limit:
    """The law that the best Weibulls with an offset tend to, where there is
    no best."""
    name = model.dist.name
    to = offset_squares_windows.towards if windowed else towards
    what = to(found.side, model.bounds[0][1])
    if found.side == FAR:
        return found.squares, what, "fit surpyval.Gumbel"
    if found.side != NEAR:
        return found.squares, what, _ADVICE.format(name=name)
    advice = (
        f"fit the {name} without an offset, or hold the offset just before "
        "that age with fixed={'gamma': ...}"
    )
    return found.squares, what, advice


def _theorems(
    dist: Any,
    windowed: bool = False,
    by_limits: bool = False,
    offset: bool = False,
) -> "tuple[str, str]":
    # (that module reads the families of this package)
    from ..._other_theorems import of_squares

    return of_squares(dist, windowed, by_limits, offset)


#: More plotted points than this and the proof is left for later: it would
#: take longer than the fit
_MOST_PROVEN = 500


#: What to do where no member has the least sum of squares
_ADVICE = (
    "use how='MLE', which says whether these data have a best {name}, or "
    "provide more distinct failure times"
)


def _limit_in_windows(
    model: "Parametric", seen: Seen, found: "Answer | None", reached: float
) -> "_Limit | None":
    """The nearest to the points of the laws that the family tends to, where
    one is as near them as a fit whose sum of squares is ``reached``."""
    if len(model.fitting_info["fixed_idx"]):
        return None
    dist = model.dist
    advice = _ADVICE.format(name=dist.name)
    limit: "_Limit | None" = None
    if found is not None:
        if found.exists is False:
            return found.squares, f"it has {found.why}", advice
        # (a limit that may be the least, but that was not shown)
        if found.limit is None:
            return None
        limit = found.limit[0], f"it has {found.limit[1]}", advice
    elif model.offset:
        limit = limit_family(dist, True, seen.x, seen.p, seen)
    elif (points := windowed_points(dist, *seen)) is not None:
        # (more points than are looked at as the fit is made)
        squares, what = _nearest_limit(points, seen)
        limit = squares, f"it has {what}", advice
    else:
        edge = nearest_edge(dist, seen, reached)
        if edge is not None:
            limit = edge.squares, edge.what, advice
    if limit is None or reached < limit[0] * (1 - 1e-9) - _NOTHING:
        return None
    return limit


def _in_windows(model: "Parametric", seen: Seen) -> Any:
    """The fit to points seen through windows (``squares_in_a_window``).

    A Weibull, an Exponential, a Rayleigh, a Gumbel and a GumbelLEV, with every
    parameter free and no offset, are not searched for: a look over every
    member and every limit of them (``windowed_squares_proof``) says which has
    the least sum of squares. So does one of a Weibull with an offset
    (``offset_squares_windows``), which is searched for where it has no best
    answer or that is not settled. The other fits are searched for from the
    usual start, from the lowest valley of a look over the family and from the
    maximum-likelihood fit, and the lowest is held against the limits that are
    known."""
    info, dist, offset = model.fitting_info, model.dist, model.offset
    const, inv_trans, fixed = (
        info["const"],
        info["inv_trans"],
        info["fixed_idx"],
    )
    args = (dist, seen, inv_trans, const, offset)
    init = info["init"]
    if len(init) == 0:
        res = nothing_to_search(windowed_fun, init, args)
        return results_of(res, inv_trans(const(res.x)), offset)
    nothing = (seen.x <= seen.start) | (seen.x >= seen.end)
    if not (offset or dist.discrete):
        # (at 0, as where the first inspection starts, a family on the ages
        # from 0 up has a chance of 0)
        nothing |= seen.x <= dist.support[0]
    if np.all(nothing):
        raise ValueError(
            f"These data say nothing of the {dist.name} by least squares "
            "(how='MSE'): every failure is at the end of its window (tr), by "
            "when every unit in it has failed, whatever the distribution. "
            "Provide failures before the ends of their windows"
        )
    found = None
    if not (offset or len(fixed)) and seen.x.size <= _MOST_PROVEN:
        found = answer(dist, seen)
    if found is not None and found.exists:
        by = _theorems(dist, True, found.by_limits)
        return _by_a_look(model, found, by)
    look = _over_every_offset(model, seen)
    if look is not None and look.exists:
        by = _theorems(dist, True, offset=True)
        return _by_a_look(model, look, by)

    jac, hess = Gradient(windowed_fun), hessian(windowed_fun)
    free = np.delete(np.arange(len(model.bounds)), fixed)

    def search(start: Any) -> Any:
        return fallback_minimize(
            windowed_fun, start, args, jac, hess, floor=search_floor(model)
        )

    res = search(init)
    starts = [
        deeper_start(
            model,
            seen.x,
            seen.p,
            inv_trans(const(res.x)),
            float(res.fun),
            seen,
        )
    ]
    with np.errstate(divide="ignore"):
        # (one can be at a limit, and is skipped below)
        starts = [info["transform"](s)[free] for s in starts if s is not None]
    if found is not None and found.params is not None:
        starts.append(info["transform"](found.params))
    if not offset:
        # (one with an offset can take seconds)
        starts.append(_likelihood_start(model))
    for start in starts:
        if start is None or not np.all(np.isfinite(start)):
            continue
        again = search(start)
        if again.fun < res.fun or not np.isfinite(res.fun):
            res = again

    params = inv_trans(const(res.x))
    if found is None and not (offset or len(fixed)):
        # (to the last digits, as ``answer`` has it, where there are more
        # points than that is asked for)
        near = bottom_near(dist, seen, params)
        if near is not None:
            at = np.asarray(info["transform"](near))
            there = float(windowed_fun(at, *args))
            if there < res.fun:
                res.x, res.fun, params = at, there, near
    if look is not None and look.params is not None:
        # (the lowest that was met, where no more is known)
        at = np.asarray(info["transform"](look.params), dtype=float)
        if np.all(np.isfinite(at)) and not res.fun <= look.squares:
            res.x, res.fun, res.success = at, look.squares, True
            params = look.params
    if look is not None and look.exists is False:
        least = look.squares - (look.short_by or 0.0)
        if windowed_fun(np.asarray(res.x), *args) < least:
            # (the limit is not below them all: nothing is said of it)
            look = look._replace(exists=None, unsure=True)
    limit: "_Limit | None"
    law = ""
    if look is not None and look.exists is False:
        limit = _limit_of_offsets(model, look, True)
        law = limit[1]
    else:
        limit = _limit_in_windows(model, seen, found, float(res.fun))
    if limit is not None:
        _warn_of_limit(model, params, limit, float(res.fun))
    elif offset:
        _warn_of_a_far_offset(model, params, float(res.fun))
    results = results_of(res, params, offset)
    if found is not None and found.exists is False:
        proof = MaximumCheck.none(
            f"the squares keep falling towards a law with {found.why}"
        )
        none_by = _theorems(dist, True, found.by_limits)[0]
        results["_proof"] = replace(proof, theorem=none_by)
    elif law:
        proof = MaximumCheck.none(f"the squares keep falling as {law}")
        none_by = _theorems(dist, True, offset=True)[0]
        results["_proof"] = replace(proof, theorem=none_by)
    return results


def mse(model: "Parametric") -> Any:
    """
    MSE: Mean Square Error
    This is simply fitting the curve to the best estimate from a non-parametric
    estimate.

    This is slightly different in that it fits it to untransformed data on
    the x and y axis. The MPP method fits the curve to the transformed data.
    This is simply fitting a the CDF sigmoid to the nonparametric estimate.

    Units seen through windows (``tl``, ``tr``) give an estimate of the chance
    of failure *given* a window, and the family's own chance given it is what
    is held against it: :func:`_in_windows`.

    The first answer is held against every member at once where that is known
    how to do (``squares_proof``), and is then proven to be the best. What
    follows is for the other fits.

    On few points the sum of squares has more than one valley. A Gumbel
    fitted to failures at 3, 4, 5 and 19 stopped at 0.0729, in the valley of
    its start, where another goes down to 0.0162. So a look over the family
    (``_least_squares_starts.deeper_start``) is made beside the search, which
    is made again from a lower valley where it finds one.

    The sum of squares can be lowest in a limit that no member reaches. A
    Weibull fitted to failures at 2, 2 and 4 and a unit withdrawn at 1
    stopped at 0.0369, where one ever more concentrated at 2 tends to
    0.0256. So the fit is compared with its family's limits
    (``_edge_laws.least_squares_limit``, and ``limit_family`` for the
    families that turn into another one), on the same points: where it is
    not below them, the search is made once more from the
    maximum-likelihood fit, and it warns where that is not either.
    """
    dist = model.dist
    seen = seen_points(dist, model.data, model.offset)
    if seen.windowed:
        return _in_windows(model, seen)
    x, F = seen.x, seen.p

    const = model.fitting_info["const"]
    inv_trans = model.fitting_info["inv_trans"]
    init = model.fitting_info["init"]
    offset = model.offset

    jac = Gradient(mse_fun)
    hess = hessian(mse_fun)

    args = (dist, x, F, inv_trans, const, offset)
    if len(init) == 0:
        # Every parameter is fixed: there is no valley to look for either
        res = nothing_to_search(mse_fun, init, args)
        return results_of(res, inv_trans(const(res.x)), offset)
    free = np.delete(
        np.arange(len(model.bounds)), model.fitting_info["fixed_idx"]
    )
    look = _over_every_offset(model, seen)
    if look is not None and look.exists:
        by = _theorems(dist, offset=True)
        return _by_a_look(model, look, by)
    res = fallback_minimize(
        mse_fun, init, args, jac, hess, floor=search_floor(model)
    )
    if look is not None and look.params is not None:
        # (the lowest that was met, where no more is known)
        at = np.asarray(
            model.fitting_info["transform"](look.params), dtype=float
        )
        if np.all(np.isfinite(at)) and not res.fun <= look.squares:
            res.x, res.fun, res.success = at, float(mse_fun(at, *args)), True

    # Over every member, where that is known how to do
    res, gap = _prove(model, np.asarray(x), np.asarray(F), res, args)
    if gap is not None:
        results = results_of(res, inv_trans(const(res.x)), offset)
        proof = MaximumCheck.proven(
            gap, "by a bound on every member of the family"
        )
        exists_by, fit_by = _theorems(dist)
        results["_proof"] = replace(
            proof, theorem=fit_by, exists_theorem=exists_by
        )
        return results

    # From a lower valley, if a look over the family finds one
    start = deeper_start(model, x, F, inv_trans(const(res.x)), float(res.fun))
    if start is not None:
        start = model.fitting_info["transform"](start)[free]
        again = fallback_minimize(
            mse_fun, start, args, jac, hess, floor=search_floor(model)
        )
        if again.fun < res.fun or not np.isfinite(res.fun):
            res = again

    limit = _lowest_limit(model, np.asarray(x), np.asarray(F))

    def beats_limit(res: Any) -> bool:
        return limit is None or res.fun < limit[0] * (1 - 1e-9)

    if not beats_limit(res) and not offset:
        start = _likelihood_start(model)
        if start is not None:
            again = fallback_minimize(
                mse_fun, start, args, jac, hess, floor=search_floor(model)
            )
            if again.fun < res.fun:
                res = again

    params = inv_trans(const(res.x))
    # None proven from the points alone is said whatever the search reached
    exists: "bool | None" = None
    law = ""
    if not (offset or len(model.fitting_info["fixed_idx"])):
        exists, law = best_exists(dist, x, F)
        law = f"towards a law with {law}"
    elif look is not None and look.exists is False:
        exists, limit = False, _limit_of_offsets(model, look)
        law = f"as {limit[1]}"
    none = exists is False
    if limit is not None and (none or not beats_limit(res)):
        _warn_of_limit(model, params, limit, float(res.fun))
    elif offset:
        _warn_of_a_far_offset(model, params, float(res.fun))

    results = results_of(res, params, offset)
    if none:
        proof = MaximumCheck.none(f"the squares keep falling {law}")
        none_by = _theorems(dist, offset=offset)[0]
        results["_proof"] = replace(proof, theorem=none_by)
    return results
