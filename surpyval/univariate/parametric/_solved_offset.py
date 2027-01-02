"""``fit(..., offset=True, solve=True)`` of a Weibull: every peak of its
likelihood, found without a start and counted, with the proof that the fit is
at the highest and that no Weibull with a shape of 1 or more is above it
(:mod:`.fitters.offset_profile`, :mod:`.fitters.offset_shapes`).

With a shape below 1 the likelihood has no highest point (:mod:`.fitters.
no_ceiling`), so what is given is the highest peak, and what is proven is that
nothing with a shape of 1 or more fits better. Where one of the two laws at the
edges of these Weibulls does, the fit says which. On inspection data, where a
unit is known to have failed before any failure at a known age, there is a
highest point, and the fit is proven to be at it."""

import functools
from collections.abc import Callable
from typing import Any

import numpy as np

from surpyval.utils.maximum_check import MaximumCheck
from surpyval.utils.maximum_proof import PROVEN_WITHIN
from surpyval.utils.no_maximum import (
    NoFiniteMaximumError,
    fitted_anyway,
    maximum_warnings_quiet,
)
from surpyval.utils.solution import OptimaCount
from surpyval.utils.theorems import is_read
from surpyval.utils.weights import mean_weight

from ._other_peaks import AS_GOOD, OtherPeak, warn_of_a_near_one
from .fitters import offset_verdict as _verdict
from .fitters.concave import family_of
from .fitters.direct_shape import DIRECT, Solved
from .fitters.mle import LaterResult, fitted_covariance

_COUNTED = (
    "bounds on the slope of the likelihood at every offset before the first "
    "failure leave no other"
)
_NO_PEAK = "the likelihood is proven to have no peak{} at any offset"


def solve(
    model: Any, data: Any, start: Callable[[], dict]
) -> "tuple[dict | None, Callable[[float], str] | None] | None":
    """What :func:`._solve.solved_fit` gives, for the offset of ``model``;
    ``None`` where no method is known for its family and ``data``."""
    dist = model.dist
    if family_of(dist) != "Weibull_" or not _verdict.is_covered(dist, data):
        return None
    known = _verdict.offset_verdict(dist, data)
    if known is None:
        return None, lambda _: (
            "solve=True could not settle how many peaks the likelihood of "
            "these data has with an offset. That can be where a unit was last "
            "seen, or entered, just before the first failure, where ages are "
            "very close to one another beside their range, and where there "
            "are very many rows. So the fit is that of the search, with what "
            "it says."
        )
    if not known.peaks:
        if not (maximum_warnings_quiet() or fitted_anyway()):
            raise NoFiniteMaximumError(
                _verdict.no_peak_refusal(dist, data, known.rises)
            )
        # (the fit without the option says so)
        return None, None
    top = np.append(known.tops[0].gamma, known.tops[0].params)
    level = -float(dist._neg_ll_func(data, *top[1:], top[0], 0.0, 1.0))
    check = _verdict.check_of(dist, data, 1.0, known, top)
    model._later = LaterResult(
        start,
        -level,
        Solved(top, np.empty((2, 2)), level, 0.0, 1),
        "The highest peak was worked out directly.",
    )
    model._proof = check
    model._optima_proven = _number(dist, known, data)
    covariance = _covariance(model, top, start)
    best_of_all = check.status == "proven" and not check.region
    results = {
        "gamma": float(top[0]),
        "f0": 0.0,
        "lfp_p": 1.0,
        "params": top[1:].copy(),
        "_covariance": covariance,
        "hess_inv": None if covariance is None else covariance.copy(),
        "_neg_ll": -level,
        "log_likelihood": level,
        "_verified": True,
        # (over every offset, as on inspection data)
        "maximum_gap": check.gap if best_of_all else None,
        # (so that nothing is searched for after it)
        "_proven": True,
        "_other_peaks": _the_others(data, known),
        "optimizer": DIRECT,
    }
    told = None
    if _short_of(known, level) > PROVEN_WITHIN:
        below = _short_of(known, level) * mean_weight(data.n, data.w)
        told = functools.partial(_say_out_of_reach, float(top[0]), below)
    elif check.status != "proven":
        told = functools.partial(_say, check, float(top[2]), known.bounded)
    return results, told


def _short_of(known: _verdict.OffsetVerdict, level: float) -> float:
    """How far the log-likelihood ``level`` at the offset given for the
    highest peak is below it: more than 0 where the peak is closer to the
    first failure than a number can be."""
    return known.tops[0].log_likelihood - level


def _say_out_of_reach(gamma: float, below: float, _: float) -> str:
    return (
        "The highest peak of the likelihood is at an offset closer to the "
        "first known failure than a number of a computer can be. The fit is "
        f"at the best that one can, {gamma!r}, where the log-likelihood is "
        f"{below:.3g} lower. If you know the offset, hold it at that: "
        "fixed={'gamma': value}."
    )


def _number(
    dist: Any, known: _verdict.OffsetVerdict, data: Any
) -> OptimaCount:
    theorems = _verdict.theorems_of(dist, data)
    return OptimaCount(
        known.peaks, "exactly", _COUNTED, theorems, known.which.strip()
    )


def _the_others(
    data: Any, known: _verdict.OffsetVerdict
) -> "tuple[OtherPeak, ...]":
    """The peaks below the highest."""
    unit = mean_weight(data.n, data.w)
    top = known.tops[0].log_likelihood
    return tuple(
        OtherPeak(
            one.params, max(top - one.log_likelihood, 0.0) * unit, one.gamma
        )
        for one in known.tops[1:]
    )


def can_be_counted(model: Any) -> bool:
    """Whether the peaks of a ``model`` with an offset, fitted by its
    likelihood, can be counted on its data."""
    return _verdict.is_plain_offset(model) and _verdict.is_covered(
        model.dist, model.surv_data, float(model.hr)
    )


def counted(model: Any, found: OptimaCount) -> OptimaCount:
    """The peaks of the likelihood of a ``model`` with an offset, counted: the
    others are listed on it. ``found`` where they are not settled, with why."""
    # (until it is done: the print does not send a user to it again)
    model._not_counted = True
    dist, data = model.dist, model.surv_data
    at = np.append(float(model.gamma), np.asarray(model.params, dtype=float))
    known = _verdict.offset_verdict(
        dist, data, float(model.hr), (at[0], at[1:])
    )
    if known is None:
        return found._replace(why="how many there are could not be settled")
    count = _number(dist, known, data)
    if not known.peaks:
        # (the fit's own is where a search stopped)
        return OptimaCount(None, "not known", _NO_PEAK.format(known.which))
    # (a proof that nobody has read is not said to be one)
    said = "are proven" if is_read(count.theorem) else "were counted"
    if at[2] < known.least_shape:
        why = f"{known.peaks} {said}{known.which}, and the fit has less"
        return found._replace(why=why)
    if known.short_by is None or known.short_by > AS_GOOD:
        top = known.tops[0]
        held = -float(
            dist._neg_ll_func(data, *top.params, top.gamma, 0.0, 1.0)
        )
        if _short_of(known, held) > AS_GOOD:
            why = (
                f"{known.peaks} {said}, and the highest is at an offset "
                "closer to the first known failure than a number can be"
            )
            return found._replace(why=why)
        init = [float(f"{v:.6g}") for v in (top.gamma, *top.params)]
        why = (
            f"{known.peaks} {said}, and the fit is not at the highest: "
            f"fit with solve=True, or with init={init}"
        )
        return found._replace(why=why)
    model._other_peaks = _the_others(data, known)
    model._n_optima = known.peaks
    model._optima_proven, model._not_counted = count, False
    warn_of_a_near_one(model)
    return count


def _covariance(model: Any, top: np.ndarray, start: Callable[[], dict]) -> Any:
    """That of the parameters with the offset held, as after a search, on the
    scale that a start sets for one."""
    model.fitting_info = start()
    x = np.asarray(model.fitting_info["transform"](top), dtype=float)
    return fitted_covariance(
        model, x, 2, (float(top[0]), 0.0, 1.0), (True, False, False), {}
    )[0]


def _say(check: MaximumCheck, beta: float, bounded: bool, _: float) -> str:
    if bounded:
        return (
            "solve=True gives the highest peak of the likelihood, but it is "
            f"not shown to be the best Weibull with an offset: {check.why}."
        )
    if beta < 1:
        return (
            "solve=True gives the highest peak of the likelihood, which has a "
            f"shape (beta) below 1: {check.why}. The likelihood rises without "
            "limit beyond it, as the offset closes on the first failure, so "
            "it is the best only of the offsets about it."
        )
    return (
        "solve=True gives the highest peak of the likelihood, but it is not "
        "shown to be the best Weibull with an offset and a shape of 1 or "
        f"more: {check.why}."
    )
