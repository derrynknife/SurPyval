"""``fit(..., solve=True)``: the answer worked out and not searched for, or a
refusal where there is no way to do that."""

import functools
import warnings
from collections.abc import Callable
from typing import Any

import numpy as np

from surpyval.utils.maximum_proof import PROVEN_WITHIN
from surpyval.utils.no_maximum import (
    maximum_warnings_quiet,
    quiet_maximum_warnings,
)
from surpyval.utils.warnings import caller_stacklevel, ignoring_warnings
from surpyval.utils.weights import mean_weight

from . import _solved_offset, _solved_shapes
from ._maximum_exists import read_data
from ._other_peaks import OtherPeak
from .fitters import solved_peaks
from .fitters._one_curve import others, peaks_of
from .fitters._truncated_maximum import windows_prove_none
from .fitters.direct_shape import DIRECT, Solved
from .fitters.mle import (
    LaterResult,
    by_rows_that_tell,
    fitted_covariance,
    without_a_search,
)

#: What was shown, for a fit with this negative log-likelihood
Told = Callable[[float], str]

#: What ``model.optimizer`` is of a fit that was not searched for
_NOT_SEARCHED = (DIRECT, "closed-form", "least squares")


#: How far the log-likelihood on the ages as they are scaled here can be from
#: that on the ages as given, as a share of it
_SAME = 1e-5

_TOO_CLOSE = (
    "solve=True cannot tell some of the ages apart: beside the stretch from "
    "the first age or window end to the last they differ in their last "
    "digits only. Leave out a `tr` far beyond every age (it changes "
    "nothing), measure the ages from a later start, or leave `solve` out "
    "to search."
)


def _one(name: str) -> str:
    return f"an {name}" if name[0] in "AEIOU" else f"a {name}"


def refuse_a_search(
    dist: Any, how: str, optimizer: "str | None", solve: bool = True
) -> None:
    """Refuse a fit asked for with ``solve=True`` whose answer an
    ``optimizer`` found, or would have to (``None``)."""
    if not solve or optimizer in _NOT_SEARCHED:
        return
    raise ValueError(
        f"There is no solved method for {_one(dist.name)} fitted by {how} to "
        "these data with these options: only a search finds the answer. "
        "Leave `solve` out to search. (solve=True serves a Weibull with an "
        "offset, fitted by maximum likelihood to data with any censoring "
        "and without truncation, or to failures and units still running with "
        "late entry (`tl`). And it serves these fitted by "
        "maximum likelihood with no option: a Weibull, a Gumbel, a GumbelLEV "
        "and a Gompertz to any data, but for a failure at the very age at "
        "which its own window opens or closes; and an ExpoWeibull and a "
        "GeneralizedGamma to data without truncation (`tl`, `tr`) or weights "
        "that differ. It serves other fits only where they are worked out "
        "without it, as a Uniform with no option is on any data.)"
    )


def solved_fit(
    model: Any,
    how: str,
    options: tuple,
    fixed: Any,
    start: Callable[[], dict],
    plain: Callable[[], Any],
) -> "tuple[dict | None, Told | None]":
    """What a maximum-likelihood fit with ``solve=True`` ends with, as
    :func:`.fitters.mle.mle_without_a_start` gives it. ``None`` where the fit
    without that option serves: it is solved without a search anyway, or the
    data are proven to have no best answer, which it says. Refused where
    neither is so and no method is known. (A fit by another method is made
    first, and refused then: :func:`refuse_a_search`.)

    The option is never worse than ``plain``, the fit without it: that serves
    too where no member is shown to be a best answer, and where the method
    stopped at its limit of work below that fit, or that fit has a proof.
    Second, for :func:`tell_besides`, what was shown of an answer without a
    proof."""
    dist = model.dist
    if how != "MLE":
        if how == "MPP" and options[0]:
            # (the line is worked out, and its offset searched for)
            refuse_a_search(dist, how, None)
        return None, None
    with np.errstate(all="ignore"), by_rows_that_tell(model):
        data = model.surv_data
        if not fixed and without_a_search(model) is not None:
            return None, None
        if options == (True, False, False) and model.hr == 1 and not fixed:
            of_an_offset = _solved_offset.solve(model, data, start)
            if of_an_offset is not None:
                return of_an_offset
        if any(options) or model.hr != 1 or fixed:
            refuse_a_search(dist, "MLE", None)
        shaped = type(dist).__name__ in _solved_shapes.FAMILIES
        if shaped or type(dist).__name__ in solved_peaks.FAMILIES:
            for proof in (windows_prove_none, read_data):
                answer = proof(dist, data)
                if answer is not None and answer.refusal is not None:
                    return None, None
            if not shaped and solved_peaks.ages_hidden(dist, data):
                raise ValueError(_TOO_CLOSE)
        found = (_solved_shapes if shaped else solved_peaks).solve(dist, data)
        if found is None:
            refuse_a_search(dist, "MLE", None)
        results = _as_results(model, data, found, start)
        if results is not None and results["maximum_gap"] is None:
            results = _the_higher(results, plain)
        return results, functools.partial(_what_is_shown, dist, found, data)


def _the_higher(results: dict, plain: Callable[[], Any]) -> "dict | None":
    """``results``, of a method that stopped early, or ``None`` where the
    ``plain`` fit is higher or proven to be the best."""
    try:
        with quiet_maximum_warnings(), ignoring_warnings():
            other = plain()
    except ValueError:
        return results
    more = results["_neg_ll"] - other._neg_ll
    higher = more > 1e-9 * max(1.0, abs(other._neg_ll))
    return None if higher or other.maximum == "verified" else results


def _as_results(
    model: Any, data: Any, found: Any, start: Callable[[], dict]
) -> "dict | None":
    """What was ``found`` as the results of a fit; ``None`` where there is no
    best answer in it, or it is out of the range of the numbers."""
    if not found.exists:
        return None
    dist, best = model.dist, found.best[0]

    def level(params: Any) -> float:
        return -float(dist._neg_ll_func(data, *params, 0.0, 0.0, 1.0, hr=1.0))

    top = level(best.params)
    inside = all(
        (low is None or low < v) and (high is None or v < high)
        for v, (low, high) in zip(best.params, dist.bounds)
    )
    if not (np.isfinite(top) and np.all(np.isfinite(best.params)) and inside):
        return None
    if not abs(top - best.log_likelihood) <= _SAME * max(1.0, abs(top)):
        raise ValueError(
            "solve=True works out the best answer of another likelihood than "
            f"the one that this {dist.name} has: one of its functions "
            "(`log_df`, `log_sf`, ...) was replaced, or a `tr` far beyond "
            "every age leaves too few digits of the ages. Put the package's "
            "own function back, leave out such a `tr` (it changes nothing), "
            "or leave `solve` out to search."
        )
    proven = found.ended and found.gap <= PROVEN_WITHIN
    covariance = _covariance(model, data, best, start)
    solved = Solved(best.params, covariance, top, found.gap, found.looks)
    model._later = LaterResult(
        start, -top, solved, "The best answer was worked out directly."
    )
    return {
        "gamma": 0.0,
        "f0": 0.0,
        "lfp_p": 1.0,
        "params": best.params.copy(),
        "_covariance": covariance,
        "hess_inv": None if covariance is None else covariance.copy(),
        "_neg_ll": -top,
        "log_likelihood": top,
        "_verified": True,
        "maximum_gap": found.gap if proven else None,
        # (so that nothing is searched for after it)
        "_proven": True,
        "_other_peaks": _the_others(dist, data, found, level),
        "optimizer": DIRECT,
    }


def _covariance(
    model: Any, data: Any, best: Any, start: Callable[[], dict]
) -> Any:
    """That of the parameters at the ``best`` answer."""
    curve = solved_peaks.solvable(model.dist, data)
    if curve is not None:
        model._covariance_by_steps = False
        return solved_peaks.covariance_at(curve, best.b)
    # (as after a search, on the scale that a start sets for one)
    model.fitting_info = start()
    x = np.asarray(model.fitting_info["transform"](best.params), dtype=float)
    plain = (0.0, 0.0, 1.0), (False, False, False)
    return fitted_covariance(model, x, len(x), *plain, {})[0]


def _the_others(
    dist: Any, data: Any, found: Any, level: Callable[[Any], float]
) -> "tuple[OtherPeak, ...]":
    """The best answers after the first, and the lower peaks that a look
    along the curve shows."""
    first = found.best[0]
    unit = mean_weight(data.n, data.w)
    tops = peaks_of(dist, data, None)
    known = [one for one in found.best if one.one or one is first]
    for one in known:
        tops = _without(tops, one)
    top = level(first.params)
    out = [
        OtherPeak(one.params, max(top - level(one.params), 0.0) * unit)
        for one in [*known[1:], *tops, *found.lower]
    ]
    return tuple(sorted(out, key=lambda one: one.below))


def _without(tops: list, peak: Any) -> list:
    """``tops`` but for ``peak``."""
    if len(tops) < 2:
        # (one alone is given as the grid has it, near its top)
        return []
    return others(tops, peak.params, peak.log_likelihood) or tops


def _what_is_shown(dist: Any, found: Any, data: Any, neg_ll: float) -> str:
    """What the method shows of an answer that it has no proof of, with the
    negative log-likelihood ``neg_ll``: its own, or that of a search."""
    unit, name = mean_weight(data.n, data.w), dist.name
    if found.why == solved_peaks._OUT_OF_RANGE:
        if np.min(data.tl) > 0:
            advice = (
                "Every unit entered late, so measure the ages from the first "
                "entry: take it off every age, `tl` and `tr`. The shape is "
                "the same, and the rate is that at the first entry."
            )
        else:
            advice = (
                "Some units were seen from the age 0 on, so the ages cannot "
                "be measured from a later start: that is another model."
            )
        return (
            f"solve=True finds the best {name}, but its rate at the age 0 is "
            "out of the range of the numbers that a computer holds, as the "
            "ages lie far from 0 beside the stretch that they cover. So the "
            f"fit is that of the search, with what it says. {advice}"
        )
    if not found.exists:
        law = (
            f"the best law that {_one(name)} comes near to without reaching "
            f"it (a log-likelihood of {found.limit * unit:.6g})"
        )
        if np.isfinite(found.gap):
            shown = f"no {name} is more than {_up(found.gap * unit)} above"
        else:
            shown = f"no {name} was found above"
        return (
            f"solve=True shows this of the data: {shown} {law}. So the fit "
            "is that of the search, with what it says."
        )
    gap = found.gap + found.best[0].log_likelihood + neg_ll
    if np.isfinite(gap):
        shown = (
            f"it is shown that no {name} is more than "
            f"{_up(max(gap, 0.0) * unit)} above it in log-likelihood, and "
            f"{PROVEN_WITHIN:g} was asked for"
        )
    else:
        shown = f"nothing is shown of how much higher another {name} can be"
    return (
        "The best answer found is not proven to be the best of all: "
        f"{shown} ({found.why})."
    )


def tell_besides(model: Any, told: "Told | None") -> None:
    """Warn, after what the fit says itself, of what ``solve=True`` has shown
    of a ``model`` that is not proven to be the best."""
    if told is None or model.maximum == "verified":
        return
    if not maximum_warnings_quiet():
        text = told(float(model._neg_ll))
        warnings.warn(text, UserWarning, stacklevel=caller_stacklevel())


def _up(size: float) -> str:
    """``size`` to two digits, and never less than it is."""
    if size <= 0:
        return "0"
    power = np.floor(np.log10(size)) - 1
    return f"{np.ceil(size / 10**power) * 10**power:.2g}"


def tell_the_range(model: Any, heuristic: str) -> None:
    """Warn, of a probability plot through Turnbull's estimate asked for with
    ``solve=True``, that the data do not settle its line; or keep that they
    do. Nothing for any other fit."""
    plotted = model.method == "MPP" and heuristic == "Turnbull"
    if not (model._solve and plotted) or model.offset:
        return
    from .fitters.line_range import UNSETTLED, LineRange

    found = model._line_range
    if found is None:
        names = model.dist.parameter_names
        model._line_range = LineRange.one_line(names, model.params)
        return
    # (a resample leaves as much open, and each would be refused)
    model._bootstrap_refusal = UNSETTLED
    if not maximum_warnings_quiet():
        warnings.warn(
            found.warning(model.params),
            UserWarning,
            stacklevel=caller_stacklevel(),
        )
