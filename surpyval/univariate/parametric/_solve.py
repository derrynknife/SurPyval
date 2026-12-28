"""``fit(..., solve=True)``: the answer worked out and not searched for, or a
refusal where there is no way to do that."""

import warnings
from collections.abc import Callable
from typing import Any

import numpy as np

from surpyval.utils.maximum_proof import PROVEN_WITHIN
from surpyval.utils.no_maximum import maximum_warnings_quiet
from surpyval.utils.warnings import caller_stacklevel
from surpyval.utils.weights import mean_weight

from ._maximum_exists import read_data
from ._other_peaks import OtherPeak
from .fitters import _solved_peaks
from .fitters._one_curve import others, peaks_of
from .fitters._truncated_maximum import windows_prove_none
from .fitters.direct_shape import DIRECT, Solved
from .fitters.mle import LaterResult, _by_rows_that_tell, _without_a_search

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


def refuse_a_search(
    dist: Any, how: str, optimizer: "str | None", solve: bool = True
) -> None:
    """Refuse a fit asked for with ``solve=True`` whose answer an
    ``optimizer`` found, or would have to (``None``)."""
    if not solve or optimizer in _NOT_SEARCHED:
        return
    raise ValueError(
        f"There is no solved method for a {dist.name} fitted by {how} to "
        "these data with these options: only a search finds the answer. "
        "Leave `solve` out to search. (solve=True serves a Weibull, a Gumbel "
        "and a GumbelLEV fitted by maximum likelihood with no option to any "
        "data, but for a failure at the very age at which its own window "
        "opens or closes, and other fits only where they are worked out "
        "without it.)"
    )


def solved_fit(
    model: Any,
    how: str,
    options: tuple,
    fixed: Any,
    start: Callable[[], dict],
) -> "dict | None":
    """What a maximum-likelihood fit with ``solve=True`` ends with, as
    :func:`.fitters.mle.mle_without_a_start` gives it. ``None`` where the fit
    without that option serves: it is solved without a search anyway, or the
    data are proven to have no best answer, which it says. Refused where
    neither is so and no method is known. (A fit by another method is made
    first, and refused then: :func:`refuse_a_search`.)

    ``_solved_short`` in it is the word for ``model.maximum`` and what is told,
    of an answer that is not shown to be the best."""
    dist = model.dist
    if how != "MLE":
        if how == "MPP" and options[0]:
            # (the line is worked out, and its offset searched for)
            refuse_a_search(dist, how, None)
        return None
    with np.errstate(all="ignore"), _by_rows_that_tell(model):
        data = model.surv_data
        if not fixed and _without_a_search(model) is not None:
            return None
        if any(options) or model.hr != 1 or fixed:
            refuse_a_search(dist, "MLE", None)
        if type(dist).__name__ in _solved_peaks.FAMILIES:
            for proof in (windows_prove_none, read_data):
                answer = proof(dist, data)
                if answer is not None and answer.refusal is not None:
                    return None
            if _solved_peaks.ages_hidden(dist, data):
                raise ValueError(_TOO_CLOSE)
        found = _solved_peaks.solve(dist, data)
        if found is None or not found.best:
            refuse_a_search(dist, "MLE", None)
        assert found is not None
        return _as_results(model, data, found, start)


def _as_results(
    model: Any, data: Any, found: Any, start: Callable[[], dict]
) -> dict:
    dist, best = model.dist, found.best[0]
    curve = _solved_peaks.solvable(dist, data)
    assert curve is not None
    # (a member that is only on the way to a limit has none)
    covariance = (
        _solved_peaks.covariance_at(curve, best.b)
        if found.exists
        else np.full((2, 2), np.nan)
    )

    def level(params: Any) -> float:
        return -float(dist._neg_ll_func(data, *params, 0.0, 0.0, 1.0, hr=1.0))

    top = level(best.params)
    if not abs(top - best.log_likelihood) <= _SAME * max(1.0, abs(top)):
        raise ValueError(_TOO_CLOSE)
    proven = found.ended and found.exists and found.gap <= PROVEN_WITHIN
    model._covariance_by_steps = False
    solved = Solved(best.params, covariance, top, found.gap, found.looks)
    model._later = LaterResult(
        start, -top, solved, "The best answer was solved for."
    )
    results = {
        "gamma": 0.0,
        "f0": 0.0,
        "lfp_p": 1.0,
        "params": best.params.copy(),
        "_covariance": covariance,
        "hess_inv": covariance.copy(),
        "_neg_ll": -top,
        "log_likelihood": top,
        "_verified": True,
        "maximum_gap": found.gap if proven else None,
        # (so that nothing is searched for after it)
        "_proven": True,
        "optimizer": DIRECT,
    }
    if not proven:
        results["_solved_short"] = _what_is_shown(dist, found, data)
    if found.exists:
        results["_other_peaks"] = _the_others(dist, data, found, level)
    return results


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
        for one in [*known[1:], *tops]
    ]
    return tuple(sorted(out, key=lambda one: one.below))


def _without(tops: list, peak: Any) -> list:
    """``tops`` but for ``peak``."""
    if len(tops) < 2:
        # (one alone is given as the grid has it, near its top)
        return []
    return others(tops, peak.params, peak.log_likelihood) or tops


def _what_is_shown(dist: Any, found: Any, data: Any) -> "tuple[str, str]":
    """The word for ``model.maximum`` of an answer that is not shown to be the
    best, and what is told of it."""
    unit = mean_weight(data.n, data.w)
    short = "" if found.ended else f" ({found.why})"
    if not found.exists:
        over = max(found.gap + found.best[0].log_likelihood - found.limit, 0.0)
        law = (
            f"the best that a {dist.name} comes near to without reaching it, "
            f"a log-likelihood of {found.limit * unit:.6g}"
        )
        shown = (
            f"no {dist.name} is more than {_up(over * unit)} above {law}"
            if np.isfinite(over)
            else f"no {dist.name} was found above {law}"
        )
        return "unverified", (
            f"It is not known whether these data have a best {dist.name}: "
            f"{shown}{short}. The parameters given are only some on the way "
            "there. Compare a simpler distribution, or fit more data."
        )
    if np.isfinite(found.gap):
        shown = (
            f"it is shown that no {dist.name} is more than "
            f"{_up(found.gap * unit)} above it in log-likelihood, and "
            f"{PROVEN_WITHIN:g} was asked for{short}"
        )
    else:
        shown = (
            f"nothing is shown of how much higher another {dist.name} can "
            f"be{short}"
        )
    return "not proven", (
        "The best answer found is not proven to be the best of all: "
        f"{shown}. model.solution.compare() sets it beside the other peaks "
        "that were seen."
    )


def _up(size: float) -> str:
    """``size`` to two digits, and never less than it is."""
    if size <= 0:
        return "0"
    power = np.floor(np.log10(size)) - 1
    return f"{np.ceil(size / 10**power) * 10**power:.2g}"


def say_what_is_shown(results: dict, maximum: str) -> str:
    """The word for ``model.maximum``: ``maximum``, or for an answer that was
    solved for and is not shown to be the best its own, with a warning."""
    told = results.pop("_solved_short", None)
    if told is None:
        return maximum
    if not maximum_warnings_quiet():
        warnings.warn(told[1], UserWarning, stacklevel=caller_stacklevel())
    return told[0]
