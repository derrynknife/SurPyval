"""The other peaks of the likelihood that a fit maximised
(``Parametric.other_peaks``), and what is said of them: at the fit, where one
is nearly as high, and at a likelihood-ratio bound that leaves out a piece of
its region around one.

They are found for the families whose likelihood has one best second parameter
at each value of the first (:mod:`.fitters._one_curve`), and for the Logistic
and the LogLogistic (:mod:`.fitters._logistic_peaks`)."""

import functools
import warnings
from collections.abc import Callable
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt
from scipy.special import chdtri

from surpyval.utils.no_maximum import maximum_warnings_quiet
from surpyval.utils.warnings import caller_stacklevel, ignoring_warnings
from surpyval.utils.weights import mean_weight

from .fitters._one_curve import Top, others
from .fitters._truncated_limits import higher

#: The level of the region that a peak is told of within, at the fit.
LEVEL = 0.95

#: Two peaks whose log-likelihoods are no further apart than this are as good
#: as each other: a fit within it of the best is ``"verified"``
AS_GOOD = 1e-6
#: And what rounding can add to that, as a share of the log-likelihood
_ROUNDING = 1e-9


class OtherPeak(NamedTuple):
    """A peak of the likelihood that is not the fit's: its ``params``, in the
    order of the fit's own, how far its log-likelihood is ``below`` that of
    the fit, and its offset, ``gamma``, for a fit with one.

    Examples
    --------
    >>> from surpyval.univariate.parametric._other_peaks import OtherPeak
    >>> OtherPeak([12.0, 3.5], 0.7).below
    0.7
    """

    params: npt.NDArray
    below: float
    gamma: float = 0.0


def how_far_below(level: float, own: float) -> "float | None":
    """How far a peak with the log-likelihood ``own`` is below a fit with
    ``level``: 0 where it is as good as the fit and only the last digits put
    it above, and ``None`` where it is better than the fit.

    Examples
    --------
    >>> from surpyval.univariate.parametric._other_peaks import (
    ...     how_far_below,
    ... )
    >>> how_far_below(-20.0, -20.5), how_far_below(-20.0, -20.0 + 1e-12)
    (0.5, 0.0)
    """
    if own < level:
        return level - own
    as_good = own - level <= AS_GOOD + _ROUNDING * abs(level)
    return 0.0 if as_good else None


def keep_peaks(dist: Any, model: Any, results: dict) -> None:
    """Keep on ``model`` the peaks that its fit found: the others, and how many
    there are with its own (``_n_optima``): ``None`` where nobody has looked
    for them, or the fit is at none of those found."""
    if "_other_peaks" in results:
        # (a fit by spacings, which has seen to it that it is the highest)
        model._other_peaks = tuple(results.pop("_other_peaks"))
        if model.maximum != "no finite maximum":
            model._n_optima = 1 + len(model._other_peaks)
        model._optima_of = np.array(results["params"], dtype=float)
        return
    peaks: "list[Top]" = results.pop("_peaks", None) or []
    out = _other_peaks_of(dist, model, results, peaks)
    model._other_peaks = out
    level = -float(results.get("_neg_ll", np.nan))
    looked = bool(out) or (
        len(peaks) == 1 and not higher(-peaks[0].log_likelihood, -level)
    )
    if looked and model.maximum != "no finite maximum":
        model._n_optima = 1 + len(out)
    model._optima_of = np.array(results["params"], dtype=float)


def _other_peaks_of(
    dist: Any, model: Any, results: dict, peaks: "list[Top]"
) -> "tuple[OtherPeak, ...]":
    """The ``peaks`` found that the fit of
    ``results`` is not at; none where it has no maximum. How far they are below
    it is by the package's own log-likelihood, with the weights as given, as
    ``neg_ll()`` is. Two peaks can be equally high, on whole ranges of data
    (``docs/proofs/equal_peaks.rst``), so one that is as good as the fit is
    listed as 0 below it, though its last digits may put it above. One that is
    higher by more is not listed: the fit is no peak above it."""
    if len(peaks) < 2 or model.maximum == "no finite maximum":
        return ()
    data, level = model.surv_data, -float(results["_neg_ll"])
    unit = mean_weight(data.n, data.w)
    out = []
    with np.errstate(all="ignore"):
        for one in others(peaks, results["params"], level):
            own = -float(dist._neg_ll_func(data, *one.params, 0.0, 0.0, 1.0))
            below = how_far_below(level, own)
            if below is not None:
                out.append(OtherPeak(one.params, below * unit))
    return tuple(sorted(out, key=lambda one: one.below))


def in_words(names: Any, params: Any) -> str:
    """``alpha = 36.23, beta = 0.9058``."""
    return ", ".join(f"{k} = {v:.4g}" for k, v in zip(names, params))


def from_entry(model_dict: dict) -> "tuple[OtherPeak, ...]":
    """The peaks of a saved model."""
    return tuple(
        OtherPeak(
            np.array(p["params"], dtype=float),
            float(p["below"]),
            float(p.get("gamma", 0.0)),
        )
        for p in model_dict.get("other_peaks") or ()
    )


def _with_an_offset(model: Any) -> bool:
    # (a regression has none)
    return bool(getattr(model, "offset", False))


def _names_of(model: Any) -> "list[str]":
    """The names of what a one-sample ``model`` has fitted, its offset too."""
    names = list(model.dist.parameter_names)
    return ["gamma", *names] if _with_an_offset(model) else names


def _all_of(model: Any, peak: OtherPeak) -> list:
    """What it fits, at ``peak``."""
    given = list(peak.params)
    return [peak.gamma, *given] if _with_an_offset(model) else given


def warn_of_a_near_one(
    model: Any,
    *,
    names: "Any | None" = None,
    params: "Any | None" = None,
    at: "Callable[[OtherPeak], Any] | None" = None,
    peaks: "tuple[OtherPeak, ...] | None" = None,
) -> None:
    """Warn of the highest of the other peaks (or of ``peaks``, some of them)
    where the data cannot tell it from the fit's: within the likelihood-ratio
    region of all the parameters at 95 %. A regression gives its ``names``,
    its ``params`` and those ``at`` a peak, in their order."""
    peaks = model._other_peaks if peaks is None else peaks
    if not peaks or maximum_warnings_quiet():
        return
    at = functools.partial(_all_of, model) if at is None else at
    names = _names_of(model) if names is None else names
    if params is None:
        gamma = getattr(model, "gamma", 0.0)
        params = _all_of(model, OtherPeak(model.params, 0.0, gamma))
    region = float(chdtri(len(names), 1.0 - LEVEL))
    near = [p for p in peaks if 2.0 * p.below < region]
    if not near:
        return
    first = near[0]
    more = len(near) - 1
    also = (
        ""
        if not more
        else f" ({more} more {'is' if more == 1 else 'are'} as near)"
    )
    advice = (
        "model.solution.compare() sets what each peak says side by side."
        if hasattr(model, "_compare_optima")
        else "see model.other_peaks, and compare what both say of the "
        "quantity you need."
    )
    # (a regression, with no ``method``, has them of its likelihood alone)
    spaced = getattr(model, "method", "MLE") == "MPS"
    solved = getattr(model, "_is_solved_uniform", None)
    solved = solved is not None and solved()
    of = "product of spacings" if spaced else "likelihood"
    if spaced:
        why = (
            "A likelihood ratio as small would not tell the two apart at "
            f"{LEVEL:.0%}. "
        )
        means = "A bootstrap's refits can end at either: "
    elif solved:
        # (which has no bounds, nor a likelihood region with a known level)
        why, means = "So little hardly tells the two apart: ", ""
    else:
        why = (
            f"That is inside the {LEVEL:.0%} likelihood region of the "
            "parameters, so the data do not rule it out. "
        )
        means = (
            "Standard errors, Wald bounds and one likelihood-ratio bound "
            "describe the fit's own peak alone: "
        )
    own, other = in_words(names, params), in_words(names, at(first))
    equal = [p for p in near if p.below <= AS_GOOD]
    if len(equal) == 1:
        # (which of the two the fit is at hangs on the last digits)
        said = (
            f"Two sets of {model.dist.name} parameters fit the data equally "
            f"well: {own}, where the fit is, and {other}, another peak of the "
            f"{of} that is as high{also}. The data do not say which"
        )
        said = f"{said}. {means}" if means else f"{said}: "
    elif equal:
        others = "; ".join(in_words(names, at(peak)) for peak in equal)
        said = (
            f"{1 + len(equal)} sets of {model.dist.name} parameters fit the "
            f"data equally well: {own}, where the fit is, and {others}, other "
            f"peaks of the {of} that are as high. The data do not say which"
        )
        said = f"{said}. {means}" if means else f"{said}: "
    else:
        value = "log" if spaced else "log-likelihood"
        said = (
            f"The data fit two sets of {model.dist.name} parameters nearly as "
            f"well. The fit is the better, {own}; the {of} has another peak "
            f"at {other}, whose {value} is only {first.below:.3g} "
            f"lower{also}. {why}{means}"
        )
    warnings.warn(
        f"{said}{advice}", UserWarning, stacklevel=caller_stacklevel()
    )


def _where_the_others_are(model: Any) -> str:
    from ._bound_ranges import can_be_listed

    if getattr(model, "_bound_ranges", None) and can_be_listed(model):
        return "model.solution.bounds() lists every piece."
    return "Take the values about the other peak as possible too."


def warn_if_left_out(
    model: Any,
    bounds: npt.ArrayLike,
    values: Callable[[Any], Any],
    what: str,
    alpha_ci: float,
    bound: str,
    rebuilt: "Callable[[OtherPeak], Any] | None" = None,
    names: "Any | None" = None,
    at: "Callable[[OtherPeak], Any] | None" = None,
) -> None:
    """Warn where the likelihood-ratio ``bounds`` leave out a peak that their
    own test does not reject: the values it keeps are then in more than one
    piece, and ``bounds`` are the piece of the fit. ``values`` gives what is
    bounded, of a model. A regression gives how a model is ``rebuilt`` at a
    peak, its ``names`` and the parameters ``at`` a peak, in their order."""
    if rebuilt is None:

        def rebuilt(peak: OtherPeak) -> Any:
            offset = {"gamma": peak.gamma} if _with_an_offset(model) else {}
            return model.dist.from_params(list(peak.params), **offset)

    at = functools.partial(_all_of, model) if at is None else at
    names = _names_of(model) if names is None else names
    peaks = model.other_peaks
    if not peaks:
        return
    tail = alpha_ci if bound == "two-sided" else 2.0 * alpha_ci
    if not 0 < tail < 1:
        return
    region = float(chdtri(1, tail))
    ends = np.asarray(bounds, dtype=float)
    pair = bound == "two-sided"
    ends = ends.reshape(-1, 2 if pair else 1)
    for peak in peaks:
        if not 2.0 * peak.below < region:
            continue
        with np.errstate(all="ignore"), ignoring_warnings():
            other = rebuilt(peak)
            there = np.asarray(values(other), dtype=float).reshape(-1)
        if there.size != len(ends):
            continue
        size = 1e-6 * np.maximum(np.abs(there), 1e-300)
        low = there < ends[:, 0] - size if bound != "upper" else False
        high = there > ends[:, -1] + size if bound != "lower" else False
        out = np.flatnonzero(low | high)
        if not out.size:
            continue
        i = int(out[0])
        place = "" if len(ends) == 1 else f" (in {out.size} of {len(ends)})"
        level = 1.0 - alpha_ci
        warnings.warn(
            f"This {level:.4g} likelihood-ratio bound on {what} leaves out "
            f"values that the data do not rule out{place}. The likelihood has "
            "another peak at "
            f"{in_words(names, at(peak))}, with a "
            f"log-likelihood {peak.below:.3g} below the fit's, where {what} "
            f"is {there[i]:.4g}. The values that the test keeps are in more "
            "than one piece, and the bound is the piece around the fit. "
            f"{_where_the_others_are(model)}",
            UserWarning,
            stacklevel=caller_stacklevel(),
        )
        return
