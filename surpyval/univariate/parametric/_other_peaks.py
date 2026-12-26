"""The other peaks of the likelihood that a fit maximised
(``Parametric.other_peaks``), and what is said of them: at the fit, where one
is nearly as high, and at a likelihood-ratio bound that leaves out a piece of
its region around one.

They are found for the families whose likelihood has one best second parameter
at each value of the first (:mod:`.fitters._one_curve`)."""

import warnings
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt
from scipy.stats import chi2

from surpyval.utils.no_maximum import maximum_warnings_quiet
from surpyval.utils.warnings import caller_stacklevel, ignoring_warnings
from surpyval.utils.weights import mean_weight

from .fitters._one_curve import Top, others

#: The level of the region that a peak is told of within, at the fit.
_LEVEL = 0.95


#: Whether the fits now made are only starts of another (:func:`as_a_start`).
_A_START: ContextVar[bool] = ContextVar("a_start_of_a_fit", default=False)


@contextmanager
def as_a_start() -> Iterator[None]:
    """For the fits that only give another fit its start: nothing is said of
    their own likelihood's other peaks, as it is not the user's model."""
    token = _A_START.set(True)
    try:
        yield
    finally:
        _A_START.reset(token)


class OtherPeak(NamedTuple):
    """A peak of the likelihood that is not the fit's: its ``params``, in the
    order of the fit's own, and how far its log-likelihood is ``below`` that
    of the fit.

    Examples
    --------
    >>> from surpyval.univariate.parametric._other_peaks import OtherPeak
    >>> OtherPeak([12.0, 3.5], 0.7).below
    0.7
    """

    params: npt.NDArray
    below: float


def other_peaks_of(
    maximum: str, results: dict, n: Any, w: Any
) -> "tuple[OtherPeak, ...]":
    """The peaks found (``results["_peaks"]``, taken out) that the fit of
    ``results`` is not at; none where it has no ``maximum``. How far they are
    below it is of the log-likelihood with the weights ``w`` as given, as
    ``neg_ll()`` is."""
    peaks: "list[Top]" = results.pop("_peaks", None) or []
    if not peaks or maximum == "no finite maximum":
        return ()
    level = -float(results["_neg_ll"])
    unit = mean_weight(n, w)
    return tuple(
        OtherPeak(one.params, (level - one.log_likelihood) * unit)
        for one in others(peaks, results["params"], level)
    )


def in_words(names: Any, params: Any) -> str:
    """``alpha = 36.23, beta = 0.9058``."""
    return ", ".join(f"{k} = {v:.4g}" for k, v in zip(names, params))


def to_entry(peaks: "tuple[OtherPeak, ...]") -> dict:
    """The entry of a saved model: none where there is no other peak."""
    if not peaks:
        return {}
    saved = [
        {"params": np.asarray(p.params).tolist(), "below": float(p.below)}
        for p in peaks
    ]
    return {"other_peaks": saved}


def from_entry(model_dict: dict) -> "tuple[OtherPeak, ...]":
    """The peaks of a saved model."""
    return tuple(
        OtherPeak(np.array(p["params"], dtype=float), float(p["below"]))
        for p in model_dict.get("other_peaks") or ()
    )


def warn_of_a_near_one(
    model: Any,
    names: "Any | None" = None,
    params: "Any | None" = None,
    at: "Callable[[OtherPeak], Any]" = lambda peak: peak.params,
) -> None:
    """Warn of the highest of the other peaks where the data cannot tell it
    from the fit's: within the likelihood-ratio region of all the parameters
    at 95 %. A regression gives its ``names``, its ``params`` and those ``at``
    a peak, in their order."""
    if not model.other_peaks or maximum_warnings_quiet() or _A_START.get():
        return
    names = model.dist.parameter_names if names is None else names
    params = model.params if params is None else params
    region = float(chi2.ppf(_LEVEL, len(names)))
    near = [p for p in model.other_peaks if 2.0 * p.below < region]
    if not near:
        return
    first = near[0]
    more = len(near) - 1
    also = (
        ""
        if not more
        else f" ({more} more {'is' if more == 1 else 'are'} as near)"
    )
    warnings.warn(
        f"The data fit two sets of {model.dist.name} parameters nearly as "
        f"well. The fit is the better, {in_words(names, params)}; the "
        f"likelihood has another peak at {in_words(names, at(first))}, "
        f"whose log-likelihood is only {first.below:.3g} lower{also}. That is "
        f"inside the {_LEVEL:.0%} likelihood region of the parameters, so the "
        "data do not rule it out. Standard errors, Wald bounds and one "
        "likelihood-ratio bound describe the fit's own peak alone: see "
        "model.other_peaks, and compare what both say of the quantity you "
        "need.",
        UserWarning,
        stacklevel=caller_stacklevel(),
    )


def warn_if_left_out(
    model: Any,
    bounds: npt.ArrayLike,
    values: Callable[[Any], Any],
    what: str,
    alpha_ci: float,
    bound: str,
    rebuilt: "Callable[[OtherPeak], Any] | None" = None,
    names: "Any | None" = None,
    at: "Callable[[OtherPeak], Any]" = lambda peak: peak.params,
) -> None:
    """Warn where the likelihood-ratio ``bounds`` leave out a peak that their
    own test does not reject: the values it keeps are then in more than one
    piece, and ``bounds`` are the piece of the fit. ``values`` gives what is
    bounded, of a model. A regression gives how a model is ``rebuilt`` at a
    peak, its ``names`` and the parameters ``at`` a peak, in their order."""
    if rebuilt is None:

        def rebuilt(peak: OtherPeak) -> Any:
            return model.dist.from_params(list(peak.params))

    names = model.dist.parameter_names if names is None else names
    peaks = model.other_peaks
    if not peaks:
        return
    tail = alpha_ci if bound == "two-sided" else 2.0 * alpha_ci
    if not 0 < tail < 1:
        return
    region = float(chi2.ppf(1.0 - tail, 1))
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
            "than one piece, and the bound is the piece around the fit. Take "
            "the values about the other peak as possible too.",
            UserWarning,
            stacklevel=caller_stacklevel(),
        )
        return
