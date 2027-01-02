"""What is proven of the peaks of a likelihood with an offset that has no
highest point (:mod:`.no_ceiling`), whichever argument it is by
(:mod:`.offset_formula`, :mod:`.offset_profile`): for the refusal of data that
leave no peak at all, and for ``model.maximum_check()``.

What the data need
------------------
Let ``P(g)`` be the likelihood with the offset held at ``g`` and the other
parameters at their best. There is a peak exactly where ``P`` turns from rising
to falling at some ``g`` before the first failure. Where that failure is at a
known age, it rises in the end: without limit, as ``g`` closes on it, however
many units share it. (On inspection data it falls instead, without limit, so
the highest peak or the limit far out is the best of all.) So
where it rises from far below the data on (for a Gamma on complete data, where
they are skewed to the right), there is a peak exactly where it falls at some
offset. That is necessary and sufficient, and what the proofs decide: they
bound the slope of ``P`` over the whole range.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt
from autograd import hessian

from surpyval.utils.maximum_check import MaximumCheck
from surpyval.utils.maximum_proof import PROVEN_WITHIN
from surpyval.utils.no_maximum import no_maximum_refusal
from surpyval.utils.theorems import is_read
from surpyval.utils.weights import mean_weight

from ._truncated_maximum import first_known
from .concave import family_of
from .offset_formula import formula_peak, short_of_the_peak
from .offset_profile import Peak, highest_peak, is_read_here
from .offset_proof import seen_from
from .offset_shapes import SHAPES, Edge, best_edge
from .offset_windows_best import (
    LIMITS,
    best_in_windows,
    is_windowed,
    level_at,
    windowed_rows,
)

#: The law that each family tends to as its offset runs off
_FAR = {
    "Gamma_": "Normal",
    "LogNormal_": "Normal",
    "LogLogistic_": "Logistic",
    "Weibull_": "Gumbel",
}


#: The laws at the edges of the Weibulls with a shape of 1 or more
_LAWS = {
    "Exponential": "Exponential with an offset",
    "Gumbel": "Gumbel, the law that a Weibull tends to as its offset runs "
    "off,",
}


class OffsetVerdict(NamedTuple):
    """The peaks of a likelihood with an offset."""

    #: Those with a shape of ``least_shape`` or more
    peaks: int
    #: Whether it rises as the offset comes in from minus infinity
    rises: bool
    #: The highest peak, if there is one
    gamma: "float | None"
    params: "npt.NDArray | None"
    #: The most that the fit is below it, where that is shown (without a fit,
    #: that the peak as it is given here is)
    short_by: "float | None" = None
    #: All of them, the highest first, where each is known
    tops: "tuple[Peak, ...]" = ()
    #: The least that the log-likelihood of that fit is
    least: float = -np.inf
    #: 1 where peaks with a shape below that are not counted (data with late
    #: entry), else 0
    least_shape: float = 0.0
    #: Whether the highest of them or the family's limit far out is the best
    #: over every shape (:func:`first_is_known_by`)
    bounded: bool = False

    @property
    def which(self) -> str:
        """Which peaks are counted, in words: ``""`` for all."""
        return " with a shape (beta) of 1 or more" if self.least_shape else ""


def offset_verdict(
    dist: Any,
    data: Any,
    hr: float = 1.0,
    fitted: "tuple[float, npt.ArrayLike] | None" = None,
) -> "OffsetVerdict | None":
    """The peaks of the likelihood of ``dist`` with an offset, every parameter
    free, on ``data``; ``None`` where they are not known.

    Examples
    --------
    >>> from surpyval import Gamma, SurpyvalData, Weibull
    >>> from surpyval.univariate.parametric.fitters.offset_verdict import (
    ...     offset_verdict,
    ... )
    >>> data = SurpyvalData([55, 60, 70, 80, 95, 120, 140])
    >>> offset_verdict(Weibull, data).peaks, offset_verdict(Gamma, data).peaks
    (0, 0)
    """
    family = family_of(dist)
    if family == "Gamma_":
        found = formula_peak(dist, data) if hr == 1 else None
        if found is None:
            return None
        return OffsetVerdict(
            found.peaks, found.rises_from_the_limit, found.gamma, found.params
        )
    if family not in _FAR:
        return None
    all_ = highest_peak(dist, data, fitted, hr)
    if all_ is None:
        return None
    if not all_.peaks and not is_read(theorems_of(dist, data)):
        # (no data are refused on a proof that nobody has read)
        return None
    return OffsetVerdict(
        all_.peaks,
        all_.rises_from_the_limit,
        all_.gamma,
        all_.params,
        all_.short_by,
        all_.tops,
        all_.least,
        all_.least_shape,
        all_.bounded,
    )


def no_peak_refusal(dist: Any, data: Any, rises: bool) -> str:
    """The refusal of data proven to leave no peak, or with late entry none
    with a shape of 1 or more, with what is proven to be the best with such a
    shape, for a Weibull."""
    if first_is_known_by(data):
        return _the_limit_is_best(dist, data)
    first = float(np.min(data.x_o))
    held = "hold the offset at a value you know, fixed={'gamma': value}"
    edge = best_edge(dist, data) if theorems_of_shapes(data) else None
    late = bool(np.any(np.isfinite(data.tl_unique)))
    if late and family_of(dist) == "Weibull_":
        return _none_from_one_on(dist, edge, first, held)
    if edge is not None and edge.name == "Exponential":
        climbs = "keeps rising" if rises else "falls and then rises"
        return no_maximum_refusal(
            dist.name,
            f"with an offset it {climbs}, without limit, as gamma closes on "
            f"the first failure ({first:g}) with a beta below 1, and it is "
            "proven to have no peak at any offset before that",
            "Fit an Exponential with an offset, surpyval.Exponential.fit(..., "
            "offset=True), with the same data: no offset Weibull with a beta "
            "of 1 or more fits better, which is proven too. Or fit with "
            f"how='MPS' (maximum product of spacings), {held}, or fit without "
            "`offset=True`",
        )
    if rises:
        return no_maximum_refusal(
            dist.name,
            "with an offset it keeps rising, without limit, as gamma closes "
            f"on the first failure ({first:g}), and it is proven to have no "
            "peak at any offset before that",
            "Fit with how='MPS' (maximum product of spacings, the standard "
            f"remedy for an offset fit), {held}, or fit without `offset=True`",
        )
    far = _FAR[family_of(dist)]
    return no_maximum_refusal(
        dist.name,
        "with an offset it falls as gamma comes in from far below the data "
        "and then rises, without limit, as it closes on the first failure "
        f"({first:g}): it is proven to have no peak at any offset",
        f"Fit a {far}, the law that the {dist.name} tends to as gamma falls: "
        f"surpyval.{far}.fit(...), with the same data and without `offset`. "
        f"Or {held}, or fit without `offset=True`. For the search's own "
        "answer all the same, and likelihood-ratio bounds measured from "
        "that law, `from surpyval.utils.no_maximum import fit_anyway` and "
        "fit inside a `with` block of it",
    )


def _the_limit_is_best(dist: Any, data: Any) -> str:
    """The refusal of data on which the first failure is known by an age
    alone: the likelihood falls all the way as the offset comes in."""
    first = float(np.min(np.concatenate([data.x_l, data.x_ir])))
    return no_maximum_refusal(
        dist.name,
        "with an offset it falls all the way as gamma comes in from far below "
        f"the data to the first age by which a unit had failed ({first:g}), "
        "which is proven: the further out the offset, the better the fit",
        "Fit a Gumbel, the law that a Weibull tends to as gamma falls: "
        "surpyval.Gumbel.fit(...), with the same data and without `offset`. "
        "No offset Weibull fits better. Or hold the offset at a value you "
        "know, fixed={'gamma': value}, or fit without `offset=True`",
    )


def _none_from_one_on(
    dist: Any, edge: "Edge | None", first: float, held: str
) -> str:
    """The refusal of data with late entry."""
    instead = f"H{held[1:]}, or fit without `offset=True`"
    if edge is not None:
        options = ", offset=True" if edge.name == "Exponential" else ""
        what = "an Exponential with an offset"
        if edge.name == "Gumbel":
            what = "a Gumbel, the law that a Weibull tends to as gamma falls"
        instead = (
            f"Fit {what}, surpyval.{edge.name}.fit(...{options}), with the "
            "same data: no offset Weibull with a beta of 1 or more fits "
            f"better, which is proven too. Or {held}, or fit without "
            "`offset=True`"
        )
    return no_maximum_refusal(
        dist.name,
        "with an offset it rises without limit as gamma closes on the first "
        f"failure ({first:g}) with a beta below 1, and it is proven to have "
        "no peak with a beta of 1 or more at any offset before that (peaks "
        "with a beta below 1 are not looked for)",
        instead,
    )


def is_plain_offset(model: Any) -> bool:
    """Whether ``model`` has an offset and every parameter free, and no other
    option but a known hazard ratio."""
    # (imported here: it imports the fitters)
    from .._bootstrap import held_parameters

    return bool(model.offset) and not (
        model.lfp or model.zi or held_parameters(model)
    )


#: The page of the theorems that the peaks rest on
_PAGE = "proofs/offsets_mixtures"


def _named(numbers: "list[str]") -> str:
    *most, last = numbers
    return f"{_PAGE}: Theorems {', '.join(most)} and {last}"


def theorems_of(dist: Any, data: Any) -> str:
    """What the count of the peaks of a Weibull, LogNormal or LogLogistic
    rests on for ``data``."""
    if family_of(dist) == "Weibull_":
        return _named(_of_the_peaks(data))
    return _named(["8", "9", "10", "11"])


def _of_the_peaks(data: Any) -> "list[str]":
    """The theorems on the peaks of a Weibull."""
    pairs, by = bool(len(data.x_il)), bool(len(data.x_l))
    if np.any(np.isfinite(data.tl_unique)):
        return ["8", "8a", "9", "9a", "10a", "11", "11b"]
    if first_is_known_by(data):
        passed = ["9", "9a", "9b"] if pairs else ["9", "9b"]
        return ["8", *passed, "10a", "10b", "11", "11b"]
    if pairs:
        return ["8", "9", "9a", "9b", "10a", "11", "11b"]
    if by:
        return ["8", "9", "9b", "10", "11", "11b"]
    return ["8", "9", "10", "11"]


def first_is_known_by(data: Any) -> bool:
    """Whether a unit is known to have failed by an age before the first
    failure at a known one, as on inspection data."""
    known_by = np.concatenate([data.x_l, data.x_ir])
    exact = np.min(data.x_o, initial=np.inf)
    return bool(np.min(known_by, initial=np.inf) < exact)


def theorems_of_shapes(data: Any) -> str:
    """What the best with a shape of 1 or more rests on for ``data`` (the
    best of all where :func:`first_is_known_by`); ``""`` where somebody has
    still to read some of it."""
    numbers = _of_the_peaks(data)
    if not first_is_known_by(data):
        ranges = bool(len(data.x_il) or len(data.x_l))
        # (with ranges, for the best Exponential with an offset)
        numbers = [*(["2", "2a"] if ranges else []), *numbers, "11a"]
        numbers.sort(key=lambda name: (int(name.rstrip("ab")), name))
    named = _named(numbers)
    return named if is_read(named) else ""


def _among_shapes(
    peak: MaximumCheck,
    known: OffsetVerdict,
    edge: "Edge | None",
    beta: float,
    data: Any,
) -> MaximumCheck:
    """What is shown of a fit that is at the highest ``peak``, with the best
    ``edge`` of the Weibulls with a shape of 1 or more, or of all of them, if
    that is known: where the fit is higher it is the best of these."""
    named = theorems_of_shapes(data)
    if edge is None or known.short_by is None or not named:
        return peak
    # (a difference is stated with the weights as given)
    unit = mean_weight(data.n, data.w)
    law = _LAWS[edge.name]
    gap = max(known.short_by, edge.most - known.least)
    if gap <= PROVEN_WITHIN and beta < 1 and not edge.of_all:
        more = f"with a shape below 1 ({beta:.6g}), and no Weibull with one"
        return replace(
            peak,
            why=f"{peak.why}, {more} of 1 or more fits better",
            theorem=named,
        )
    if gap <= PROVEN_WITHIN:
        lower = (known.least - edge.most) * unit
        than = f"{lower:.3g} lower"
        if lower <= 0:
            than = "as good, to within a millionth"
        why = (
            f"{peak.why}, and the fit is at the highest; the best {law} is "
            f"{than}"
        )
        if edge.of_all:
            why += (
                ", and as the offset closes on the first age by which a unit "
                "is known to have failed the likelihood falls without limit"
            )
            # (it is highest at a peak where the limit is below one)
            exists = edge.most < known.least or None
            found = MaximumCheck.proven(gap * unit, why, exists=exists)
            return replace(found, theorem=named)
        why += (
            ". (With a shape below 1 the likelihood rises without limit as "
            "the offset closes on the first failure)"
        )
        found = MaximumCheck.proven(gap * unit, why, exists=None)
        return replace(found, region=SHAPES, theorem=named)
    if edge.least > known.least:
        by = (edge.least - known.least) * unit
        more = f"the best {law} is {by:.3g} higher"
        if edge.of_all:
            more += ", so no offset Weibull is the best"
        return replace(peak, why=f"{peak.why}; {more}", theorem=named)
    return peak


def check_offset(model: Any) -> MaximumCheck:
    """``maximum_check()`` of a fit with an offset: whether it is at the
    highest peak that there is before the first failure, and for a Weibull
    whether it is the best of all with a shape of 1 or more
    (:mod:`.offset_shapes`).

    Examples
    --------
    >>> from surpyval import Weibull
    >>> x = [12, 15, 17, 18, 20, 21, 22, 25, 26, 30, 35]
    >>> check = Weibull.fit(x, offset=True).maximum_check()
    >>> check.status, check.maximum_exists, check.region
    ('proven', False, 'all offset Weibulls with a shape (beta) of 1 or more')
    """
    if not is_plain_offset(model):
        return MaximumCheck.not_known(
            "the proof is for an offset with every parameter free, without a "
            "limited share or zeros"
        )
    model._ensure_surv_data()
    dist, data, hr = model.dist, model.surv_data, float(model.hr)
    at = np.append(float(model.gamma), np.asarray(model.params, dtype=float))
    if family_of(dist) == "Weibull_" and is_windowed(data):
        return check_in_windows(dist, data, hr, at)
    known = offset_verdict(dist, data, hr, (at[0], at[1:]))
    if known is None:
        return MaximumCheck.not_known(
            "the peaks of a likelihood with an offset are known only for a "
            "Gamma on failures alone, and for a Weibull, LogNormal and "
            "LogLogistic on failures, units still running and units found "
            "failed by an age after the first failure, without windows; and "
            "for a Weibull with units found failed by any age or between any "
            "two, or with failures and running units that entered late (`tl`)"
        )
    if not known.peaks or known.params is None:
        return MaximumCheck.not_known(
            f"the likelihood is proven to have no peak{known.which} at any "
            "offset before the first failure"
        )
    return check_of(dist, data, hr, known, at)


#: What the best with a shape of 1 or more rests on for data in windows
_IN_WINDOWS = ["11c", "11d", "11e", "11f", "11g", "11h"]


def check_in_windows(
    dist: Any,
    data: Any,
    hr: float,
    at: npt.NDArray,
    until: float = np.inf,
) -> MaximumCheck:
    """What is known of a Weibull's fit ``at`` an offset, a scale and a shape
    on data with right truncation, or with late entry and ranges: how it
    compares with the best of all with a shape of 1 or more
    (:mod:`.offset_windows_best`), of those with an offset below ``until``.

    Examples
    --------
    >>> from surpyval import Weibull
    >>> x = [12, 15, 17, 18, 19, 20, 21, 22, 23, 25]
    >>> tr = [20, 30, 32, 31, 34, 29, 35, 33, 37, 40]
    >>> check = Weibull.fit(x, tr=tr, offset=True).maximum_check()
    >>> check.status, check.region
    ('proven', 'all offset Weibulls with a shape (beta) of 1 or more')
    """
    best = best_in_windows(dist, data, hr, until=until)
    if best is not None and best.nothing:
        return replace(
            MaximumCheck.none(best.why), theorem=f"{_PAGE}: Theorem 11c"
        )
    if best is None or not best.settled:
        more = "" if best is None else f": {best.why}"
        return MaximumCheck.not_known(
            "the best offset Weibull with a shape (beta) of 1 or more could "
            f"not be settled on these data, which have windows{more}"
        )
    named, unit = _named(_IN_WINDOWS), mean_weight(data.n, data.w)
    fit = level_at(windowed_rows(data), at, hr)
    gap = max(best.most - float(fit.lo), 0.0)
    higher = best.level - float(fit.hi)
    why = (
        "bounds on the likelihood over cells of every offset before the "
        "first known failure and every shape of 1 or more, at any scale, "
        f"leave nothing higher than {_words_of(best)}"
    )
    if at[0] >= min(until, first_known(data)):
        return MaximumCheck.not_known(
            f"{why}; the fit's offset is on the first known failure, or past "
            "it, where its likelihood is not one to compare with that"
        )
    if gap <= PROVEN_WITHIN and at[2] >= 1:
        if best.params is None:
            why += ", and the fit is as good, to within a millionth"
        found = MaximumCheck.proven(gap * unit, why, exists=None)
        return replace(found, region=SHAPES, theorem=named)
    if gap <= PROVEN_WITHIN:
        return MaximumCheck.not_known(
            f"{why}, and the fit, with a shape below 1 ({at[2]:.6g}), is more "
            "likely than that; of shapes below 1 nothing is known"
        )
    if higher > PROVEN_WITHIN:
        found = MaximumCheck.beaten(best.params, higher * unit, why)
        return replace(found, theorem=named)
    return MaximumCheck.not_known(
        f"{why}; the fit is lower than that by {gap * unit:.3g} at most"
    )


def _words_of(best: Any) -> str:
    """The best of the Weibulls with an offset, as the end of a sentence."""
    if best.params is None:
        return (
            f"the best {LIMITS[best.name]}, which the best of these Weibulls "
            "come as close to as one likes"
        )
    gamma, alpha, beta = best.params
    return (
        f"the one with gamma = {gamma:.6g}, alpha = {alpha:.6g} and beta = "
        f"{beta:.6g}"
    )


def is_covered(dist: Any, data: Any, hr: float = 1.0) -> bool:
    """Whether the peaks of ``dist`` with an offset can be found on ``data``:
    whether they are among the families and the kinds of rows of
    :mod:`.offset_profile`."""
    return is_read_here(dist, data, hr)


def check_of(
    dist: Any, data: Any, hr: float, known: OffsetVerdict, at: npt.NDArray
) -> MaximumCheck:
    """What the peaks that are ``known`` show of the fit ``at`` an offset and
    parameters."""
    top = np.append(float(known.gamma or 0.0), np.asarray(known.params))

    # (without the units that were last seen before the offset, whose terms
    # are 0 but have no derivatives; its ages are from the offset)
    seen = seen_from(data, float(top[0]))

    def neg_ll(p: Any, rows: Any = data, start: float = 0.0) -> Any:
        return dist._neg_ll_func(rows, *p[1:], p[0] - start, 0.0, 1.0, hr=hr)

    with np.errstate(all="ignore"):
        by = float(neg_ll(at)) - float(neg_ll(top))
        H = np.full((3, 3), np.nan)
        if seen is not None:
            about = hessian(lambda p: neg_ll(p, seen, float(top[0])))
            H = np.asarray(about(top), dtype=float)
    off = at - top
    square = float(off @ H @ off)
    short = known.short_by
    if short is None and family_of(dist) == "Gamma_":
        short = short_of_the_peak(dist, data, float(at[0]), at[1:])
    why = (
        "bounds on the slope of the likelihood over every offset before the "
        f"first {'known ' if known.bounded else ''}failure find {known.peaks} "
        f"{'peak' if known.peaks == 1 else 'peaks'}{known.which}"
    )
    if short is not None and short <= PROVEN_WITHIN and np.isfinite(square):
        # (and what the place of the top is rounded by)
        distance = float(np.sqrt(max(square, 0.0))) + 1e-6
        found = MaximumCheck.peak(
            distance, why, "with the offset before the first failure"
        )
        if family_of(dist) == "Gamma_":
            return found
        found = replace(found, theorem=theorems_of(dist, data))
        edge = best_edge(dist, data, hr)
        return _among_shapes(found, known, edge, float(at[2]), data)
    if by > PROVEN_WITHIN:
        by *= mean_weight(data.n, data.w)
        return MaximumCheck.beaten(top, by, why)
    return MaximumCheck.not_known(why + ", but the fit is not shown to be it")
