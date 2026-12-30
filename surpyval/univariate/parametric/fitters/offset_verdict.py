"""What is proven of the peaks of a likelihood with an offset that has no
highest point (:mod:`.no_ceiling`), whichever argument it is by
(:mod:`.offset_formula`, :mod:`.offset_profile`): for the refusal of data that
leave no peak at all, and for ``model.maximum_check()``.

What the data need
------------------
Let ``P(g)`` be the likelihood with the offset held at ``g`` and the other
parameters at their best. There is a peak exactly where ``P`` turns from rising
to falling at some ``g`` before the first failure. In the end it always rises:
without limit, as ``g`` closes on that failure, however many units share it. So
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

from .concave import family_of
from .offset_formula import formula_peak, short_of_the_peak
from .offset_profile import Peak, highest_peak, is_read_here
from .offset_proof import seen_from
from .offset_shapes import SHAPES, Edge, best_edge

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
    return OffsetVerdict(
        all_.peaks,
        all_.rises_from_the_limit,
        all_.gamma,
        all_.params,
        all_.short_by,
        all_.tops,
        all_.least,
    )


def no_peak_refusal(dist: Any, data: Any, rises: bool) -> str:
    """The refusal of data proven to leave no peak, with what is proven to be
    the best with a shape of 1 or more, for a Weibull."""
    first = float(np.min(data.x_o))
    held = "hold the offset at a value you know, fixed={'gamma': value}"
    edge = best_edge(dist, data) if _theorems_of_shapes(data) else None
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


def is_plain_offset(model: Any) -> bool:
    """Whether ``model`` has an offset and every parameter free, and no other
    option but a known hazard ratio."""
    # (imported here: it imports the fitters)
    from .._bootstrap import held_parameters

    return bool(model.offset) and not (
        model.lfp or model.zi or held_parameters(model)
    )


#: What the peaks of a Weibull, LogNormal and LogLogistic rest on
COVER = "proofs/offsets_mixtures: Theorems 8, 9, 10 and 11"
#: And that a Weibull is the best with a shape of 1 or more
_SHAPES = "proofs/offsets_mixtures: Theorems 8, 9, 10, 11 and 11a"
#: With units found failed, for the best Exponential with an offset
_SHAPES_BY = "proofs/offsets_mixtures: Theorems 2, 2a, 8, 9, 10, 11 and 11a"


def _theorems_of_shapes(data: Any) -> str:
    """What the best with a shape of 1 or more rests on for ``data``; ``""``
    where somebody has still to read some of it."""
    named = _SHAPES_BY if np.asarray(data.x_l).size else _SHAPES
    return named if is_read(named) else ""


def _among_shapes(
    peak: MaximumCheck,
    known: OffsetVerdict,
    edge: "Edge | None",
    beta: float,
    data: Any,
) -> MaximumCheck:
    """What is shown of a fit that is at the highest ``peak``, with the best
    ``edge`` of the Weibulls with a shape of 1 or more, if that is known:
    where the fit is higher it is the best of all of these."""
    named = _theorems_of_shapes(data)
    if edge is None or known.short_by is None or not named:
        return peak
    # (a difference is stated with the weights as given)
    unit = mean_weight(data.n, data.w)
    law = _LAWS[edge.name]
    gap = max(known.short_by, edge.most - known.least)
    if gap <= PROVEN_WITHIN and beta < 1:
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
        found = MaximumCheck.proven(
            gap * unit,
            f"{peak.why}, and the fit is at the highest; the best {law} is "
            f"{than}. (With a shape below 1 the likelihood rises without "
            "limit as the offset closes on the first failure)",
            exists=None,
        )
        return replace(
            found,
            region=SHAPES,
            theorem=named,
        )
    if edge.least > known.least:
        by = (edge.least - known.least) * unit
        more = f"the best {law} is {by:.3g} higher"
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
    known = offset_verdict(dist, data, hr, (at[0], at[1:]))
    if known is None:
        return MaximumCheck.not_known(
            "the peaks of a likelihood with an offset are known only for a "
            "Gamma on failures alone, and for a Weibull, LogNormal and "
            "LogLogistic on failures, units still running and units found "
            "failed by an age after the first failure, without windows"
        )
    if not known.peaks or known.params is None:
        return MaximumCheck.not_known(
            "the likelihood is proven to have no peak at any offset before "
            "the first failure"
        )
    return check_of(dist, data, hr, known, at)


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
        f"first failure find {known.peaks} "
        f"{'peak' if known.peaks == 1 else 'peaks'}"
    )
    if short is not None and short <= PROVEN_WITHIN and np.isfinite(square):
        # (and what the place of the top is rounded by)
        distance = float(np.sqrt(max(square, 0.0))) + 1e-6
        found = MaximumCheck.peak(
            distance, why, "with the offset before the first failure"
        )
        if family_of(dist) == "Gamma_":
            return found
        found = replace(found, theorem=COVER)
        edge = best_edge(dist, data, hr)
        return _among_shapes(found, known, edge, float(at[2]), data)
    if by > PROVEN_WITHIN:
        by *= mean_weight(data.n, data.w)
        return MaximumCheck.beaten(top, by, why)
    return MaximumCheck.not_known(why + ", but the fit is not shown to be it")
