"""The best Uniform for data with censored rows, worked out by
:mod:`.uniform_search` and not searched for from a start: what the fit makes
of it, and what is refused. The theorems are in ``docs/proofs/uniform_any.rst``.
"""

from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np

from surpyval.utils.asked_fit import is_asked_for
from surpyval.utils.maximum_proof import PROVEN_WITHIN
from surpyval.utils.no_maximum import NoFiniteMaximumError, no_maximum_refusal
from surpyval.utils.weights import mean_weight

from .._other_peaks import OtherPeak
from ._truncated_maximum import rows_of
from .direct_shape import DIRECT
from .uniform_search import search

if TYPE_CHECKING:
    from surpyval.utils.surpyval_data import SurpyvalData

#: The page of the theorems
PAGE = "proofs/uniform_any"

#: Why such a fit has no bound of any kind, and no standard error
NO_BOUND = (
    "of a Uniform fitted to censored rows only the estimates are known, as "
    "its likelihood has corners at the best ends, where none of the usual "
    "limits holds. Use the estimates alone (sf, qf, mean), or fit another "
    "distribution for a bound"
)


class Found(NamedTuple):
    """What the rows say of the best Uniform: the ``peaks``, each ``(a, b,
    log-likelihood)``, the best first; ``toward``, what the likelihood rises
    to where no Uniform is the best; whether one ``exists`` (``None``: not
    known); whether many are equally good (``level``); how much higher another
    can be at most (``gap``); and the ``theorems`` that say so."""

    peaks: "tuple[tuple[float, float, float], ...]"
    toward: str
    exists: "bool | None"
    level: bool
    gap: float
    theorems: str


def is_solved(
    dist: Any, data: "SurpyvalData", how: str, options: tuple, hr: float
) -> bool:
    """Whether a fit is solved here: a Uniform by maximum likelihood, with a
    censored row and with none of ``options`` (an offset, a limited share,
    zeros and fixed parameters), asked for by the user. (A Uniform inside
    another model, a mixture or a regression, is refused such rows as it was:
    nothing is known of that model's own answer.)

    Examples
    --------
    >>> from surpyval import SurpyvalData, Uniform
    >>> from surpyval.univariate.parametric.fitters import direct_uniform
    >>> plain = (False, False, False, None)
    >>> data = SurpyvalData([3, 5, 9, 12], c=[0, 0, 0, 1])
    >>> direct_uniform.is_solved(Uniform, data, "MLE", plain, 1.0)
    True
    """
    law = getattr(dist, "_has_the_uniform_law", None)
    if law is None or how != "MLE" or hr != 1 or any(options):
        return False
    if not np.any(np.asarray(data.c) != 0) or not is_asked_for(dist):
        return False
    return bool(law())


def found_for(data: "SurpyvalData") -> Found:
    """The best Uniform for ``data``."""
    rows = rows_of(data, (-np.inf, np.inf))
    known, n = rows.exact, rows.n
    if not len(n):
        return Found((), "", True, True, 0.0, "")
    first = float(np.min(np.where(known, rows.start, rows.end)))
    last = float(np.max(np.where(known, rows.end, rows.start)))
    spike = f"a law with every failure ever closer to {first:g}"
    if last < first:
        held = f"every one from {last:g} to {first:g}"
        return Found((), held, True, True, 0.0, "Theorem 3")
    at_end = known & (rows.start == first) & (rows.tr == first)
    at_start = known & (rows.end == last) & (rows.tl == last)
    if last == first and known.any() or at_end.any() or at_start.any():
        spike = (
            spike
            if not at_start.any()
            else spike.replace(f"{first:g}", f"{last:g}")
        )
        return Found((), spike, False, False, 0.0, "Theorem 3")
    if last == first:
        near = (
            f"every narrow one about {first:g} with the same share before it"
        )
        return Found((), near, True, True, 0.0, "Theorem 3")
    found = search(*rows[:4], known, n)
    a, b, top = found.a, found.b, found.log_likelihood
    return Found(((a, b, top),), "", None, False, found.gap, "")


def results_for(dist: Any, data: "SurpyvalData") -> dict:
    """The results of a fit that :func:`is_solved`; refused where no Uniform
    is the best, or none alone."""
    found = found_for(data)
    if found.level:
        raise NoFiniteMaximumError(
            no_maximum_refusal(
                dist.name,
                (
                    f"many Uniforms fit equally well ({found.toward})"
                    if found.toward
                    else "many Uniforms fit equally well"
                ),
                "Provide more units, or units seen at other ages, or fix an "
                "end with `fixed={'a': ...}` or `fixed={'b': ...}`",
                "has no single best answer",
            )
        )
    if found.exists is False or not found.peaks:
        raise NoFiniteMaximumError(
            no_maximum_refusal(
                dist.name,
                f"it keeps rising towards {found.toward}, which no Uniform "
                "reaches",
                "Provide more failures at known ages, or fix an end with "
                "`fixed={'a': ...}` or `fixed={'b': ...}`",
            )
        )

    def level(params: Any) -> float:
        with np.errstate(all="ignore"):
            return -float(dist._neg_ll_func(data, *params, 0.0, 0.0, 1.0))

    params = np.array(found.peaks[0][:2], dtype=float)
    top = level(params)
    if not np.isfinite(top):
        raise ArithmeticError(
            f"The best {dist.name} for these data is out of the range of the "
            "numbers. Give the ages in another unit of time."
        )
    others = [np.array(peak[:2], dtype=float) for peak in found.peaks[1:]]
    # (with weights as they are given, as the model's own)
    unit = mean_weight(data.n, data.w)
    peaks = [OtherPeak(at, max(top - level(at), 0.0) * unit) for at in others]
    proven = found.exists is True and found.gap <= PROVEN_WITHIN
    return {
        "params": params,
        "gamma": 0.0,
        "f0": 0.0,
        "lfp_p": 1.0,
        "_neg_ll": -top,
        "log_likelihood": top,
        "_covariance": None,
        "hess_inv": None,
        "res": None,
        "optimizer": DIRECT,
        "maximum_gap": found.gap if proven else None,
        # (so that nothing is searched for after it)
        "_proven": True,
        "_other_peaks": tuple(sorted(peaks, key=lambda one: one.below)),
        "_solved_uniform": found,
    }


def solution_of(model: Any) -> "Found | None":
    """What was found for the fitted ``model``; ``None`` where it is not a
    Uniform solved here. (Of a model that was read back it is worked out
    again.)"""
    if model.dist.name != "Uniform" or model.data is None:
        return None
    if model.method != "MLE" or getattr(model, "optimizer", "") != DIRECT:
        return None
    if model._solved_uniform is None:
        model._ensure_surv_data()
        model._solved_uniform = found_for(model.surv_data)
    return model._solved_uniform


def theorem_of(model: Any) -> str:
    """The theorems by which the solved ``model`` is the best, ``""`` for any
    other."""
    found = solution_of(model)
    return f"{PAGE}: {found.theorems}" if found and found.theorems else ""
