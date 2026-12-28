"""The best Uniform for data with censored rows, worked out by
:mod:`.uniform_search` and not searched for from a start: what the fit makes
of it, and what is refused. The theorems are in ``docs/proofs/uniform_any.rst``.
"""

from typing import TYPE_CHECKING, Any

import numpy as np

from surpyval.utils.maximum_proof import PROVEN_WITHIN
from surpyval.utils.no_maximum import NoFiniteMaximumError, no_maximum_refusal
from surpyval.utils.weights import mean_weight

from .._other_peaks import OtherPeak
from ._truncated_maximum import rows_of
from .direct_shape import DIRECT
from .uniform_search import Found, solve

if TYPE_CHECKING:
    from surpyval.utils.surpyval_data import SurpyvalData

#: The page of the theorems
PAGE = "proofs/uniform_any"

#: Why such a fit has no bound of any kind, and no standard error
NO_BOUND = (
    "the data have censored rows, for which the best ends of a Uniform are "
    "solved for, and how far off they can be is not worked out: its "
    "likelihood has corners there, and none of the usual limits holds"
)


def is_solved(
    dist: Any, data: "SurpyvalData", how: str, options: tuple, hr: float
) -> bool:
    """Whether a fit is solved here: a Uniform by maximum likelihood, with a
    censored row and with none of ``options`` (an offset, a limited share,
    zeros and fixed parameters).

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
    return bool(np.any(np.asarray(data.c) != 0)) and law()


def found_for(data: "SurpyvalData") -> Found:
    """The best Uniform for ``data``."""
    return solve(rows_of(data, (-np.inf, np.inf)))


def results_for(dist: Any, data: "SurpyvalData") -> dict:
    """The results of a fit that :func:`is_solved`; refused where no Uniform
    is the best, or none alone."""
    found = found_for(data)
    if found.level:
        raise NoFiniteMaximumError(
            no_maximum_refusal(
                dist.name,
                f"many Uniforms fit equally well ({found.toward})"
                if found.toward
                else "many Uniforms fit equally well",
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
