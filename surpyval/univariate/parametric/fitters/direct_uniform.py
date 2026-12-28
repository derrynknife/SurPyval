"""The best Uniform for data with censored rows, worked out by
:mod:`.uniform_search` and not searched for from a start: what the fit makes
of it, and what is refused. The theorems are in
``docs/proofs/uniform_any.rst``.
"""

from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np

from surpyval.utils.asked_fit import is_asked_for
from surpyval.utils.maximum_proof import PROVEN_WITHIN
from surpyval.utils.no_maximum import NoFiniteMaximumError, no_maximum_refusal
from surpyval.utils.weights import mean_weight

from .._other_peaks import OtherPeak
from ._truncated_maximum import Rows, rows_of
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


#: How many times as far away as the ages are apart an end is that stands for
#: none
_FAR_OFF = 1e9


def _without_far_ends(rows: Rows) -> Rows:
    """``rows`` with no end where one is so far away (1e18, say) that it was
    written for none: beside it the ages lose their digits, and the
    likelihood is the same for every law that does not reach so far."""
    both = np.stack(rows[:2])
    size = np.where(np.isfinite(both), np.abs(both), np.inf)
    near = both[np.argmin(size, axis=0), np.arange(len(rows.n))]
    near = near[np.isfinite(near)]
    if not len(near):
        return rows
    low, high = float(np.min(near)), float(np.max(near))
    away = _FAR_OFF * ((high - low) or max(abs(low), 1e-300))
    first, last = low - away, high + away
    start, tl = (
        np.where(v < first, -np.inf, v) for v in (rows.start, rows.tl)
    )
    end, tr = (np.where(v > last, np.inf, v) for v in (rows.end, rows.tr))
    return rows._replace(start=start, end=end, tl=tl, tr=tr)


def _value(rows: Rows, a: float, b: float) -> float:
    """The log-likelihood of ``[a, b]``, ``nan`` where it has none."""
    start, end, tl, tr, n, exact = rows
    inside = np.minimum(end, b) - np.maximum(start, a)
    window = np.minimum(tr, b) - np.maximum(tl, a)
    return float(np.sum(n * np.log(np.where(exact, 1.0, inside) / window)))


def _sharpened(rows: Rows, a: float, b: float) -> "tuple[float, float]":
    """``(a, b)``, the place of a peak to some digits, to nearly all of them.
    An end that is an age of the rows, but for rounding, is that age; one
    between two ages is where the slope there is 0 (Theorem 6), by Newton's
    steps."""
    ages = np.concatenate(rows[:4])
    ages = np.unique(ages[np.isfinite(ages)])
    wide = b - a
    at = np.array([a, b])
    near = np.array([ages[int(np.argmin(np.abs(ages - v)))] for v in at])
    held = np.abs(near - at) <= 1e-7 * wide
    at = np.where(held, near, at)
    if held.all():
        return float(at[0]), float(at[1])
    start, end, tl, tr, n, exact = rows
    ranged = ~exact
    for _ in range(20):
        low, high = at
        slope, bend = np.zeros(2), np.zeros((2, 2))
        for first, last, some, w in (
            (start, end, ranged, n),
            (tl, tr, np.ones(len(n), bool), -n),
        ):
            # (how the length changes with a and with b)
            by = np.stack([-1.0 * (first < low), 1.0 * (last > high)])
            size = np.minimum(last, high) - np.maximum(first, low)
            size = np.where(some, size, 1.0)
            by = np.where(some, by, 0.0)
            slope += (by / size) @ w
            bend -= (by / size**2 * w) @ by.T
        free = ~held
        inside = bend[np.ix_(free, free)]
        if not np.all(np.isfinite(inside)):
            break
        if not np.all(np.linalg.eigvalsh(inside) < 0):
            break
        step = np.zeros(2)
        step[free] = np.linalg.solve(inside, -slope[free])
        if np.max(np.abs(step)) > 1e-3 * wide:
            break
        at = at + step
        if np.max(np.abs(step)) <= 1e-15 * wide:
            break
    return float(at[0]), float(at[1])


def found_for(data: "SurpyvalData") -> Found:
    """The best Uniform for ``data``."""
    rows = _without_far_ends(rows_of(data, (-np.inf, np.inf)))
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
    top = found.log_likelihood
    a, b = found.a, found.b
    with np.errstate(all="ignore"):
        nearer = _sharpened(rows, a, b)
        if _value(rows, *nearer) >= _value(rows, a, b) - 1e-13 * np.sum(n):
            a, b = nearer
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
