"""The best Uniform for data with censored rows, worked out by
:mod:`.uniform_search` and not searched for from a start: what the fit makes
of it, and what is refused. The theorems are in
``docs/proofs/uniform_any.rst``.
"""

from dataclasses import replace
from typing import TYPE_CHECKING, Any

import numpy as np

from surpyval.utils.aliases import own_name
from surpyval.utils.asked_fit import is_asked_for
from surpyval.utils.maximum_check import MaximumCheck
from surpyval.utils.maximum_proof import PROVEN_WITHIN
from surpyval.utils.no_maximum import NoFiniteMaximumError, no_maximum_refusal
from surpyval.utils.weights import mean_weight

from .._maximum_exists import rounding_share
from .._other_peaks import OtherPeak
from ._truncated_maximum import Rows, _every_row, _same_ages
from .direct_shape import DIRECT
from .uniform_search import WORK, Found, solve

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
    apart = high - low
    if not apart > 0:
        # (all at one age: the next end is what they are measured by)
        ends = np.concatenate(rows[:4])
        off = np.abs(ends[np.isfinite(ends)] - low)
        apart = float(np.min(off[off > 0], initial=np.inf))
    away = _FAR_OFF * apart
    first, last = low - away, high + away
    start, tl = (
        np.where(v < first, -np.inf, v) for v in (rows.start, rows.tl)
    )
    end, tr = (np.where(v > last, np.inf, v) for v in (rows.end, rows.tr))
    return rows._replace(start=start, end=end, tl=tl, tr=tr)


def _is_absurd(found: Found, data: "SurpyvalData") -> bool:
    """Whether the best law found is so far beyond the rows that it is a
    point on the way to a limit."""
    a, b, _ = found.peaks[0]
    ends = np.concatenate(_rows(data)[:4])
    ends = ends[np.isfinite(ends)]
    return bool(b - a > 1e6 * np.ptp(ends)) and np.ptp(ends) > 0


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
        bends = np.linalg.eigvalsh(inside)
        if not np.max(bends) < -1e-12 * np.max(np.abs(bends)):
            # (level along some line but for rounding)
            break
        step = np.zeros(2)
        step[free] = np.linalg.solve(inside, -slope[free])
        if np.max(np.abs(step)) > 1e-3 * wide:
            break
        at = at + step
        if np.max(np.abs(step)) <= 1e-15 * wide:
            break
    return float(at[0]), float(at[1])


def _rows(data: "SurpyvalData") -> Rows:
    # (a law placed freely along the ages can tell two that differ in their
    # last digits but one)
    rows, says = _every_row(data, (-np.inf, np.inf), False)
    # (far ends first: beside a range as wide two ages are one but for
    # rounding that are not)
    rows = _without_far_ends(rows.where(says))
    says = rows.exact | (rows.start > rows.tl) | (rows.end < rows.tr)
    return _same_ages(rows.where(says), rounding_share("age"))


def found_for(data: "SurpyvalData", budget: float = WORK) -> Found:
    """The best Uniform for ``data``."""
    rows = _rows(data)
    found = solve(rows, budget)
    if not found.peaks or found.theorems == "Theorem 4":
        # (the root of one equation has its digits: large counts would take
        # some of them away again)
        return found
    a, b, top = found.peaks[0]
    with np.errstate(all="ignore"):
        nearer = _sharpened(rows, a, b)
        least = _value(rows, a, b) - 1e-13 * np.sum(rows.n)
        if _value(rows, *nearer) >= least:
            a, b = nearer
    return found._replace(peaks=((a, b, top), *found.peaks[1:]))


def results_for(dist: Any, data: "SurpyvalData") -> dict:
    """The results of a fit that :func:`is_solved`; refused where no Uniform
    is the best, or none alone."""
    found = found_for(data)
    if found.level and found.exists is False:
        # (so far out that the laws there differ by rounding alone, and every
        # one is below the limit)
        wide = "an ever wider Uniform"
        found = found._replace(level=False, toward=found.toward or wide)
    if found.level:
        a, b, _ = found.peaks[0]
        one = f", the one from {a:.6g} to {b:.6g} among them"
        raise NoFiniteMaximumError(
            no_maximum_refusal(
                dist.name,
                "a whole stretch of answers fits equally well"
                + (one if np.isfinite(b - a) else ""),
                "Provide more units, or units seen at other ages, or fit "
                "another distribution",
                "has no single best answer",
            )
        )
    if (
        found.exists is not True
        and not found.toward
        and _is_absurd(found, data)
    ):
        found = found._replace(toward="an ever wider Uniform")
    if found.toward:
        # (where it is not shown that no law is as high, none was found)
        raise NoFiniteMaximumError(
            no_maximum_refusal(
                dist.name,
                f"it is highest towards {found.toward}, and no Uniform "
                f"{'is' if found.exists is False else 'was found'} as likely",
                "Provide more failures at known ages, or fit another "
                "distribution",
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
    if own_name(model.dist) != "Uniform" or model.data is None:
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


def read_off_by(model: Any) -> str:
    """The theorem by which the ends of a Uniform ``model`` are the first and
    the last of its failures, ``""`` for any other: Theorem 1 of failures
    alone, Theorem 2 with a limited share."""
    if own_name(model.dist) != "Uniform" or model.method != "MLE":
        return ""
    if getattr(model, "optimizer", "") != "closed-form":
        return ""
    return f"{PAGE}: Theorem {2 if model.lfp else 1}"


def one_peak_by(data: "SurpyvalData") -> str:
    """The theorem by which the likelihood of a Uniform on ``data`` has one
    peak at most, ``""`` where none says so.

    Examples
    --------
    >>> from surpyval import SurpyvalData
    >>> from surpyval.univariate.parametric.fitters import direct_uniform
    >>> data = SurpyvalData([3, 5, 9, 12], c=[0, 0, 0, 1])
    >>> direct_uniform.one_peak_by(data)
    'proofs/uniform_any: Theorem 3'
    """
    rows = _rows(data)
    start, exact = rows.start, rows.exact
    late, shut = np.isfinite(rows.tl), np.isfinite(rows.tr)
    if not np.any(late | shut):
        return f"{PAGE}: Theorem 3"
    if not np.any(exact):
        return ""
    # (or the mirror image of these rows)
    running = not np.any(shut) and np.all(exact | np.isposinf(rows.end))
    found = not np.any(late) and np.all(exact | np.isneginf(start))
    early = running and np.all(rows.tl <= np.min(start[exact]))
    early = early or (found and np.all(rows.tr >= np.max(start[exact])))
    return f"{PAGE}: Theorem 4" if early else ""


def check(model: Any) -> MaximumCheck:
    """``maximum_check()`` of a Uniform solved here that was not proven to be
    the best: with ten times the work of the fit."""
    data = model.surv_data
    unit = mean_weight(data.n, data.w)
    top = -float(model.neg_ll()) / unit
    found = found_for(data, 10.0 * WORK)
    if not found.peaks:
        return MaximumCheck.not_known(found.why)
    a, b, best = found.peaks[0]
    level = 1e-9 * max(1.0, abs(top))
    if best > top + level:
        return MaximumCheck.beaten(
            np.array([a, b]), (best - top) * unit, "a better one was found"
        )
    gap = max(found.gap, 0.0) * unit
    if found.exists is not True or gap > PROVEN_WITHIN * unit:
        shown = f"nothing is higher than the fit by more than {gap:.3g}"
        why = f"{found.why}: {shown}" if found.why else shown
        return MaximumCheck.not_known(why)
    answer = MaximumCheck.proven(
        gap, "the best answer was worked out directly, and the fit is at it"
    )
    return replace(answer, theorem=f"{PAGE}: {found.theorems}")
