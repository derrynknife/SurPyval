"""Whether a one-sample likelihood has a highest value, asked of a fitted
model (``model.maximum_exists``).

The proofs are those that a fit is refused by, before its search:
``_maximum_exists`` for data without windows and
``fitters._truncated_maximum`` for data with them. Each says that there is a
maximum, that there is none, or which simpler law a member has to be more
likely than. A fitted member that is more likely than that law proves that
there is a maximum, though not that it is the highest member.
"""

from dataclasses import replace
from typing import Any

import numpy as np

from surpyval.utils.maximum_check import Existence, MaximumCheck
from surpyval.utils.maximum_proof import PROVEN_WITHIN
from surpyval.utils.silent_rows import telling
from surpyval.utils.theorems import is_read
from surpyval.utils.weights import mean_weight

from ._bootstrap import _fixed
from ._maximum_exists import (
    _GATHER_OR_FLATTEN,
    _POSITION_SPREAD,
    Answer,
    failure_ranges,
    read_data,
)
from ._maximum_on_request import theorem_of
from ._start_stop import joined_rows
from .fitters import direct_uniform, solved_peaks
from .fitters._curve_ceiling import (
    an_end_is_far_off,
    ceiling_above,
    is_there_a_best,
)
from .fitters._logistic_peaks import ages_of
from .fitters._one_curve import curve_of, peaks_of
from .fitters._truncated_maximum import (
    best_limit,
    limits_bound,
    truncated_rows,
    windows_decide,
    windows_prove_none,
)
from .fitters.concave import coordinates, kinds_of_data
from .fitters.direct_shape import DIRECT
from .fitters.direct_shape import solve as solved_directly
from .fitters.no_ceiling import (
    mixture_has_no_ceiling,
    offset_has_no_ceiling,
)
from .fitters.offset_verdict import theorems_of_shapes
from .fitters.one_peak import has_one_peak
from .fitters.share_proof import by_tangents
from .fitters.windowed_check import (
    against_the_limit,
    theorem,
    theorem_of_none,
)

_ROWS_SAY = "the data rule out every edge that the family could run to"
_BEATS = (
    "the fit is more likely than every simpler law that the family tends to"
)

_EQUAL = (
    "a whole curve of parameters has the best value, and the data cannot "
    "choose among them"
)
_NO_CEILING = (
    "the likelihood rises without limit as the law closes on an observation"
)


def _said(answer: Answer) -> Existence:
    """What a refusal says of whether there is a best value."""
    if answer.level:
        return Existence(True, _EQUAL)
    return Existence(False, str(answer.refusal))


def _log_likelihood(model: Any) -> float:
    """The log-likelihood that the fit searched: with weights scaled to a
    mean of 1, as the simpler laws' are."""
    data = model.surv_data
    return -float(model.neg_ll()) / mean_weight(data.n, data.w)


def mixture_exists(model: Any) -> Existence:
    """Whether the likelihood that a ``MixtureModel`` was fitted by has a
    highest value: not where a component can shrink onto one failure.

    Examples
    --------
    >>> import surpyval as surv
    >>> from surpyval.univariate.parametric._existence import mixture_exists
    >>> x = [1, 2, 3, 4, 6, 9, 20, 30, 33, 40]
    >>> model = surv.MixtureModel.fit(x, dist=surv.Weibull, m=2)
    >>> mixture_exists(model).exists
    False
    """
    data = getattr(model, "data", None)
    if data is not None and mixture_has_no_ceiling(model.dist, data, model.m):
        named = type(model.dist).__name__ in _POSITION_SPREAD
        named = named and kinds_of_data(data, (-np.inf, np.inf)).isdisjoint(
            {"entry", "end"}
        )
        return Existence(
            False, _NO_CEILING, f"{_OFFSETS_PAGE}: Theorem 14" if named else ""
        )
    if model.maximum_gap is not None:
        return Existence(
            True,
            "no part of the likeliest mixture can run to an end of its range",
            f"{_OFFSETS_PAGE}: Theorem 12",
        )
    return Existence(None)


def theorem_of_mixture(model: Any) -> str:
    """The theorem that a ``"verified"`` mixture is the best by.

    Examples
    --------
    >>> import surpyval as surv
    >>> from surpyval.univariate.parametric._existence import (
    ...     theorem_of_mixture,
    ... )
    >>> x = [1, 1.2, 1.9, 2.5, 3, 40, 55, 90, 160]
    >>> model = surv.MixtureModel.fit(x, dist=surv.Exponential, m=2)
    >>> theorem_of_mixture(model)
    'proofs/offsets_mixtures: Theorem 12'
    """
    return f"{_OFFSETS_PAGE}: Theorem 12"


def one_sample_exists(model: Any) -> Existence:
    """Whether the likelihood that a ``Parametric`` was fitted by has a
    highest value, with the reason; not known of a family, an option or
    data that no proof covers.

    Examples
    --------
    >>> import surpyval as surv
    >>> from surpyval.univariate.parametric._existence import (
    ...     one_sample_exists,
    ... )
    >>> model = surv.Gamma.fit([4, 7, 9, 12, 15], c=[0, 0, 1, 0, 1])
    >>> model.maximum, one_sample_exists(model).exists
    ('verified', True)
    """
    solved = direct_uniform.solution_of(model)
    if solved is not None:
        why = "the best answer was worked out directly"
        named = direct_uniform.theorem_of(model)
        return Existence(solved.exists, why if solved.exists else "", named)
    read_off = direct_uniform.read_off_by(model)
    if read_off and model.maximum == "verified":
        return Existence(True, "its ends are failures", read_off)
    dist, fixed = model.dist, _fixed(model)
    offset, lfp, zi = bool(model.offset), bool(model.lfp), bool(model.zi)
    hr = float(model.hr)
    try:
        model._ensure_surv_data()
    except ValueError:
        return Existence(None, "the model does not have its data")
    data = model.surv_data
    joined = joined_rows(dist, data, offset)
    data = data if joined is None else joined
    if offset and offset_has_no_ceiling(dist, data, fixed, zi):
        # (whatever the search reached)
        return Existence(False, _NO_CEILING, _theorem_of_offset(model, data))
    if type(dist).__name__ == "Hypoexponential_" and dist.k > 3:
        # (the best with one stage fewer is not itself proven to be that)
        return Existence(None)
    answer = read_data(dist, data, offset, lfp, zi, fixed, hr)
    if answer is not None:
        found = _read(answer, model)
        if found.exists is None or answer.level:
            return found
        return found._replace(theorem=_theorem_of_rows(model, found.exists))
    if offset or fixed:
        return Existence(None)
    if lfp or zi:
        # (True here only where the rows that neither share can explain
        # settle that there is a maximum)
        if windows_decide(dist, data, offset, lfp, zi, fixed) and hr == 1:
            return Existence(True, _ROWS_SAY, theorem("Theorem 20"))
        return Existence(None)
    answer = windows_prove_none(dist, data, hr)
    if answer is not None and answer.refusal is not None:
        found = _said(answer)
        if found.exists is False:
            named = theorem_of_none(dist, data, hr)
            found = found._replace(theorem=named)
        return found
    limit = best_limit(dist, data) if hr == 1 else None
    if limit is None or not limits_bound(dist, data):
        return Existence(None)
    return against_the_limit(dist, data, limit, model.params)


_PROOFS_PAGE = "Proofs That a Fit Has a Solution"


_SHARE_PAGE = "proofs/limited_share"
_FAMILY_PAGE = "proofs/gamma_beta_gompertz"
_OFFSETS_PAGE = "proofs/offsets_mixtures"

#: What the rows say of a best member, and the ceilings, of the families that
#: are not concave on every kind of rows
_CONDITIONS = {
    "Gamma_": "Theorem 2",
    "Beta_": "Theorem 2",
    "Gompertz_": "Theorem 3",
    "InverseGaussian_": "Theorem 4",
}
_CEILINGS = {
    "Gamma_": "Theorem 11",
    "Gompertz_": "Theorem 12",
    "InverseGaussian_": "Theorem 14",
    "Beta_": "Theorem 15",
}


def _on_its_page(model: Any) -> bool:
    """Whether the theorems about the plain fit of a Gamma, Beta, Gompertz or
    InverseGaussian cover ``model``, but for windows."""
    options = model.offset or model.lfp or model.zi or model.hr != 1
    if type(model.dist).__name__ not in _CEILINGS or options:
        return False
    if model._user_fixed_idx() or model.data is None:
        return False
    model._ensure_surv_data()
    return True


def _share_alone(model: Any) -> bool:
    """Whether a limited share is the one option of the fit."""
    others = model.offset or model.zi or model.hr != 1
    return bool(model.lfp and not others and not model._user_fixed_idx())


_LARGER = ("GeneralizedGamma_", "ExpoWeibull_")


def _without_options(model: Any) -> bool:
    """Whether every parameter was free, on data without windows."""
    options = model.offset or model.lfp or model.zi or model.hr != 1
    windows = np.any(np.isfinite(np.asarray(model.surv_data.t)))
    return not (options or model._user_fixed_idx() or windows)


_COUNTS_PAGE = "proofs/counts"


def _count_theorem(model: Any) -> str:
    """The theorem on the page of the count models by which there is a best
    value, for data without windows and a fit with no option; ``""`` for
    another model. (That of the BetaGeometric is not read yet.)"""
    dist = model.dist
    name = type(dist).__name__
    plain = not (model.offset or model.lfp or model.zi or model.hr != 1)
    if not plain or model._user_fixed_idx() or model.data is None:
        return ""
    model._ensure_surv_data()
    data = model.surv_data
    if truncated_rows(dist, data) is not None:
        return ""
    kinds = set(np.asarray(data.c).tolist())
    if name in ("Poisson_", "Geometric_"):
        number = "1"
    elif name == "NegativeBinomial_":
        number = "4" if kinds == {0} else "3"
    elif name == "Hypoexponential_" and dist.k in (2, 3):
        number = "10" if dist.k == 2 and kinds <= {0, 1} else "9"
    else:
        return ""
    return f"{_COUNTS_PAGE}: Theorem {number}"


def _theorem_of_rows(model: Any, exists: bool) -> str:
    """The theorem by which the rows, or the fit against the best limit, say
    whether there is a best value; ``""`` where none is written."""
    counts = _count_theorem(model) if exists else ""
    if counts:
        return counts
    if _on_the_page(model):
        return f"{_PROOFS_PAGE}: Theorems 2 and 3"
    name = type(model.dist).__name__
    if name in _LARGER and _without_options(model):
        return theorem_of(model, exists)
    if _on_its_page(model):
        windows = np.isfinite(np.asarray(model.surv_data.t, dtype=float))
        theorem = _CONDITIONS[name]
        return "" if np.any(windows) else f"{_FAMILY_PAGE}: {theorem}"
    if not _share_alone(model):
        return _theorem_of_offset(model, model.surv_data)
    rows = failure_ranges(model.dist, model.surv_data)
    if name in ("Exponential_", "Rayleigh_"):
        both = bool(np.any(rows.failed) and not np.all(rows.failed))
        number = "4" if rows.one_sided and both else "3"
        return f"{_SHARE_PAGE}: Theorem {number}"
    exact = bool(np.any(rows.start == rows.end))
    if name in _GATHER_OR_FLATTEN:
        data = model.surv_data
        x = np.asarray(data.x, dtype=float).reshape(len(data.c), -1)[:, -1]
        by_the_end = name == "Beta_" and np.any((data.c != 1) & (x >= 1))
        if not exact and (by_the_end or not exists):
            return ""
        return f"{_FAMILY_PAGE}: Theorem 18"
    if name not in _POSITION_SPREAD:
        return ""
    if exact:
        return f"{_SHARE_PAGE}: Theorem 1"
    if exists:
        return f"{_SHARE_PAGE}: Theorem 2"
    # (that no member is level with the best law of any kind)
    return f"{_SHARE_PAGE}: Theorems 2 and 9"


def _theorem_of_offset(model: Any, data: Any) -> str:
    """The theorem that says whether a fit with an offset, and with no other
    option, has a best value on ``data``; ``""`` where none is written."""
    others = model.lfp or model.zi or model.hr != 1
    if not model.offset or others or model._user_fixed_idx():
        return ""
    name = type(model.dist).__name__
    kinds = kinds_of_data(data, (-np.inf, np.inf))
    if name in ("Weibull_", "LogNormal_", "LogLogistic_", "Gamma_"):
        number = 5
    elif name in ("Exponential_", "Rayleigh_"):
        number = 2 if kinds <= {"exact", "right"} else 0
        if name == "Exponential_" and _ranges_end_later(data, kinds):
            number = 2
    else:
        number = 3 if name == "InverseGaussian_" and kinds == {"exact"} else 0
    if number == 3:
        x, n = np.asarray(data.x_o), np.asarray(data.n_o, dtype=float)
        # (with a third of the failures at the first age it says nothing)
        share = 3.0 * float(np.sum(n[x == np.min(x)])) / float(np.sum(n))
        number = 0 if abs(share - 1.0) < 1e-9 else 3
    named = f"{_OFFSETS_PAGE}: Theorem {number}"
    # (one that nobody has read yet is not given as a reason)
    return named if number and is_read(named) else ""


def _ranges_end_later(data: Any, kinds: frozenset) -> bool:
    """Whether every row that is no exact failure or running unit is a range
    that ends after the first failure, and there are no windows."""
    if "exact" not in kinds or not kinds.isdisjoint({"entry", "end"}):
        return False
    ends = np.concatenate([data.x_l, data.x_ir])
    return bool(np.all(ends > np.min(data.x_o)))


def _on_the_page(model: Any) -> bool:
    """Whether the theorems of the first page of proofs cover ``model``: the
    families that are a location and a scale, on data without windows and
    with no option."""
    name = type(model.dist).__name__
    plain = not (model.offset or model.lfp or model.zi or model.hr != 1)
    if name not in (*_POSITION_SPREAD, "DiscreteWeibull_") or not plain:
        return False
    if model._user_fixed_idx() or model.data is None:
        return False
    model._ensure_surv_data()
    data = model.surv_data
    return (
        truncated_rows(model.dist, data) is None
        or joined_rows(model.dist, data) is not None
    )


_CURVE_PAGE = "proofs/counting_peaks"
#: One that was solved for, with any number of peaks (``fit(solve=True)``)
_SOLVED = f"proofs/solved_many_peaks: Theorem 1; {_CURVE_PAGE}: Theorem 10a"
#: And a Gompertz, whose shapes lie on both sides of 0
_SOLVED_GOMPERTZ = (
    f"proofs/solved_gompertz: Theorem 1; {_CURVE_PAGE}: Theorem 10a"
)


def _solved_by(dist: Any) -> str:
    return _SOLVED_GOMPERTZ if type(dist).__name__ == "Gompertz_" else _SOLVED


def _on_one_curve(model: Any) -> str:
    """The theorems of a ceiling on the one curve that the peaks of a family
    are on (``fitters._curve_ceiling``), or over all members of a Logistic or a
    LogLogistic, for a plain fit to truncated data."""
    plain = not (model.offset or model.lfp or model.zi or model.hr != 1)
    if not plain or model._user_fixed_idx() or model.data is None:
        return ""
    model._ensure_surv_data()
    if ages_of(model.dist, model.surv_data) is not None:
        return "proofs/logistic_peaks: Theorems 4, 5, 6, 7 and 8"
    if curve_of(model.dist, model.surv_data) is None:
        return ""
    name = type(model.dist).__name__
    if name == "Gompertz_":
        return f"{_CURVE_PAGE}: Theorems 10a, 10b, 11 and 12"
    if name in ("Weibull_", "Gumbel_", "GumbelLEV_"):
        return f"{_CURVE_PAGE}: Theorems 10a, 10b and 11"
    if name in ("Normal_", "LogNormal_"):
        return f"{_CURVE_PAGE}: Theorems 13, 14 and 15"
    return ""


def _of_one_peak(model: Any) -> bool:
    """Whether a fit to truncated data is proven by a likelihood that is
    concave, or has one peak at most, and not by the ceiling, which is then
    not worked out: no theorem is written for these two."""
    dist, data = model.dist, model.surv_data
    return coordinates(dist, data, {}) is not None or has_one_peak(dist, data)


def curve_check(model: Any) -> MaximumCheck:
    """``maximum_check()`` of a fit to truncated data of a family whose peaks
    are on one curve: the ceiling that a fit makes only where it is quick.

    Examples
    --------
    >>> import numpy as np
    >>> import surpyval as surv
    >>> from surpyval.univariate.parametric._existence import curve_check
    >>> x = np.linspace(1, 9, 250)
    >>> model = surv.Weibull.fit(x, tr=12.0)
    >>> model.maximum, curve_check(model).status
    ('not proven', 'proven')
    """
    if direct_uniform.solution_of(model) is not None:
        return direct_uniform.check(model)
    theorem = _on_one_curve(model)
    if not theorem or model.maximum == "no finite maximum":
        return MaximumCheck.not_known("")
    data = model.surv_data
    fit = (model.dist, data, model.params, -_log_likelihood(model))
    top = next(iter(peaks_of(model.dist, data, None)), None)
    level = 1e-9 * max(1.0, abs(fit[3]))
    if top is not None and top.log_likelihood > -fit[3] + level:
        by = (top.log_likelihood + fit[3]) * mean_weight(data.n, data.w)
        return MaximumCheck.beaten(
            top.params, by, "the likelihood has a higher peak"
        )
    # (what nearly every proof needs; where that is not enough the best answer
    # is solved for, and only then is the ceiling given all the work)
    small = min(_A_ROW * len(data.n) + _BESIDES, _WORK)
    proof = ceiling_above(*fit, small)
    if proof.gap is None:
        solved = _solved_check(model, proof.why, -fit[3])
        if solved.status != "not known" or small == _WORK:
            return solved
        if an_end_is_far_off(model.dist, data):
            # (the strips beside it are cut for a minute, and never end)
            return MaximumCheck.not_known(solved.why or proof.why)
        proof = ceiling_above(*fit, _WORK)
    if proof.gap is None:
        return solved if solved.why else MaximumCheck.not_known(proof.why)
    if not is_there_a_best(model.dist, data, model.params, proof):
        return MaximumCheck.not_known(
            "nothing is higher than the fit by more than "
            f"{proof.gap * mean_weight(data.n, data.w):.3g}, but it is not "
            "shown that a best answer exists: the likelihood is as high, for "
            "all that can be told, in a limit that the family does not reach"
        )
    answer = MaximumCheck.proven(
        proof.gap * mean_weight(data.n, data.w),
        "no parameters are above a ceiling worked out for all of them",
        exists=None,
    )
    return replace(answer, theorem=theorem)


def _solved_check(model: Any, why: str, top: float) -> MaximumCheck:
    """:func:`curve_check` for a fit of the log-likelihood ``top`` whose own
    ceiling could not be made, for the reason ``why``: the best answer is
    solved for, as with ``solve=True``."""
    dist, data = model.dist, model.surv_data
    found = solved_peaks.solve(dist, data)
    if found is None or not found.best:
        return MaximumCheck.not_known(why)
    unit, best = mean_weight(data.n, data.w), found.best[0]
    more = best.log_likelihood - top
    gap = found.gap + max(more, 0.0)
    # (a search ends a little below the best: no more than what is asked for)
    level = 1e-9 * max(1.0, abs(top))
    if found.exists and more > level and gap > PROVEN_WITHIN:
        return MaximumCheck.beaten(
            best.params, more * unit, "the best answer was worked out directly"
        )
    if not (found.ended and found.exists):
        by = gap * unit
        shown = f", and nothing is higher than the fit by more than {by:.3g}"
        shown = shown if np.isfinite(gap) else ""
        return MaximumCheck.not_known((found.why or why) + shown)
    answer = MaximumCheck.proven(
        gap * unit,
        "the best answer was worked out directly, and the fit is at it",
        exists=None,
    )
    return replace(answer, theorem=_solved_by(dist))


#: The most work, in strips times rows, for that: a minute or so
_WORK = 3_000_000
#: The part of it that is tried first
_A_ROW, _BESIDES = 200, 50_000


_DIRECT_PAGE = "proofs/weibull_direct_late"
_ONE_WAY_PAGE = "proofs/weibull_one_way"
_NORMAL_PAGE = "proofs/normal_direct"
_LOGISTIC_PAGE = "proofs/logistic_solved"
_GAMMA_PAGE = "proofs/gamma_direct"
_WINDOWS_PAGE = "proofs/normal_direct_any"


def _solved_directly(model: Any) -> str:
    """The theorems of a fit worked out by the one equation for its shape
    (``fitters.direct_shape``), or, for a Normal, a LogNormal, a Logistic, a
    LogLogistic and a Gamma, by Newton's steps (``fitters.direct_normal``,
    ``direct_windows``, ``direct_logistic`` and ``direct_gamma``), and not by
    a search: those that its gap is from. ``""`` for any other."""
    if model.method != "MLE" or getattr(model, "optimizer", "") != DIRECT:
        return ""
    if model.data is None:
        return ""
    model._ensure_surv_data()
    dist, data = model.dist, model.surv_data
    if dist.name == "Uniform":
        return direct_uniform.theorem_of(model)
    if model.offset:
        # (a Weibull's, on data with a highest point: ``_solved_offset``)
        return theorems_of_shapes(data)
    gompertz = type(dist).__name__ == "Gompertz_"
    if type(dist).__name__ in _LARGER:
        # (one that was solved for: ``_solved_shapes``)
        number = 11 if type(dist).__name__ == "ExpoWeibull_" else 6
        return f"proofs/larger_families: Theorem {number}"
    if type(dist).__name__ in solved_peaks.FAMILIES and not model.zi:
        if not solved_directly(dist, telling(data, dist)):
            return _solved_by(dist)
    # (start-stop rows that cancel are no late entry)
    late = (
        truncated_rows(dist, data) is not None
        and joined_rows(dist, data) is None
    )
    split = f"; {_DIRECT_PAGE}: Theorem 7" if model.zi else ""
    if type(dist).__name__ in ("Normal_", "LogNormal_"):
        if late and np.any(data.c != 0):
            # (one peak at most: ``fitters.one_peak`` has the proof)
            return ""
        if late:
            return f"{_WINDOWS_PAGE}: Theorem 1{split}"
        return f"{_NORMAL_PAGE}: Theorem 3{split}"
    if type(dist).__name__ in ("Logistic_", "LogLogistic_"):
        return f"{_LOGISTIC_PAGE}: Theorem 4{split}"
    if gompertz or late:
        numbers = ["2", "6"] if gompertz else ["1", "2"]
        if model.zi:
            # (the zeros split off)
            numbers.append("7")
        first, last = ", ".join(numbers[:-1]), numbers[-1]
        return f"{_DIRECT_PAGE}: Theorems {first} and {last}"
    if type(dist).__name__ == "Gamma_":
        number = 1 if np.all(np.asarray(data.c) == 0) else 3
        return f"{_GAMMA_PAGE}: Theorem {number}"
    return f"{_ONE_WAY_PAGE}: Theorem 4{split}"


def theorem_of_fit(model: Any) -> str:
    """The theorem that a ``"verified"`` fit is the best by, with its page:
    for the families that are a location and a scale, on data without
    windows and with no option, for a Gamma, Beta, Gompertz or
    InverseGaussian on rows that need a ceiling, for a limited share on
    failures and running units, for an offset alone, for a fit solved
    directly, and for one under a ceiling on the curve of its peaks. ``""``
    for any other.

    Examples
    --------
    >>> import surpyval as surv
    >>> from surpyval.univariate.parametric._existence import theorem_of_fit
    >>> theorem_of_fit(surv.DiscreteWeibull.fit([4, 7, 9, 12, 15]))
    'Proofs That a Fit Has a Solution: Theorems 5 and 6'
    >>> theorem_of_fit(surv.Logistic.fit([4, 7, 9, 12, 15]))
    'proofs/logistic_solved: Theorem 4'
    >>> theorem_of_fit(surv.Weibull.fit([4, 7, 9, 12, 15]))
    'proofs/weibull_one_way: Theorem 4'
    >>> theorem_of_fit(surv.Weibull.fit([4, 7, 9, 12, 15], tl=3))
    'proofs/weibull_direct_late: Theorems 1 and 2'
    >>> theorem_of_fit(surv.Gamma.fit([4, 7, 9, 12, 15]))
    'proofs/gamma_direct: Theorem 1'
    >>> theorem_of_fit(surv.Beta.fit([0.2, 0.3, 0.5, 0.6]))
    ''
    """
    directly = _solved_directly(model) or direct_uniform.read_off_by(model)
    if directly:
        return directly
    if _on_its_page(model):
        data = model.surv_data
        planes = coordinates(model.dist, data, {}) is not None
        if not (planes or np.any(np.isfinite(data.tr_unique))):
            return f"{_FAMILY_PAGE}: {_CEILINGS[type(model.dist).__name__]}"
        # (elsewhere tangent planes serve, or a window ends: a ceiling on the
        # one curve of the peaks can still be made)
    if not _on_the_page(model):
        if type(model.dist).__name__ in ("Poisson_", "Geometric_"):
            theorem = _count_theorem(model)
            if theorem and model.maximum_gap != 0:
                theorem += f"; {_PROOFS_PAGE}: Theorems 5 and 6"
            return theorem
        if _share_alone(model) and model.data is not None:
            model._ensure_surv_data()
            fit = (model.dist, model.surv_data, model.params, model.lfp_p)
            if by_tangents(*fit):
                return f"{_SHARE_PAGE}: Theorem 6"
        if model.offset and model.data is not None:
            model._ensure_surv_data()
            named = _theorem_of_offset(model, model.surv_data)
            if named.endswith("3"):
                return f"{_OFFSETS_PAGE}: Theorems 3 and 4"
            if named.endswith("2"):
                # (a Rayleigh's is concave in both, by (a); an Exponential's
                # best offset is the first failure at every rate, by (b), and
                # what is left is concave in the rate)
                return f"{named}; {_PROOFS_PAGE}: Theorems 5 and 6"
        named = _on_one_curve(model)
        return "" if named and _of_one_peak(model) else named
    if model.maximum_gap == 0:
        # (a formula for the one point where the slope is zero)
        return f"{_PROOFS_PAGE}: Theorem 1"
    return f"{_PROOFS_PAGE}: Theorems 5 and 6"


def _read(answer: Answer, model: Any) -> Existence:
    """``answer`` with the fit's own log-likelihood where it asks for it."""
    if answer.refusal is not None:
        return _said(answer)
    if answer.limit is None:
        return Existence(True, _ROWS_SAY)
    if answer.limit.beaten_by(_log_likelihood(model)):
        if not answer.limit.proven:
            return Existence(
                None,
                f"the family can run to {answer.limit.what}, and that is not "
                "proven to be the best law of its kind",
            )
        return Existence(True, _BEATS)
    return Existence(None, f"the family can run to {answer.limit.what}")
