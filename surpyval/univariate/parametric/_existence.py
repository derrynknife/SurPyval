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
from surpyval.utils.weights import mean_weight

from ._bootstrap import _fixed
from ._maximum_exists import (
    _POSITION_SPREAD,
    Answer,
    failure_ranges,
    read_data,
)
from ._start_stop import joined_rows
from .fitters._curve_ceiling import ceiling_above, is_there_a_best
from .fitters._one_curve import curve_of, peaks_of
from .fitters._truncated_maximum import (
    best_limit,
    likelihood_at,
    limits_bound,
    truncated_rows,
    windows_decide,
    windows_prove_none,
)
from .fitters.mom import _MATCHED, mom_fun, sample_central
from .fitters.no_ceiling import (
    mixture_has_no_ceiling,
    offset_has_no_ceiling,
)
from .fitters.share_proof import by_tangents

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
        return Existence(False, _NO_CEILING)
    return Existence(None)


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
    ('not proven', True)
    """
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
        return Existence(False, _NO_CEILING)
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
            return Existence(True, _ROWS_SAY)
        return Existence(None)
    answer = windows_prove_none(dist, data, hr)
    if answer is not None and answer.refusal is not None:
        return _said(answer)
    limit = best_limit(dist, data) if hr == 1 else None
    if limit is None or not limits_bound(dist, data):
        return Existence(None)
    if limit.passed or limit.log_likelihood == -np.inf:
        return Existence(True, _ROWS_SAY)
    # (by the likelihood that keeps its digits: the fit's own, at a spread
    # of 1e9, can come out above a law that it is below)
    value = likelihood_at(dist, data, model.params)
    if limit.beaten_by(_log_likelihood(model) if np.isnan(value) else value):
        return Existence(True, _BEATS)
    return Existence(None)


_PROOFS_PAGE = "Proofs That a Fit Has a Solution"


_SHARE_PAGE = "proofs/limited_share"


def _share_alone(model: Any) -> bool:
    """Whether a limited share is the one option of the fit."""
    others = model.offset or model.zi or model.hr != 1
    return bool(model.lfp and not others and not model._user_fixed_idx())


def _theorem_of_rows(model: Any, exists: bool) -> str:
    """The theorem by which the rows, or the fit against the best limit, say
    whether there is a best value; ``""`` where none is written."""
    if _on_the_page(model):
        return f"{_PROOFS_PAGE}: Theorems 2 and 3"
    if not _share_alone(model):
        return ""
    name = type(model.dist).__name__
    rows = failure_ranges(model.dist, model.surv_data)
    if name in ("Exponential_", "Rayleigh_"):
        both = bool(np.any(rows.failed) and not np.all(rows.failed))
        number = "4" if rows.one_sided and both else "3"
        return f"{_SHARE_PAGE}: Theorem {number}"
    if name not in _POSITION_SPREAD:
        return ""
    if np.any(rows.start == rows.end):
        return f"{_SHARE_PAGE}: Theorem 1"
    if exists:
        return f"{_SHARE_PAGE}: Theorem 2"
    # (that no member is level with the best law of any kind)
    return f"{_SHARE_PAGE}: Theorems 2 and 9"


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


def _on_one_curve(model: Any) -> str:
    """The theorems of a ceiling on the one curve that the peaks of a family
    are on (``fitters._curve_ceiling``), for a plain fit to truncated data."""
    plain = not (model.offset or model.lfp or model.zi or model.hr != 1)
    if not plain or model._user_fixed_idx() or model.data is None:
        return ""
    model._ensure_surv_data()
    if curve_of(model.dist, model.surv_data) is None:
        return ""
    return _theorems_on_the_curve(type(model.dist).__name__)


def _theorems_on_the_curve(name: str) -> str:
    """:func:`_on_one_curve` for a family by name."""
    if name == "Gompertz_":
        return f"{_CURVE_PAGE}: Theorems 10a, 10b, 11 and 12"
    if name in ("Weibull_", "Gumbel_", "GumbelLEV_"):
        return f"{_CURVE_PAGE}: Theorems 10a, 10b and 11"
    if name in ("Normal_", "LogNormal_"):
        return f"{_CURVE_PAGE}: Theorems 13, 14 and 15"
    return ""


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
    proof = ceiling_above(*fit, _WORK)
    if proof.gap is None:
        return MaximumCheck.not_known(proof.why)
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


#: The most work, in strips times rows, for that: a minute or so
_WORK = 3_000_000


def theorem_of_fit(model: Any) -> str:
    """The theorem that a ``"verified"`` fit is the best by, with its page:
    for the families that are a location and a scale, on data without
    windows and with no option, and for a limited share on failures and
    running units. ``""`` for any other.

    Examples
    --------
    >>> import surpyval as surv
    >>> from surpyval.univariate.parametric._existence import theorem_of_fit
    >>> theorem_of_fit(surv.Weibull.fit([4, 7, 9, 12, 15]))
    'Proofs That a Fit Has a Solution: Theorems 5 and 6'
    >>> theorem_of_fit(surv.Gamma.fit([4, 7, 9, 12, 15]))
    ''
    """
    if not _on_the_page(model):
        if _share_alone(model) and model.data is not None:
            model._ensure_surv_data()
            fit = (model.dist, model.surv_data, model.params, model.lfp_p)
            if by_tangents(*fit):
                return f"{_SHARE_PAGE}: Theorem 6"
        return _on_one_curve(model)
    if model.maximum_gap == 0:
        # (a formula for the one point where the slope is zero)
        return f"{_PROOFS_PAGE}: Theorem 1"
    return f"{_PROOFS_PAGE}: Theorems 5 and 6"


_DIRECT_PAGE = "proofs/direct_moments_and_spacings"


def _is_plain(model: Any) -> bool:
    options = model.offset or model.lfp or model.zi or model.hr != 1
    return not options and not model._user_fixed_idx()


def has_a_window(model: Any) -> bool:
    """Whether some unit of a fit by spacings was seen in a window. Without
    one, what is proven of the fit is so by the direct solution."""
    low, high = model.dist.support
    t = np.asarray(model.data["t"], dtype=float)
    return bool(np.any(t[:, 0] > low) or np.any(t[:, 1] < high))


def theorem_of_spacings(model: Any) -> str:
    """The theorem that a ``"verified"`` fit by spacings is the best by: the
    product of spacings has one peak, or in one window is the likelihood of
    made-up rows, whose every peak is found.

    Examples
    --------
    >>> import surpyval as surv
    >>> from surpyval.univariate.parametric._existence import (
    ...     theorem_of_spacings,
    ... )
    >>> theorem_of_spacings(surv.Weibull.fit([4, 7, 9, 12], how="MPS"))
    'proofs/direct_moments_and_spacings: Theorem 5'
    """
    if model.maximum != "verified" or model.data is None:
        return ""
    if not has_a_window(model):
        return f"{_DIRECT_PAGE}: Theorem 5"
    curve = _theorems_on_the_curve(type(model.dist).__name__)
    return f"{_DIRECT_PAGE}: Theorem 6; {curve}" if curve else ""


def spacings_exist(model: Any) -> Existence:
    """Whether the product of spacings has a highest value: known where the
    fit was proven to be it."""
    theorem = theorem_of_spacings(model)
    if not theorem:
        return Existence(None)
    return Existence(True, "the fit was found to be the maximum", theorem)


def moments_match(model: Any) -> Existence:
    """Whether some member of the family has the sample's mean and variance:
    just one of a Weibull and of a LogLogistic does.

    Examples
    --------
    >>> import surpyval as surv
    >>> from surpyval.univariate.parametric._existence import moments_match
    >>> moments_match(surv.Weibull.fit([4, 7, 9, 12], how="MOM")).theorem
    'proofs/direct_moments_and_spacings: Theorem 1'
    """
    number = _ONE_OF_ITS_MOMENTS.get(type(model.dist).__name__)
    if number is None or not _is_plain(model) or model.data is None:
        return Existence(None)
    x = np.asarray(model.data["x"], dtype=float)
    if not (np.all(x > 0) and np.min(x) < np.max(x)):
        return Existence(None)
    return Existence(
        True,
        "just one member of the family has the mean and the variance of "
        "the sample",
        f"{_DIRECT_PAGE}: Theorem {number}",
    )


def moments_check(model: Any) -> MaximumCheck:
    """``maximum_check()`` of a fit by moments: no distance between the moments
    is below 0, so a model with those of the sample is short of the best by no
    more than its own distance. It is worked out again here, of the parameters
    that the model has now."""
    known = moments_match(model)
    off = _off_the_moments(model) if known.exists else np.inf
    if not off <= _MATCHED:
        return MaximumCheck.not_known(
            "the model does not have the mean and the variance of the sample"
            if known.exists
            else "SurPyval has no proof of it for these data"
        )
    return replace(
        MaximumCheck.proven(off, str(known.why)), theorem=known.theorem
    )


def _off_the_moments(model: Any) -> float:
    """The distance that a fit by moments makes small, at the parameters."""
    x = np.repeat(
        np.asarray(model.data["x"], dtype=float),
        np.asarray(model.data["n"], dtype=int),
    )

    def same(params: Any) -> Any:
        return params

    params = np.asarray(model.params, dtype=float)
    sample = sample_central(x, len(params))
    with np.errstate(all="ignore"):
        return float(
            mom_fun(params, model.dist, same, same, False, sample, np.std(x))
        )


_ONE_OF_ITS_MOMENTS = {"Weibull_": "1", "LogLogistic_": "3"}


def _read(answer: Answer, model: Any) -> Existence:
    """``answer`` with the fit's own log-likelihood where it asks for it."""
    if answer.refusal is not None:
        return _said(answer)
    if answer.limit is None:
        return Existence(True, _ROWS_SAY)
    if answer.limit.beaten_by(_log_likelihood(model)):
        return Existence(True, _BEATS)
    return Existence(None, f"the family can run to {answer.limit.what}")
