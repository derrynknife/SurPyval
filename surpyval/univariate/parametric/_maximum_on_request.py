"""Proofs of the maximum that take too long for every fit, to be asked for:
:func:`shown`. A GeneralizedGamma's or an ExpoWeibull's on rows of any kind
without truncation takes about as long as the fit (0.05 to 0.5 seconds with 100
rows, one with 1,000 of mixed kinds). Of a GeneralizedF only that there is a
maximum can be shown, in 0.3 to 5 seconds."""

from __future__ import annotations

from dataclasses import replace
from typing import Any, NamedTuple

import numpy as np

from surpyval.utils.maximum_check import Existence, MaximumCheck
from surpyval.utils.maximum_proof import PROVEN_WITHIN
from surpyval.utils.own_law import known_class
from surpyval.utils.theorems import is_read
from surpyval.utils.weights import as_weighted

#: The families that :func:`shown` knows
_FAMILIES = ("GeneralizedGamma_", "GeneralizedF_", "ExpoWeibull_", "Beta4_")
#: Where the theorems are
PAGE = "proofs/larger_families"


class Shown(NamedTuple):
    """What is proven of a fit."""

    #: Whether there is a maximum: ``True`` and ``False`` are proven, ``None``
    #: is not known
    exists: bool | None
    #: The most that the highest log-likelihood over every parameter value
    #: can be above the fit's; ``None`` where that is not shown to be within
    #: what was asked. With weights it is for those scaled to a mean of 1,
    #: as the fit has them (``as_weighted`` turns it to the weights as given)
    gap: float | None
    reason: str


def shown(
    dist: Any, surv_data: Any, params: Any, within: float = PROVEN_WITHIN
) -> Shown | None:
    """What is proven of the maximum-likelihood fit ``params`` of ``dist`` to
    ``surv_data``, with every parameter free and no offset, share or hazard
    ratio; ``None`` for a family or data that no proof here covers.

    Examples
    --------
    >>> from surpyval import GeneralizedGamma, SurpyvalData
    >>> from surpyval.univariate.parametric._maximum_on_request import shown
    >>> x = [2, 3, 4, 5, 5, 6, 7, 9, 12, 20, 8, 15]
    >>> data = SurpyvalData(x, c=[0] * 10 + [1] * 2)
    >>> model = GeneralizedGamma.fit(x, c=[0] * 10 + [1] * 2)
    >>> model.maximum
    'not proven'
    >>> proof = shown(GeneralizedGamma, data, model.params)
    >>> proof.exists, proof.gap <= 1e-6
    (True, True)
    """
    from . import (
        _beta4_maximum,
        _expo_weibull_maximum,
        _generalized_f_maximum,
        _generalized_gamma_censored,
    )
    from ._maximum_exists import chance_rises, failure_ranges, meeting_time
    from ._shape_profile import scaled

    if known_class(dist) == "Beta4_":
        return _of_a_beta4(_beta4_maximum.unbounded, dist, surv_data)
    proof: Any = {
        "GeneralizedGamma_": _generalized_gamma_censored,
        "GeneralizedF_": _generalized_f_maximum,
        "ExpoWeibull_": _expo_weibull_maximum,
    }.get(known_class(dist))
    if proof is None or np.any(np.isfinite(np.asarray(surv_data.t))):
        return None
    rows = failure_ranges(dist, surv_data)
    ages = np.where(np.isfinite(rows.start), rows.start, rows.end)
    one_age = rows.one_sided and np.all(ages == ages[:1])
    if one_age and len(set(np.isfinite(rows.start).tolist())) == 2:
        return Shown(
            True,
            None,
            "every unit was only seen to have failed by one age or to have "
            "lasted past it, and every law with the best chance of failure by "
            "that age is as likely: no one answer is the best",
        )
    if not len(rows.start) or meeting_time(rows) is not None:
        return Shown(False, None, "one failure time explains every row")
    if rows.one_sided and not chance_rises("log", rows):
        return Shown(
            False, None, "the chance of failure does not rise with age"
        )
    data = scaled(*rows[:3])
    if data is None:
        return None
    gap = None
    if proof is not _generalized_f_maximum:
        # (its two shapes have no ceiling next to a GeneralizedGamma)
        gap = proof.gap(data, params, within)
    if gap is not None:
        return Shown(
            True, gap, "no parameter values are above the fit by more"
        )
    said = proof.exists(data, params)
    return Shown(said.exists, None, said.reason)


def better_start(dist: Any, surv_data: Any, value: float) -> Any | None:
    """The parameters of a member that is more likely, by more than 1e-6,
    than a fit whose log-likelihood is ``value``, with every parameter free
    and no option: the best at a few shapes, as the likelihood can have a
    peak at more than one. ``None`` where there is none, or for a family or
    data that no proof here covers."""
    data = _scaled_rows(dist, surv_data)
    if data is None:
        return None
    best, params = _with_a_proof()[known_class(dist)].best_seen(data)
    if not (best > value + 1e-6 and np.all(np.isfinite(params))):
        return None
    return params if known_class(dist)[0] == "G" or min(params) > 0 else None


def has_one(dist: Any, surv_data: Any) -> bool | None:
    """Whether data are proven to have a maximum (``True``) or none
    (``False``), of a fit with every parameter free and no option
    (:func:`shown` has the families); ``None`` where neither is."""
    proof = _with_a_proof().get(known_class(dist))
    if proof is None or _scaled_rows(dist, surv_data) is None:
        return None
    from ._maximum_exists import failure_ranges

    return proof.exists_on(*failure_ranges(dist, surv_data)[:3])


def _with_a_proof() -> dict[str, Any]:
    from . import _expo_weibull_maximum, _generalized_gamma_censored

    return {
        "GeneralizedGamma_": _generalized_gamma_censored,
        "ExpoWeibull_": _expo_weibull_maximum,
    }


def _scaled_rows(dist: Any, surv_data: Any) -> Any | None:
    """The rows on the scaled log ages where a proof here is for them:
    without windows, and with no age that explains them all."""
    from ._maximum_exists import _known_ages, failure_ranges, meeting_time
    from ._shape_profile import scaled

    if known_class(dist) not in _with_a_proof():
        return None
    if np.any(np.isfinite(np.asarray(surv_data.t))):
        return None
    rows = failure_ranges(dist, surv_data)
    if not _known_ages(rows) or meeting_time(rows) is not None:
        return None
    return scaled(*rows[:3])


def _of_a_beta4(unbounded: Any, dist: Any, surv_data: Any) -> Shown | None:
    from ._maximum_exists import failure_ranges

    if np.any(np.isfinite(np.asarray(surv_data.t))):
        return None
    rows = failure_ranges(dist, surv_data)
    end = unbounded(rows.start, rows.end)
    if end is None:
        return Shown(
            None,
            None,
            "the likelihood has an upper limit; whether it is reached is "
            "not known",
        )
    which, shape = {"a": ("first", "alpha"), "b": ("last", "beta")}[end]
    return Shown(
        False,
        None,
        f"the likelihood has no upper limit: it grows without end as {end} "
        f"nears the {which} failure at a known age with {shape} below 1. A "
        "fit with both ends away from the data is a local maximum",
    )


def _plain(model: Any) -> bool:
    """Whether every parameter is free, with no option on the fit."""
    from ._bootstrap import _fixed

    return not (
        model.offset
        or model.lfp
        or model.zi
        or float(model.hr) != 1
        or _fixed(model)
    )


def named(number: int) -> str:
    """The theorem of that number on the page, once somebody who did not write
    its proof has read it; else ``""``."""
    by = f"{PAGE}: Theorem {number}"
    return by if is_read(by) else ""


def theorem_of(model: Any, exists: bool) -> str:
    """The theorem that a plain fit's data have a best answer by, or none
    (:func:`named`); ``""`` for a GeneralizedGamma that has none on failures
    alone, whose own ceiling is not on the page."""
    from ._maximum_exists import failure_ranges, meeting_time

    name = known_class(model.dist)
    if name == "Beta4_":
        return "" if exists else named(14)
    rows = failure_ranges(model.dist, model.surv_data)
    if meeting_time(rows) is not None:
        return named(2)
    if exists:
        return named(1)
    if rows.one_sided:
        return named(3)
    if name == "ExpoWeibull_":
        return named(12)
    alone = bool(np.all(rows.start == rows.end))
    return "" if alone else named(7)


def one_sample_check(model: Any) -> MaximumCheck:
    """``maximum_check()`` of a ``Parametric``: what :func:`shown` says.

    Examples
    --------
    >>> from surpyval import ExpoWeibull
    >>> x = [2, 3, 4, 5, 5, 6, 7, 9, 12, 20, 8, 15]
    >>> model = ExpoWeibull.fit(x, c=[0] * 10 + [1] * 2)
    >>> check = model.maximum_check()
    >>> check.status, check.gap <= 1e-6
    ('proven', True)
    """
    if not _plain(model):
        return MaximumCheck.not_known(
            "SurPyval has no slower proof for a fit with an option or a "
            "fixed parameter"
        )
    none = MaximumCheck.not_known(
        "SurPyval has no slower proof for this family and these data"
    )
    if known_class(model.dist) not in _FAMILIES:
        return none
    try:
        model._ensure_surv_data()
    except ValueError:
        return MaximumCheck.not_known("the model does not have its data")
    data = model.surv_data
    said = shown(model.dist, data, model.params)
    if said is None:
        return none
    if said.gap is not None:
        gap = as_weighted(said.gap, data.n, data.w)
        check = MaximumCheck.proven(float(gap or 0.0), said.reason)
        number = {"GeneralizedGamma_": 6, "ExpoWeibull_": 11}
        return replace(check, theorem=named(number[known_class(model.dist)]))
    if said.exists is None:
        return MaximumCheck.not_known(said.reason)
    made = MaximumCheck.exists if said.exists else MaximumCheck.none
    return replace(
        made(said.reason), theorem=theorem_of(model, bool(said.exists))
    )


def beta4_exists(model: Any) -> Existence:
    """Whether a Beta4's likelihood has a highest value: not where it has no
    upper limit (``_beta4_maximum``); else not known."""
    if known_class(model.dist) != "Beta4_" or not _plain(model):
        return Existence(None)
    try:
        model._ensure_surv_data()
    except ValueError:
        return Existence(None, "the model does not have its data")
    said = shown(model.dist, model.surv_data, model.params)
    if said is None:
        return Existence(None)
    by = theorem_of(model, False) if said.exists is False else ""
    return Existence(said.exists, said.reason, by)
