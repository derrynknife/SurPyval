"""What is proven of the recurrent-event models with a frailty, as
:mod:`surpyval.utils.maximum_check` asks for it: whether there is a best
answer, and whether the fit is it. The theorems are on the page
``docs/proofs/recurrent_frailty.rst``."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import Any

import numpy as np

from surpyval.recurrent._frailty_proof import (
    check_causes,
    check_shared,
    has_maximum,
)
from surpyval.recurrent._joint_frailty_proof import joint_has_maximum
from surpyval.recurrent._nested_frailty_proof import check_nested
from surpyval.recurrent.parametric.spline_nhpp import SplineNHPP
from surpyval.recurrent.regression._cox_frailty_proof import (
    check_recurrent_cox_frailty,
    cox_frailty_has_maximum,
)
from surpyval.utils.frailty_proof import Verdict
from surpyval.utils.maximum_check import MaximumCheck

_PAGE = "proofs/recurrent_frailty: Theorem"


def _nested(model: Any) -> bool:
    return getattr(getattr(model, "_lik", None), "n_frailty", 1) == 2


def shared_exists(model: Any) -> "tuple[bool | None, str, str]":
    """Of a ``SharedFrailtyModel`` or a ``NestedFrailtyModel``."""
    exists, why = has_maximum(model, by_the_fit=False)
    if exists is None and getattr(model, "maximum_gap", None) is not None:
        gamma = model.family == "gamma" and not _nested(model)
        if gamma and "shape may run off" in why:
            # (a gap is only given to a fit above the limit)
            return (
                True,
                "the fit is above the limit that the likelihood has as the "
                "shape and the variance run off",
                f"{_PAGE} 20",
            )
        return True, "the fit is within a known gap of the best", ""
    if exists is None:
        return exists, why, ""
    if not exists:
        number = 5
        if "rises to a limit" in why:
            number = 20
        elif "without end" in why:
            number = 3
        return False, why, f"{_PAGE} {number}"
    if _nested(model):
        return True, why, f"{_PAGE} 18"
    if model.family == "inverse_gaussian":
        return True, why, f"{_PAGE} 4"
    return True, why, f"{_PAGE} {22 if 'skewed' in why else 2}"


def causes_exist(model: Any) -> "tuple[bool | None, str, str]":
    """Of a ``CauseSpecificFrailty``."""
    exists, why = has_maximum(model, by_the_fit=False)
    if exists is None and getattr(model, "maximum_gap", None) is not None:
        return True, "the fit is within a known gap of the best", ""
    return exists, why, f"{_PAGE} 14" if exists else ""


def cox_exists(model: Any) -> "tuple[bool | None, str, str]":
    """Of a ``RecurrentCoxFrailtyModel``."""
    exists, why = cox_frailty_has_maximum(model)
    if not exists or model.theta_given:
        return exists, why, ""
    return True, why, f"{_PAGE} 15"


def joint_exists(model: Any) -> "tuple[bool | None, str, str]":
    """Of a ``JointFrailtyModel``."""
    exists, why = joint_has_maximum(model)
    return exists, why, f"{_PAGE} 24" if exists else ""


def _said(
    told: Verdict, theorem: str, by: "Callable[[Any], float] | None" = None
) -> MaximumCheck:
    if told.gap is not None:
        answer = MaximumCheck.proven(
            told.gap,
            f"{told.tried} ceilings cover every variance",
            exists=None,
        )
        return replace(answer, theorem=theorem)
    if told.better is None:
        return MaximumCheck.not_known(told.why)
    params, theta = told.better
    more = 0.0 if by is None else by(params)
    if more > 0:
        return MaximumCheck.beaten(params, more, "found by the proof")
    return MaximumCheck.not_known(
        f"a higher likelihood was found at a variance of {theta}"
    )


def _higher(model: Any) -> "Callable[[Any], float]":
    def by(params: Any) -> float:
        here, there = (
            float(model._neg_ll(np.nan_to_num(np.asarray(at, dtype=float))))
            for at in (model.params, params)
        )
        return here - there

    return by


def fit_theorem(model: Any) -> str:
    """The theorem behind a fit that is proven as it is made."""
    if getattr(model, "theta_given", False):
        return f"{_PAGE} 16"
    if isinstance(getattr(model, "dist", None), SplineNHPP):
        return f"{_PAGE} 17"
    return f"{_PAGE} 9"


def check_shared_fit(model: Any) -> MaximumCheck:
    """Of a ``SharedFrailtyModel`` or a ``NestedFrailtyModel``."""
    if _nested(model):
        return _said(check_nested(model), f"{_PAGE} 25", _higher(model))
    return _said(check_shared(model), fit_theorem(model), _higher(model))


def check_causes_fit(model: Any) -> MaximumCheck:
    """Of a ``CauseSpecificFrailty``."""
    return _said(check_causes(model), f"{_PAGE} 9", _higher(model))


def check_cox_fit(model: Any) -> MaximumCheck:
    """Of a ``RecurrentCoxFrailtyModel``."""
    by = f"{_PAGE} 16" if model.theta_given else f"{_PAGE}s 9 and 16"
    return _said(check_recurrent_cox_frailty(model), by)
