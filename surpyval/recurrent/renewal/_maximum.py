"""``maximum_exists`` and ``maximum_check()`` of the imperfect-repair models,
with covariates or not (:mod:`surpyval.utils.maximum_check`): which of the
arguments of ``docs/proofs/repair.rst`` is about the model, and its answer."""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

from surpyval.recurrent.renewal import _ari_proof, _repair_proof
from surpyval.recurrent.renewal._g1_proof import G1Problem
from surpyval.recurrent.renewal._no_maximum import life_of
from surpyval.recurrent.renewal._repair_proof import Answer, RepairProblem
from surpyval.recurrent.renewal.renewal_model import event_positions
from surpyval.utils.maximum_check import MaximumCheck
from surpyval.utils.no_maximum_proof import Model, prove, rows_of

_OTHER = (
    "the argument is for a Weibull, Rayleigh or Exponential life, without "
    "covariates or with ones that name groups"
)


def _covariates(model: Any, data: Any) -> npt.NDArray | None:
    """The columns whose coefficients were estimated; ``None`` for a model
    without covariates."""
    coeffs = getattr(model, "coeffs", None)
    if coeffs is None:
        return None
    return np.asarray(data.Z, dtype=float)[:, ~np.isnan(coeffs)]


def _separation_free(data: Any, Z: npt.NDArray) -> bool:
    """Whether it is proven that no combination of the covariates and a
    constant is 0 at every failure, at most 0 everywhere and below it
    somewhere (Theorem 3's condition 2)."""
    gap = np.asarray(data.get_interarrival_times(), dtype=float)
    failed = np.asarray(data.c) == 0
    seen = failed | (gap > 0)
    until = np.where(failed, 1.0, np.inf)[seen]
    rows = rows_of(np.ones(int(seen.sum())), until, Z[seen])
    return prove(rows, Model(True, False, concave=True)).exists


def _problem(model: Any, data: Any) -> Any:
    """What is known of the model on its data at once: something with
    ``has_maximum()``, or ``None``."""
    Z = _covariates(model, data)
    family = model._family()
    dist = model.model.dist
    if family == "GeneralizedOneRenewal":
        return None
    if family == "ARI":
        return None if Z is not None else _ari_proof.ARIProblem(data, dist)
    return _repair_proof.repair_problem(data, dist, _ages(model), Z)


def _ages(model: Any) -> tuple:
    if model._family() == "ARA":
        return "ara", float(model.m)
    return model.kijima_type, 1.0


def _g1(model: Any, args: tuple) -> G1Problem:
    if getattr(model, "coeffs", None) is None:
        x, i, c, _, dist = args
        Z = None
    else:
        data, dist = args[0], args[1]
        x, i, c = data.get_interarrival_times(), data.i, data.c
        Z = _covariates(model, data)
    return G1Problem(x, event_positions(i), np.asarray(c) == 0, dist, Z)


def _answer(model: Any) -> tuple[Answer, Any]:
    """Whether there is a maximum, and the problem that says so."""
    args = getattr(getattr(model, "_neg_ll", None), "args", None)
    if args is None:
        return Answer(None), None
    family = model._family()
    if family == "GeneralizedOneRenewal":
        problem = _g1(model, args)
        return problem.has_maximum(), problem
    data = args[0]
    found = _problem(model, data)
    if found is not None:
        return found.has_maximum(), found
    Z = _covariates(model, data)
    if Z is not None and _exists_by_covariates(model, data, Z):
        return Answer(True), None
    return Answer(None), None


def _exists_by_covariates(model: Any, data: Any, Z: npt.NDArray) -> bool:
    """Whether the condition holds that covariates of any kind leave: proven
    where nothing but separation can take the maximum away."""
    gap = np.asarray(data.get_interarrival_times(), dtype=float)
    failed = np.asarray(data.c) == 0
    if model._family() == "ARI":
        # (some item with a failure before its last age, or a constant rate)
        found = _ari_proof.within_the_watch(data, model.model.dist)
    else:
        life = life_of(model.model.dist)
        tied = bool(np.any(failed & (gap == 0)))
        bounded = model._family() == "ARA"
        found = life == "Exponential" or (
            life == "Rayleigh" and (bounded or not tied)
        )
    return bool(found) and _separation_free(data, Z)


def exists(model: Any) -> Any:
    """``maximum_exists``: ``True``, ``False`` or ``None``, with why."""
    answer, _ = _answer(model)
    if answer.exists is None:
        return None
    if answer.exists:
        return True, "the data meet the model's condition for a maximum"
    return False, answer.why


def check(model: Any) -> MaximumCheck:
    """``maximum_check()``: the proofs that take too long for every fit."""
    args = getattr(getattr(model, "_neg_ll", None), "args", None)
    if args is None:
        return MaximumCheck.not_known(
            "the data are needed, and a model that was saved has none"
        )
    answer, problem = _answer(model)
    if answer.exists is False:
        return MaximumCheck.none(answer.why)
    family = model._family()
    value = float(model.log_likelihood)
    if family == "GeneralizedOneRenewal":
        gap, _ = problem.settle(np.asarray(model._mle, dtype=float), value)
        if gap is not None:
            return MaximumCheck.proven(
                gap,
                "the likelihood is concave",
                True if answer.exists is True else None,
            )
        why = "the likelihood is not known to be concave with this life"
        return _left(answer, why)
    if family == "ARI":
        found, gap, _ = _ari_proof.check_fit(model)
        why = (
            "a search in boxes over the repair and the shape (and one "
            "covariate that is a number) that did not come to an end, or "
            "more of these than it takes"
        )
        how = "a ceiling over boxes of every repair and shape"
    elif isinstance(problem, RepairProblem):
        gap, _ = problem.shortfall(value)
        found = answer
        why = "the ceiling was not brought down to the fit"
        how = "a ceiling over every repair, at its best shape and scale"
    else:
        found, gap, _ = _repair_proof.check_fit(model)
        why = _OTHER + (
            "; with one that is a number and a Weibull life, a bound "
            "outside the boxes searched was too loose"
        )
        how = "a ceiling over boxes of every repair, shape and coefficient"
    if gap is not None:
        # (a ceiling this near the fit does not show that a maximum exists)
        known = answer.exists is True or found.exists is True
        return MaximumCheck.proven(gap, how, True if known else None)
    return _left(answer if answer.exists else found, why)


def _left(answer: Answer, why: str) -> MaximumCheck:
    if answer.exists:
        return MaximumCheck.exists(why)
    return MaximumCheck.not_known(why)
