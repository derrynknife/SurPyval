"""``maximum_exists`` and ``maximum_check()`` of the imperfect-repair models,
with covariates or not (:mod:`surpyval.utils.maximum_check`): which of the
arguments of ``docs/proofs/repair.rst`` is about the model, and its answer."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
import numpy.typing as npt

from surpyval.recurrent.renewal import _ari_proof, _repair_proof
from surpyval.recurrent.renewal._g1_proof import _LAWS, G1Problem
from surpyval.recurrent.renewal._no_maximum import life_of
from surpyval.recurrent.renewal._repair_proof import (
    Answer,
    OtherLife,
    RepairProblem,
)
from surpyval.recurrent.renewal.renewal_model import event_positions
from surpyval.utils.maximum_check import MaximumCheck
from surpyval.utils.no_maximum_proof import Model, prove, rows_of

_OTHER = (
    "the argument is for a Weibull, Rayleigh or Exponential life, without "
    "covariates or with ones that name groups"
)


#: What a search by boxes rests on
_BOXES = "proofs/repair: Theorem 13; proofs/general_prover: Theorem 5"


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
    if Z is not None and family != "ARI":
        ends = _repair_proof.EndsOfRepair(
            data, model.model.dist, _ages(model), Z
        )
        if ends.has_maximum().exists is False:
            return ends.has_maximum(), ends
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


def _on_page(numbers: str) -> str:
    """``numbers`` of the page of these proofs, as a theorem is named."""
    many = "s" if " and " in numbers else ""
    return f"proofs/repair: Theorem{many} {numbers}" if numbers else ""


def _theorem(model: Any, problem: Any) -> str:
    """The theorem that says whether there is a maximum, ``""`` where the
    argument has no number of its own."""
    family = model._family()
    if family == "GeneralizedOneRenewal":
        return _on_page("1" if problem.name in _LAWS else "")
    if family == "ARI":
        return _on_page("12")
    if isinstance(problem, OtherLife):
        return _on_page("17" if problem.has_maximum().spike else "16")
    if life_of(model.model.dist) == "Exponential":
        return _on_page("18")
    if family == "ARA":
        return _on_page("3")
    if isinstance(problem, _repair_proof.EndsOfRepair):
        return _on_page("4")
    if not isinstance(problem, RepairProblem):
        return ""
    if problem.shape is not None:
        found = np.isfinite(problem._rayleigh_top())
        return _on_page("11 and 15" if found else "")
    if problem.pull == 0:
        return _on_page("5")
    return _on_page("4 and 11" if problem.way else "4")


def _of_a_ceiling(problem: RepairProblem) -> str:
    """The theorems that :meth:`RepairProblem.ceiling` goes by."""
    if problem.name == "Exponential":
        return _on_page("14 and 18")
    if problem.bounded:
        return _on_page("8 and 14")
    if problem.pull == 0:
        return _on_page("5 and 14")
    if problem.shape is not None:
        return _on_page("8, 11, 14 and 15")
    return _on_page("8, 9, 10, 11 and 14")


def theorem_of_fit(model: Any) -> str:
    """The theorems that a ``"verified"`` fit is the best by.

    Examples
    --------
    >>> from surpyval.recurrent import ARA
    >>> from surpyval.recurrent.renewal._maximum import theorem_of_fit
    >>> theorem_of_fit(ARA.fit([3, 5, 9, 10], c=[0, 0, 0, 1]))
    'proofs/repair: Theorems 8 and 14'
    """
    if model._family() == "GeneralizedOneRenewal":
        return _on_page("2")
    args = getattr(getattr(model, "_neg_ll", None), "args", None)
    problem = None if args is None else _problem(model, args[0])
    if not isinstance(problem, RepairProblem):
        return ""
    return _of_a_ceiling(problem)


def exists(model: Any) -> Any:
    """``maximum_exists``: ``True``, ``False`` or ``None``, with why, and the
    theorem that says so."""
    answer, problem = _answer(model)
    if answer.exists is None:
        return None
    why = answer.why
    if answer.exists:
        why = "the data meet the model's condition for a maximum"
    return bool(answer.exists), why, _theorem(model, problem)


def check(model: Any) -> MaximumCheck:
    """``maximum_check()``: the proofs that take too long for every fit."""
    args = getattr(getattr(model, "_neg_ll", None), "args", None)
    if args is None:
        return MaximumCheck.not_known(
            "the data are needed, and a model that was saved has none"
        )
    answer, problem = _answer(model)
    if answer.exists is False:
        none = MaximumCheck.none(answer.why)
        return replace(none, theorem=_theorem(model, problem))
    there_is = _theorem(model, problem) if answer.exists else ""
    family = model._family()
    value = float(model.log_likelihood)
    if family == "GeneralizedOneRenewal":
        gap, _ = problem.settle(np.asarray(model._mle, dtype=float), value)
        if gap is not None:
            concave = MaximumCheck.proven(
                gap,
                "the likelihood is concave",
                True if answer.exists is True else None,
            )
            return replace(
                concave, theorem=_on_page("2"), exists_theorem=there_is or None
            )
        why = "the likelihood is not known to be concave with this life"
        return _left(answer, why, there_is)
    if family == "ARI":
        found, gap, _ = _ari_proof.check_fit(model)
        why = (
            "a search in boxes over the repair and the shape (and one "
            "covariate that is a number) that did not come to an end, or "
            "more of these than it takes"
        )
        how = "a ceiling over boxes of every repair and shape"
        by = _BOXES
    elif isinstance(problem, RepairProblem):
        gap, _ = problem.shortfall(value)
        found = answer
        why = "the ceiling was not brought down to the fit"
        how = "a ceiling over every repair, at its best shape and scale"
        by = _of_a_ceiling(problem)
    else:
        found, gap, _ = _repair_proof.check_fit(model)
        why = _OTHER + (
            "; with one that is a number and a Weibull life, a bound "
            "outside the boxes searched was too loose"
        )
        how = "a ceiling over boxes of every repair, shape and coefficient"
        by = _BOXES if problem is None else ""
    if gap is not None:
        # (a ceiling this near the fit does not show that a maximum exists)
        known = answer.exists is True or found.exists is True
        if known and not there_is and by == _BOXES:
            there_is = _BOXES
        answered = MaximumCheck.proven(gap, how, True if known else None)
        return replace(answered, theorem=by, exists_theorem=there_is or None)
    return _left(answer if answer.exists else found, why, there_is)


def _left(answer: Answer, why: str, there_is: str) -> MaximumCheck:
    if answer.exists:
        return replace(MaximumCheck.exists(why), theorem=there_is)
    return MaximumCheck.not_known(why)
