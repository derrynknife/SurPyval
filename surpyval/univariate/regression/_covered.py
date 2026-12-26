"""A fitted proportional hazards or odds regression whose likelihood is not
known to be concave, proven to be the maximum by :mod:`._baseline_cover`: its
data and parameters in that module's terms, and back."""

from __future__ import annotations

import copy
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt

from surpyval.univariate.parametric.fitters.concave import (
    ANY_CENSORING,
    family_of,
    kinds_of_data,
)
from surpyval.univariate.parametric.fitters.share_proof import (
    POSITION_AND_SPREAD,
)
from surpyval.utils.maximum_proof import PROVEN_WITHIN, not_below_rounding
from surpyval.utils.weights import as_weighted

from ._baseline_cover import BETWEEN, EXACT, FAILED, RUNNING, Problem, cover
from ._baseline_scan import best_of_all
from .kinds import PROPORTIONAL_HAZARD, PROPORTIONAL_ODDS

_Array = npt.NDArray

_LINKS = {PROPORTIONAL_HAZARD: "hazard", PROPORTIONAL_ODDS: "odds"}
#: The curves that are straight lines: those regressions are concave.
_STRAIGHT = {("hazard", "smallest"), ("odds", "logistic")}


class CoverProof(NamedTuple):
    """What is proven of a fit."""

    #: The most that the log-likelihood can be higher anywhere; ``None``
    #: where that is not proven.
    gap: "float | None" = None
    #: Parameters with a higher log-likelihood, where some were met.
    higher: "_Array | None" = None
    #: Why nothing is proven.
    why: str = ""


class Check(NamedTuple):
    """What :func:`check_maximum` finds of a fitted model."""

    #: Whether the data have a maximum under the model: ``True`` and
    #: ``False`` on a proof, ``None`` where it is not known.
    exists: "bool | None"
    #: The most that the log-likelihood can be higher than the fit's anywhere,
    #: in the units of ``neg_ll()``; ``None`` where that is not proven.
    gap: "float | None"
    #: Parameters with a higher log-likelihood, where some were met.
    higher: "_Array | None"
    #: Why there is none, or what is missing.
    reason: str


class _Terms(NamedTuple):
    """A fit in the terms of the cover."""

    problem: Problem
    #: The fit's ``(a, b)`` and free coefficients there.
    t: _Array
    gamma: _Array
    #: The direction in which ``(a, b)`` is free, where it is not both; or
    #: no direction, where it is held.
    free: "_Array | None"
    #: What its log-likelihood is less than that of the ages.
    constant: float
    log: bool


def _terms_of(
    kind: str,
    dist: Any,
    data: Any,
    params: _Array,
    held: "tuple[int, ...]",
) -> "_Terms | None":
    family = POSITION_AND_SPREAD.get(family_of(dist))
    link = _LINKS.get(kind)
    if family is None or link is None:
        return None
    law, log, to, _ = family
    if (link, law) in _STRAIGHT:
        return None
    kinds = kinds_of_data(data, dist.support)
    if not (kinds <= ANY_CENSORING and "exact" in kinds):
        return None
    k = len(dist.param_map)
    Z = np.asarray(data.Z, dtype=float)
    if Z.shape[1] != params.size - k:
        return None
    if link == "odds":
        Z = -Z
    code = np.full(len(Z), RUNNING)
    x = np.zeros(len(Z))
    for mask, value, row in (
        (data.mask_o, data.x_o, EXACT),
        (data.mask_r, data.x_r, RUNNING),
        (data.mask_l, data.x_l, FAILED),
    ):
        code[mask], x[mask] = row, value
    since = np.zeros(len(Z))
    code[data.mask_i] = BETWEEN
    since[data.mask_i], x[data.mask_i] = data.x_il, data.x_ir
    n = np.asarray(data._likelihood_counts(), dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        y = np.log(x) if log else x
        since = np.log(since) if log else since
    # (after age 0 and by another is by that one)
    code = np.where((code == BETWEEN) & np.isneginf(since), FAILED, code)
    # (running at age 0 says nothing)
    keep = ~((code == RUNNING) & np.isneginf(y))
    y, Z, code, n = y[keep], Z[keep], code[keep], n[keep]
    since = since[keep]
    if not (np.all(np.isfinite(y)) and np.ptp(y) > 0):
        return None
    loose = [j for j in range(Z.shape[1]) if j + k not in held]
    fixed = [j for j in range(Z.shape[1]) if j + k in held]
    known = Z[:, fixed] @ params[k:][fixed]
    problem = Problem(link, law, y, Z[:, loose], code, n, known, since)
    middle, spread = problem.middle, problem.spread
    a, b = to(*params[:k])
    failed = code == EXACT
    constant = problem.failures * float(np.log(spread))
    if log:
        constant += float(n[failed] @ y[failed])
    free: "_Array | None" = None
    if k == 1 and 0 not in held or k == 2 and 1 in held and 0 not in held:
        free = np.array([1.0, 0.0])
    elif k == 2 and 0 in held and 1 not in held:
        # v = b (y - m), with m the position held
        m = float(np.log(params[0])) if log and law != "normal" else params[0]
        free = np.array([middle - m, spread])
    elif k == 2 and 0 in held or k == 1 and 0 in held:
        free = np.zeros(2)
    return _Terms(
        problem,
        np.array([a + b * middle, b * spread]),
        params[k:][loose],
        free,
        constant,
        log,
    )


def _back(
    dist: Any, terms: _Terms, held: "tuple[int, ...]", old: _Array, at: Any
) -> _Array:
    """The parameters at ``at``, an ``(a, b)`` and free coefficients."""
    t, gamma = at
    k = len(dist.param_map)
    b = t[1] / terms.problem.spread
    out = old.copy()
    own = POSITION_AND_SPREAD[family_of(dist)][3](
        t[0] - b * terms.problem.middle, b
    )
    for i in range(k):
        if i not in held:
            out[i] = own[i]
    loose = [j for j in range(k, old.size) if j not in held]
    out[loose] = gamma
    return out


def best_start(kind: str, dist: Any, data: Any) -> "_Array | None":
    """The parameters of the highest point that a look over every baseline
    meets (:mod:`._baseline_scan`), for a proportional hazards regression that
    the cover applies to, with nothing held; ``None`` for any other."""
    if kind != PROPORTIONAL_HAZARD:
        return None
    k = len(dist.param_map)
    size = k + np.asarray(data.Z).shape[1]
    terms = _terms_of(kind, dist, data, np.ones(size), ())
    if terms is None or terms.free is not None:
        return None
    found = best_of_all(terms.problem)
    if found is None:
        return None
    out = _back(dist, terms, (), np.ones(size), found[:2])
    return out if np.all(np.isfinite(out)) else None


def cover_proof(
    kind: str,
    dist: Any,
    data: Any,
    params: npt.ArrayLike,
    held: "tuple[int, ...]" = (),
    log_likelihood: "float | None" = None,
) -> "CoverProof | None":
    """What :mod:`._baseline_cover` proves of the fit ``params`` of the
    regression of ``kind`` with the baseline ``dist`` to ``data``, with the
    parameters ``held`` (by position) at their values. ``None`` where it does
    not apply. ``log_likelihood`` is that of the fit by the model itself,
    which has to be the same here.

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval import WeibullPO
    >>> from surpyval.univariate.regression._covered import cover_proof
    >>> x = [3.0, 5.0, 6.0, 8.0, 9.0, 12.0, 14.0, 20.0]
    >>> Z = [0, 1, 0, 1, 0, 1, 1, 0]
    >>> model = WeibullPO.fit(x, Z, c=[0, 0, 0, 0, 0, 0, 1, 1])
    >>> proof = cover_proof(
    ...     "Proportional Odds", model.distribution, model.data, model.params
    ... )
    >>> proof.gap < 1e-6
    True
    """
    params = np.asarray(params, dtype=float)
    if not np.all(np.isfinite(params)):
        return None
    terms = _terms_of(kind, dist, data, params, held)
    if terms is None:
        return None
    problem, t, gamma = terms.problem, terms.t, terms.gamma
    if not (np.all(np.isfinite(t)) and t[1] > 0):
        return None
    with np.errstate(all="ignore"):
        value = problem.value(t, gamma)
    if log_likelihood is not None:
        here = value - terms.constant
        if not abs(here - log_likelihood) <= 1e-8 * (1.0 + abs(here)):
            return CoverProof(why="another likelihood")
    if terms.free is not None and not np.any(terms.free):
        # the baseline is held, and the rest concave
        with np.errstate(all="ignore"):
            best, found = problem.highest(t[None], gamma[None])
            settled = problem.settles(t, gamma)
        if not settled:
            return CoverProof(why="coefficients")
        gap = max(float(best[0]) - value, 0.0)
        if gap > PROVEN_WITHIN:
            higher = _back(dist, terms, held, params, (t, found.gamma[0]))
            return CoverProof(higher=higher)
        return CoverProof(not_below_rounding(gap, value))
    out = cover(problem, t, gamma, terms.free)
    if out.higher is not None:
        return CoverProof(higher=_back(dist, terms, held, params, out.higher))
    if not out.done:
        return CoverProof(why=out.why)
    return CoverProof(not_below_rounding(max(out.above, 0.0), value))


#: What is said for each way in which the cover comes to nothing.
_MISSING = {
    "far": (
        "it is not shown that the likelihood falls as the baseline runs off, "
        "as it need not where a covariate is far from 0, the covariates take "
        "in a constant, or no unit with every covariate at 0 failed"
    ),
    "cells": "the search over every baseline was given up",
    "coefficients": "the data hardly determine the coefficients, or not",
    "too many rows": "there are too many different rows",
    "higher": "the likelihood is higher at other parameters",
}
_NOT_COVERED = (
    "no proof is known for this model with these rows (truncated ones, say, "
    "or none that failed at a known age)"
)


def check_maximum(model: Any) -> Check:
    """Whether the data of a fitted parametric regression have a maximum, and
    whether the fit is it, by every proof there is: that of the fit, and
    :func:`cover_proof`, which takes about a third of the time of a fit and
    is not part of one.

    Examples
    --------
    >>> from surpyval import LogNormalPH
    >>> from surpyval.univariate.regression._covered import check_maximum
    >>> x = [3.0, 5.0, 6.0, 8.0, 9.0, 12.0, 14.0, 20.0]
    >>> model = LogNormalPH.fit(x, [0, 1, 0, 1, 0, 1, 1, 0])
    >>> model.maximum
    'not proven'
    >>> found = check_maximum(model)
    >>> found.exists, found.gap < 1e-6
    (True, True)
    """
    if model.maximum == "verified" and model.maximum_gap is not None:
        return Check(True, float(model.maximum_gap), None, "")
    data = model.data
    center = np.asarray(model.center, dtype=float)
    if np.any(center != 0):
        data = copy.copy(data)
        data.add_covariates(np.asarray(data.Z, dtype=float) - center)
    names = {**model.distribution_param_map}
    k = len(names)
    names.update({key: k + j for key, j in model.phi_param_map.items()})
    held = tuple(sorted(names[key] for key in model.fixed if key in names))
    weight = as_weighted(1.0, data.n, data.w)
    proof = cover_proof(
        model.kind,
        model.distribution,
        data,
        model.params,
        held,
        -float(model.neg_ll()) / weight,
    )
    answer = getattr(model.data, "_answer", None)
    exists = True if answer is not None and answer.exists else None
    if proof is None:
        return Check(exists, None, None, _NOT_COVERED)
    if proof.gap is not None:
        return Check(True, proof.gap * weight, None, "")
    if proof.higher is not None:
        return Check(exists, None, proof.higher, _MISSING["higher"])
    return Check(exists, None, None, _MISSING.get(proof.why, proof.why))
