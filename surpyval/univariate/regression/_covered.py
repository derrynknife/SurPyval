"""A fitted proportional hazards or odds regression whose likelihood is not
known to be concave, proven to be the maximum by :mod:`._baseline_cover`: its
data and parameters in that module's terms, and back."""

from __future__ import annotations

import copy
from dataclasses import replace
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt

from surpyval.univariate.parametric.fitters.concave import (
    ANY_CENSORING,
    family_of,
    kinds_of_data,
)
from surpyval.univariate.parametric.fitters.direct_shape import DIRECT
from surpyval.univariate.parametric.fitters.share_proof import (
    POSITION_AND_SPREAD,
)
from surpyval.utils.maximum_check import Existence, MaximumCheck
from surpyval.utils.maximum_proof import PROVEN_WITHIN, not_below_rounding
from surpyval.utils.own_law import known_class
from surpyval.utils.weights import as_weighted

from ._baseline_cover import BETWEEN, EXACT, FAILED, RUNNING, Problem, cover
from ._baseline_scan import best_of_all
from ._data_say import data_say, no_upper_limit
from ._grouped_ages import grouped_ages_say, lost_quietly
from .kinds import (
    ACCELERATED_FAILURE_TIME,
    PROPORTIONAL_HAZARD,
    PROPORTIONAL_ODDS,
)

_Array = npt.NDArray

_LINKS = {PROPORTIONAL_HAZARD: "hazard", PROPORTIONAL_ODDS: "odds"}
#: The curves that are straight lines: those regressions are concave.
_STRAIGHT = {("hazard", "smallest"), ("odds", "logistic")}
#: The most rows that every fit is asked about.
_MOST_ROWS = 1000


class CoverProof(NamedTuple):
    """What is proven of a fit."""

    #: The most that the log-likelihood can be higher anywhere; ``None``
    #: where that is not proven.
    gap: "float | None" = None
    #: Parameters with a higher log-likelihood, where some were met.
    higher: "_Array | None" = None
    #: Why nothing is proven.
    why: str = ""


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


#: The most of the ages' range that lies between a baseline's 1% and 99% ages
#: for it to close on one age. (Of 220 small samples with a covariate 20 to 300
#: from 0 the baselines that the likelihood drew to one age had at most 0.025,
#: and those of ordinary peaks at least 0.37.)
_ONE_AGE = 0.05


def closes_on_one_age(dist: Any, params: npt.ArrayLike, x: Any) -> bool:
    """Whether the baseline ``dist`` with ``params`` (its own come first) has
    all but its first and last failures at next to one age, by the side of the
    range of the ages ``x`` (:data:`_ONE_AGE`; of their logs, for a life that
    begins at 0).

    Examples
    --------
    >>> from surpyval import Logistic
    >>> from surpyval.univariate.regression._covered import closes_on_one_age
    >>> [closes_on_one_age(Logistic, [5, s], [1, 11]) for s in (0.05, 0.06)]
    [True, False]
    """
    own = np.asarray(params, dtype=float)[: len(dist.param_map)]
    ages = np.unique(np.asarray(x, dtype=float))
    ages = ages[np.isfinite(ages)]
    with np.errstate(all="ignore"):
        ends = np.asarray(dist.qf(np.array([0.01, 0.99]), *own), dtype=float)
        if dist.support[0] == 0:
            ages, ends = np.log(ages[ages > 0]), np.log(ends)
        reach = float(np.ptp(ages)) if ages.size > 1 else 1.0
        return bool(ends[1] - ends[0] < _ONE_AGE * reach)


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
}
_WHY = "no baseline does better, at any coefficients"


def _held(model: Any) -> "tuple[int, ...]":
    """The parameters held, by position."""
    k = len(model.distribution_param_map)
    names = dict(model.distribution_param_map)
    names.update({key: k + j for key, j in model.phi_param_map.items()})
    return tuple(sorted(names[key] for key in model.fixed if key in names))


def _data_of(model: Any) -> Any:
    """The data, with the covariates from where the fit has them."""
    center = np.asarray(model.center, dtype=float)
    if not np.any(center != 0):
        return model.data
    data = copy.copy(model.data)
    data.add_covariates(np.asarray(data.Z, dtype=float) - center)
    return data


def _what_the_theorems_are_about(model: Any) -> bool:
    """Whether what ``model`` maximised is what the proofs are about: the
    likelihood itself, with no penalty, of covariates that act through
    ``exp(beta'Z)``, each coefficient free over the whole line. (A custom
    ``phi`` or ``phi_bounds``, or a ``penalizer``, can give a best answer to
    data that have none without it, and the other way round.)"""
    from ._fit_skeleton import LogLinearPhi

    if getattr(model, "penalty", None) is not None:
        return False
    if getattr(model.reg_model, "phi", None) is not LogLinearPhi.phi:
        return False
    return nothing_bounded(
        getattr(model.model, "phi_bounds", ()), model.data.Z
    )


def nothing_bounded(bounds: Any, Z: Any) -> bool:
    """Whether a link's ``phi_bounds``, for the covariates ``Z``, bound no
    coefficient.

    Examples
    --------
    >>> from surpyval.univariate.regression._covered import nothing_bounded
    >>> nothing_bounded(((None, None),), [[1.0]])
    True
    >>> nothing_bounded(lambda Z: ((0, None),) * Z.shape[1], [[1.0]])
    False
    """
    if callable(bounds):
        bounds = bounds(np.asarray(Z, dtype=float))
    return all(
        (low is None or low == -np.inf) and (high is None or high == np.inf)
        for low, high in bounds
    )


#: What is said of a fit that they are not about.
_NOT_ABOUT = (
    "the proofs are about the likelihood without a penalty, and covariates "
    "that act through exp(beta'Z) with coefficients that nothing bounds"
)


def rises_without_limit(model: Any) -> bool:
    """Whether the likelihood of a proportional hazards fit is proven to have
    no upper limit (:func:`._data_say.no_upper_limit`), so that the fit
    is at a local maximum at best. Asked at every fit: a linear programme in
    the rows, not asked of more than :data:`_MOST_ROWS`.

    Examples
    --------
    >>> from surpyval import LogisticPH
    >>> from surpyval.univariate.regression._covered import (
    ...     rises_without_limit,
    ... )
    >>> x = [1, 5, 6, 7, 8]
    >>> model = LogisticPH.fit(x, Z=[[0], [1], [1.1], [1], [1.1]])
    >>> rises_without_limit(model), model.maximum
    (True, 'local maximum')
    """
    if getattr(model, "kind", None) != PROPORTIONAL_HAZARD or model.fixed:
        return False
    if not _what_the_theorems_are_about(model):
        return False
    params = np.asarray(model.params, dtype=float)
    data = _data_of(model)
    if len(data.Z) > _MOST_ROWS:
        return False
    if not np.all(np.isfinite(params)):
        # (a column that says nothing; only the data count here)
        params = np.ones(params.size)
    terms = _terms_of(model.kind, model.distribution, data, params, ())
    if terms is None:
        return False
    law = POSITION_AND_SPREAD[family_of(model.distribution)][0]
    return no_upper_limit(terms.problem, law)


def baseline_exists(model: Any) -> "Existence | None":
    """Whether the data of a fitted regression have a maximum under it, where
    the data alone say (:mod:`._data_say`, and
    :func:`._grouped_ages.grouped_ages_say`), for ``model.maximum_exists``.

    Examples
    --------
    >>> from surpyval import LogNormalPO
    >>> from surpyval.univariate.regression._covered import baseline_exists
    >>> x = [3.0, 5.0, 6.0, 8.0, 9.0, 12.0, 14.0, 20.0]
    >>> said = baseline_exists(LogNormalPO.fit(x, [0, 1, 0, 1, 0, 1, 1, 0]))
    >>> said.exists, said.theorem
    (True, 'proofs/regressions: Theorem 9')
    """
    kind = getattr(model, "kind", None)
    if kind not in (*_LINKS, ACCELERATED_FAILURE_TIME) or model.fixed:
        return None
    if not _what_the_theorems_are_about(model):
        return Existence(None, _NOT_ABOUT)
    data = _data_of(model)
    if kind == ACCELERATED_FAILURE_TIME:
        if not lost_quietly(kind, model.distribution):
            return None
        kinds = kinds_of_data(data, model.distribution.support)
        if family_of(model.distribution) == "Rayleigh_" or not (
            kinds <= ANY_CENSORING
        ):
            return None
        said = grouped_ages_say(data, np.asarray(data.Z, dtype=float))
        if said is None:
            return None
        return Existence(
            said,
            (
                "no choice of one age in each group explains every row"
                if said
                else "one age in each group explains every row, so that the "
                "likelihood rises without limit as the law tightens there"
            ),
            "proofs/regressions: Theorem 8",
        )
    params = np.asarray(model.params, dtype=float)
    if not np.all(np.isfinite(params)):
        params = np.ones(params.size)
    terms = _terms_of(kind, model.distribution, data, params, ())
    if terms is None:
        return None
    law = POSITION_AND_SPREAD[family_of(model.distribution)][0]
    return Existence(*data_say(terms.problem, law))


#: The regressions whose likelihood is concave, so that a fit is proven as it
#: is made: the baselines, by the kind.
_CONCAVE = {
    PROPORTIONAL_HAZARD: {
        *("Weibull_", "Exponential_", "Gumbel_", "Rayleigh_", "Geometric_"),
        *("DiscreteWeibull_", "Gompertz_"),
    },
    ACCELERATED_FAILURE_TIME: {
        *("Weibull_", "Exponential_", "Rayleigh_", "LogNormal_"),
        "LogLogistic_",
    },
    PROPORTIONAL_ODDS: {"Logistic_", "LogLogistic_"},
}


def theorem_of_fit(model: Any) -> str:
    """The theorem that a ``"verified"`` regression is the best by, with its
    page: on data without windows, with nothing held. ``""`` for any other.

    Examples
    --------
    >>> import surpyval as surv
    >>> from surpyval.univariate.regression._covered import theorem_of_fit
    >>> x, Z = [4, 7, 9, 12, 15], [0, 1, 0, 1, 0]
    >>> theorem_of_fit(surv.LogNormalAFT.fit(x, Z))
    'proofs/regressions: Theorem 5'
    >>> theorem_of_fit(surv.WeibullPH.fit(x, Z))
    'proofs/weibull_direct_regressions: Theorem 3'
    >>> theorem_of_fit(surv.LogisticPO.fit(x, Z))
    'proofs/logistic_solved: Theorem 4'
    >>> theorem_of_fit(surv.WeibullPH.fit(x, Z, tl=1))
    ''
    """
    kind = getattr(model, "kind", None)
    if kind not in _CONCAVE or model.fixed or model.data is None:
        return ""
    if not _what_the_theorems_are_about(model):
        return ""
    if model.optimizer == DIRECT:
        # (its gap is from one look, and not from planes)
        if family_of(model.distribution) in ("LogLogistic_", "Logistic_"):
            return "proofs/logistic_solved: Theorem 4"
        return "proofs/weibull_direct_regressions: Theorem 3"
    dist = model.distribution
    data = _data_of(model)
    if not kinds_of_data(data, dist.support) <= ANY_CENSORING:
        return ""
    groups = lost_quietly(kind, dist) and (
        grouped_ages_say(data, np.asarray(data.Z, dtype=float)) is True
    )
    if known_class(dist) in _CONCAVE[kind] or groups:
        return "proofs/regressions: Theorem 5"
    return ""


def check_maximum(model: Any) -> MaximumCheck:
    """:func:`cover_proof` of a fitted regression, for
    ``model.maximum_check()``: it takes about a third of the time of a fit, and
    is not part of one.

    Examples
    --------
    >>> from surpyval import LogNormalPH
    >>> x = [3.0, 5.0, 6.0, 8.0, 9.0, 12.0, 14.0, 20.0]
    >>> model = LogNormalPH.fit(x, [0, 1, 0, 1, 0, 1, 1, 0])
    >>> model.maximum
    'not proven'
    >>> found = model.maximum_check()
    >>> found.status, found.gap < 1e-6
    ('proven', True)
    """
    if getattr(model, "kind", None) not in _LINKS:
        return MaximumCheck.not_known("no proof is known for this model")
    if not _what_the_theorems_are_about(model):
        return MaximumCheck.not_known(_NOT_ABOUT)
    data = _data_of(model)
    said = baseline_exists(model)
    if said is not None and said.exists is False:
        return replace(MaximumCheck.none(said.why), theorem=said.theorem)
    weight = as_weighted(1.0, data.n, data.w)
    proof = cover_proof(
        model.kind,
        model.distribution,
        data,
        model.params,
        _held(model),
        -float(model.neg_ll()) / weight,
    )
    if proof is None:
        return MaximumCheck.not_known(
            "no proof is known for this model with these rows (truncated "
            "ones, say, or none that failed at a known age)"
        )
    if proof.gap is not None:
        found = MaximumCheck.proven(proof.gap * weight, _WHY)
        return replace(found, theorem="proofs/regressions: Theorem 15")
    for higher in (getattr(model, "_higher_point", None), proof.higher):
        if higher is None:
            continue
        by = float(model.neg_ll())
        by -= float(model.model.neg_ll(data, *higher)) * weight
        if by > 0:
            return MaximumCheck.beaten(
                higher, by, "met in a search over every baseline"
            )
    why = _MISSING.get(proof.why, proof.why)
    if said is not None and said.exists:
        return replace(MaximumCheck.exists(why), theorem=said.theorem)
    return MaximumCheck.not_known(why)
