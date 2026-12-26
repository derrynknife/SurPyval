"""A fitted proportional hazards or odds regression whose likelihood is not
known to be concave, proven to be the maximum by :mod:`._baseline_cover`: its
data and parameters in that module's terms, and back."""

from __future__ import annotations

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

from ._baseline_cover import EXACT, FAILED, RUNNING, Problem, cover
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
    if not (kinds <= ANY_CENSORING - {"interval"} and "exact" in kinds):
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
    n = np.asarray(data._likelihood_counts(), dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        y = np.log(x) if log else x
    # (running at age 0 says nothing)
    keep = ~((code == RUNNING) & np.isneginf(y))
    y, Z, code, n = y[keep], Z[keep], code[keep], n[keep]
    if not (np.all(np.isfinite(y)) and np.ptp(y) > 0):
        return None
    loose = [j for j in range(Z.shape[1]) if j + k not in held]
    fixed = [j for j in range(Z.shape[1]) if j + k in held]
    problem = Problem(
        link, law, y, Z[:, loose], code, n, Z[:, fixed] @ params[k:][fixed]
    )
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
        if not found.found[0]:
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
