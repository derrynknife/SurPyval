r"""Data on which an additive hazards likelihood has a highest point: the
converse of the ridge (:mod:`._ridge`).

For failures at known times above 0 and units still running, watched from 0,
and a baseline ``h_0``, ``H_0`` with a location and a spread (Weibull,
LogNormal, LogLogistic, Normal, Gumbel, Logistic) or a Gamma. A unit has the
hazard ``h_i = h_0(x_i) + e_i`` and the cumulative hazard ``H_i = H_0(x_i) +
x_i e_i``, ``e_i = beta'Z_i``. Both are at least 0 at every ``x_i``: that is
the model's support.

**A balance** is a set of units with weights ``w_i > 0`` and ``sum w_i Z_i =
0``: units whose covariates are all 0, or that pull against each other. In it
the coefficients cancel:

.. math::
    \sum w_i h_i = \sum w_i h_0(x_i), \qquad
    \sum (w_i / x_i) H_i = \sum (w_i / x_i) H_0(x_i)

So a failure in a balance has a hazard of at most a constant times the largest
baseline hazard at the balance's times, and the units of a balance have
together at least a constant times the baseline's cumulative hazard there.

**The condition.** Some balance that holds a failure has all of its times at or
before ``T``, and another has all of its times after ``T``. For a Weibull or a
Gumbel, whose hazard grows as fast as its cumulative hazard, the second also
holds a unit seen at or after the last failure of all. Then there is a highest
point.

*Why.* Any one unit adds at most ``log(2 h_0(x_i))`` or a constant: its
``-H_i`` is not above 0, and if ``e_i > h_0`` it adds ``log(2 e_i) - x_i e_i``
at most. Let the baseline run off, that is leave every closed and bounded set
of its parameters.

- *It concentrates* at or after the middle ``m`` between ``T`` and the second
  balance: ``log h_0`` at the times of the first falls to minus infinity as
  fast as ``H_0`` grows past a place (a square over the variance for a Normal,
  one over the scale for a Logistic, the shape for the others). So the failure
  of the first balance costs that, while the others gain the log of one over
  the spread, or, for a Weibull or a Gumbel, ``v = b log(x / alpha)`` at the
  last failure, against ``H_0`` there, ``e^v``, which the second balance costs.
- *It concentrates before* ``m``: ``H_0`` grows without end at the times of the
  second balance, in the same measure, and that is lost.
- *It moves away or spreads out*: ``h_0`` falls to 0 at every time, and with it
  the failure of the first balance; or ``H_0`` rises without end at every time,
  and is lost by the second, faster than the logs of ``h_0`` gain. (A Gamma's
  shape falling to 0 does the one or the other: its ``h_0`` is at most a
  constant times the shape over the survival, so that either that is small or
  ``H_0`` is of the size of the log of the shape.)

So the log-likelihood falls to minus infinity. On a closed and bounded set of
baselines the coefficients cannot run off either: along a direction that moves
some ``e_i``, that unit loses ``x_i e_i``, or leaves the support. (A direction
that moves none is a coefficient that the data do not determine, which the fit
holds.) The log-likelihood is continuous there, or minus infinity, and the
support is closed. So it has a highest point.

In plain words: two failures of the baseline alone, at different ages, among
units whose covariates are all 0, are enough for a Normal, LogNormal, Logistic,
LogLogistic or Gamma; so are one failure and a unit still running at a later
age. For a Weibull or a Gumbel some unit of that kind also has to be seen as
late as the last failure.

*Not necessary.* Between this and the ridge are data of which nothing is said.
For a Weibull or a Gumbel without that last unit, there is one more argument
(:func:`_in_groups`): the covariates put each unit in one group, two failures
at different ages have covariates of 0, and in every other group the ages are
not all the same.

*Why.* A coefficient above 0 only takes from a unit's gain, as above. One below
0 is stopped by the support at its group's units, first at its earliest age
``s``: ``-e <= H_0(s) / s``. As the shape grows with ``alpha < s``, a unit of
the group seen at ``x > s`` keeps at least half of ``H_0(x)``, ``(x /
alpha)^b``, which is more than ``b log(s / alpha)``, all that each of those at
``s`` can gain. So no group gains more than the log of the shape, and the
failures at 0 lose the shape times the log of the ratio of their ages. In every
other way off the failures at 0 lose as before.

*For a Weibull* less is enough, and that is enough for a Gompertz: a unit seen
as late as the last failure is in a balance, of units of any age, and a failure
is in one whose units were all seen before it (:func:`_by_last_unit`). The
proof is that of a ceiling for large shapes
(``docs/proofs/additive_weibull.rst``, Theorems 5 and 10). It is so with late
entry too (Theorem 15), but for a Weibull where every unit entered late: the
shape can then fall to 0 as the scale runs off, and a member has to be as high
as that limit.

Were all the units of a group seen at one age, their baseline could be
cancelled there. That can leave no highest point even with two failures at 0:
failures at 4 and 5 there, and three at 20 in the group. The Weibull with
``alpha = 5`` gains ``3 log 4`` a unit of shape and loses ``log 5/4``
(:mod:`._earlier_ridge`).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

from surpyval.univariate.parametric.fitters.concave import family_of
from surpyval.utils.maximum_check import Existence
from surpyval.utils.no_maximum_proof import Model, prove, rows_of

from ..kinds import ADDITIVE_HAZARD
from . import _other_shapes, _shape_ceiling
from ._earlier_ridge import gathers_last, rises_earlier
from ._ridge import find_ridge

#: The baselines covered, and whether the hazard grows as the cumulative one.
_BASELINES = {
    "Weibull_": True,
    "Gumbel_": True,
    "LogNormal_": False,
    "LogLogistic_": False,
    "Normal_": False,
    "Logistic_": False,
    "Gamma_": False,
}
#: Those of :func:`_by_last_unit`, and the theorem
_LATE = {"Weibull_": "Theorem 5", "Gompertz_": "Theorem 10"}

#: The page with the proofs, and that of the ceiling over a Weibull's shapes
PAGE = "proofs/additive_distributional"
SHAPES = "proofs/additive_weibull"

_NOT_KEPT = (
    "no failure and later age were found among units whose covariates "
    "cancel, which would keep the baseline from concentrating"
)
_RUNS_OFF = (
    "every unit entered late, so the shape can fall to 0 as the scale runs "
    "off, and no fit was shown to be as high as that limit"
)
_KEPT = (
    "failures and later ages among units whose covariates cancel keep the "
    "baseline from concentrating"
)


def balanced(Z: npt.NDArray) -> npt.NDArray:
    """Which rows of ``Z`` are in a balance: a mask of the largest set of rows
    that has weights, all above 0, with which it adds to 0; none where that is
    not shown.

    A direction ``d`` with ``d'Z_i >= 0`` for every row, above 0 for some,
    rules those out of any balance. Without one there is a balance of all the
    rows (Stiemke). The directions are found, and that there is none proven, by
    ``no_maximum_proof.prove``, for which the rows are units found failed."""
    left = np.arange(len(Z))
    while left.size:
        some = Z[left]
        moved = np.any(some != 0, axis=0)
        if not moved.any():
            break
        some = some[:, moved]
        rows = rows_of(np.zeros(len(some)), np.ones(len(some)), some)
        proof = prove(rows, Model(False, spread=False, concave=True))
        if proof.along is None:
            if not proof.exists:
                left = left[:0]
            break
        by = some @ proof.along[2:]
        out = by > 1e-9 * float(np.max(np.abs(by)))
        if not out.any():
            left = left[:0]
            break
        left = left[~out]
    out = np.zeros(len(Z), dtype=bool)
    out[left] = True
    return out


def _by_last_unit(x: npt.NDArray, failed: npt.NDArray, Z: npt.NDArray) -> bool:
    # (the latest unit in a balance: the others of the first failure's have
    # the most room before it)
    late = x >= np.max(x[failed])
    late[late] &= balanced(Z)[late]
    if not late.any():
        return False
    return _holds(x < np.max(x[late]), failed, Z)


def _by_balances(
    x: npt.NDArray, failed: npt.NDArray, Z: npt.NDArray, grows: bool
) -> bool:
    ages = np.unique(x)
    # The earliest age by which a balance holds a failure: found by halving,
    # as a balance stays one as units are added
    low, high = 0, ages.size - 1
    if not _holds(x <= ages[-1], failed, Z):
        return False
    while low < high:
        middle = (low + high) // 2
        if _holds(x <= ages[middle], failed, Z):
            high = middle
        else:
            low = middle + 1
    late = x > ages[low]
    if grows:
        # (a balance of all of them, one as late as the last failure)
        return _holds(late, x >= np.max(x[failed]), Z)
    return _holds(late, late, Z)


def _holds(some: npt.NDArray, wanted: npt.NDArray, Z: npt.NDArray) -> bool:
    """Whether a balance of the units ``some`` has one that is ``wanted``."""
    at = np.flatnonzero(some)
    if not np.any(wanted[at]):
        return False
    zero = np.all(Z[at] == 0, axis=1)
    return bool(np.any(wanted[at] & zero)) or bool(
        np.any(wanted[at] & balanced(Z[at]))
    )


def _in_groups(x: npt.NDArray, failed: npt.NDArray, Z: npt.NDArray) -> bool:
    if np.any(np.sum(Z != 0, axis=1) > 1):
        return False
    zero = np.all(Z == 0, axis=1)
    if np.unique(x[zero & failed]).size < 2:
        return False
    for column in Z.T:
        at = column != 0
        if np.any(column[at] < 0) or np.unique(x[at]).size < 2:
            return False
    return True


def has_highest_point(
    dist: Any, data: Any, Z: npt.NDArray
) -> "tuple[bool | None, str, str]":
    """Whether an additive hazards likelihood is proven to have a highest point
    on ``data``, ``Z`` the covariates whose coefficients are searched, with
    nothing held; why; and by which theorem."""
    family = family_of(dist)
    if family not in _BASELINES and family not in _LATE:
        return None, "not known for this baseline", ""
    n = np.asarray(data._likelihood_counts(), dtype=float)
    kept = n > 0
    c = np.asarray(data.c)[kept]
    t = np.asarray(data.t, dtype=float)[kept]
    if (
        not np.all(np.isin(c, (0, 1)))
        or not np.any(c == 0)
        or np.any(np.isfinite(t) & (t != dist.support[0]))
        and not (family in _LATE and not np.any(np.isfinite(t[:, 1])))
    ):
        return (
            None,
            "known only for failures at known times and units still running, "
            "watched from the start (or from later on, with a Weibull or a "
            "Gompertz baseline)",
            "",
        )
    x = np.asarray(data.x, dtype=float)
    x = (x[:, 0] if x.ndim == 2 else x)[kept]
    if not np.all(x > 0) or not np.all(np.isfinite(x)):
        return None, "known only for times above 0", ""
    failed, Z = c == 0, np.asarray(Z, dtype=float)[kept]
    entered = t[:, 0] > 0
    if np.any(entered):
        if not _by_last_unit(x, failed, Z):
            return None, _NOT_KEPT, ""
        if family == "Weibull_" and np.all(entered):
            # (settled by the fit: :func:`_above_the_limit`)
            return None, _RUNS_OFF, ""
        return True, _KEPT, f"{SHAPES}: Theorem 15"
    if family in _BASELINES:
        grows = _BASELINES[family]
        if _by_balances(x, failed, Z, grows) or (
            grows and _in_groups(x, failed, Z)
        ):
            return True, _KEPT, f"{PAGE}: Theorems A3 and A4"
    if family in _LATE and _by_last_unit(x, failed, Z):
        return True, _KEPT, f"{SHAPES}: {_LATE[family]}"
    return None, _NOT_KEPT, ""


def _above_the_limit(model: Any) -> bool:
    """Whether a member at the fit's shape is as high as the limit that a
    Weibull baseline has at a shape of 0 where every unit entered late
    (theorem 15 of the page on it): there is a highest point then."""
    rows = _shape_ceiling.rows_of(model)
    if isinstance(rows, str) or not _shape_ceiling.trusted():
        return False
    limit = _shape_ceiling.ceiling_at_0(rows)
    s = float(model.params[1])
    rows = _other_shapes.law_at(rows, s)
    best = _shape_ceiling.best_at(rows, s)
    if best is None:
        return False
    found = _shape_ceiling.log_likelihood(rows, s, best[0], best[1:])
    return bool(found.lo >= limit)


def exists(model: Any) -> "Existence | None":
    """``maximum_exists`` of a parametric additive hazards ``model``: the
    condition above, or the ridge's; ``None`` for any other model."""
    fitted = searched(model)
    if fitted is None:
        return None
    free, held = fitted
    k = int(model.model.k_dist)
    if held or not set(range(k)) <= set(free):
        return Existence(None, "not known with a parameter held at a value")
    params = np.nan_to_num(np.asarray(model.params, dtype=float))
    aliased = set(range(params.size)) - set(free)
    ridge = find_ridge(model.model, model.data, params, aliased)
    if ridge is not None:
        start = float(model.model.dist.support[0])
        at = [j - k for j in free[k:]]
        if not gathers_last(model.data, start, ridge, at):
            return Existence(
                None,
                "the likelihood seems to rise without limit as the baseline's "
                "failures gather at the last failure, but that rests on sums "
                "that rounding could change",
            )
        # (A11 is of every kind of row)
        return Existence(
            False,
            "the likelihood rises without limit as the baseline's failures "
            "gather at the last failure",
            f"{PAGE}: Theorem A11",
        )
    if rises_earlier(model.model, model.data, params, aliased) is not None:
        return Existence(
            False,
            "the likelihood rises without limit as the baseline's failures "
            "gather at one age and the coefficients cancel it after that",
            f"{PAGE}: Theorems A1 and A2",
        )
    Z = np.asarray(model.data.Z, dtype=float)[:, [j - k for j in free[k:]]]
    found = has_highest_point(model.model.dist, model.data, Z)
    if found[1] == _RUNS_OFF and _above_the_limit(model):
        return Existence(True, _KEPT, f"{SHAPES}: Theorem 15")
    return Existence(*found)


def searched(model: Any) -> "tuple[list[int], bool] | None":
    """The places of the parameters of an additive hazards ``model`` that were
    searched, and whether one is held at a value other than a coefficient's 0;
    ``None`` for any other model, and one whose covariates are measured from
    their means (its baseline is that of a unit that need not be there)."""
    if getattr(model, "kind", None) != ADDITIVE_HAZARD:
        return None
    pmap, dist = model.reg_model.phi_param_map, model.model.param_map
    k = len(dist)
    places = {**dist, **{name: k + j for name, j in pmap.items()}}
    fixed = {
        name: v for name, v in dict(model.fixed).items() if name in places
    }
    center = getattr(model, "center", None)
    if center is not None and np.any(np.asarray(center, dtype=float)):
        return None
    given = any(name in dist or (v == v and v) for name, v in fixed.items())
    params = np.asarray(model.params, dtype=float)
    free = [
        j
        for name, j in sorted(places.items(), key=lambda item: item[1])
        if name not in fixed and np.isfinite(params[j])
    ]
    return free, given
