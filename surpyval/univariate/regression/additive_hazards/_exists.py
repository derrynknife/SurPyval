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
from scipy.optimize import linprog

from surpyval.univariate.parametric.fitters.concave import family_of
from surpyval.utils.linalg import finite_lstsq
from surpyval.utils.maximum_check import Existence
from surpyval.utils.no_maximum_proof import Model, prove, rows_of

from .._prediction import baseline_kind
from ..kinds import ADDITIVE_HAZARD
from . import _other_shapes, _shape_ceiling
from ._earlier_ridge import gathers_last, rises_earlier
from ._linear_region import BASELINES, concave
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
    if baseline_kind(model.model.dist) in BASELINES:
        # (the hazard is linear in the parameters: no ridge)
        return _of_a_linear_hazard(model, free, held)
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


def _of_a_linear_hazard(
    model: Any, free: "list[int]", held: bool
) -> Existence:
    """Which theorem says that there is a best answer, of an Exponential or a
    Rayleigh baseline's fit that is known to be it: that of data on which each
    unit was seen alive for a time, and some with a failure among them have
    covariates that cancel. No other fit is answered for."""
    unknown = Existence(None, "")
    data = model.data
    if held or 0 not in free or model.maximum != "verified":
        return unknown
    if not concave(data):
        if _in_windows(model, free):
            why = "each group's rows bound its hazard from both sides"
            return Existence(True, why, f"{PAGE}: Theorem A16")
        return unknown
    x = np.asarray(data.x, dtype=float)
    first = x if x.ndim == 1 else x[:, 0]
    c = np.asarray(data.c)
    entry = np.asarray(data.t, dtype=float)[:, 0]
    entry = np.where(np.isfinite(entry), np.maximum(entry, 0.0), 0.0)
    until = np.where(c == -1, entry, np.maximum(first, entry))
    says = (until > entry) | (c != 1)
    if not np.all((until > entry)[says]):
        return unknown
    Z = np.asarray(data.Z, dtype=float)[:, [j - 1 for j in free if j]]
    Z, until, failed = Z[says], until[says], (c != 1)[says]
    # (each covariate in its own units: the programme's tolerance is not)
    size = np.max(np.abs(Z), axis=0, initial=0.0)
    Z = Z / np.where(size > 0, size, 1.0)
    if baseline_kind(model.model.dist) == "Rayleigh":
        left = until - Z @ finite_lstsq(Z, until, rcond=None)[0]
        cancels = np.max(np.abs(left)) <= 1e-6 * np.max(until)
        if cancels and not np.any(entry[says] > 0):
            return unknown
    balance = linprog(
        np.zeros(len(Z)),
        A_eq=np.vstack([Z.T, failed.astype(float)]),
        b_eq=np.r_[np.zeros(Z.shape[1]), 1.0],
    )
    if balance.status != 0:
        return unknown
    # (and to within rounding of its own terms: values of one covariate can
    # be of very different sizes)
    left = np.abs(balance.x @ Z)
    if np.any(left > 1e-9 * (balance.x @ np.abs(Z))):
        return unknown
    why = "each unit was seen alive for a time, and the baseline is not 0"
    return Existence(True, why, f"{PAGE}: Theorem A13")


def _in_windows(model: Any, free: "list[int]") -> bool:
    """Whether Theorem A16 says that there is a best answer: with an
    Exponential baseline, windows that end and covariates that name groups."""
    data = model.data
    if baseline_kind(model.model.dist) != "Exponential":
        return False
    Z = np.asarray(data.Z, dtype=float)[:, [j - 1 for j in free if j]]
    named, group = np.unique(Z, axis=0, return_inverse=True)
    apart = named[np.any(named != 0, axis=1)]
    if len(apart) == len(named) or (
        len(apart) and np.linalg.matrix_rank(apart) < len(apart)
    ):
        return False
    x, c = np.asarray(data.x, dtype=float), np.asarray(data.c)
    first, last = (x, x) if x.ndim == 1 else (x[:, 0], x[:, 1])
    entry, end = np.asarray(data.t, dtype=float).T
    entry = np.where(np.isfinite(entry), np.maximum(entry, 0.0), 0.0)
    a = np.where(c == -1, entry, np.maximum(first, entry))
    b = np.where(c == 1, end, np.minimum(last, end))
    says = (a > entry) | (b < end) | (c == 0)
    n, ends = np.asarray(data.n, dtype=float), np.isfinite(end)
    if getattr(data, "w", None) is not None:
        n = n * np.asarray(data.w, dtype=float)
    with np.errstate(invalid="ignore"):
        early = np.where(ends, (entry + end - a - b) / 2.0, entry - a)
    for g in range(len(named)):
        of = says & (np.ravel(group) == g)
        if not np.any(a[of] > entry[of]):
            return False
        if np.any(~ends[of] & (c[of] != 1)):
            continue
        size = n[of] @ (entry[of] + np.where(ends[of], end[of], a[of]))
        if not n[of] @ early[of] > 1e-9 * size:
            return False
    return True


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


def theorem_of_fit(model: Any) -> str:
    """The theorem that a ``"verified"`` fit with an Exponential or a Rayleigh
    baseline is the best by, with its page; ``""`` for any other model.

    Examples
    --------
    >>> from surpyval import ExponentialAH
    >>> from surpyval.univariate.regression.additive_hazards._exists import (
    ...     theorem_of_fit,
    ... )
    >>> x, Z = [4, 7, 9, 12, 15], [0, 1, 0, 1, 0]
    >>> theorem_of_fit(ExponentialAH.fit(x, Z))
    'proofs/additive_distributional: Theorem A14'
    """
    if searched(model) is None or model.data is None:
        return ""
    kind = baseline_kind(model.model.dist)
    if kind not in BASELINES:
        return ""
    if concave(model.data):
        return f"{PAGE}: Theorem A14"
    if kind != "Exponential":
        return ""
    return f"{PAGE}: Theorem A15; Proofs That a Fit Has a Solution: Theorem 6"
