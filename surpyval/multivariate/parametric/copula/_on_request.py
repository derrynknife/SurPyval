"""The proofs that take longer than a fit may spend on them, for a fitted
copula model: :func:`check`.

What is checked is the copula's own stage, its margins held as they are
(``how="IFM"``); each margin says of itself whether its fit is proven. Margins
and copula fitted together have no proof here, only
:func:`._existence.maximum_exists`: their likelihood is concave in nothing, and
can have more than one peak.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt

from surpyval.utils import maximum_check as shared
from surpyval.utils.maximum_check import MaximumCheck
from surpyval.utils.maximum_check import maximum_check as check_of
from surpyval.utils.maximum_check import measure_of
from surpyval.utils.maximum_proof import PROVEN_WITHIN

from . import (
    _existence,
    _proof,
    _proof_dependence,
    _proof_nd,
)

#: How many times the work of a proof at a fit one on request may take, for the
#: families of two series.
_TIMES = 50.0

#: Why a dependence that names groups is the best
_GROUPS = "each group has its own"


class Checked(NamedTuple):
    """What :func:`check` found."""

    #: Whether a maximum is proven to exist, or not to; ``None`` for neither
    exists: bool | None
    #: The most that the log-likelihood of the fit can be below its highest
    #: value; ``None`` where that is not proven
    short_by: float | None
    #: Parameters of the copula that are likelier than the fit's by more than
    #: ``PROVEN_WITHIN``, where some were come across
    likelier: npt.NDArray | None
    why: str


class _Thorough(_proof.Problem):
    """A problem that is gone on with while there is work left."""

    def climb(self, *args: Any) -> tuple[float, float, float]:
        return _proof_nd.climb(*args)


def _one_number(
    family: Any, dims: list, weights: Any, theta: float
) -> _proof.Proof:
    found = _proof.prove(family, dims, weights, theta)
    if found is not None and found.short_by is not None:
        return found
    base = getattr(family, "base", family)
    mirrored = base.name == "Frank" and theta < 0
    work = _proof._Work(len(weights), _TIMES)
    problem = _Thorough(family, dims, weights, mirrored, work)
    if not problem.known:
        return _proof.Proof(theta, None)
    other = (
        _Thorough(family, dims, weights, not mirrored, work)
        if base.name == "Frank"
        else None
    )
    return _proof.prove_problem(problem, other, theta, PROVEN_WITHIN)


def check(model: Any) -> Checked:
    """Whether the copula of ``model`` is proven to be the likeliest for its
    margins, however long that takes (seconds).

    Examples
    --------
    >>> from surpyval import Weibull
    >>> from surpyval.multivariate import Gumbel
    >>> from surpyval.multivariate.parametric.copula._on_request import check
    >>> margins = [Weibull.from_params([10 * (d + 1), 2]) for d in range(3)]
    >>> x = Gumbel.from_params([1.8], margins).random(40, random_state=1)
    >>> c = (x > 20).astype(int)
    >>> x[x > 20] = 20
    >>> model = Gumbel.fit(x, c=c, margins=margins)
    >>> model.maximum
    'not proven'
    >>> found = check(model)
    >>> found.exists, bool(found.short_by < 1e-6)
    (True, True)
    """
    if hasattr(model, "_dependence"):
        return _regression(model)
    exists, why, _ = _existence.maximum_exists(model)
    if model.data is None or model.method != "IFM":
        return Checked(exists, None, None, why)
    family, n = model.copula, model.data.n
    params = np.asarray(model.params, dtype=float)
    dims = family._prepared(model.margins, model.data)
    for d in dims:
        d["logf"] = np.zeros_like(np.asarray(d["logf"], dtype=float))
    if exists is False or not np.isfinite(params).all():
        return Checked(exists, None, None, why)
    if not params.size:
        return Checked(True, 0.0, None, why)
    at, gap = params, None
    with np.errstate(all="ignore"):
        if _proof.covers(family):
            found = _one_number(family, dims, n, float(params[0]))
            at, gap = np.array([found.theta]), found.short_by
        elif _proof_nd.covers(family):
            found = _proof_nd.prove(
                family,
                dims,
                n,
                float(params[0]),
                times=_proof_nd.ON_REQUEST,
            )
            at, gap = np.array([found.theta]), found.short_by
        elif hasattr(family, "structure") or hasattr(family, "edges"):
            # (a Gaussian of more series, or a vine: as at the fit)
            at, gap = family._proven(model.margins, model.data, params)

        def value(p: npt.NDArray) -> float:
            return -float(family.neg_ll(p, dims, n))

        return _against_the_fit(value, params, at, gap, exists, why)


def _against_the_fit(
    value: Any,
    params: npt.NDArray,
    at: npt.NDArray,
    gap: float | None,
    exists: bool | None,
    why: str,
) -> Checked:
    """What a proof at ``at`` says of the fit's ``params``."""
    short = 0.0 if np.array_equal(at, params) else value(at) - value(params)
    if gap is not None:
        exists = True
        gap = max(short, 0.0) + gap
        if gap > 3 * PROVEN_WITHIN:
            return Checked(True, None, at, "another peak is higher")
        return Checked(True, gap, None, why)
    likelier = at if short > PROVEN_WITHIN else None
    return Checked(exists, None, likelier, why)


def _regression(model: Any) -> Checked:
    """The same for a ``CopulaRegression``."""
    if model.data is None or model.method != "IFM":
        return Checked(None, None, None, "margins and dependence together")
    dep, n = model._dependence, model.data.n
    family, dims, params, W = _existence.regression_rows(model)
    if not np.isfinite(params).all():
        return Checked(None, None, None, "the fit has no parameters")
    if not params.size:
        return Checked(True, 0.0, None, "the copula has no parameter")

    def value(p: npt.NDArray) -> float:
        return -float(dep.neg_ll(p, dims, n))

    with np.errstate(all="ignore"):
        if W is None:
            exists, why, _ = _existence.copula_stage(family, dims, n, params)
            if exists is False or not _proof.covers(family):
                return Checked(exists, None, None, why)
            one = _one_number(family, dims, n, float(params[0]))
            at = np.array([one.theta])
            return _against_the_fit(
                value, params, at, one.short_by, exists, why
            )
        theta = np.broadcast_to(dep.theta(params), n.shape)
        gap = _proof_dependence.by_group(family, dims, n, W, theta)
        if gap is not None:
            return Checked(True, gap, None, _GROUPS)
        found = _proof_dependence.prove(family, dims, n, W, params)
        why = (
            "the likelihood falls without bound far out"
            if found.exists
            else "coefficients without end are not ruled out"
        )
        return _against_the_fit(
            value,
            params,
            found.entries,
            found.short_by,
            found.exists or None,
            why,
        )


def maximum_check(model: Any) -> MaximumCheck:
    """``model.maximum_check()`` of a copula model or a ``CopulaRegression``,
    for ``surpyval.utils.maximum_check``: :func:`check`, and of each margin
    that was fitted what it says of itself."""
    exists, why, known_by = _existence.exists(model)
    if exists is False:
        return replace(MaximumCheck.none(why), theorem=known_by)
    found = check(model)
    given = "" if model.method == "MLE" else " given the fitted margins"
    if found.likelier is not None:
        value = _fitted_value(model)
        return MaximumCheck.beaten(
            found.likelier,
            value(found.likelier) - value(np.asarray(model.params)),
            f"another copula of the family is likelier{given}",
            exists=exists,
        )
    if found.short_by is None:
        return (
            replace(MaximumCheck.exists(why), theorem=known_by)
            if exists
            else MaximumCheck.not_known(why or found.why)
        )
    gap, named = found.short_by, {}
    if np.size(model.params):  # (else the copula has nothing to prove)
        named["the copula"] = _theorem_of(model, found.why)
    for d, margin in enumerate(model.margins if model.method == "IFM" else ()):
        if not hasattr(margin, "maximum") or measure_of(margin) is None:
            continue  # (given, or with no likelihood of its own)
        own = check_of(margin)
        if own.status != "proven" or own.gap is None:
            return MaximumCheck.not_known(
                "the copula is proven to be the best given the margins; "
                f"of a margin: {own.why}"
            )
        gap += own.gap
        named[f"margin {d + 1}"] = own.theorem
    answer = MaximumCheck.proven(
        gap, f"the best{given}: no other copula of the family is likelier"
    )
    best = shared._of_every_part(named) if named else ""
    return replace(
        answer, theorem=best, exists_theorem=known_by if exists else best
    )


def theorems(model: Any) -> str:
    """The theorems by which a fit that was found to be the best is it: the
    copula's, and those of the margins that were fitted."""
    named = {"the copula": _theorem_of(model)} if np.size(model.params) else {}
    for d, margin in enumerate(model.margins):
        measure = measure_of(margin) if hasattr(margin, "maximum") else None
        if measure is not None:
            named[f"margin {d + 1}"] = shared._theorem(margin, measure)
    return shared._of_every_part(named) if named else ""


def _theorem_of(model: Any, why: str = "") -> str:
    """The theorem by which a copula, or a dependence, is the best (``why``
    says by which road, of a dependence)."""
    by = _existence.by
    if hasattr(model, "_dependence"):
        if model._dependence.W is None:
            return by(5)
        return by(11, 5) if why == _GROUPS else by(12, 13)
    family = model.copula
    if hasattr(family, "edges"):
        return by(10, 5)
    if _proof.covers(family) or _proof_nd.covers(family):
        return by(5)
    return by(7) if np.all(np.asarray(model.data.c) == 0) else by(8)


def _fitted_value(model: Any) -> Any:
    """The copula's log-likelihood at the fitted margins."""
    if hasattr(model, "_dependence"):
        family, dims, params, _ = _existence.regression_rows(model)
        target, k = model._dependence, params.size
    else:
        target = model.copula
        dims = target._prepared(model.margins, model.data)
        k = len(np.asarray(model.params))
    n = model.data.n
    return lambda p: -float(target.neg_ll(np.asarray(p)[:k], dims, n))
