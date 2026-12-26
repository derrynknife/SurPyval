"""The proofs that take longer than a fit may spend on them, for a fitted
copula model: :func:`check`.

What is checked is the copula's own stage, its margins held as they are
(``how="IFM"``); each margin says of itself whether its fit is proven. Margins
and copula fitted together have no proof here, only
:func:`._existence.maximum_exists`: their likelihood is concave in nothing, and
can have more than one peak.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt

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
    >>> found.exists, found.short_by < 1e-6
    (True, True)
    """
    if hasattr(model, "_dependence"):
        return _regression(model)
    exists, why = _existence.maximum_exists(model)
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
    dep, data = model._dependence, model.data
    if data is None:
        return Checked(None, None, None, "the model was not fitted")
    if model.method != "IFM":
        return Checked(
            None, None, None, "margins and dependence together: not known"
        )
    layout = model._parameter_layout()
    parts = layout.build(layout.values)
    params = np.asarray(model.params, dtype=float)[: layout.n_cop]
    if parts is None or not np.isfinite(params).all():
        return Checked(None, None, None, "the fit has no parameters")
    dims = [m.prepare(*data.dimension(d)) for d, m in enumerate(parts[1])]
    for d in dims:
        d["logf"] = np.zeros_like(d["logf"])
    family, n = dep.family, data.n
    if not params.size:
        return Checked(True, 0.0, None, "the copula has no parameter")

    def value(p: npt.NDArray) -> float:
        return -float(dep.neg_ll(p, dims, n))

    with np.errstate(all="ignore"):
        if dep.W is None:
            exists, why = _existence.copula_stage(family, dims, n, params)
            if exists is False or not _proof.covers(family):
                return Checked(exists, None, None, why)
            one = _one_number(family, dims, n, float(params[0]))
            at = np.array([one.theta])
            return _against_the_fit(
                value, params, at, one.short_by, exists, why
            )
        theta = np.broadcast_to(dep.theta(params), n.shape)
        gap = _proof_dependence.by_group(family, dims, n, dep.W, theta)
        if gap is not None:
            return Checked(True, gap, None, "each group has its own")
        found = _proof_dependence.prove(family, dims, n, dep.W, params)
        return _against_the_fit(
            value,
            params,
            found.entries,
            found.short_by,
            found.exists or None,
            (
                "the likelihood falls far out"
                if found.exists
                else "coefficients without end are not ruled out"
            ),
        )
