"""What is proven of a regression by ``how="MOM"`` or ``how="MPS"``, for
``model.maximum_exists`` and ``model.maximum_check()``
(``utils.maximum_check``, whose table names these functions).

The coefficients are worked out from the data again, and how far they can be
from the one solution of their equations is known from one look. The model's
own are then held to them, and its baseline to the data:

- by moments, to the mean and the variance of the ages over their fitted means
  (of their logs, for a LogNormal);
- by spacings, by the proof that no other baseline has a higher product of
  spacings of the ages brought to one value of the covariates. That is what the
  method does with its coefficients: it is no proof that other coefficients
  have not a higher one, and with other coefficients it has many peaks
  (Theorem 6).

A gap is in the measure's own units: the squared distance between the moments,
each in parts of itself, or the log of the product of spacings.

The theorems are those of ``docs/proofs/regressions_by_moments.rst`` and
``docs/proofs/regressions_by_moments_two_laws.rst``.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt

from surpyval.univariate.parametric.fitters.concave import family_of
from surpyval.utils.maximum_check import Existence, MaximumCheck

from ._direct_moments import (
    Coefficients,
    means_off,
    moment_coefficients,
    spaced_rows,
)
from ._moment_fit import Law, law_of
from .kinds import PROPORTIONAL_HAZARD

_WEIBULL = "proofs/regressions_by_moments"
_TWO = "proofs/regressions_by_moments_two_laws"
_ONE_SAMPLE = "proofs/direct_moments_and_spacings"
_SPACINGS = "proofs/other_measures: Theorem 6"

#: By family and method, the theorems that say that there is a best answer,
#: and those that say that a fit is it. (``""``: argued. The LogNormal's
#: moments are least squares on the logs, which has a formula.) By spacings
#: none says that there is one over the coefficients too.
_THEOREMS = {
    ("Weibull_", "MOM"): (
        f"{_WEIBULL}: Theorems 1 and 4",
        f"{_WEIBULL}: Theorems 2 and 4; {_ONE_SAMPLE}: Theorem 2",
    ),
    ("Weibull_", "MPS"): (
        "",
        f"{_WEIBULL}: Theorems 1, 2 and 5; {_SPACINGS}",
    ),
    ("LogLogistic_", "MOM"): (
        f"{_WEIBULL}: Theorems 1 and 4; {_TWO}: Theorem 1",
        f"{_WEIBULL}: Theorem 2; {_TWO}: Theorem 1; {_ONE_SAMPLE}: Theorem 4",
    ),
    ("LogLogistic_", "MPS"): (
        "",
        f"{_TWO}: Theorem 3; {_SPACINGS}",
    ),
    ("LogNormal_", "MPS"): (
        "",
        f"{_TWO}: Theorem 3; {_SPACINGS}",
    ),
    ("LogNormal_", "MOM"): ("", ""),
}

#: That a Weibull by proportional hazards is the same model as one by
#: accelerated lives, and so is its answer
_SAME_MODEL = f"{_WEIBULL}: Theorem 7"

#: Why ``maximum_exists`` is not known of a fit by spacings
_BASELINE_ALONE = (
    "by spacings one is shown for the baseline alone, with the coefficients "
    "held: whether there is one over the coefficients too is not known"
)
_NOT_THE_ANSWER = "the model is not shown to be this method's own answer"

#: How far the model's log middle ages can be from those of the solution and
#: be said to be them, and so the moments. They come out at 1e-15 to 1e-12
_AT_THE_SOLUTION = 1e-8


class _Again(NamedTuple):
    """The first step, made again from the model's data."""

    law: Law
    found: Coefficients
    x: npt.NDArray
    #: The covariates that have a coefficient
    Z: npt.NDArray
    n: npt.NDArray


def _again(model: Any) -> "_Again | str":
    """The coefficients of the model's data, or why they are not known."""
    data = getattr(model, "data", None)
    if data is None or getattr(model, "_restored", False):
        return "the model does not carry the data of its fit"
    law = law_of(model.model, model.how)
    if law is None or (family_of(model.dist), model.how) not in _THEOREMS:
        return "SurPyval has no proof for this family by this method"
    free = np.isfinite(_split(model)[1])
    x, n = np.asarray(data.x, dtype=float), np.asarray(data.n, dtype=float)
    t = np.asarray(data.t, dtype=float)
    plain = x.ndim == 1 and np.all(np.asarray(data.c) == 0) and np.all(x > 0)
    if not plain or np.any((t[:, 0] > 0) | np.isfinite(t[:, 1])):
        return "the theorems are of units that all failed, seen from age 0"
    Z = np.asarray(data.Z, dtype=float)[:, free]
    found = law.coefficients(x, Z, n)
    if found is None:
        return "the equations of the coefficients could not be solved again"
    return _Again(law, found, x, Z, n)


def moment_fit_exists(model: Any) -> Existence:
    """Whether the data of a regression by moments have an answer; for one by
    spacings that is not known, of the coefficients and the baseline
    together.

    Examples
    --------
    >>> import surpyval as sp
    >>> from surpyval.univariate.regression._moment_proof import (
    ...     moment_fit_exists,
    ... )
    >>> x, Z = [1.0, 3.0, 6.0, 10.0], [0, 0, 1, 1]
    >>> moment_fit_exists(sp.WeibullAFT.fit(x, Z, how="MOM")).exists
    True
    """
    again = _again(model)
    if isinstance(again, str):
        return Existence(None, again)
    if model.how == "MPS":
        return Existence(None, _BASELINE_ALONE)
    by = _theorems(model)[0]
    if again.found.explained:
        return Existence(False, "the covariates explain every age", by)
    return Existence(
        True,
        "the covariates do not explain every age, and then there is one",
        by,
    )


def check_moment_fit(model: Any) -> MaximumCheck:
    """The proof that a regression by moments or by spacings is the answer of
    its method.

    Examples
    --------
    >>> import surpyval as sp
    >>> from surpyval.univariate.regression._moment_proof import (
    ...     check_moment_fit,
    ... )
    >>> x, Z = [1.0, 3.0, 6.0, 10.0], [0, 0, 1, 1]
    >>> check_moment_fit(sp.WeibullPH.fit(x, Z, how="MPS")).status
    'proven'
    """
    again = _again(model)
    if isinstance(again, str):
        return MaximumCheck.not_known(again)
    known = moment_fit_exists(model)
    if known.exists is False:
        return replace(MaximumCheck.none(known.why), theorem=known.theorem)
    if known.exists:
        short = replace(MaximumCheck.exists(known.why), theorem=known.theorem)
    else:
        short = MaximumCheck.not_known(_NOT_THE_ANSWER)
    if again.found.explained:
        return short
    slopes = _slopes(model, again)
    away = _away(slopes, again)
    if not away <= _AT_THE_SOLUTION:
        return short
    # The baseline of the ages over the solution's middles, by the model's own
    # coefficients: they carry it from its place to the mean covariates
    found = again.found
    at = found.log_middle + float((_centre(model) - found.middle) @ slopes)
    own = again.law.moved(_split(model)[0], -at)
    region = ""
    if model.how == "MOM":
        gap = away**2 + _moments_apart(model.dist, own, again)
        if not gap <= _AT_THE_SOLUTION**2:
            return short
        why = (
            "every fitted mean is that of the one solution, and the spread is "
            f"that of the data, to {np.sqrt(2.0 * gap):.1g} of themselves"
        )
    else:
        by = _short_by(model.dist, own, again)
        if by is None:
            return short
        gap, region = by, "every baseline with these coefficients"
        why = (
            f"the coefficients are those by {again.law.words}, and with them "
            "no other baseline has a higher product of spacings (other "
            "coefficients can have)"
        )
    return replace(
        MaximumCheck.proven(gap, why, exists=known.exists),
        theorem=_theorems(model)[1],
        region=region,
        exists_theorem=known.theorem,
    )


def _theorems(model: Any) -> "tuple[str, str]":
    """The theorems of :data:`_THEOREMS` for ``model``."""
    exists, fit = _THEOREMS[family_of(model.dist), model.how]
    if model.kind == PROPORTIONAL_HAZARD:
        exists = f"{exists}; {_SAME_MODEL}" if exists else ""
        fit = f"{fit}; {_SAME_MODEL}"
    return exists, fit


def _split(model: Any) -> "tuple[npt.NDArray, npt.NDArray]":
    """The baseline's parameters and the coefficients, of those that the
    model predicts with."""
    params = np.asarray(model.params, dtype=float)
    return params[: model.k_dist], params[model.k_dist :]


def _free(model: Any) -> npt.NDArray:
    return np.isfinite(_split(model)[1])


def _centre(model: Any) -> npt.NDArray:
    """The covariates that the model's baseline is at."""
    free = _free(model)
    centre = getattr(model, "center", None)
    if centre is None:
        return np.zeros(int(free.sum()))
    return np.asarray(centre, dtype=float)[free]


def _slopes(model: Any, again: _Again) -> npt.NDArray:
    """The model's coefficients as those of the log of a middle age."""
    baseline, coefficients = _split(model)
    slopes = coefficients[_free(model)]
    if model.kind == PROPORTIONAL_HAZARD:
        assert again.law.hazards is not None
        slopes = slopes / again.law.hazards(baseline)
    # (SurPyval's sign is that of a shorter life)
    return -slopes


def _away(slopes: npt.NDArray, again: _Again) -> float:
    """How far the log of a middle age by ``slopes`` can be from that of the
    solution, at any unit, but for a number that is the same for all: that is
    the baseline's."""
    found = again.found
    apart = (again.Z - found.middle) @ (slopes - found.theta[1:])
    if again.law.coefficients is moment_coefficients:
        off = means_off(found, again.x, again.Z, again.n)
    else:
        off = _least_squares_off(again)
    return float(np.max(np.abs(apart), initial=0.0)) + off


def _least_squares_off(again: _Again) -> float:
    """The same of least squares on the logs. The equations are linear: what
    the residuals leave of them is the distance."""
    Z, n = again.Z - again.found.middle, again.n
    U = np.column_stack([np.ones(len(n)), Z / np.sqrt(n @ Z**2 / n.sum())])
    root = np.sqrt(n)
    Q, R = np.linalg.qr(root[:, None] * U)
    left = np.linalg.solve(R, Q.T @ (root * again.found.log_ratio))
    return float(np.max(np.abs(U @ left)))


def _moments_apart(dist: Any, own: npt.NDArray, again: _Again) -> float:
    """The squared distance of the mean and the spread of the law ``own`` from
    those of the ages over their fitted middles, each in parts of itself."""
    logs, n = again.found.log_ratio, again.n / again.n.sum()
    family = family_of(dist)
    with np.errstate(all="ignore"):
        if family == "LogNormal_":
            # (the logs' mean, in units of their spread)
            sigma = float(np.sqrt(n @ logs**2))
            mean, ratio = own[0] / sigma, (own[1] / sigma) ** 2
        else:
            mean, relative = _log_moments(family, own)
            ratio = relative / float(n @ np.expm1(logs) ** 2)
        apart = mean**2 + (0.5 * np.log(ratio)) ** 2
    return float(apart) if np.isfinite(apart) else np.inf


def _log_moments(family: str, own: npt.NDArray) -> "tuple[float, float]":
    """The log of the mean, and the variance over its square."""
    from scipy.special import gammaln

    from surpyval.univariate.parametric.fitters import (
        direct_moments_and_spacings as direct,
    )

    t = 1.0 / own[1]
    if family == "Weibull_":
        log_ratio = direct.weibull_ratio(np.array([t]))[0][0]
        relative = float(np.expm1(log_ratio))
        return float(np.log(own[0]) + gammaln(1.0 + t)), relative
    # (a LogLogistic; its variance over the mean square is 1 - w cot(w))
    p = float(direct.loglogistic_share(np.array([t * t]))[0][0])
    return float(np.log(own[0]) - np.log(np.sinc(t))), p / (1.0 - p)


def _short_by(dist: Any, own: npt.NDArray, again: _Again) -> "float | None":
    """How far the log of the product of spacings can be below the highest,
    or ``None`` where that is not proven."""
    from surpyval.univariate.parametric.fitters.spacings_proof import (
        prove_best,
        spacings_of,
    )

    ratios, counts, k = spaced_rows(again.found, again.n)
    if family_of(dist) == "LogNormal_":
        params = own * k
    else:
        params = np.array([own[0] ** k, own[1] / k])
    rows = spacings_of(ratios, np.zeros(len(ratios)), counts)
    best = prove_best(dist, rows, params)
    if best is None or not best[0].holds or best[0].moved:
        return None
    return float(best[0].short_by or 0.0)
