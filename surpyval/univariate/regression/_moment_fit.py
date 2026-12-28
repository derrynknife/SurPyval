"""``how="MOM"`` and ``how="MPS"`` of the regressions that have them (#2423):
the checks of the data, the fit (``_direct_moments``, ``_direct_two_laws``) put
in a model, and what
such a model says where a fit by maximum likelihood would answer from its
likelihood.

``how="MLE"`` never comes here.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
import numpy.typing as npt
from scipy.optimize import OptimizeResult

from surpyval.univariate.parametric.fitters.concave import family_of
from surpyval.univariate.parametric.fitters.direct_shape import DIRECT
from surpyval.utils.ways_out import BY_MOMENTS

from ._direct_moments import (
    Baseline,
    Coefficients,
    by_spacings,
    moment_coefficients,
    weibull_by_moments,
)
from ._direct_two_laws import (
    log_coefficients,
    loglogistic_by_moments,
    lognormal_by_moments,
)
from .kinds import ACCELERATED_FAILURE_TIME, PROPORTIONAL_HAZARD

if TYPE_CHECKING:
    from surpyval.utils.surpyval_data import SurpyvalData

    from .parametric_regression_model import ParametricRegressionModel

METHODS = ("MLE", "MOM", "MPS")

_NAMES = {"MOM": "moments", "MPS": "product of spacings"}


class Law(NamedTuple):
    """How one family is fitted by one method. The fit is of an accelerated
    failure time model: a family adds its entries to :data:`LAWS` and no
    more."""

    #: The first step, ``(x, Z, n)`` to the :class:`Coefficients`, or ``None``
    #: where the steps did not arrive
    coefficients: Callable[..., "Coefficients | None"]
    #: Its words, after "Coefficients by"
    words: str
    #: The second, ``(found, n, dist)`` to the family's parameters for the ages
    #: over their fitted middles
    baseline: Callable[..., "Baseline | None"]
    #: ``(params, s)`` to those of the same law with every age times ``e^s``
    moved: Callable[[npt.NDArray, float], npt.NDArray]
    #: What the coefficients are multiplied by where the model is told as one
    #: of proportional hazards; ``None`` for a family that is not one
    hazards: "Callable[[npt.NDArray], float] | None" = None


def _scale_moved(params: npt.NDArray, s: float) -> npt.NDArray:
    """For a family whose first parameter is a scale."""
    with np.errstate(over="ignore"):
        return np.array([params[0] * np.exp(s), *params[1:]])


def _log_moved(params: npt.NDArray, s: float) -> npt.NDArray:
    """For one whose first parameter is the mean of the log."""
    return np.array([params[0] + s, *params[1:]])


def _shape(params: npt.NDArray) -> float:
    return float(params[1])


_WEIBULL = (_scale_moved, _shape)
_LEAST_SQUARES = (log_coefficients, "least squares on the log ages")

#: By family (``family_of``) and method
LAWS: "dict[tuple[str, str], Law]" = {
    ("Weibull_", "MOM"): Law(
        moment_coefficients, "moments", weibull_by_moments, *_WEIBULL
    ),
    ("Weibull_", "MPS"): Law(
        moment_coefficients, "moments", by_spacings, *_WEIBULL
    ),
    # (the moments of the logs, as in a fit of one sample)
    ("LogNormal_", "MOM"): Law(
        *_LEAST_SQUARES, lognormal_by_moments, _log_moved
    ),
    ("LogNormal_", "MPS"): Law(*_LEAST_SQUARES, by_spacings, _log_moved),
    ("LogLogistic_", "MOM"): Law(
        moment_coefficients, "moments", loglogistic_by_moments, _scale_moved
    ),
    ("LogLogistic_", "MPS"): Law(*_LEAST_SQUARES, by_spacings, _scale_moved),
}


def law_of(fitter: Any, how: str, log_linear: bool = True) -> "Law | None":
    """The entry of ``fitter``'s family, or ``None`` where it has not the
    method."""
    law = LAWS.get((family_of(fitter.dist), how))
    kind = getattr(fitter, "_penalised_kind", None)
    if law is None or not log_linear:
        return None
    if kind == PROPORTIONAL_HAZARD:
        return None if law.hazards is None else law
    return law if kind == ACCELERATED_FAILURE_TIME else None


def by_likelihood(fitter: Any, how: Any, log_linear: bool = True) -> bool:
    """Whether ``how`` asks for the fit by maximum likelihood; a ``how`` that
    is no method, or one that this regression has not, is refused.

    Examples
    --------
    >>> from surpyval import ExponentialAFT, WeibullAFT
    >>> from surpyval.univariate.regression._moment_fit import by_likelihood
    >>> by_likelihood(WeibullAFT, "MLE"), by_likelihood(WeibullAFT, "MOM")
    (True, False)
    >>> by_likelihood(ExponentialAFT, "MOM")
    Traceback (most recent call last):
        ...
    ValueError: ExponentialAFT.fit has no how='MOM': how='MOM' and how='MPS' are for WeibullAFT.fit, WeibullPH.fit, LogNormalAFT.fit and AFT(LogLogistic).fit. Use how='MLE' (the default).
    """  # noqa: E501
    if how == "MLE":
        return True
    where = f"{fitter._repr_name()}.fit"
    if how not in METHODS:
        raise ValueError(
            f"{where}: how must be 'MLE' (maximum likelihood, the default), "
            "'MOM' (moments) or 'MPS' (moments, and the baseline by product "
            f"of spacings); got {how!r}."
        )
    if law_of(fitter, how, log_linear) is None:
        raise ValueError(
            f"{where} has no how={how!r}: how='MOM' and how='MPS' are for "
            f"{BY_MOMENTS}. Use how='MLE' (the default)."
        )
    return False


def _refuse(where: str, how: str, why: str) -> ValueError:
    return ValueError(f"{where} with how={how!r} {why}")


def _check_arguments(
    where: str, how: str, init: Any, fixed: Any, w: Any
) -> None:
    if fixed:
        raise _refuse(
            where,
            how,
            f"holds no parameter (fixed={dict(fixed)!r}): its equations are "
            "solved for all of them together. Leave fixed out, or use "
            "how='MLE'.",
        )
    if init is not None:
        raise _refuse(
            where,
            how,
            "takes no init: it has one answer, which is worked out from the "
            "data without a search. Leave init out.",
        )
    if w is not None:
        from surpyval.utils.weights import WeightedRefusal

        raise WeightedRefusal(
            f"{where} with how={how!r} takes no weights w. Give repeated "
            "rows as counts n, or use how='MLE', which takes them."
        )


def _check_data(where: str, how: str, data: "SurpyvalData") -> None:
    c = np.asarray(data.c)
    n = np.asarray(data.n, dtype=float)
    if np.any(c != 0):
        raise _refuse(
            where,
            how,
            f"needs every age of failure, and {n[c != 0].sum():g} of the "
            f"{n.sum():g} units are censored: the moments of the ages are "
            "not known then. Use how='MLE', which takes them.",
        )
    t = np.asarray(data.t, dtype=float)
    # (nobody fails before 0, so a window from there says nothing)
    seen = (t[:, 0] > 0) | np.isfinite(t[:, 1])
    if np.any(seen):
        raise _refuse(
            where,
            how,
            f"takes no truncated data, and {n[seen].sum():g} of the "
            f"{n.sum():g} units have a window (t, tl or tr): the ages seen "
            "through one have another mean. Use how='MLE', which takes "
            "them.",
        )


def fit_by_moments(
    fitter: Any,
    how: str,
    x: npt.ArrayLike,
    Z: npt.ArrayLike,
    c: "npt.ArrayLike | None",
    n: "npt.ArrayLike | None",
    t: "npt.ArrayLike | None",
    init: "npt.ArrayLike | None",
    fixed: "dict[str, float] | None",
    center: bool,
    w: "npt.ArrayLike | float | None",
    reg_model: Any,
) -> "ParametricRegressionModel":
    """The model of ``fitter`` (``WeibullAFT`` or ``WeibullPH``) fitted by
    moments, or by moments and its baseline by product of spacings
    (``docs/proofs/regressions_by_moments.rst``). The arguments are those of
    ``fit``, the window as ``t``."""
    from ._fit_skeleton import (
        Centring,
        LogLinearPhi,
        alias_coefficients,
        assemble_regression_model,
        centred_copy,
        coefficient_map,
        regression_rows,
    )

    where, kind = f"{fitter._repr_name()}.fit", fitter._penalised_kind
    _check_arguments(where, how, init, fixed, w)
    data = regression_rows(fitter, x, Z, c, n, t, None)
    _check_data(where, how, data)

    columns = np.asarray(data.Z, dtype=float)
    pmap = coefficient_map(columns, fitter.param_map)
    held = alias_coefficients(
        fitter, kind, columns, data.n, {}, pmap, True, None, center
    )
    names = sorted(pmap, key=pmap.__getitem__)
    free = [j for j, name in enumerate(names) if name not in held]

    law = law_of(fitter, how)
    assert law is not None
    found = law.coefficients(data.x, columns[:, free], data.n)
    baseline = _baseline(where, how, law, found, data, fitter)
    assert found is not None
    centring = Centring.plan(fitter, kind, columns, data.n, held, center)
    raw, at = data, np.zeros(columns.shape[1])
    if centring is not None:
        centring.raw, at = raw, centring.center
        data = centred_copy(raw, at)
    params = np.zeros(fitter.k_dist + columns.shape[1])
    params[: fitter.k_dist] = law.moved(
        baseline.params, found.log_middle_at(at[free])
    )
    # (in SurPyval's sign, above 0 where the life is shorter)
    slopes = -found.theta[1:]
    if kind == PROPORTIONAL_HAZARD:
        assert law.hazards is not None
        slopes = law.hazards(baseline.params) * slopes
    params[fitter.k_dist + np.array(free, dtype=int)] = slopes

    with np.errstate(all="ignore"):
        neg_ll = float(fitter.neg_ll(data, *params))
    if not np.isfinite(neg_ll):
        raise _refuse(
            where,
            how,
            "found its answer, and by it some unit's age has a chance that is "
            "0 to the digits of the computer: one age is too far from the "
            "others, or one count far above the others makes the spread too "
            "small. Check that age and the counts n.",
        )
    model = assemble_regression_model(
        fitter,
        kind,
        reg_model(pmap),
        data,
        OptimizeResult(
            x=params,
            fun=neg_ll,
            success=True,
            status=0,
            nit=found.steps,
            optimizer=DIRECT,
            message="solved directly, without a search",
        ),
        params,
        (*fitter.bounds, *LogLinearPhi.phi_bounds(columns)),
        pmap,
        held,
        centring=centring,
    )
    model.how = how
    # It maximises no likelihood (maximum_check() proves what it does)
    model.maximum = "not applicable"
    model.maximum_gap = None
    return model


def _baseline(
    where: str,
    how: str,
    law: Law,
    found: "Coefficients | None",
    data: "SurpyvalData",
    fitter: Any,
) -> Baseline:
    """The baseline, or the refusal of data without one."""
    if found is not None and found.explained:
        rows = np.asarray(data.n).sum()
        raise _refuse(
            where,
            how,
            "has no answer for this data: the covariates explain the ages "
            f"of the {rows:g} units exactly (the log of the age is a "
            "constant and a mix of the covariates), so there is no spread "
            "left that would tell the shape, and maximum likelihood has no "
            "answer either. Use fewer covariates, or more units.",
        )
    answer = None
    if found is not None:
        answer = law.baseline(found, data.n, fitter.dist)
    if answer is None:
        raise _refuse(
            where,
            how,
            "did not reach its answer: the digits of the computer are too "
            "few for these ages and covariates (values very far apart, or "
            "ages that the covariates explain all but exactly). Use "
            "how='MLE'.",
        )
    return answer


# -- what such a model says --------------------------------------------------


def coefficients_by(model: Any) -> str:
    """The words for how the coefficients of ``model`` were found."""
    law = law_of(model.model, model.how)
    return "moments" if law is None else law.words


_REFIT = "refit with how='MLE'"


def no_likelihood_bounds(model: Any) -> "tuple[str, str]":
    """Why ``model`` has no Wald and no likelihood-ratio bound, and what to
    use."""
    why = (
        f"it was fitted by {_NAMES[model.how]} (how={model.how!r}), not by "
        "maximum likelihood, so it has neither the information behind a Wald "
        "bound nor the highest likelihood that a likelihood-ratio bound is "
        "measured from"
    )
    return why, (
        "method='bootstrap' or method='bca', which refit resampled units by "
        f"the same method, or {_REFIT}"
    )


def refuse_unless_by_likelihood(model: Any, what: str = "") -> None:
    """Refuse the covariance, tests and checks that a ``model`` fitted by
    moments or spacings does not have; nothing for any other."""
    if not getattr(model, "_by_moments", False):
        return
    why, use = no_likelihood_bounds(model)
    what = what or "its standard errors, p-values and tests"
    raise ValueError(
        f"This model has no {what.removeprefix('its ')}: {why}. For a bound "
        f"ask param_cb, rmst_cb or another of its cb methods for {use}."
    )


def offered_bounds(
    model: Any, name: str, offered: "tuple[str, ...]"
) -> "tuple[tuple[str, ...], dict]":
    """The bounds that a ``model`` fitted by moments or spacings has, of
    ``offered``, and why not the others (``offered_without_data``)."""
    from surpyval.utils.validation import bound_owner

    why, use = no_likelihood_bounds(model)
    kept = tuple(kind for kind in offered if kind in ("bootstrap", "bca"))
    without = model._restored or getattr(model, "data", None) is None
    if without or not kept:
        raise ValueError(
            f"{bound_owner(model)}.{name} has no bound here: {why}. The "
            "bootstrap refits resampled units, "
            + (
                "and a model restored from a dict, or built with "
                "with_params, does not keep its data: refit it to them."
                if without
                else f"which this method does not offer: {_REFIT}."
            )
        )
    return kept, {"wald": (why, use), "lr": (why, use)}
