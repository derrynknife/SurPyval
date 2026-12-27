"""What is proven of a shared frailty fit, asked for after it: whether it is
the maximum (:func:`prove`), and whether there is one at all
(:func:`has_maximum`). For the models of ``frailty``, ``CoxFrailty`` and
``CompetingRisksFrailty``."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
import numpy.typing as npt

from surpyval.utils.maximum_check import MaximumCheck
from surpyval.utils.no_maximum import PASSED_CHECKS
from surpyval.utils.theorems import is_read

from ._variance_proof import (
    LINEAR_BASELINES,
    Cause,
    Ceiling,
    Layout,
    _endless,
    proven_name,
    tied_at_the_end,
    without,
)

UNCOVERED = (
    "there is no argument for this baseline, or for late entry and inspected "
    "units"
)
#: Every proof here is of the likelihood alone (or for ``CoxMixedEffects`` of
#: the integrated partial likelihood): a penalty makes another function of it.
PENALISED = "the fit is of a penalised likelihood, which no proof is about"
#: The page of the theorems named below
PAGE = "proofs/frailty"
_COX = "CoxFrailtyModel"
_CAUSES = "CompetingRisksFrailty"
_SINGLE = "FrailtyModel"
_MIXED = "CoxMixedEffectsModel"


def _layout_of(model: Any) -> "Layout | None":
    """The rows of a parametric fit, or ``None`` where they are of another
    kind (late entry, intervals, another baseline) or not kept."""
    if type(model).__name__ == _CAUSES:
        lik = model._lik
        if lik is None or lik.tl is not None:
            return None
        x, cause, n, Z, inv = lik.x, lik.cause, lik.n, lik.Z, lik.inv
        at = np.r_[_free_params(model)]
        causes = [
            Cause(proven_name(p.dist), at[p.base], at[p.coef], p.kept)
            for p in lik.parts
        ]
    else:
        data = getattr(model, "_fit_data", None)
        if data is None or "rows" in data:
            return None
        x, n, Z, inv = data["x"], data["w"], data["Z"], data["inv"]
        cause = np.where(data["c"] == 0, 0, -1)
        beta = model.beta[np.isfinite(model.beta)]
        causes = [
            Cause(
                proven_name(model.dist),
                model.dist_params,
                beta,
                np.arange(beta.size),
            )
        ]
    if any(one.name not in LINEAR_BASELINES for one in causes):
        return None
    seen = (n > 0) & ((x > 0) | (cause >= 0))
    if not np.all(x[seen] > 0):
        return None
    inv = np.unique(inv[seen], return_inverse=True)[1]
    return Layout(x[seen], cause[seen], n[seen], Z[seen], inv, causes)


def _free_params(model: Any) -> Any:
    """A competing-risks fit's parameters without the aliased ones, in the
    order of its likelihood."""
    params = np.asarray(model.params, dtype=float)
    return params[np.isfinite(params)]


def prove(model: Any) -> Ceiling:
    """The most that the log-likelihood can be above the fit's anywhere, a
    higher point where one is met, or why nothing is proven. It takes from a
    fifth of the fit's time to a few times it."""
    if getattr(model, "penalty", None) is not None:
        return Ceiling(None, reason=PENALISED)
    kind = type(model).__name__
    if kind == _MIXED:
        # (its log determinant moves with the best effects, and is neither
        # convex nor concave in the variances)
        return Ceiling(None, reason="a Laplace approximation")
    if kind == _COX:
        from ._cox_variance_proof import prove_cox

        return prove_cox(model)
    if kind == _CAUSES:
        return model._proof_of(_free_params(model))
    data = getattr(model, "_fit_data", None)
    if data is None:
        return Ceiling(None, reason="the model has no data")
    from .frailty_fitter import FrailtyFitter

    beta = model.beta[np.isfinite(model.beta)]
    nat = np.r_[model.dist_params, beta, model.theta]
    fitter = FrailtyFitter.create(model.dist, model.family)
    return fitter._prove(nat, data, in_fit=False)


def _cox_has_maximum(model: Any) -> "tuple[bool | None, str]":
    """:func:`has_maximum` of a ``CoxFrailty`` fit: where the coefficients of
    the Cox fit without a frailty are proven to have a maximum."""
    data = getattr(model, "_fit_data", None)
    if data is None:
        return None, "the model has no data"
    if data["theta"] is not None:
        return None, "the variance was given"
    if model.family == "lognormal" and not _groups_compared(
        data["x"], data["c"], data["n"], data["inv"]
    ):
        return None, "no failure is compared with a unit of another group"
    if not _cox_is_proven(model, data):
        return None, "the Cox fit without a frailty is not proven"
    return True, "the coefficients have a maximum without a frailty, " + (
        "and then the best variance is 0 or finite, always"
    )


def _cox_is_proven(model: Any, data: dict) -> bool:
    """Whether the Cox fit without a frailty is proven to be the maximum."""
    from surpyval.utils.no_maximum import quiet_maximum_warnings
    from surpyval.utils.warnings import ignoring_warnings

    from ..proportional_hazards.cox_ph import CoxPH

    kept = np.flatnonzero(np.isfinite(model.beta))
    if not kept.size:
        return True
    with quiet_maximum_warnings(), ignoring_warnings():
        cox = CoxPH.fit(
            data["x"],
            data["Z"][:, kept],
            data["c"],
            data["n"],
            tie_method=model.tie_method,
            center=True,
        )
    return cox.maximum == "verified"


def _groups_compared(x: Any, c: Any, n: Any, inv: Any) -> bool:
    """Whether a failure has units of two groups at risk: the first failure
    has the most (without late entry)."""
    seen = np.asarray(n) > 0
    first = np.min(x[seen & (c == 0)])
    return np.unique(inv[seen & (x >= first)]).size > 1


def _mixed_has_maximum(model: Any) -> "tuple[bool | None, str]":
    """:func:`has_maximum` of a ``CoxMixedEffects`` fit: known for one random
    intercept, without strata or late entry."""
    # (not of its engine, which a pickled model is without)
    data = model._prep
    if data is None:
        return None, "the model has no data"
    if model._options[1] is not None:
        return None, "the variances were given"
    if (
        sum(term.n_params for term in data.terms) != 1
        or not np.all(data.terms[0].V == 1.0)
        or data.strata is not None
        or np.any(np.isfinite(data.tl))
    ):
        return None, "known for one random intercept, without strata or entry"
    if not _groups_compared(data.x, data.c, data.w, data.terms[0].inv):
        return None, "no failure is compared with a unit of another group"
    rows = {"x": data.x, "Z": data.Z, "c": data.c, "n": data.w}
    if not _cox_is_proven(model, rows):
        return None, "the Cox fit without the random effect is not proven"
    return True, "the coefficients have a maximum without the random " + (
        "effect, and then the best variance is 0 or finite, always"
    )


def _inspected(model: Any) -> "tuple[bool | None, str, int | str] | None":
    """Whether a parametric fit with units inspected (``_inspected_existence``)
    or groups that entered late (``_late_existence``) has a maximum; ``None``
    for a fit of another kind."""
    data = getattr(model, "_fit_data", None)
    if type(model).__name__ != _SINGLE or data is None or "rows" not in data:
        return None
    rows, name = data["rows"], proven_name(model.dist)
    late = np.isfinite(rows.tl) & (rows.tl > 0)
    if not name or (late.any() and rows.by_unit):
        return None
    Z = np.asarray(data["Z"], dtype=float)
    if late.any():
        from ._late_existence import has_maximum as of_late

        x, tl = rows.x[:, 0], np.where(late, rows.tl, 0.0)
        shaped = name == "Weibull"
        return of_late(
            x, rows.c, rows.w, tl, Z, rows.inv, shaped, model.family
        )
    from ._inspected_existence import has_maximum as of_inspected

    return of_inspected(
        rows.x,
        rows.c,
        rows.w,
        Z,
        rows.inv,
        name == "Weibull",
        model.family,
    )


def has_maximum(model: Any) -> "tuple[bool | None, str]":
    """Whether the data of a fit have a maximum of its likelihood, or
    ``None`` where that is not known, and why.

    - *Without a frailty* there is one or not whatever the variance: the
      parameters run off in the same directions at each of them, those that
      leave every failure's hazard as it is and lower another. So where the
      best fit without a frailty is proven, what is left is a variance
      without end.
    - *A Cox fit* always has a finite best variance (``_cox_variance_proof``,
      ``_cox_laplace``, and for the lognormal's Laplace approximation
      ``MixedCoxEngine.best_single``).
    - *An inverse Gaussian* one too (``_other_variance_proof``).
    - *Units inspected*: ``_inspected_existence``.
    - *Late entry by groups*, gamma: ``_late_existence``.
    - *Gamma, lognormal and positive stable*, with a Weibull or an
      Exponential baseline: where ``_variance_proof``'s ``P(0)`` is finite.
      It bounds the likelihood of a group with a failure, once ``theta`` runs
      to its end, but for a factor that goes to 0: ``nu``, its root, and
      ``alpha``. There is none where failures are together at the end of
      every group (:func:`tied_at_the_end`)."""
    if getattr(model, "penalty", None) is not None:
        return None, PENALISED
    kind = type(model).__name__
    if kind == _MIXED:
        return _mixed_has_maximum(model)
    if kind == _COX:
        return _cox_has_maximum(model)
    inspected = _inspected(model)
    if inspected is not None:
        return inspected[:2]
    layout = _layout_of(model)
    if layout is None:
        return None, UNCOVERED
    family = getattr(model, "family", "gamma")
    atoms, phi = layout.atoms, layout.to_phi()
    if atoms.shape_at.size == len(layout.causes) and family != (
        "inverse_gaussian"
    ):
        data = getattr(model, "_fit_data", None)
        if data is None:
            lik = model._lik
            rows = lik.x, lik.cause >= 0, lik.n, lik.inv
        else:
            rows = data["x"], data["c"] == 0, data["w"], data["inv"]
        if tied_at_the_end(*rows):
            return False, "failures are together at the end of every group"
    if not np.all(np.isfinite(phi)):
        return None, "the fit has a parameter without end"
    with np.errstate(all="ignore"):
        if not np.isfinite(without(atoms, phi).top[0]):
            return None, "the fit without a frailty is not proven"
        if family == "inverse_gaussian":
            return True, "the best variance is 0 or finite, always"
        if not np.isfinite(_endless(atoms, phi)):
            return (
                None,
                (
                    "the shape may run off with the variance: it is not shown "
                    "that a failure comes before its group's last age"
                ),
            )
    return (
        True,
        "the best variance is finite: the likelihood goes to 0 as it grows",
    )


def exists(model: Any) -> "tuple[bool | None, str, str]":
    """``maximum_exists`` (``utils.maximum_check``)."""
    known, why = has_maximum(model)
    return known, why, _theorem_of(model, known)


def _read(named: str) -> str:
    """``named``, theorems of :data:`PAGE`, where somebody has read them all:
    else an answer names none, and is called argued."""
    return named if is_read(named) else ""


def _theorem_of(model: Any, known: "bool | None") -> str:
    """The theorem by which :func:`has_maximum` says what is ``known``."""
    if known is None:
        return ""
    inspected = _inspected(model)
    if inspected is not None:
        return _read(f"{PAGE}: Theorem {inspected[2]}")
    if not known:
        return _read(f"{PAGE}: Theorem 4")
    kind = type(model).__name__
    family = getattr(model, "family", "gamma")
    if kind == _MIXED or (kind == _COX and family == "lognormal"):
        number = 13
    elif family == "inverse_gaussian":
        number = 5
    elif kind == _COX and family == "gamma":
        number = 11
    else:
        number = 3
    return _read(f"{PAGE}: Theorem {number}")


def theorem_of_fit(model: Any) -> str:
    """The theorems by which a fit found ``"verified"``, or by
    :func:`check`, is the best."""
    if type(model).__name__ == _COX:
        return _read(f"{PAGE}: Theorems 9, 11 and 12")
    if _inspected(model) is not None:
        return _read(f"{PAGE}: Theorems 9a, 10, 15, 17 and 19a")
    return _read(f"{PAGE}: Theorems 9 and 10")


def check(model: Any) -> MaximumCheck:
    """``maximum_check()`` (``utils.maximum_check``)."""
    known, why = has_maximum(model)
    found = prove(model)
    if found.gap is not None:
        proven = MaximumCheck.proven(
            found.gap,
            "a ceiling over every variance, and at each over all the other "
            "parameters",
            exists=None,
        )
        return replace(proven, theorem=theorem_of_fit(model))
    better = found.better or _higher_peak(model)
    if better is not None:
        theta, point, by = better
        return MaximumCheck.beaten(
            _in_order(model, theta, point),
            by,
            "a higher peak at another variance",
            exists=None,
        )
    if known is False:
        return replace(
            MaximumCheck.none(why), theorem=_theorem_of(model, known)
        )
    if known:
        return replace(
            MaximumCheck.exists(f"{why}; of the fit: {found.reason}"),
            theorem=_theorem_of(model, known),
        )
    return MaximumCheck.not_known(found.reason or why)


def _higher_peak(model: Any) -> "tuple[float, Any, float] | None":
    """A higher peak than a fit at a variance of 0 that is not proven the
    best, from a second search at a large variance (#2372)."""
    if (
        getattr(model, "penalty", None) is not None
        or model.maximum not in PASSED_CHECKS
        or type(model).__name__ not in (_SINGLE, _CAUSES)
        or model.theta != 0
    ):
        return None
    if type(model).__name__ == _CAUSES:
        return model._higher_peak()
    if getattr(model, "_fit_data", None) is None or model.n_groups < 2:
        return None
    from .frailty_fitter import FrailtyFitter

    return FrailtyFitter.create(model.dist, model.family)._higher_peak(model)


def _in_order(model: Any, theta: float, point: Any) -> npt.NDArray:
    """A better point's parameters in the order of the model's own, an
    aliased coefficient ``nan``."""
    parts = point if isinstance(point, list) else [((), point)]
    beta = np.atleast_2d(np.asarray(model.beta, dtype=float))
    out = []
    for (params, found), own in zip(parts, beta):
        full = np.full(own.size, np.nan)
        full[np.isfinite(own)] = found
        out += [np.asarray(params, dtype=float), full]
    return np.concatenate([*out, [theta]])
