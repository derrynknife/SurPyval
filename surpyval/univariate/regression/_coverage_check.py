"""The coverage check of a fitted parametric regression model,
``ParametricRegressionModel.coverage_check``: the plain parametric
models' check (:mod:`surpyval.univariate.parametric._coverage_check`),
with the design's covariates.

The design (DECISIONS.md, 19 Dec 2026, proposed):

- **The covariates are held at their observed rows.** Each simulated
  data set has the fit's units, each with its own row of ``Z`` (a row
  with count ``n = k`` is ``k`` units), and each unit's lifetime is drawn
  from the fitted model given its row.
- **The censoring is read from the data as for the plain models**
  (complete, type I, type II, random), over the whole sample. Random
  censoring is drawn from the reverse Kaplan-Meier estimate of the whole
  sample, which assumes the censoring does not depend on the covariates;
  the result says so (``note``). ``design=`` overrides it as for the plain
  models; one censoring time per unit is taken in the order of the rows
  given to the fit, where each row is one unit and none was dropped.
- The refit is the model's own fitter on the same rows of ``Z``, with
  its fixed parameters and its centring of the covariates.

Refused, each naming what to use instead: time-varying covariates,
truncated and left- or interval-censored data, weighted and penalised
fits, the distributional, mixture-cure, zero-inflated and promotion-time
regressions, the proportional odds, additive hazards and accelerated life
families, a discrete or custom baseline, aliased coefficients, and a
model without its data. Frailty and semi-parametric (Cox) models have no
check yet.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt

from surpyval.univariate.parametric import _coverage_check as engine

from . import kinds

#: The families the check reproduces.
KINDS = (kinds.PROPORTIONAL_HAZARD, kinds.ACCELERATED_FAILURE_TIME)

#: What a refusal suggests instead.
INSTEAD = (
    "To check a coverage there, simulate data sets with model.random at "
    "the data's covariate rows, censor them as your study was, refit each "
    "and count the bounds that hold the model's value; or use a bootstrap "
    "bound (method='bootstrap'), which resamples the units as they are."
)

#: The note a random-censoring design carries.
RANDOM_NOTE = (
    "censoring times drawn from the reverse Kaplan-Meier of the whole "
    "sample: censoring assumed independent of the covariates"
)


def refusal(model: Any) -> str | None:
    """Why ``model``'s design cannot be reproduced by the check (a
    sentence saying what to do instead), or ``None`` where it can."""
    from .parametric_regression_model import ParametricRegressionModel

    if type(model) is not ParametricRegressionModel:
        return (
            f"coverage_check does not yet simulate a "
            f"{type(model).__name__} (a distributional, mixture-cure, "
            "zero-inflated or promotion-time regression): its parts need "
            "a design of their own. " + INSTEAD
        )
    if model.kind not in KINDS:
        return (
            f"coverage_check does not yet simulate a {model.kind} "
            "regression; it simulates the proportional hazards and "
            "accelerated failure time families. " + INSTEAD
        )
    if getattr(model, "data", None) is None or model._restored:
        return (
            "coverage_check needs the data the model was fitted to (their "
            "units, covariates and censoring are the design it "
            "simulates); this model was restored from a dict or built "
            "with with_params. Fit it to the data. " + INSTEAD
        )
    if model.is_tvc:
        return (
            "coverage_check does not yet simulate time-varying covariates: "
            "each subject's covariate path is a design the fit does not "
            "keep. Simulate the paths by hand and refit with fit_tvc."
        )
    if getattr(model, "weighted", False):
        return (
            "coverage_check does not simulate a weighted fit: the weights' "
            "design is not in the data. Use a bootstrap bound "
            "(method='bootstrap'), the case bootstrap of the weighted "
            "units."
        )
    if getattr(model, "penalty", None) is not None:
        return (
            "coverage_check does not check a penalised fit: it has no "
            "confidence bounds to check. Refit without the penalty."
        )
    if getattr(model.dist, "discrete", False):
        return (
            "coverage_check does not yet simulate a discrete baseline. "
            + INSTEAD
        )
    if float(model.gamma) != 0.0 or float(model.lfp_p) != 1.0:
        return (
            "coverage_check does not yet simulate a regression with an "
            "offset or a limited-failure proportion. " + INSTEAD
        )
    if np.size(model.aliased):
        return (
            "coverage_check does not check a model with aliased "
            "coefficients (they have no value to simulate from): refit "
            "without the aliased covariates."
        )
    data = model.data
    c = np.asarray(data.c)
    if np.isin(c, (-1, 2)).any():
        return (
            "coverage_check does not yet reproduce left- or "
            "interval-censored data: their inspection times are a design "
            "the data do not record. " + INSTEAD
        )
    if np.isfinite(np.asarray(data.t, dtype=float)).any():
        return (
            "coverage_check does not yet reproduce truncated data: how "
            "units entered the study is a design the data do not record. "
            + INSTEAD
        )
    n = np.asarray(data.n, dtype=float)
    if not np.all(n == np.round(n)):
        return (
            "coverage_check needs whole counts n (units); this model's "
            "data have fractional counts. " + INSTEAD
        )
    return None


def units(model: Any) -> tuple[npt.NDArray, npt.NDArray, npt.NDArray]:
    """The fit's rows ``(x, c, n)``, for reading the design."""
    data = model.data
    return (
        np.asarray(data.x, dtype=float),
        np.asarray(data.c, dtype=int),
        np.asarray(data.n, dtype=float).astype(int),
    )


def _unit_rows(model: Any) -> npt.NDArray:
    """Each unit's covariate row, in the order of ``units`` expanded by
    the counts."""
    data = model.data
    n = np.asarray(data.n, dtype=float).astype(int)
    Z = np.asarray(data.Z, dtype=float).reshape(len(n), -1)
    return np.repeat(Z, n, axis=0)


def support_low(model: Any) -> float:
    return float(np.asarray(model.dist.support, dtype=float)[0])


def unit_times(model: Any, values: npt.NDArray) -> npt.NDArray:
    """One censoring time per unit given in the order of the rows given
    to the fit, put in the order of the fit's rows; refused where the
    rows are not one unit each, or some were dropped."""
    data = model.data
    n = np.asarray(data.n, dtype=float)
    source = getattr(data, "_source_rows", None)
    given = getattr(data, "_rows_given", None)
    if source is None or given != len(n) or not np.all(n == 1):
        raise ValueError(
            "design: one censoring time per unit is taken for a "
            "regression fitted to one row a unit, with no row dropped, in "
            "the order of the rows given to the fit; this fit has counts "
            "or dropped rows. Pass 'type1', 'type2', 'random' or one "
            "censoring time."
        )
    return np.asarray(values, dtype=float)[np.asarray(source)]


def simulate(
    model: Any, design: Any, rng: np.random.Generator
) -> tuple[npt.NDArray, ...]:
    """One data set ``(x, c, n, Z)`` of the design, a row a unit: each
    unit's lifetime drawn at its own covariate row, then (for random
    censoring) the censoring times, from the replicate's generator."""
    Z = _unit_rows(model)
    life = np.asarray(
        model.random(1, Z, random_state=rng)[0], dtype=float
    ).ravel()
    ones = np.ones(design.n)
    zeros = np.zeros(design.n, dtype=int)
    if design.name == "complete":
        return life, zeros, ones, Z
    if design.name == "type2":
        r = int(design.failures or 0)
        if r >= design.n:
            return life, zeros, ones, Z
        order = np.argsort(life, kind="stable")
        stop = life[order[r - 1]]
        c = np.ones(design.n, dtype=int)
        c[order[:r]] = 0
        return np.where(c == 1, stop, life), c, ones, Z
    limit = engine._censoring_times(design, rng)
    c = (life > limit).astype(int)
    return np.minimum(life, limit), c, ones, Z


def refit(model: Any, sample: tuple[npt.NDArray, ...]) -> Any:
    """The model's own fitter on a simulated data set."""
    x, c, n, Z = sample
    fixed = {k: v for k, v in model.fixed.items() if k != model.life_parameter}
    return model.model.fit(
        x,
        Z,
        c=c,
        n=n,
        fixed=fixed or None,
        center=model._has_center(),
    )


def fixed_names(model: Any) -> set:
    return set(model.fixed)


def _row(model: Any, Z: Any, on: str) -> npt.NDArray:
    """The one covariate row the bound is checked at, as numbers."""
    if Z is None:
        raise ValueError(
            f"Z: give the covariate row to check the bound at, for "
            f"on={on!r} (one row: the regression's bounds are at a "
            "covariate vector)."
        )
    row = np.asarray(model._prepare_Z(Z), dtype=float)
    if row.ndim != 2 or row.shape[0] != 1:
        raise ValueError(
            f"Z: give one covariate row to check the bound at; got "
            f"{row.shape[0] if row.ndim == 2 else row.size} rows. Check "
            "each row in its own call."
        )
    if not np.isfinite(row).all():
        raise ValueError(f"Z must be finite numbers; got {Z!r}.")
    return row


def target(
    model: Any, on: str, x: Any, Z: Any
) -> tuple[Any, npt.NDArray, Callable[..., Any]]:
    """``(x, truth, bound_of)`` at the covariate row ``Z`` (none for a
    parameter)."""
    if on == "param":
        names = list(model.parameter_names)
        if Z is not None:
            raise ValueError(
                "Z: on='param' checks param_cb, which takes no covariate "
                f"row; got {Z!r}. Leave Z out."
            )
        if not isinstance(x, str):
            raise ValueError(
                "x: name the parameter to check for on='param', one of "
                f"{names}; got {x!r}."
            )
        if x in model.fixed:
            raise ValueError(
                f"x: {x!r} is fixed (fixed= at fit), not estimated, so it "
                "has no bound to check. Check another parameter, or refit "
                f"with {x!r} free."
            )
        if x not in names:
            raise ValueError(
                f"x: unknown parameter {x!r}; expected one of {names} "
                "(on='param' checks param_cb(x))."
            )
        value = float(np.asarray(model.params, dtype=float)[names.index(x)])
        return x, np.array([value]), lambda m, **kw: m.param_cb(x, **kw)
    row = _row(model, Z, on)
    if on == "mean":
        if x is not None:
            raise ValueError(
                f"x: on='mean' checks mean_cb, which takes no x; got {x!r}. "
                "Leave x out."
            )
        truth = np.asarray(model.mean(row), dtype=float).reshape(-1)
        return None, truth, lambda m, **kw: m.mean_cb(row, **kw)
    pts = engine._points(on, x)
    if on == "quantile":
        truth = np.asarray(model.qf(pts, row), dtype=float).reshape(-1)
        return pts, truth, lambda m, **kw: m.quantile_cb(pts, row, **kw)
    truth = np.asarray(getattr(model, on)(pts, row), dtype=float).reshape(-1)
    return pts, truth, lambda m, **kw: m.cb(pts, row, on=on, **kw)


def note(model: Any, design: Any) -> str | None:
    return RANDOM_NOTE if design.name == "random" else None


#: The regression family of the check.
FAMILY = engine._Family(
    refusal=refusal,
    units=units,
    support_low=support_low,
    unit_times=unit_times,
    simulate=simulate,
    refit=refit,
    target=target,
    fixed_names=fixed_names,
    note=note,
    reserved=("cluster",),
)
