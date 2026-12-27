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
- The refit is the model's own fitter on the same rows of ``Z`` (the
  numeric design matrix: a DataFrame or formula fit's named parameters,
  fixed ones included, are matched by position), with its centring of
  the covariates. A Royston-Parmar fit whose fitter placed its knots has
  them placed again on each simulated data set by the same rule; knots
  given to the fitter are kept. The result's ``note`` says which.

Refused, each naming what to use instead: time-varying covariates,
truncated and left- or interval-censored data, weighted and penalised
fits, the distributional, mixture-cure, zero-inflated and promotion-time
regressions, the proportional odds, additive hazards and accelerated life
families, a discrete or custom baseline, aliased coefficients, a
model without its data, and ``bound_options={"cluster": ...}`` (it
labels the user's rows). Frailty and semi-parametric (Cox) models have no
check yet.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt

from surpyval.univariate.parametric._coverage_check import (
    Family,
    censoring_times,
    check_points,
)
from surpyval.utils.no_maximum import fit_anyway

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
        article = "an" if model.kind[0].lower() in "aeiou" else "a"
        return (
            f"coverage_check does not yet simulate {article} {model.kind} "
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
    from surpyval.univariate.parametric.parametric import (
        is_custom_distribution,
    )

    if getattr(model.dist, "discrete", False) or is_custom_distribution(
        model.dist
    ):
        which = (
            "a custom" if is_custom_distribution(model.dist) else "a discrete"
        )
        return (
            f"coverage_check does not yet simulate {which} baseline (as "
            "for the plain models: its draws and refits are not checked "
            "here). " + INSTEAD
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
        why = (
            f"{int(given) - len(n)} of its {int(given)} rows were dropped "
            "(a missing covariate)"
            if given is not None and given != len(n)
            else "its rows have counts n above 1"
        )
        raise ValueError(
            "design: one censoring time per unit is taken only for a "
            "regression fitted to one row a unit, with no row dropped, in "
            f"the order of the rows given to the fit; in this fit {why}, "
            "so per-unit times are refused. Pass 'type1', 'type2', "
            "'random' or one censoring time."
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
    limit = censoring_times(design, rng)
    c = (life > limit).astype(int)
    return np.minimum(life, limit), c, ones, Z


def positional_name(model: Any, name: str) -> str:
    """The name a refit gives the model's parameter ``name``: the refit is
    fitted to the numeric design matrix, so a coefficient named by its
    column (a DataFrame or formula fit) is ``coef_j`` there, by position;
    the baseline's parameters keep their names."""
    names = list(model.parameter_names)
    i = names.index(name)
    k_dist = int(model.k_dist)
    return name if i < k_dist else f"coef_{i - k_dist}"


def _knots_origin(model: Any) -> tuple[str, bool] | None:
    """For a Royston-Parmar fit, ``(origin, recorded)``: whether its knots
    were ``"placed"`` on its data by the fitter's rule or ``"given"`` to
    the fitter, and whether the fit recorded it (``SplineBaseline
    .knots_given``) or it is read from the knots' equality with the rule's
    on the data (a baseline that did not record it). ``None`` for any
    other fit."""
    dist = model.distribution
    knots = getattr(dist, "knots", None)
    if knots is None or getattr(dist, "name", "") != "RoystonParmar":
        return None
    given = getattr(dist, "knots_given", None)
    if given is not None:
        return ("given" if given else "placed"), True
    from .royston_parmar_regression import regression_knots

    data = model.data
    try:
        placed = regression_knots(
            np.asarray(data.x, dtype=float),
            np.asarray(data.Z, dtype=float),
            np.asarray(data.c),
            np.asarray(data.n),
            None,
            int(np.size(knots)) - 1,
        )
    except ValueError:
        return "given", False
    same = np.shape(placed) == np.shape(knots) and np.allclose(placed, knots)
    return ("placed" if same else "given"), False


def _knots_rule(model: Any) -> tuple[int, str] | None:
    """For a Royston-Parmar fit whose knots its fitter placed on its data
    (not given to it), ``(df, scale)`` to place them again on each
    simulated data set; ``None`` for any other fit (and for one whose
    knots were given, which the refits keep)."""
    origin = _knots_origin(model)
    if origin is None or origin[0] != "placed":
        return None
    dist = model.distribution
    return int(np.size(dist.knots)) - 1, str(dist.scale)


def refit(model: Any, sample: tuple[npt.NDArray, ...]) -> Any:
    """The model's own fitter on a simulated data set, with its fixed
    parameters (by their positional names, as the refit names them), its
    centring, and, for a Royston-Parmar fit whose knots its fitter placed,
    the knots placed again on the simulated data by the same rule. Data
    with no finite maximum are fitted all the same, and counted by the
    model's ``maximum``: the bound a user would read is what is checked."""
    x, c, n, Z = sample
    fixed = {
        positional_name(model, k): v
        for k, v in model.fixed.items()
        if k != model.life_parameter
    }
    kwargs: dict[str, Any] = {
        "c": c,
        "n": n,
        "fixed": fixed or None,
        "center": model._has_center(),
    }
    if getattr(model, "_by_moments", False):
        kwargs = {**kwargs, "how": model.how}
    rule = _knots_rule(model)
    if rule is not None:
        from .royston_parmar_regression import RoystonParmarRegression

        df, scale = rule
        with fit_anyway():
            return RoystonParmarRegression(df, scale).fit(x, Z, **kwargs)
    with fit_anyway():
        return model.model.fit(x, Z, **kwargs)


def fixed_names(model: Any) -> set:
    return set(model.fixed)


def _named(model: Any) -> list[str] | None:
    """The covariate names a row is read by (``None`` for a model fitted
    on arrays, whose rows are read in order)."""
    if getattr(model, "_model_spec", None) is not None:
        return list(model._coefficient_names())
    names = getattr(model, "feature_names", None)
    return list(names) if names else None


def _row_forms(model: Any, k: int, named: bool) -> str:
    """The forms a covariate row is taken in, for a refusal: by name, the
    names the row is read by (a formula's variables, not the design
    columns it makes of them), or its ``k`` numbers in the fitted order."""
    numbers = f"a 1-D row of its {k} value{'' if k == 1 else 's'}"
    if not named:
        number = "a number, " if k == 1 else ""
        return f"{number}{numbers} or [[...]]"
    by_name = "a Series, dict or one-row DataFrame by the"
    spec = getattr(model, "_model_spec", None)
    if spec is None:
        return (
            f"{by_name} covariates' names {list(model.feature_names)}, or "
            f"{numbers} in the fitted order"
        )
    return (
        f"{by_name} formula's variables {sorted(spec.required_variables)}, "
        f"or {numbers} in the order of the design's columns "
        f"{_named(model)}"
    )


def _check_labels(model: Any, Z: Any) -> None:
    """Refuse a Series for a fit on arrays whose labels are the model's
    coefficient names out of their order: the covariates of such a fit are
    read in order, never by name (a dict or DataFrame is refused), so its
    values would go to other coefficients than its labels say."""
    names = covariate_names(model)
    labels = list(Z.index)
    if any(
        label in names and names.index(label) != i
        for i, label in enumerate(labels)
        if isinstance(label, str)
    ):
        raise ValueError(
            f"Z: the Series is labelled {labels}, and this model's "
            f"covariates are read in the order they were fitted, {names}, "
            "not by name (it was fitted on arrays). Give the values in "
            "that order."
        )


def covariate_vector(model: Any, Z: Any, on: str) -> npt.NDArray:
    """The one covariate row the bound is checked at, as numbers: read as
    the model's own ``sf`` and bounds read it (``prepare_Z``: a Series or
    dict by name for a model with named covariates), with a single
    number or a 1-D row of the covariates' values taken as one row."""
    from .regression_data import named_row

    if Z is None:
        raise ValueError(
            f"Z: give the covariate row to check the bound at, for "
            f"on={on!r} (one row: the regression's bounds are at a "
            "covariate vector)."
        )
    k = int(model._n_covariates())
    given = Z
    named = getattr(model, "feature_names", None) is not None or (
        getattr(model, "_model_spec", None) is not None
    )
    what = _row_forms(model, k, named)
    is_series = hasattr(Z, "to_frame") and getattr(Z, "ndim", 2) == 1
    if isinstance(Z, dict) or is_series:
        if named:
            if is_series and not all(isinstance(i, str) for i in Z.index):
                raise ValueError(
                    f"Z: a Series for this model's named covariates needs "
                    f"their names as its labels; got {given!r}. Give "
                    f"{what}."
                )
            try:
                # the model's own reading of a named row (its dtypes
                # inferred, so a formula codes each column as it did)
                Z = named_row(Z, model.feature_names, model._model_spec)
            except ValueError as error:
                raise ValueError(f"Z: {error} Give {what}.") from None
        elif isinstance(Z, dict):
            raise ValueError(
                f"Z: a dict names the covariates, and this model's have no "
                f"names (it was fitted on arrays); give {what}."
            )
        else:
            _check_labels(model, Z)
            Z = [list(Z.to_numpy())]
    elif not hasattr(Z, "columns"):
        values = np.asarray(Z, dtype=object)
        if values.ndim == 0 and k == 1:
            Z = [[Z]]
        elif values.ndim == 1 and values.size == k:
            Z = [list(values)]
    if hasattr(Z, "columns") and named:
        # every variable the fit reads, before the formula sees the row
        spec = getattr(model, "_model_spec", None)
        needed = (
            sorted(spec.required_variables)
            if spec is not None
            else list(model.feature_names)
        )
        missing = [v for v in needed if v not in Z.columns]
        if missing:
            raise ValueError(
                f"Z: the row has no {missing} (the fit reads {needed}); got "
                f"{given!r}. Give {what}."
            )
    try:
        row = np.asarray(model._prepare_Z(Z), dtype=float)
    except ValueError as error:
        # the wrong width's own "Give one value per covariate" is said
        # below, with the forms a row takes here
        said = str(error).partition(" Give one value per ")[0]
        raise ValueError(f"Z: {said} Give {what}.") from None
    if row.ndim != 2 or row.shape[0] != 1:
        rows = row.shape[0] if row.ndim == 2 else row.size
        raise ValueError(
            f"Z: give one covariate row to check the bound at -- {what}; "
            f"got {rows} rows from {given!r}. Check each row in its own call."
        )
    if not np.isfinite(row).all():
        raise ValueError(
            f"Z must be finite numbers, with no missing value; got "
            f"{given!r}. Give {what}."
        )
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
        i = names.index(x)
        value = float(np.asarray(model.params, dtype=float)[i])

        def param_bound(m: Any, **kw: Any) -> Any:
            # by position: a refit names a coefficient coef_j
            return m.param_cb(list(m.parameter_names)[i], **kw)

        return x, np.array([value]), param_bound
    row = covariate_vector(model, Z, on)
    if on == "mean":
        if x is not None:
            raise ValueError(
                f"x: on='mean' checks mean_cb, which takes no x; got {x!r}. "
                "Leave x out."
            )
        truth = np.asarray(model.mean(row), dtype=float).reshape(-1)
        return None, truth, lambda m, **kw: m.mean_cb(row, **kw)
    pts = check_points(on, x)
    if on == "quantile":
        truth = np.asarray(model.qf(pts, row), dtype=float).reshape(-1)
        return pts, truth, lambda m, **kw: m.quantile_cb(pts, row, **kw)
    truth = np.asarray(getattr(model, on)(pts, row), dtype=float).reshape(-1)
    return pts, truth, lambda m, **kw: m.cb(pts, row, on=on, **kw)


def note(model: Any, design: Any) -> str | None:
    notes = [RANDOM_NOTE] if design.name == "random" else []
    origin = _knots_origin(model)
    if origin is not None:
        text = (
            "spline knots placed again on each simulated data set by the "
            "fit's rule"
            if origin[0] == "placed"
            else "spline knots held at the fit's (they were given, not "
            "placed by the fitter's rule)"
        )
        if not origin[1]:
            text += (
                " -- read from the knots' equality with the rule's on the "
                "data, as the fit did not record whether they were given"
            )
        notes.append(text)
    return "; ".join(notes) or None


def covariate_names(model: Any) -> list[str]:
    """The names of the covariate row's columns: the coefficients'."""
    return list(model.parameter_names)[int(model.k_dist) :]


def covariate_row(model: Any, on: str, Z: Any) -> npt.NDArray | None:
    """The covariate row a function, quantile or mean bound is checked
    at, for the result (none for a parameter)."""
    return None if on == "param" else covariate_vector(model, Z, on)


#: The regression family of the check.
FAMILY = Family(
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
    covariate_row=covariate_row,
    covariates=True,
    covariate_names=covariate_names,
)
