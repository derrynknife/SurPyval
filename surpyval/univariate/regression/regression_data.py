"""
Helpers for fitting and predicting parametric regression models directly
from pandas DataFrames.

These utilities let a user fit a regression model by naming the columns of a
DataFrame (or by providing a ``formula``) so that the names of the covariates
are retained on the fitted model. The same metadata is then used at prediction
time so that a DataFrame can be passed to ``sf``, ``ff``, ``df``, ``hf``,
``Hf`` and ``random`` and the correct columns will be selected automatically.
"""

from __future__ import annotations

import copy
import decimal
import inspect
import numbers
import re
import warnings
from collections.abc import Callable, Iterable
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
import pandas as pd
from formulaic import Formula, ModelSpec
from formulaic.parser.types import (  # type: ignore[import-untyped]
    Factor,
    Term,
)

from surpyval.serialisation import Entry
from surpyval.utils import (
    check_covariate_rows,
    finite_covariate_mask,
    formula_model_matrix,
    is_missing_event,
    numeric_columns,
    refuse_time_values,
    xcnt_handler,
)
from surpyval.utils.covariates import read_formula
from surpyval.utils.dataframe import (
    check_columns,
    exact_or_range_frame,
    frame_column,
)
from surpyval.utils.errors import NotAvailable
from surpyval.utils.pandas_string_compat import is_pandas_string
from surpyval.utils.shapes import one_value_per_row
from surpyval.utils.units import takes_unit
from surpyval.utils.warnings import caller_stacklevel, ignoring_warnings

from ._aliasing import covariate_columns
from ._how_argument import how_asked
from ._penalty_argument import penalty_from_df

if TYPE_CHECKING:
    from .parametric_regression_model import ParametricRegressionModel


_ALIASED_DOC = """The columns of ``Z`` whose coefficients the data cannot
determine: {why}. Their ``beta`` is ``nan`` (R's ``NA``){also}, and
predictions take it as 0."""


def _aliased_columns(model: Any) -> npt.NDArray:
    return np.flatnonzero(np.isnan(np.asarray(model.beta, dtype=float)))


def check_covariate_width(
    Z: Any, names: list[str], what: str = "covariate"
) -> None:
    """Refuse prepared covariates ``Z`` whose number of columns is not the
    model's (#657): ``names`` are the model's covariates, in order. A
    scalar or a 1-D ``Z`` is one value per row for a one-covariate model,
    else one row. A wrong width gave numpy's broadcast or alignment error
    (``shapes (3,) and (2,) not aligned``), or a plausible prediction
    from the wrong columns.

    Examples
    --------
    >>> from surpyval.univariate.regression.regression_data import (
    ...     check_covariate_width,
    ... )
    >>> check_covariate_width([[1.0, 2.0]], ["coef_0", "coef_1"])
    >>> check_covariate_width([1.0, 2.0, 3.0], ["coef_0", "coef_1"])
    Traceback (most recent call last):
    ...
    ValueError: The model has 2 covariates (coef_0, coef_1); Z gives 3 per row. Give one value per covariate, in that order, for each row of Z.
    """  # noqa: E501
    arr = np.asarray(Z)
    p = len(names)
    if arr.ndim == 0 or (arr.ndim == 1 and p == 1):
        width = 1
    elif arr.ndim in (1, 2):
        width = arr.shape[-1]
    else:
        raise ValueError(
            "Z must be one covariate row, or a 2-D array with a row per "
            "prediction; got an array of shape {}.".format(arr.shape)
        )
    if width == p:
        return
    raise ValueError(
        "The model has {} {}{} ({}); Z gives {} per row. Give one value per "
        "{}, in that order, for each row of Z.".format(
            p, what, "" if p == 1 else "s", ", ".join(names), width, what
        )
    )


def truncation_window(x: Any, t: Any, tl: Any = None, tr: Any = None) -> Any:
    """The ``t`` of a parametric regression fit, an ``(N, 2)`` array of
    ``[tl, tr]`` rows, from its ``tl`` / ``tr`` (each a value per row of
    ``x``, or one for every row; the side not given is untruncated), so
    that every fitter takes ``t``, ``tl`` and ``tr`` (Design Principle 1,
    #662). ``t`` itself is returned as it is; given with ``tl`` or
    ``tr`` it is refused.

    Examples
    --------
    >>> from surpyval.univariate.regression.regression_data import (
    ...     truncation_window,
    ... )
    >>> truncation_window([5.0, 7.0], None, tl=[1.0, 2.0])
    array([[ 1., inf],
           [ 2., inf]])
    """
    if tl is None and tr is None:
        return t
    if t is not None:
        raise ValueError(
            "Give the truncation once: as t (an (N, 2) array of [tl, tr] "
            "rows) or as tl / tr, not both."
        )
    rows = len(x) if hasattr(x, "__len__") else 1

    def column(value: Any, fill: float, name: str) -> npt.NDArray:
        if value is None:
            return np.full(rows, fill)
        arr = np.asarray(value, dtype=float)
        if arr.ndim == 0:
            return np.full(rows, float(arr))
        if arr.ndim != 1 or arr.size != rows:
            raise ValueError(
                "{} has {} values for {} rows of x; give one per row, or "
                "a single value for every row.".format(name, arr.size, rows)
            )
        return arr

    return np.column_stack(
        [column(tl, -np.inf, "tl"), column(tr, np.inf, "tr")]
    )


class NoLikelihoodError(ValueError, NotImplementedError, AttributeError):
    """A model fitted by estimating equations, not by maximising a
    likelihood, asked for one (#662). A ``ValueError``, as every model
    says a comparison value is not available for its fit (Fine-Gray's
    ``neg_ll``, a model built from parameters); a
    ``NotImplementedError``, as the model has none to implement; and an
    ``AttributeError``, so that ``hasattr(model, "log_likelihood")`` is
    ``False``, as for a model without the attribute."""


class NoLikelihoodMixin:
    """``neg_ll``, ``log_likelihood``, ``aic``, ``bic`` and ``aic_c`` on a
    model that has no likelihood to give them (Lin and Ying's additive
    hazards, Buckley-James): each raises :class:`NoLikelihoodError`
    saying why, rather than being absent (#662). The host gives the
    reason, ``_NO_LIKELIHOOD_WHY``."""

    _NO_LIKELIHOOD_WHY = "it is not fitted by maximum likelihood"

    def _no_likelihood(self, what: str) -> NoLikelihoodError:
        return NoLikelihoodError(
            "{} has no {}: {}. Compare such models by their fit to the "
            "data (concordance(), or the predictions), or fit a "
            "likelihood-based model to compare by likelihood.".format(
                type(self).__name__, what, self._NO_LIKELIHOOD_WHY
            )
        )

    def neg_ll(self) -> float:
        """Raises :class:`NoLikelihoodError`: the model has no
        likelihood."""
        raise self._no_likelihood("likelihood (neg_ll)")

    @property
    def log_likelihood(self) -> float:
        """Raises :class:`NoLikelihoodError` (an ``AttributeError``, so
        ``hasattr`` is ``False``): the model has no likelihood."""
        raise self._no_likelihood("likelihood (log_likelihood)")

    def aic(self) -> float:
        """Raises :class:`NoLikelihoodError`: there is no likelihood to
        penalise."""
        raise self._no_likelihood("AIC")

    def bic(self) -> float:
        """Raises :class:`NoLikelihoodError`: there is no likelihood to
        penalise."""
        raise self._no_likelihood("BIC")

    def aic_c(self) -> float:
        """Raises :class:`NoLikelihoodError`: there is no likelihood to
        penalise."""
        raise self._no_likelihood("AIC_c")


class LinearPredictorMixin:
    """The coefficient and linear-predictor accessors of the
    semi-parametric regression models (Cox, proportional odds, Lin-Ying
    additive hazards, Buckley-James, Fine-Gray and the competing-risks
    PH model), each of which carried its own copy: the aliased columns,
    ``beta`` with an aliased coefficient as 0, the centre, the design
    matrix of new covariates, and ``beta'(Z - center)``.

    A model class says what makes a coefficient undetermined for it in
    ``_ALIASED_WHY`` (and anything else that is ``nan`` with it in
    ``_ALIASED_ALSO``), which completes the docstring of its
    :attr:`aliased`; a class that defines its own ``aliased`` keeps it.
    """

    beta: Any
    center: Any
    feature_names: Any
    _model_spec: Any

    _ALIASED_WHY = (
        "a constant column, which the baseline absorbs, or a linear "
        "combination of the others"
    )
    _ALIASED_ALSO = ""
    #: Whether :meth:`_prepare_Z` refuses covariates of the wrong width
    #: with a message naming the coefficients (#657); the models whose
    #: ``parameter_names`` are one per column of ``Z`` set it.
    _CHECKS_WIDTH = False

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if "aliased" not in cls.__dict__:
            doc = _ALIASED_DOC.format(
                why=cls._ALIASED_WHY, also=cls._ALIASED_ALSO
            )
            setattr(cls, "aliased", property(_aliased_columns, doc=doc))

    @property
    def aliased(self) -> npt.NDArray:
        return _aliased_columns(self)

    def _coef(self) -> npt.NDArray:
        """``beta`` with an aliased coefficient as 0, as the predictions
        use it (R's ``predict.coxph`` does the same)."""
        beta = np.asarray(self.beta, dtype=float)
        return np.where(np.isnan(beta), 0.0, beta)

    def _center(self) -> npt.NDArray:
        """The centre as an array, zeros for a model without one."""
        if self.center is None:
            return np.zeros(np.asarray(self.beta, dtype=float).shape[0])
        return np.asarray(self.center, dtype=float)

    def _prepare_Z(self, Z: npt.ArrayLike | pd.DataFrame) -> npt.NDArray:
        """
        Convert ``Z`` to a numeric design matrix: a DataFrame is read by
        the covariate names (or expanded by the formula) recorded by
        ``fit_from_df`` -- it used to be read by column position, and a
        formula's raw columns were not expanded at all (#370); an array is
        taken as it is, in the fitted column order.
        """
        Zp = prepare_Z(Z, self.feature_names, self._model_spec)
        if self._CHECKS_WIDTH:
            # One value per coefficient, said so (#657)
            names = list(getattr(self, "parameter_names"))
            check_covariate_width(Zp, names)
            return one_value_per_row(Zp, len(names))
        return Zp

    def _log_risk(self, Z: npt.NDArray) -> npt.NDArray:
        """``beta'(Z - center)`` for numeric covariate rows ``Z``, the log
        of the multiplier of the baseline."""
        return (Z - self._center()) @ self._coef()

    def _log_phi(self, Z: npt.ArrayLike | pd.DataFrame) -> npt.NDArray:
        """``beta'(Z - center)`` for covariates ``Z`` as the predictions
        take them (:meth:`_prepare_Z`; a scalar for a one-covariate
        model), the log of the model's ``phi``."""
        Z_arr = np.asarray(self._prepare_Z(Z), dtype=float)
        if Z_arr.ndim == 0:
            Z_arr = Z_arr.reshape(1)
        return self._log_risk(Z_arr)

    @staticmethod
    def _times_risk(base: npt.NDArray, log_risk: npt.NDArray) -> npt.NDArray:
        """``base * exp(log_risk)`` computed as ``exp(log(base) +
        log_risk)``: a baseline at ``Z = 0`` far from the data is tiny and
        ``exp(beta'Z)`` huge, and their product is formed without either
        overflowing (#463). A zero baseline stays 0, and nan stays nan."""
        with np.errstate(divide="ignore", over="ignore"):
            return np.exp(np.log(base) + log_risk)


def drop_intercept(model_matrix: Any) -> Any:
    """Drop the intercept column from a materialised model matrix.

    Formulas are materialised *with* their implicit intercept so that
    ``formulaic`` gives categorical terms reference-level (reduced-rank)
    coding — with no intercept it emits a full one-hot whose columns sum to
    a constant, which is exactly collinear with the baseline distribution's
    scale (or the Cox baseline), leaving the coefficients non-identified
    (#252). The intercept column itself is then removed because the baseline
    plays that role.
    """
    if "Intercept" in model_matrix.columns:
        return model_matrix.drop(columns=["Intercept"])
    return model_matrix


def check_finite_event_times(x: npt.ArrayLike, c: npt.ArrayLike) -> None:
    """Refuse an exactly observed (``c == 0``) time that is not finite.

    A failure at infinity is not an observation: the semi-parametric
    fitters used to take it as an event time (``CoxPH`` then returned a
    coefficient of 19.4 on two rows, #394). A right-censored infinite
    time -- a unit that never failed -- is accepted, as elsewhere.
    """
    x_arr = np.asarray(x, dtype=float)
    event = np.asarray(c) == 0
    exact = x_arr[event] if x_arr.ndim == 1 else x_arr[event].ravel()
    if not np.isfinite(exact).all():
        raise ValueError(
            "Exactly observed values (c=0) must be finite in 'x'; an item "
            "that had not failed by the end of observation is right "
            "censored (c=1)."
        )


def semi_parametric_inputs(
    x: npt.ArrayLike | None,
    Z: npt.ArrayLike | None,
    c: npt.ArrayLike | None,
    n: npt.ArrayLike | None,
    tl: npt.ArrayLike | None = None,
    *,
    censoring: str | None,
    truncation: str | None = None,
    rows: tuple = (),
) -> tuple:
    """The input checks the semi-parametric fitters share (Cox, the
    semi-parametric proportional odds, Lin-Ying additive hazards,
    Fine-Gray and Buckley-James): ``(x, c, n, tl, Z, *rows)`` as floats,
    ``x`` and ``tl`` one-dimensional, ``Z`` two-dimensional.

    In order: a two-dimensional ``tl`` (a ``[tl, tr]`` pair) is refused
    with the model's message ``truncation``; the data are read by
    :func:`~surpyval.utils.xcnt_handler`; left- or interval-censored rows
    are refused with ``censoring`` (``None`` leaves that to the caller);
    a two-column ``x`` with no interval row (``xl == xr`` everywhere) is
    read as its first column; ``Z`` must have a row per observation; rows
    with a missing or infinite covariate are dropped, with a warning, from
    every array, the extra per-row arrays ``rows`` too; and only then are
    the exactly observed times checked to be finite
    (:func:`check_finite_event_times`), so a row with a bad covariate is
    dropped rather than refused (principle 3). The model-specific checks
    stay with each fitter.
    """
    if tl is not None and np.ndim(tl) == 2:
        raise ValueError(truncation)
    x_h, c_h, n_h, t_h = xcnt_handler(x, c, n, tl=tl, group_and_sort=False)
    c_arr = np.asarray(c_h, dtype=float)
    if censoring is not None and np.isin(c_arr, (-1, 2)).any():
        raise ValueError(censoring)
    x_arr = np.asarray(x_h, dtype=float)
    if x_arr.ndim == 2:
        # Two columns with no interval row: xl == xr on every row.
        x_arr = x_arr[:, 0]
    n_arr = np.asarray(n_h, dtype=float)
    tl_arr = np.asarray(t_h, dtype=float)[:, 0]
    Z_arr = np.asarray(Z, dtype=float)
    if Z_arr.ndim == 1:
        Z_arr = Z_arr.reshape(-1, 1)
    elif Z_arr.ndim != 2:
        raise ValueError("Covariate matrix must be two dimensional")
    # Checked before the mask indexes the data (a mismatch was a bare
    # IndexError from the mask).
    check_covariate_rows(Z_arr, x_arr.shape[0])
    mask = finite_covariate_mask(Z_arr)
    x_arr, c_arr, n_arr, tl_arr, Z_arr = (
        a[mask] for a in (x_arr, c_arr, n_arr, tl_arr, Z_arr)
    )
    extra = tuple(np.asarray(a)[mask] for a in rows)
    check_finite_event_times(x_arr, c_arr)
    return (x_arr, c_arr, n_arr, tl_arr, Z_arr, *extra)


def canonical_rows(
    x: npt.NDArray,
    c: npt.NDArray,
    n: npt.NDArray,
    tl: npt.NDArray,
    Z: npt.NDArray,
) -> npt.NDArray:
    """The order of the rows sorted by every column: time, censoring,
    entry time, covariates and count, in that order, as
    ``canonical_order`` sorts a parametric regression's (#728, #777).

    A semi-parametric fit (Buckley-James, the proportional odds model)
    runs on its rows in this order, so that it is the same to the last
    digit whatever order they are given in (#760): its sums rounded
    differently in each order, by 1e-16, and Buckley-James's bootstrap
    resampled the rows as given. The count is the last key, so data with
    counts sort as their rows expanded one per unit do (Buckley-James's
    bootstrap, which resamples the units, then draws the same).

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval.univariate.regression.regression_data import (
    ...     canonical_rows,
    ... )
    >>> x = np.array([3.0, 1.0, 3.0])
    >>> one = np.ones(3)
    >>> canonical_rows(x, np.zeros(3), one, np.zeros(3), [[2.0], [5.0], [1.0]])
    array([1, 2, 0])
    """
    Z_arr = np.asarray(Z, dtype=float).reshape(len(x), -1)
    return np.lexsort([n, *Z_arr.T[::-1], tl, c, x])


def design_matrix_from_df(
    df: pd.DataFrame,
    Z_cols: str | list[str] | None = None,
    formula: str | None = None,
) -> tuple[npt.NDArray, list[str], Any]:
    """
    Build a covariate design matrix ``Z`` from a pandas DataFrame.

    Exactly one of ``Z_cols`` or ``formula`` must be provided.

    Parameters
    ----------
    df : pandas.DataFrame
        The dataframe containing the covariate columns.
    Z_cols : str or list of str, optional
        The column name(s) of the covariates to use.
    formula : str, optional
        A ``formulaic`` formula describing the design matrix, e.g.
        ``"age + sex + age:sex"``. The formula is materialised with its
        implicit intercept so categoricals get reference-level
        (reduced-rank) coding, and the intercept column is then dropped —
        the baseline distribution provides the intercept, and a full
        one-hot encoding would be exactly collinear with it (#252). An
        explicit ``"0 + ..."`` opts out and keeps every level's column;
        with the baseline as the intercept, the fit then aliases the last
        level (#476).

    Returns
    -------
    Z : numpy.ndarray
        The two dimensional design matrix.
    feature_names : list of str
        The names of the columns of ``Z``.
    model_spec : formulaic.ModelSpec or None
        The fitted ``formulaic`` model specification when a ``formula`` was
        used. This is retained so that the exact same encoding (including
        categorical factor levels) can be reproduced at prediction time.
        ``None`` when ``Z_cols`` was used.
    """
    from surpyval.utils.dataframe import as_pandas as _as_pandas

    df = _as_pandas(df)
    if (Z_cols is None) and (formula is None):
        raise ValueError("One of 'Z_cols' or 'formula' must be provided")

    if (Z_cols is not None) and (formula is not None):
        raise ValueError(
            "Either 'Z_cols' or 'formula' must be provided; not both"
        )

    if formula is not None:
        # One row per row of ``df`` (all-nan where a formula column is
        # missing): formulaic's default drops such rows, which left ``Z``
        # shorter than the times taken from the same frame. The fitter then
        # drops the nan rows from every array together, with a warning.
        try:
            model_matrix, model_spec = formula_model_matrix(formula, df)
            model_matrix = drop_intercept(model_matrix)
            Z = np.asarray(model_matrix, dtype=float)
        except Exception as error:
            try:
                text = _text_column_error(formula, df)
            except Exception:  # (the search never hides what it explains)
                text = None
            if text is None:
                raise
            raise text from error
        joined = _joined_text(model_matrix, model_spec, df) or _unread_text(
            model_spec, df
        )
        if joined is not None:
            raise _text_not_computed(*joined)
        return Z, list(model_matrix.columns), model_spec

    # Exactly one of Z_cols / formula is provided (validated above), so at
    # this point (formula is None) Z_cols must be set.
    assert Z_cols is not None
    if isinstance(Z_cols, str):
        Z_cols = [Z_cols]
    else:
        Z_cols = list(Z_cols)

    # Named, with the columns there are, as a missing x_col is (#663).
    check_columns(df, Z_cols=Z_cols)

    Z = numeric_columns(df, Z_cols)
    return Z, Z_cols, None


class FrameDesign:
    """The covariates a ``fit_from_df`` reads from a DataFrame, and the
    rows it fits: ``Z``, ``feature_names`` and ``model_spec`` as from
    :func:`design_matrix_from_df`, and ``rows``, the frame (less the rows
    with a missing covariate, with ``drop_missing``)."""

    def __init__(
        self,
        df: pd.DataFrame,
        Z_cols: str | list[str] | None,
        formula: str | None,
        drop_missing: bool = False,
        optional: bool = False,
    ) -> None:
        self.formula = formula
        self.Z: Any
        self.feature_names: list[str] | None
        if optional and Z_cols is None and formula is None:
            # A model that may have no covariates (a frailty model).
            self.Z, self.feature_names, self.model_spec = None, None, None
        else:
            self.Z, self.feature_names, self.model_spec = (
                design_matrix_from_df(df, Z_cols=Z_cols, formula=formula)
            )
        if drop_missing:
            mask = finite_covariate_mask(self.Z)
            self.Z = self.Z[mask]
            df = df.loc[mask]
        self.rows = df

    def column(self, name: str | None) -> Any:
        """The values of column ``name`` of the rows, or ``None``."""
        return None if name is None else self.rows[name].values

    def causes(self, e_col: str) -> npt.NDArray:
        """The column of causes, a censored row's cause ``None`` (a blank
        or NaN cell is read as one)."""
        e = self.rows[e_col].to_numpy(dtype=object).copy()
        e[[is_missing_event(v) for v in e]] = None
        return e

    def fit(self, fit: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        """``fit(*args, **kwargs)``, its aliasing warning naming the
        covariate columns (#476), and the model it returns with the
        ``feature_names``, ``formula`` and ``_model_spec`` it predicts
        from a DataFrame by."""
        with covariate_columns(self.feature_names, self.Z, self.model_spec):
            model = fit(*args, **kwargs)
        model.feature_names = self.feature_names
        model.formula = self.formula
        model._model_spec = self.model_spec
        return model


def prepare_Z(
    Z: npt.ArrayLike | pd.DataFrame,
    feature_names: list[str] | None = None,
    model_spec: Any = None,
) -> npt.NDArray:
    """
    Convert a covariate input ``Z`` into a numeric design matrix.

    If ``Z`` is a pandas DataFrame, the columns are selected using the
    ``feature_names`` and/or ``model_spec`` that were stored when the model was
    fit from a DataFrame, ensuring the same covariates (and encoding) are used
    for prediction. Any other input is read as an array of floats, in the
    fitted column order.

    Parameters
    ----------
    Z : array_like or pandas.DataFrame
        The covariates to prepare.
    feature_names : list of str, optional
        The covariate column names recorded at fit time.
    model_spec : formulaic.ModelSpec, optional
        The formula model specification recorded at fit time.

    Returns
    -------
    Z : numpy.ndarray
        The numeric design matrix: from a DataFrame, the recorded columns
        (or the formula's expansion); otherwise ``Z`` as a float array, with
        ``None`` read as a missing value (``nan``).
    """
    Z = named_row(Z, feature_names, model_spec)
    if not isinstance(Z, pd.DataFrame):
        # As floats: a list (or object array) holding ``None`` is then a
        # missing value, predicted as nan, not a TypeError from ``Z @ beta``.
        return np.asarray(Z, dtype=float)

    if model_spec is not None:
        # A row with a missing value comes back as an all-nan row -- so its
        # prediction is nan, in place -- rather than being dropped, which
        # shifted every later prediction onto the wrong ``x``.
        Z = object_columns_as_numbers(Z, model_spec)
        Z = categorical_columns_as_objects(Z, model_spec)
        return _formula_rows(model_spec, Z)

    if feature_names is not None:
        unknown = [c for c in feature_names if c not in Z.columns]
        if len(unknown) > 0:
            raise ValueError(f"{unknown} not in dataframe columns")
        return Z[feature_names].values.astype(float)

    raise ValueError(
        "A pandas DataFrame was passed as Z but the model was not fit with "
        "named covariates. Fit the model with 'fit_from_df' (or pass a numpy "
        "array) to predict from a DataFrame."
    )


def named_row(Z: Any, feature_names: list[str] | None, model_spec: Any) -> Any:
    """``Z`` as a DataFrame where it names its covariates (#921): a dict
    ``{name: value}`` (or ``{name: values}``) and a pandas Series labelled
    by covariate names are one item's (or several items') covariates, read
    by name as a DataFrame is; a Series named after a covariate is that
    column. A dict is refused for a model whose covariates have no names
    (it used to fail on ``float(dict)``); anything else is returned as it
    is.

    Examples
    --------
    >>> from surpyval.univariate.regression.regression_data import named_row
    >>> named_row({"age": 50.0, "arm": 1}, ["arm", "age"], None)
       age  arm
    0  50.0    1
    """
    named = feature_names is not None or model_spec is not None
    kind = type(Z).__name__
    if kind in (
        "ItemLifetime",
        "ItemHistory",
        "SurpyvalData",
        "EventHistoryData",
    ) or (
        isinstance(Z, (list, tuple))
        and Z
        and type(Z[0]).__name__ in ("ItemLifetime", "ItemHistory")
    ):
        # A record, a list of records or a dataset: its covariates, by
        # name where both it and the model name them (#940)
        from surpyval.utils.record_predict import covariates_as_Z

        Z = covariates_as_Z(Z, feature_names if named else None)
        if not hasattr(Z, "columns"):
            return Z
    if isinstance(Z, dict):
        if not named:
            raise ValueError(
                "The covariates were given by name, but this model's "
                "covariates have no names (it was fitted on arrays): give "
                "the values in the order they were fitted, or fit with "
                "named covariates (fit_from_df, a DataFrame Z, or data "
                "with covariate_names)."
            )
        several = any(np.ndim(value) > 0 for value in Z.values())
        return pd.DataFrame(Z) if several else pd.DataFrame([Z])
    if isinstance(Z, pd.Series) and named:
        if (
            Z.name is not None
            and feature_names is not None
            and (str(Z.name) in feature_names)
        ):
            return Z.to_frame()
        labels = list(Z.index)
        if labels and all(isinstance(label, str) for label in labels):
            return Z.to_frame().T.infer_objects()
    return Z


def named_covariates(Z: Any, feature_names: list[str] | None) -> Any:
    """``Z`` for a model that reads covariate rows itself (Fine-Gray, the
    proportional intensity models): a DataFrame, Series or dict read by
    the model's ``feature_names`` (#921), as :func:`prepare_Z` reads them;
    anything else as it is."""
    if isinstance(Z, dict) or (
        feature_names is not None and isinstance(Z, (pd.Series, pd.DataFrame))
    ):
        return prepare_Z(Z, feature_names, None)
    return Z


def categorical_columns_as_objects(Z: pd.DataFrame, model_spec: Any) -> Any:
    """Recast the numeric columns of ``Z`` that the formula codes as
    categorical, so they are coded against the fitted levels.

    A column entered bare as a categorical factor -- a ``pd.Categorical``
    of integers at fit time, say -- but passed for prediction with a plain
    numeric (or boolean) dtype is read by ``formulaic`` as a *numerical*
    factor, and the fitted structure then broadcasts its raw value into
    every level's column (``k[T.2]`` and ``k[T.3]`` both equal to ``k``):
    a silently wrong design matrix. As ``object`` it is categorical again.
    """
    recast = {}
    for expr, (kind, _state) in model_spec.encoder_state.items():
        if kind is not Factor.Kind.CATEGORICAL or expr not in Z.columns:
            continue
        column = Z[expr]
        if isinstance(column.dtype, pd.CategoricalDtype):
            continue
        if pd.api.types.is_numeric_dtype(column):
            recast[expr] = column.astype(object)
    return Z.assign(**recast) if recast else Z


def object_columns_as_numbers(Z: pd.DataFrame, model_spec: Any) -> Any:
    """Recast the columns of ``Z`` that hold numbers, and that the formula
    computes a number from, but that do not have a numeric dtype, so they
    are not read as categorical.

    A row taken from a frame of mixed columns
    (``df.iloc[0].to_frame().T``) has every column of dtype ``object``,
    numbers included, and a ``None`` in a dict makes its column one.
    Numbers (and booleans) are converted, with a missing value as
    ``nan``. A column the formula reads as a number itself (``load``) is
    refused by name where it holds anything else, text of digits
    included, but for a pandas ``string`` column of numbers, which is read
    as the fit reads one; one it computes from (``I(group == "a")``) may
    hold text.
    """
    recast = {}
    bare, variables = _numeric_variables(model_spec)
    for column in dict.fromkeys(v for v in variables if v in Z.columns):
        values = Z[column]
        if pd.api.types.is_numeric_dtype(values) or _is_time(values):
            continue
        values = values.astype(object)
        missing = pd.isna(values)
        known = values[~missing]
        bad = [v for v in known if not isinstance(v, _NUMBERS)]
        if bad and column in bare:
            if not is_pandas_string(Z[column]):
                raise _not_numbers(column, bad[0])
            words = [v for v in bad if not _spells_number(v)]
            if words:
                raise _not_numbers(column, words[0])
        if bad:
            continue
        logical = all(isinstance(v, (bool, np.bool_)) for v in values)
        recast[column] = (
            values.astype(bool)
            if logical and len(values)
            else values.where(~missing, np.nan).astype(float)
        )
    return Z.assign(**recast) if recast else Z


#: What a column of numbers may hold (a numpy boolean is no ``Number``)
_NUMBERS = (numbers.Real, decimal.Decimal, np.bool_)


def _is_time(values: pd.Series) -> bool:
    """Whether a column holds dates or durations, which a formula can
    compute a number from."""
    return pd.api.types.is_datetime64_any_dtype(
        values
    ) or pd.api.types.is_timedelta64_dtype(values)


def _not_numbers(column: str, value: Any) -> ValueError:
    return ValueError(
        f"Column {column!r} of Z does not hold numbers, which the model's "
        f"formula needs there: it has {_native(value)!r}. Give it as a "
        "numeric column (for text that spells numbers, "
        f"Z[{column!r}] = pandas.to_numeric(Z[{column!r}]))."
    )


def _formula_rows(model_spec: Any, Z: pd.DataFrame) -> npt.NDArray:
    """The design matrix of a fitted formula at the rows ``Z``
    (:func:`~surpyval.utils.formula_model_matrix`, without the intercept),
    naming the column where it fails on one that holds text and is used in
    a computation (``np.log(load)``)."""
    materialised = False

    def compute(rows: pd.DataFrame) -> npt.NDArray:
        nonlocal materialised
        materialised = False
        model_matrix, spec = formula_model_matrix(model_spec, rows)
        materialised = True
        out = np.asarray(drop_intercept(model_matrix), dtype=float)
        joined.append(
            _joined_text(model_matrix, spec, rows) or _unread_text(spec, rows)
        )
        return out

    joined: list[tuple[str, dict[str, str], str] | None] = []
    _refuse_numbers_for_categories(model_spec, Z)
    try:
        out = compute(Z)
    except Exception as error:
        # A ValueError of the materialisation is an unknown level's, which
        # names its column; one after it is a text that is no number. An
        # unknown name is a column that is not there.
        if (isinstance(error, ValueError) and not materialised) or isinstance(
            error.__cause__, NameError
        ):
            raise
        computed = [
            str(expr)
            for expr, (kind, _state) in model_spec.encoder_state.items()
            if kind is Factor.Kind.NUMERICAL
        ]
        for column, value in _text_causes(compute, computed, Z).items():
            raise _not_numbers(column, value) from error
        for column in _numeric_variables(model_spec)[1]:
            if column not in Z.columns or _is_time(Z[column]):
                continue
            if is_pandas_string(Z[column]) and all(
                _spells_number(v) for v in Z[column].dropna()
            ):
                # (read as numbers, and not found to be the cause above)
                continue
            for value in Z[column].dropna():
                if not isinstance(value, _NUMBERS):
                    raise _not_numbers(column, value) from error
        raise
    if joined[0] is not None:
        raise _not_numbers(*next(iter(joined[0][1].items())))
    return out


def _joined_text(
    model_matrix: pd.DataFrame, model_spec: Any, df: pd.DataFrame
) -> tuple[str, dict[str, str], str] | None:
    """The first term of a formula, materialised as ``model_matrix`` on
    ``df``, that took text for the numbers it was asked for, the columns
    of text it did so to, each with a value of it, and what came of one;
    ``None`` if there is none.

    A pandas ``string`` column is read as numbers, but only once the term is
    computed: ``dose * 2`` of ``"2"`` is ``"22"``, read as 22. So a term
    that is still text, and not a column as it is, is computed with the
    numbers that its columns spell too. It stands where that gives the same,
    or fails, as it then works on text as such
    (``dose.str.replace("kg", "")``). Where the two differ it is refused if
    it joined text (:func:`_joins`), or if it names no text of its own, as
    the numbers were then meant (``dose.max()``, "9" over "10"). Any other
    may be a recode of text (``dose.replace("4", "3")``), and stands.
    """
    text = [
        column
        for column, dtype in model_matrix.dtypes.items()
        if isinstance(dtype, pd.StringDtype) or dtype == object
    ]
    if not text:
        return None
    df = df.reset_index(drop=True)
    for term, _, names in model_spec.structure:
        if not set(names) & set(text) or all(
            f.eval_method is Factor.EvalMethod.LOOKUP for f in term.factors
        ):
            continue
        columns = _text_columns([str(f.expr) for f in term.factors], df)
        numbers = {
            c: pd.to_numeric(df[c], errors="coerce").astype(float)
            for c in columns
        }
        if not columns or any(
            (numbers[c].isna() & df[c].notna()).any() for c in columns
        ):
            continue
        rows = df.dropna(subset=list(columns))
        try:
            with ignoring_warnings():
                was, now = (
                    read_formula(Formula([term]), frame)
                    for frame in (rows, rows.assign(**numbers))
                )
                given = was.iloc[:, 0]
                read = given.astype(float)
                meant = now.iloc[:, 0].astype(float)
                every = read.index.union(meant.index)
                read, meant = read.reindex(every), meant.reindex(every)
                moved = every[
                    ~((read == meant) | (read.isna() & meant.isna()))
                ]
        except Exception:
            continue
        if not len(moved):
            continue
        joins = _joins(term, rows, columns)
        if not joins and any(q in str(term) for q in "'\""):
            continue
        first, at = next(iter(columns)), moved[0]
        columns[first] = str(rows.loc[at, first])
        if not joins and any(
            kind is Factor.Kind.CATEGORICAL
            for kind, _state in now.model_spec.encoder_state.values()
        ):
            return (
                str(term),
                columns,
                "it makes text of numbers too, so that whether it means "
                "the numbers or the text cannot be told",
            )
        gives = f"{str(given[at])!r}" if at in given.index else "nothing"
        return (
            str(term),
            columns,
            f"it {'joins' if joins else 'compares'} text, so that "
            f"{columns[first]!r} gives {gives}"
            + ("" if joins else f", where the number gives {meant[at]:g}"),
        )
    return None


def _unread_text(
    model_spec: Any, df: pd.DataFrame
) -> tuple[str, dict[str, str], str] | None:
    """The first term of a formula that compares text with a number, as
    :func:`_joined_text` gives one that joins it; ``None`` if there is none.

    ``dose == 4`` of the text ``"4"`` is false, at every row, and nothing
    fails. Such a term gives the same whatever the text is, and something
    else with the numbers that the text spells. One that looks at the text
    (``dose == "4"``) changes with it, or gives the same with the numbers.
    """
    df = df.reset_index(drop=True)
    for term, _, _ in model_spec.structure:
        if not any(
            f.eval_method is Factor.EvalMethod.PYTHON for f in term.factors
        ):
            continue
        columns = _text_columns([str(f.expr) for f in term.factors], df)
        # (the value kept is one that spells no number, if there is one)
        if not columns or not all(map(_spells_number, columns.values())):
            continue
        rows = df.dropna(subset=list(columns))
        frames = (
            rows,
            rows.assign(**{c: rows[c].astype(str) + _MARK for c in columns}),
            rows.assign(**{c: rows[c].astype(float) for c in columns}),
        )
        try:
            with ignoring_warnings():
                given, other, meant = (
                    read_formula(Formula([term]), frame)
                    .astype(float)
                    .reindex(rows.index)
                    for frame in frames
                )
        except Exception:
            continue
        if not given.equals(other) or given.shape != meant.shape:
            continue
        moved = np.flatnonzero(
            ~np.isclose(given, meant, rtol=0, atol=0, equal_nan=True).all(1)
        )
        if len(moved):
            first = next(iter(columns))
            columns[first] = str(rows[first].iloc[moved[0]])
            return (
                str(term),
                columns,
                f"it compares text with a number, and {columns[first]!r} is "
                "equal to none",
            )
    return None


# Ends the text of a number in _joins: below every digit, so that marked
# text sorts as it did
_MARK = "\x1f"


def _joins(term: Any, rows: pd.DataFrame, columns: Iterable[str]) -> bool:
    """Whether a formula term joins the text of ``columns``: with a mark at
    the end of each number that they, and the term itself, spell, a value of
    it has two. A recode (``dose.replace("4", "3")``) has one."""

    def mark(literal: re.Match) -> str:
        quote, value = literal.groups()
        end = _MARK if _spells_number(value) else ""
        return f"{quote}{value}{end}{quote}"

    marked = Term(
        [
            Factor(
                re.sub(r"(['\"])([^'\"\\]*)\1", mark, str(factor.expr)),
                eval_method=factor.eval_method,
            )
            for factor in term.factors
        ]
    )
    try:
        with ignoring_warnings():
            matrix = read_formula(
                Formula([marked]),
                rows.assign(**{c: rows[c] + _MARK for c in columns}),
            )
    except Exception:
        return False
    return any(
        isinstance(value, str) and value.count(_MARK) > 1
        for value in np.asarray(matrix, dtype=object).flat
    )


def _refuse_numbers_for_categories(model_spec: Any, Z: pd.DataFrame) -> None:
    """Refuse rows ``Z`` where a term that the fit coded as categories, as
    it gave text (``I(site + "a")``), gives numbers: ``formulaic`` then
    writes the number into the column of every level."""
    for term, _, _ in model_spec.structure:
        for factor in term.factors:
            expr = str(factor.expr)
            kind, state = model_spec.encoder_state.get(expr, (None, {}))
            if (
                kind is not Factor.Kind.CATEGORICAL
                or factor.eval_method is not Factor.EvalMethod.PYTHON
                or expr.startswith("C(")
            ):
                continue
            columns = [
                c
                for c in _columns_named([expr], Z)
                if pd.api.types.is_numeric_dtype(Z[c])
            ]
            if not columns:
                continue
            try:
                with ignoring_warnings():
                    matrix = read_formula(
                        Formula([Term([factor])]), Z.reset_index(drop=True)
                    )
            except Exception:
                # (the prediction itself says what is wrong)
                continue
            ((now, _),) = matrix.model_spec.encoder_state.values()
            if (
                now is Factor.Kind.NUMERICAL
                and len(matrix)
                and pd.api.types.infer_dtype(matrix.iloc[:, -1]) != "string"
            ):
                levels = ", ".join(map(repr, state.get("categories", [])[:5]))
                raise ValueError(
                    f"The formula term {expr!r} was fitted as categories "
                    f"(such as {levels}), but gives numbers at these rows, as "
                    f"the column(s) {', '.join(map(repr, columns))} of Z hold "
                    "numbers. Give the values as the fit had them; where the "
                    "term gives text at some rows only, give these together "
                    "with one of those."
                )


def categories_kept(model_spec: Any, df: pd.DataFrame) -> Any:
    """The formula of ``model_spec``, with the terms that the fit coded as
    categories, and that are computed from a pandas ``string`` column of
    ``df``, held to that.

    A model saved by an earlier version on pandas 2 or 3.0 can have such a term
    (``dose.case_when([(dose == "4", "3")])``), which is now read as
    numbers (#2446); ``formulaic`` would write the number into the column
    of every level.
    """
    strings = [
        c for c in df.columns if df[c].ndim == 1 and is_pandas_string(df[c])
    ]
    fitted = {
        str(expr)
        for expr, (kind, _state) in model_spec.encoder_state.items()
        if kind is Factor.Kind.CATEGORICAL
        and _columns_named([str(expr)], df[strings])
    }

    def held(factor: Any) -> bool:
        return (
            factor.eval_method is Factor.EvalMethod.PYTHON
            and str(factor.expr) in fitted
        )

    if not any(held(f) for term in model_spec.formula for f in term.factors):
        return model_spec.formula
    formula = copy.deepcopy(model_spec.formula)
    for term in formula:
        for factor in term.factors:
            if held(factor):
                factor.kind = Factor.Kind.CATEGORICAL
    return formula


def _columns_named(expressions: list[str], df: pd.DataFrame) -> list[str]:
    """The columns of ``df`` that ``expressions`` name. (A name in
    backticks, ``my dose``, is that column and not one called ``dose``.)"""
    text = " ".join(expressions)
    quoted = set(re.findall(r"`([^`]*)`", text))
    bare = re.sub(r"`[^`]*`", " ", text)
    return [
        column
        for column in df.columns
        if isinstance(column, str)
        and df[column].ndim == 1
        and (
            column in quoted
            or re.search(rf"(?<![\w.]){re.escape(column)}(?!\w)", bare)
        )
    ]


def _text_columns(expressions: list[str], df: pd.DataFrame) -> dict[str, str]:
    """The columns of ``df`` that ``expressions`` name and that hold text,
    each with a value of it (one that spells no number, if there is one)."""
    text = {}
    for column in _columns_named(expressions, df):
        strings = [v for v in df[column] if isinstance(v, str)]
        if strings:
            text[column] = next(
                (v for v in strings if not _spells_number(v)), strings[0]
            )
    return text


def _text_causes(
    compute: Callable[[pd.DataFrame], Any],
    expressions: list[str],
    df: pd.DataFrame,
) -> dict[str, str]:
    """The columns of text in ``df``, of those named in ``expressions``,
    because of which ``compute(df)`` fails, each with a value of it (one
    that spells no number, if there is one).

    A column is one only where that is checked: ``compute`` works with
    numbers in place of every such column, and fails with this one's text
    put back. So a column read correctly (``g == "x"``) is not blamed for
    what fails beside it, nor any column for an error that numbers do not
    cure (a reference level that is not there).
    """

    def works(rows: pd.DataFrame) -> bool:
        try:
            with ignoring_warnings():
                compute(rows)
        except Exception:
            return False
        return True

    text = _text_columns(expressions, df)
    # (few different values, as a categorical term has a column for each, and
    # none that a formula is likely to name, as a reference level of 1)
    numbered = 1.0 + (np.arange(len(df)) % 16 + 0.5) / 16
    if not text or not works(df.assign(**dict.fromkeys(text, numbered))):
        return {}
    return {
        column: value
        for column, value in text.items()
        if not works(df.assign(**{c: numbered for c in text if c != column}))
    }


def _spells_number(value: str) -> bool:
    try:
        float(value)
    except ValueError:
        return False
    return True


def _text_column_error(formula: Any, df: pd.DataFrame) -> ValueError | None:
    """The error of a fit whose ``formula`` cannot be computed from a
    column of ``df`` that holds text, naming the term and the column, or
    ``None`` if that is not known to be why it failed.

    Asked only once the formula has failed. pandas, numpy or pyarrow then
    say which operation failed ("can't multiply sequence by non-int"), not
    on which column. Each factor is computed on its own and then each term,
    as a pandas ``string`` column is itself read as numbers and fails only
    where it is multiplied (``s:load``).
    """
    df = df.reset_index(drop=True)
    for term in Formula(formula):
        for part in [*(Term([f]) for f in term.factors), term]:

            def compute(rows: pd.DataFrame, part: Any = part) -> None:
                matrix = read_formula(Formula([part]), rows)
                np.asarray(matrix, dtype=float)

            try:
                with ignoring_warnings():
                    compute(df)
                continue
            except Exception as error:
                failure = error.__cause__ or error
            names = [factor.expr for factor in part.factors]
            columns = _text_causes(compute, names, df)
            if columns:
                return _text_not_computed(
                    str(part),
                    columns,
                    f"{type(failure).__name__}: {failure}",
                    _codes_as_categories(part, df),
                )
    return None


def _codes_as_categories(term: Any, df: pd.DataFrame) -> bool:
    """Whether a term that recodes a column of ``df``
    (``site.where(site != "c", "b")``) can be entered as categories, as
    ``C(...)`` of itself."""
    factor, *more = term.factors
    if more or factor.eval_method is not Factor.EvalMethod.PYTHON:
        return False
    try:
        with ignoring_warnings():
            read_formula(Formula(f"C({factor.expr})"), df)
    except Exception:
        return False
    return True


def _text_not_computed(
    term: str, columns: dict[str, str], failure: str, coded: bool = False
) -> ValueError:
    has = ", ".join(f"{c!r} (it has {str(v)!r})" for c, v in columns.items())
    first = next(iter(columns))
    name = first if first.isidentifier() else f"`{first}`"
    if coded:
        name = term
    return ValueError(
        f"The formula term {term!r} cannot be computed from the "
        f"column(s) {has}, which hold text ({failure}). "
        "Give a column of numbers as a numeric one (for text that spells "
        f"numbers, df[{first!r}] = "
        f"pandas.to_numeric(df[{first!r}])), or enter a column of "
        f"categories as C({name})."
    )


def _numeric_variables(model_spec: Any) -> tuple[set[str], list[str]]:
    """The data columns that a fitted formula reads as numbers as they are
    (``load``), and all those that its numerical factors are computed from
    (``load`` of ``np.log(load)`` too)."""
    numerical = {
        str(expr)
        for expr, (kind, _state) in model_spec.encoder_state.items()
        if kind is Factor.Kind.NUMERICAL
    }
    variables = [
        str(v)
        for factor, needed in model_spec.factor_variables.items()
        if str(factor) in numerical
        for v in needed
        if v.source == "data"
    ]
    return numerical.intersection(variables), variables


def unseen_levels_error(
    model_spec: Any, df: pd.DataFrame, detail: str
) -> ValueError:
    """The error for a categorical value outside a formula term's levels.

    ``formulaic`` codes a value that is not one of a categorical term's
    levels -- a level not seen when the model was fitted, or not in a
    ``C(g, levels=[...])`` list -- as the reference level (all-zero
    columns), with only a ``DataMismatchWarning``: a silently wrong design
    matrix (#371). :func:`surpyval.utils.formula_model_matrix` turns that
    warning into this error, which names each column and its unknown
    levels. A term that codes a single column as is (``g``, ``C(g)``,
    ``C(g, levels=...)``, ``C(g, contr.sum)``, ...) is checked here
    directly; for any other categorical term (``C(k + 1)``, say), or
    without a ``model_spec``, ``formulaic``'s own ``detail`` is quoted
    instead. Missing values are not levels: their rows come back as
    ``nan``. A declared level with no rows in the fitted data (see
    :func:`record_empty_levels`) is not a fitted level either.
    """
    found, unresolved = _unknown_levels(model_spec, df)
    if found:
        return _unknown_levels_error(found)
    terms = f" in the formula term(s) {unresolved}" if unresolved else ""
    return ValueError(f"Unknown categorical level(s){terms}: {detail}")


# The key under which the fitted state of a categorical formula term lists
# its levels that had no rows in the fitted data (#377). ``formulaic``
# reads only the state's "categories", so the key travels with the spec
# (and, through ``model_spec_to_meta``, with a saved model) unused by it.
EMPTY_LEVELS_KEY = "empty_levels"


def record_empty_levels(model_spec: Any, df: pd.DataFrame) -> None:
    """Warn about, and record on ``model_spec``, each categorical level
    with no rows in the fitted data ``df``.

    A level declared with ``C(g, levels=[...])`` (or an unused category of
    a ``pd.Categorical`` column) gets a column of the design matrix, and
    so a coefficient, even when no row of the data has it: nothing
    estimates that coefficient, and a prediction for the level returned a
    made-up number (#377). The fit goes ahead -- declaring the full list
    of levels keeps the coding the same across data splits -- with one
    ``UserWarning`` naming each column and its empty levels, which are
    stored under ``EMPTY_LEVELS_KEY`` in the term's encoder state, so that
    predicting for them raises as for a level the model was never fitted
    with (:func:`refuse_empty_levels`). ``df`` holds the rows the design
    matrix kept (those with no missing value). Terms that do not code a
    column as is (``C(k + 1)``, say) are not checked.
    """
    found = []
    for expr, (kind, state) in model_spec.encoder_state.items():
        if kind is not Factor.Kind.CATEGORICAL:
            continue
        column = _factor_column(model_spec, str(expr), df.columns)
        if column is None:
            continue
        values = df[column]
        present = set(pd.unique(values[~pd.isna(values)]))
        empty = [lv for lv in state.get("categories", []) if lv not in present]
        if empty:
            state[EMPTY_LEVELS_KEY] = empty
            found.append(
                f"column {column!r} has no rows at the level(s) "
                f"{[_native(v) for v in empty]} of the formula term "
                f"{str(expr)!r}"
            )
    if found:
        warnings.warn(
            "Categorical level(s) with no rows in the fitted data: "
            + "; ".join(found)
            + ". Their coefficients have nothing to be estimated from, so "
            "predicting for such a level raises a ValueError, as for a "
            "level the model was not fitted with.",
            UserWarning,
            stacklevel=caller_stacklevel(),
        )


def refuse_empty_levels(model_spec: Any, df: pd.DataFrame) -> None:
    """Raise the unknown-level ``ValueError`` if a row of ``df`` has a
    level that had no rows in the fitted data (see
    :func:`record_empty_levels`); ``formulaic`` codes it without
    complaint, since the level was declared."""
    if not any(
        EMPTY_LEVELS_KEY in state
        for _, state in model_spec.encoder_state.values()
    ):
        return
    found, _ = _unknown_levels(model_spec, df)
    if found:
        raise _unknown_levels_error(found)


def refuse_unknown_levels(model_spec: Any, df: pd.DataFrame) -> bool:
    """Raise the unknown-level ``ValueError`` if a row of ``df`` has a
    value outside the fitted levels of a categorical term of
    ``model_spec`` (a level not seen in the fitted data, or one with no
    rows there), checked before ``formulaic`` materialises it. Returns
    whether every categorical term could be checked so, by the column it
    codes as is; a term computed from the data (``C(k + 1)``, say) cannot
    be, and is left to ``formulaic``'s own ``DataMismatchWarning``."""
    found, unresolved = _unknown_levels(model_spec, df)
    if found:
        raise _unknown_levels_error(found)
    return not unresolved


def _unknown_levels(
    model_spec: Any, df: pd.DataFrame
) -> tuple[list[str], list[str]]:
    """The description of each column of ``df`` with a value outside the
    fitted levels of its categorical term, and the categorical terms that
    cannot be checked by column."""
    found = []
    unresolved = []
    encoder_state = {} if model_spec is None else model_spec.encoder_state
    for expr, (kind, state) in encoder_state.items():
        if kind is not Factor.Kind.CATEGORICAL:
            continue
        column = _factor_column(model_spec, str(expr), df.columns)
        if column is None:
            unresolved.append(str(expr))
            continue
        values = df[column]
        empty = list(state.get(EMPTY_LEVELS_KEY, []))
        levels = [lv for lv in state.get("categories", []) if lv not in empty]
        unseen = set(pd.unique(values[~pd.isna(values)])).difference(levels)
        if unseen:
            unseen_list = sorted((_native(v) for v in unseen), key=str)
            text = (
                f"column {column!r} has the level(s) {unseen_list}, which "
                f"are not among the levels {[_native(v) for v in levels]} "
                f"of the formula term {str(expr)!r}"
            )
            declared = [v for v in unseen_list if v in empty]
            if declared:
                text += (
                    f" ({declared} declared, but with no rows in the fitted "
                    "data)"
                )
            found.append(text)
    return found, unresolved


def _unknown_levels_error(found: list[str]) -> ValueError:
    return ValueError(
        "Unknown categorical level(s): "
        + "; ".join(found)
        + ". The model has no coefficient for a level it was not fitted "
        "with; only the levels with rows in the fitted data can be used."
    )


def _factor_column(model_spec: Any, expr: str, columns: Any) -> str | None:
    """The DataFrame column a categorical term codes as is -- a bare
    column ``g`` or a ``C(g, ...)`` wrapper -- or ``None`` for any other
    term (whose values are computed from the data)."""
    for factor, variables in model_spec.factor_variables.items():
        if str(factor) != expr:
            continue
        data = [str(v) for v in variables if v.source == "data"]
        if len(data) != 1 or data[0] not in columns:
            return None
        column = data[0]
        wrapped = re.match(r"C\(\s*" + re.escape(column) + r"\s*[,)]", expr)
        return column if expr == column or wrapped else None
    return None


def _native(value: Any) -> Any:
    # ``np.str_('d')`` prints as "np.str_('d')" in a list since numpy 2.
    return value.item() if isinstance(value, np.generic) else value


def formula_to_string(formula: Any) -> str:
    """The text of a formula, in a form that parses back to the same terms.

    A formula given as text (as every fitted model keeps it) is returned
    unchanged. ``str`` of a parsed ``formulaic.Formula`` (which the Cox,
    Buckley-James and competing-risks fitters kept before 0.22) lists
    the intercept when there is one but says nothing when there is not,
    so ``"0 + z + g"`` came back as ``"z + g"`` -- which parses *with*
    an intercept, giving a different design matrix. The ``"0 + "`` is put
    back here.
    """
    if isinstance(formula, str):
        return formula
    text = str(formula)
    if all(str(term) != "1" for term in formula):
        text = "0 + " + text
    return text


def serialise_covariate_meta(model: Any, out: dict) -> None:
    """Store a fitted model's covariate metadata into its ``to_dict``.

    ``feature_names``, ``formula`` and -- when the model was fit from a
    formula -- the ``formula_meta`` needed to rebuild the design-matrix
    transformer on load, so a restored model expands raw covariates
    (e.g. categoricals) exactly as the original did (#244). Every
    DataFrame-fittable model class used to carry this block verbatim.
    """
    if model.feature_names is not None:
        out["feature_names"] = list(model.feature_names)
    if model.formula is not None:
        out["formula"] = formula_to_string(model.formula)
        if getattr(model, "_model_spec", None) is not None:
            out["formula_meta"] = model_spec_to_meta(model._model_spec)


def restore_covariate_meta(model: Any, model_dict: dict) -> None:
    """The ``from_dict`` counterpart of :func:`serialise_covariate_meta`:
    read back ``feature_names``/``formula`` and rebuild the formula's
    design-matrix transformer from the stored ``formula_meta`` (#244)."""
    model.feature_names = model_dict.get("feature_names")
    model.formula = model_dict.get("formula")
    formula_meta = model_dict.get("formula_meta")
    if model.formula is not None and formula_meta is not None:
        model._model_spec, model.formula = _rebuild_model_spec(
            model.formula, formula_meta, model.feature_names
        )


class CovariateMeta(Entry):
    """The covariates' names, formula and design, as an entry of a model's
    declared dictionary (``_fields``): written by
    :func:`serialise_covariate_meta` and read back by
    :func:`restore_covariate_meta`."""

    keys = ("feature_names", "formula", "formula_meta")

    def write(self, model: Any, out: dict) -> None:
        serialise_covariate_meta(model, out)

    def restore(self, model: Any, model_dict: dict) -> None:
        restore_covariate_meta(model, model_dict)


#: The covariate entry every regression model's dictionary ends with.
COVARIATE_META = CovariateMeta()


# Keys that mark an encoded value in a stored formula state (see
# ``_state_to_json``); a dictionary using one as a key is stored as items.
_STATE_TAGS = ("__ndarray__", "__tuple__", "__items__")


def _state_to_json(value: Any, expr: str) -> Any:
    """``value`` (a ``formulaic`` encoder or transform state) as strict
    JSON that :func:`_state_from_json` reads back to an equal value.

    Numbers, strings, booleans, ``None`` and lists are kept as they are;
    a numeric array, a tuple and a dictionary with a non-string key (e.g.
    ``poly``'s ``{0: ..., 1: ...}``) are tagged so they come back as the
    same type. Anything else cannot be stored faithfully and raises.
    """
    if isinstance(value, np.ndarray):
        if value.dtype.kind not in "biuf":
            raise _unserialisable_state(expr, value)
        return {"__ndarray__": value.tolist(), "dtype": value.dtype.name}
    if isinstance(value, np.generic):
        value = value.item()
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, list):
        return [_state_to_json(v, expr) for v in value]
    if isinstance(value, tuple):
        return {"__tuple__": [_state_to_json(v, expr) for v in value]}
    if isinstance(value, dict):
        if all(isinstance(k, str) and k not in _STATE_TAGS for k in value):
            return {k: _state_to_json(v, expr) for k, v in value.items()}
        return {
            "__items__": [
                [_state_to_json(k, expr), _state_to_json(v, expr)]
                for k, v in value.items()
            ]
        }
    raise _unserialisable_state(expr, value)


def _state_from_json(value: Any) -> Any:
    """The inverse of :func:`_state_to_json`."""
    if isinstance(value, list):
        return [_state_from_json(v) for v in value]
    if not isinstance(value, dict):
        return value
    if "__ndarray__" in value:
        return np.asarray(value["__ndarray__"], dtype=value["dtype"])
    if "__tuple__" in value:
        return tuple(_state_from_json(v) for v in value["__tuple__"])
    if "__items__" in value:
        return {
            _hashable(_state_from_json(k)): _state_from_json(v)
            for k, v in value["__items__"]
        }
    return {k: _state_from_json(v) for k, v in value.items()}


def _hashable(key: Any) -> Any:
    # A tuple key was stored as a tagged list; lists cannot be dict keys.
    return tuple(key) if isinstance(key, list) else key


#: What to do about a formula that cannot be saved.
_INSTEAD_OF_FORMULA = (
    "Refit with the covariate entered directly or with a covariate list "
    "instead of a formula."
)


def _unserialisable_state(expr: str, value: Any) -> NotAvailable:
    return NotAvailable(
        f"Serialising the formula term '{expr}' is not supported: its "
        f"fitted state holds a {type(value).__name__}, which cannot be "
        "stored as JSON. " + _INSTEAD_OF_FORMULA
    )


def model_spec_to_meta(model_spec: Any) -> dict:
    """
    Capture the JSON-safe state needed to rebuild a ``formulaic`` model spec.

    A model fit with a ``formula`` carries a ``formulaic`` ``ModelSpec`` that
    knows how to expand raw covariates into the fitted design matrix. That
    spec is not itself JSON-serialisable, so this extracts what the encoding
    depends on besides the formula string (stored separately by the
    caller):

    - ``encoder_state``: each factor's kind and, for a categorical factor
      -- a bare column or a wrapped term such as ``C(g, levels=...)`` or
      ``C(g, contr.sum)`` -- its levels, in order, with their JSON types
      (so integer levels stay integers), and those with no rows in the
      fitted data (``"empty_levels"``, see :func:`record_empty_levels`);
    - ``transform_state``: the fitted statistics of the data-dependent
      transforms (``scale``, ``center``, ``poly``, ``bs``, ``cs``, ...);
    - ``data_variables``: the DataFrame columns the formula reads.

    The formula re-applies the contrasts and any literal ``levels=``
    itself. When the formula uses only bare categorical columns with
    string levels, none of them empty, and no transform state, the
    ``factor_levels`` / ``numeric_features`` pair the v0.17 - v0.20
    readers expect is written too, so those releases restore it
    identically; any other formula
    leaves the pair out, so an older release fails to rebuild it rather
    than rebuilding a different encoding.

    The metadata is rebuilt (:func:`rebuild_model_spec`) before it is
    returned, so a formula that could not be restored -- a term whose state
    is not JSON-representable, or one that reads a name from outside the
    DataFrame and ``formulaic``'s transforms -- raises
    ``ValueError`` here, at save time, rather than on load.
    """
    data_variables = sorted(
        str(v) for v in model_spec.variables if v.source == "data"
    )

    encoder_state = {}
    factor_levels: dict[str, list] | None = {}
    for factor, (kind, state) in model_spec.encoder_state.items():
        factor = str(factor)
        # ``contrasts`` is kept for introspection only; the formula
        # re-evaluates the contrasts from its own text.
        state = {k: v for k, v in state.items() if k != "contrasts"}
        encoder_state[factor] = {
            "kind": kind.value,
            "state": _state_to_json(state, factor),
        }
        if "categories" in state and factor_levels is not None:
            levels = encoder_state[factor]["state"]["categories"]
            # A v0.20 reader would not know a level with no fitted rows
            # (#377) and would predict for it, so it gets no pair.
            if (
                factor in data_variables
                and EMPTY_LEVELS_KEY not in state
                and all(isinstance(lv, str) for lv in levels)
            ):
                factor_levels[factor] = levels
            else:
                factor_levels = None

    transform_state = {
        str(expr): _state_to_json(state, str(expr))
        for expr, state in model_spec.transform_state.items()
    }

    meta: dict[str, Any] = {
        "data_variables": data_variables,
        "encoder_state": encoder_state,
        "transform_state": transform_state,
    }
    # Rebuild it now, so a formula that cannot be restored fails here, at
    # save time, rather than when the file is loaded.
    formula = formula_to_string(model_spec.formula)
    try:
        rebuilt = rebuild_model_spec(formula, meta)
    except Exception as err:
        raise NotAvailable(
            f"Serialising the formula '{formula}' is not supported: its "
            f"design-matrix transformer cannot be rebuilt ({err}). "
            + _INSTEAD_OF_FORMULA
        ) from err
    if list(rebuilt.column_names) != list(model_spec.column_names):
        raise NotAvailable(
            f"Serialising the formula '{formula}' is not supported: it "
            "rebuilds the columns {} instead of {}. ".format(
                list(rebuilt.column_names), list(model_spec.column_names)
            )
            + _INSTEAD_OF_FORMULA
        )
    if factor_levels is not None and not transform_state:
        meta["factor_levels"] = factor_levels
        meta["numeric_features"] = sorted(
            set(data_variables) - set(factor_levels)
        )
    return meta


def rebuild_model_spec(
    formula: str, meta: dict, feature_names: list[str] | None = None
) -> Any:
    """
    Reconstruct a ``formulaic`` model spec from a formula and stored metadata.

    The stored encoder and transform states (see :func:`model_spec_to_meta`)
    are attached to a fresh spec of the same formula, which is materialised
    once against a one-row template of missing values -- each categorical
    column typed to its stored levels -- so ``formulaic`` also derives the
    column structure (with the implicit intercept, matching fit time --
    #252). The states fix the levels, their order and every fitted
    transform statistic, so the returned spec expands raw covariates
    exactly as the original did. Metadata written by v0.17 - v0.20
    (``factor_levels`` / ``numeric_features`` only) is read too.

    With ``feature_names`` given, the rebuilt columns are checked against
    it, and a ``ValueError`` raised if they differ.
    """
    return _rebuild_model_spec(formula, meta, feature_names)[0]


def _rebuild_model_spec(
    formula: str, meta: dict, feature_names: list[str] | None
) -> tuple[Any, str]:
    """:func:`rebuild_model_spec`, also returning the formula text used
    (which differs only for a repaired v0.17 - v0.20 Cox formula)."""
    formula = str(formula)
    if "encoder_state" in meta:
        encoder_state = {
            expr: (
                Factor.Kind(entry["kind"]),
                _state_from_json(entry.get("state", {})),
            )
            for expr, entry in meta["encoder_state"].items()
        }
        transform_state = {
            expr: _state_from_json(state)
            for expr, state in meta.get("transform_state", {}).items()
        }
        data_variables = list(meta.get("data_variables", []))
    else:
        # The v0.17 - v0.20 layout: bare categorical columns (levels stored
        # as strings) and numeric columns only.
        factor_levels = meta.get("factor_levels", {})
        encoder_state = {
            col: (Factor.Kind.CATEGORICAL, {"categories": list(levels)})
            for col, levels in factor_levels.items()
        }
        transform_state = {}
        data_variables = sorted(
            set(factor_levels) | set(meta.get("numeric_features", []))
        )

    def rebuild(text: str) -> Any:
        return _materialise_spec(
            text, encoder_state, transform_state, data_variables
        )

    spec = rebuild(formula)
    if feature_names is None or _spec_columns(spec) == list(feature_names):
        return spec, formula
    if "encoder_state" not in meta and not formula.startswith("0 +"):
        # v0.17 - v0.20 Cox and competing-risks models stored ``str`` of
        # their parsed formula, which drops a "0 +" (see
        # ``formula_to_string``); the stored names tell the two apart.
        repaired = "0 + " + formula
        spec = rebuild(repaired)
        if _spec_columns(spec) == list(feature_names):
            return spec, repaired
    raise ValueError(
        "The stored formula {!r} rebuilds the design-matrix columns {} but "
        "the model was fit with {}; the serialised model is inconsistent."
        "".format(formula, _spec_columns(spec), list(feature_names))
    )


def _spec_columns(spec: Any) -> list[str]:
    return [c for c in spec.column_names if c != "Intercept"]


def _materialise_spec(
    formula: str,
    encoder_state: dict,
    transform_state: dict,
    data_variables: list[str],
) -> Any:
    """A spec of ``formula`` with the given states, materialised once so it
    also carries the column structure.

    The template has one row, all missing: ``formulaic`` evaluates every
    factor on it (so each gets its kind, and the structure follows) and
    then drops the row. Missing values keep bounded transforms (``bs``,
    ``log``, ...) from rejecting a placeholder, and no transform refits
    its state from them, as the stored state is used. A bare categorical
    column is typed with its levels so it is read as categorical.
    """
    template: dict[str, Any] = {v: [np.nan] for v in data_variables}
    for expr, (kind, state) in encoder_state.items():
        if expr in template and kind is Factor.Kind.CATEGORICAL:
            template[expr] = pd.Categorical(
                [np.nan], categories=list(state.get("categories", []))
            )
    spec = ModelSpec(
        formula=Formula(formula),
        encoder_state=encoder_state,
        transform_state=transform_state,
    )
    frame = pd.DataFrame(template)
    # (read now, as formulaic writes to the state it is given)
    numerical = {
        expr
        for expr, (kind, _state) in encoder_state.items()
        if kind is Factor.Kind.NUMERICAL
    }
    states = copy.deepcopy(encoder_state)
    with ignoring_warnings(), np.errstate(all="ignore"):
        rebuilt = read_formula(spec, frame).model_spec
        text = _text_recoded(rebuilt, numerical, frame)
        if text:
            frame = frame.astype(dict.fromkeys(text, "string"))
            spec = spec.update(encoder_state=states)
            rebuilt = read_formula(spec, frame).model_spec
    return rebuilt


def _text_recoded(
    model_spec: Any, numerical: set[str], template: pd.DataFrame
) -> list[str]:
    """The columns of a ``template`` of missing numbers that hold text in
    the fitted terms: those of a term that gave numbers in the fit
    (``numerical``) and has no column here, as text put among numbers is
    coded as categories (``dose.case_when([(dose == "4", "3")])``)."""
    return _columns_named(
        [
            str(factor.expr)
            for term, _, names in model_spec.structure
            if not names
            for factor in term.factors
            if factor.eval_method is Factor.EvalMethod.PYTHON
            and str(factor.expr) in numerical
        ],
        template,
    )


def regression_times(
    df: pd.DataFrame,
    x_col: str | None,
    xl_col: str | None,
    xr_col: str | None,
) -> npt.NDArray:
    """The ``x`` of a regression fit from the columns of ``df``: the times
    ``x_col``, or the interval ends ``xl_col`` and ``xr_col`` as the two
    columns of an ``(N, 2)`` ``x`` (#571)."""
    intervals = xl_col is not None or xr_col is not None
    if (x_col is not None) == intervals or (
        intervals and (xl_col is None or xr_col is None)
    ):
        raise ValueError(
            "Give the times exactly once: as `x_col`, or as the interval "
            "ends `xl_col` and `xr_col` together"
        )
    if x_col is not None:
        return frame_column(df, x_col, "x_col", time=True)
    return np.column_stack(
        [
            frame_column(df, xl_col, "xl_col", time=True),
            frame_column(df, xr_col, "xr_col", time=True),
        ]
    ).astype(float)


class DataFrameRegressionMixin:
    """
    Mixin adding a ``fit_from_df`` method to a parametric regression fitter.

    The fitter must expose a ``fit(x, Z, c=None, n=None, t=None, init=None,
    fixed=None)`` method returning a ``ParametricRegressionModel``.
    """

    # Provided by the host fitter class this mixin is combined with.
    fit: Callable[..., ParametricRegressionModel]

    @penalty_from_df
    @takes_unit
    def fit_from_df(
        self,
        df: pd.DataFrame,
        x_col: str | None = None,
        Z_cols: str | list[str] | None = None,
        c_col: str | None = None,
        n_col: str | None = None,
        tl_col: str | None = None,
        tr_col: str | None = None,
        xl_col: str | None = None,
        xr_col: str | None = None,
        formula: str | None = None,
        init: npt.ArrayLike | None = None,
        fixed: dict[str, float] | None = None,
        center: bool = False,
        w_col: str | None = None,
    ) -> ParametricRegressionModel:
        """
        Fit the regression model using a pandas DataFrame as the input.

        The names of the covariates are retained on the fitted model so that a
        DataFrame can later be passed to the prediction methods (``sf``,
        ``ff``, ``df``, ``hf``, ``Hf``, ``random``) and the correct columns
        will be selected automatically.

        Parameters
        ----------
        df : pandas.DataFrame
            The dataframe containing the data.
        x_col : str, optional
            The column name of the observed times. Required unless
            ``xl_col`` and ``xr_col`` are given.
        Z_cols : str or list of str, optional
            The column name(s) of the covariates. Mutually exclusive with
            ``formula``.
        c_col : str, optional
            The column name of the censoring indicator.
        n_col : str, optional
            The column name of the number of observations at each time.
        tl_col : str, optional
            The column name of the left truncation values.
        tr_col : str, optional
            The column name of the right truncation values.
        xl_col, xr_col : str, optional
            The column names of the left and right ends of each
            observation's interval, in place of ``x_col``: the two columns
            of the ``(N, 2)`` ``x`` that :meth:`fit` takes for interval
            censored data, with ``c_col`` giving the censoring of each row
            as for :meth:`fit` (#571). Given with ``x_col``, each row is
            an exact time in ``x_col`` or a range in these, the other
            blank; a row giving both is left out, with a warning.
        formula : str, optional
            A ``formulaic`` formula describing the covariates, e.g.
            ``"age + sex"``. Mutually exclusive with ``Z_cols``.
        init : array_like, optional
            The initial values for the parameters.
        fixed : dict, optional
            A dictionary of parameters to fix to a specific value.
        center : bool, optional
            Report the baseline at the covariate means (stored as
            ``model.center``) instead of at ``Z = 0``; see ``fit``. Not
            available for an accelerated life model.
        w_col : str, optional
            The column name of the sampling, propensity or censoring
            weights, passed to ``fit`` as ``w``.

        Returns
        -------
        ParametricRegressionModel
            The fitted model, with ``feature_names`` (and ``formula``) set.

        Examples
        --------
        >>> import numpy as np
        >>> import pandas as pd
        >>> from surpyval import Weibull, WeibullPH
        >>> np.random.seed(1)
        >>> age = np.random.uniform(20, 60, 100)
        >>> weight = np.random.uniform(50, 100, 100)
        >>> time = Weibull.random(100, 10, 2) * np.exp(-0.02 * (age - 40))
        >>> df = pd.DataFrame({
        ...     "time": time,
        ...     "age": age,
        ...     "weight": weight,
        ...     "censored": np.zeros(100, dtype=int),
        ... })
        >>> model = WeibullPH.fit_from_df(
        ...     df, x_col="time", Z_cols=["age", "weight"], c_col="censored"
        ... )
        >>> model.feature_names
        ['age', 'weight']
        >>> model.sf([10, 20], df[["age", "weight"]].head(2)).round(4)
        array([0.4757, 0.0024])
        """
        from surpyval.utils.dataframe import as_pandas as _as_pandas

        df = _as_pandas(df)
        df, x_col, xl_col, xr_col = exact_or_range_frame(
            df, x_col, xl_col, xr_col, c_col
        )
        x = regression_times(df, x_col, xl_col, xr_col)
        check_columns(df, c_col=c_col, n_col=n_col, tl_col=tl_col)
        check_columns(df, tr_col=tr_col)
        Z, feature_names, model_spec = design_matrix_from_df(
            df, Z_cols, formula
        )

        c = None if c_col is None else df[c_col].values
        n = None if n_col is None else df[n_col].values

        if (tl_col is None) and (tr_col is None):
            t = None
        else:
            n_rows = len(df)
            for name, col in (("tl", tl_col), ("tr", tr_col)):
                if col is not None:
                    refuse_time_values(df[col], name)  # (#480)
            tl = (
                np.full(n_rows, -np.inf)
                if tl_col is None
                else df[tl_col].values.astype(float)
            )
            tr = (
                np.full(n_rows, np.inf)
                if tr_col is None
                else df[tr_col].values.astype(float)
            )
            t = np.column_stack([tl, tr])

        # Passed only when asked for: the accelerated life fitter, which
        # shares this method, has no ``center`` (#463).
        extra: dict = {}
        if center:
            if "center" not in inspect.signature(self.fit).parameters:
                raise ValueError(
                    "center=True is not available for this model: its "
                    "covariates enter through a life model of the stress, "
                    "not a linear predictor with an origin to move."
                )
            extra["center"] = True
        if w_col is not None:
            check_columns(df, w_col=w_col)
            extra["w"] = df[w_col].values
        extra.update(how_asked())
        with covariate_columns(feature_names, Z, model_spec):
            model = self.fit(
                x, Z, c=c, n=n, t=t, init=init, fixed=fixed, **extra
            )

        model.feature_names = feature_names
        model.formula = formula
        model._model_spec = model_spec

        return model
