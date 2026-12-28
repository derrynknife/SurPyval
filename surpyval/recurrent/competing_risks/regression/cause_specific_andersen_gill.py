"""
Recurrent events of several types with a baseline left unspecified: an
Andersen-Gill model for each type.

Each event type (mark ``e``) has its own baseline intensity, left
unspecified as in a Cox model, and its own covariate coefficients,

.. math::
    \\lambda_k(t \\mid Z) = \\lambda_{0k}(t)\\, e^{\\beta_k' Z(t)}.

Each type is fitted by :data:`~surpyval.recurrent.AndersenGill` to its
own events, an item at risk of that type over its whole observation
window: another type's event is, for this type, a time at which nothing
happened (Cook and Lawless 2007, ch. 6). The partial likelihood of the
types factorises, so the fits are the type-by-type Andersen-Gill fits and
nothing here has a likelihood of its own. It is the semi-parametric
counterpart of :class:`CauseSpecificProportionalIntensity`.

What the types share is the items: an item's events of one type may be
correlated with each other and with its events of another type. Each
type's coefficients have the robust (sandwich) covariance with each item
a cluster, as ``AndersenGill`` gives them, and :meth:`covariance` the
joint one over every type's coefficients, the items' influences on all of
them; the bounds on the total over the types add each item's influences
on the types' curves before squaring them, so they hold whatever the
dependence between the types within an item.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from surpyval.recurrent.competing_risks.parametric.cause_specific_nhpp import (
    event_labels,
)
from surpyval.recurrent.competing_risks.regression import (
    cause_specific_proportional_intensity as _cspi,
)
from surpyval.recurrent.regression.recurrent_cox import (
    ANDERSEN_GILL,
    RecurrentCoxModel,
    checked_rows,
    fit_layout,
    frame_names,
    numeric_column,
    rows_from_event_times,
)
from surpyval.serialisation import (
    SerialisableMixin,
    dict_numbers,
    require_model_tag,
    stamp_schema,
    to_native,
)
from surpyval.univariate.competing_risks.labels import (
    label_from_native,
    label_mask,
    ordered_labels,
)
from surpyval.univariate.information_criteria import SummedCriteriaMixin
from surpyval.univariate.regression._aliasing import (
    collect_aliased,
    covariate_columns,
    dataframe_covariates,
    warn_collected,
)
from surpyval.utils.covariance_state import says_its_state
from surpyval.utils.dataframe import (
    check_columns,
    frame_column,
    require_frame,
)
from surpyval.utils.deprecation import ambiguous_item_ids
from surpyval.utils.no_bayes import NO_FINITE_BASELINE, refuses_fit_bayes
from surpyval.utils.no_maximum import (
    combined_gap,
    combined_maximum,
    refused_in,
)
from surpyval.utils.recurrent_data import (
    accepts_recurrent_surpyval_data,
    notes_text,
    takes_terminal_column,
)
from surpyval.utils.shapes import (
    check_paired_rows,
    covariate_rows,
    keeps_query_shape,
)
from surpyval.utils.units import takes_unit
from surpyval.utils.validation import (
    check_alpha_ci,
    check_bound_method,
    check_option,
    refuse_unused_bootstrap_options,
    unknown_cause_error,
)
from surpyval.utils.wald_maximum import (
    stays_in_every_part,
    wald_is_nan,
    wald_needs_a_maximum,
)
from surpyval.utils.warnings import caller_stacklevel
from surpyval.utils.ways_out import names_its_missing_bounds

_NAME = "CauseSpecificAndersenGill"


def _marked_failures(c: Any, e: Any, nrow: int) -> tuple[npt.NDArray, list]:
    """Each row's mark (``None`` where it has none) and the event types,
    in order; a failure row without a mark warns and counts towards no
    type, as :class:`CauseSpecificProportionalIntensity` reads one."""
    marks = _cspi._marks(e, nrow)
    flags = np.zeros(nrow) if c is None else numeric_column(c, "c", nrow)
    failed = flags == 0
    unmarked = failed & np.array([m is None for m in marks], dtype=bool)
    if unmarked.any():
        warnings.warn(
            f"{int(unmarked.sum())} row(s) that end in an event (c = 0) "
            "have no event type (e is missing). They count towards no "
            "type, so the types' intensities are underestimated by those "
            "events; give their types if they are known.",
            stacklevel=caller_stacklevel(),
        )
    types = ordered_labels(marks[failed])
    if not types:
        raise ValueError(
            "The data have no events of any type (no c = 0 row with an "
            "event type in e), so there is nothing to fit."
        )
    return marks, types


def _flags_for(c: Any, marks: npt.NDArray, cause: Any) -> npt.NDArray:
    """The flags of one type's fit: 0 on its own events, 1 elsewhere (an
    event of another type is a time at which nothing happened)."""
    nrow = marks.shape[0]
    flags = np.zeros(nrow) if c is None else numeric_column(c, "c", nrow)
    if not np.isin(flags, (0, 1)).all():
        # AndersenGill's own refusal of other codes
        return flags
    return np.where((flags == 0) & label_mask(marks, cause), 0, 1)


def _bounds(
    H: npt.NDArray,
    se: npt.NDArray,
    alpha_ci: float,
    bound: str,
    bound_type: str,
) -> npt.NDArray:
    """``RecurrentCoxModel.cif_cb``'s bounds from a curve and its
    standard error."""
    from scipy.stats import norm

    z = norm.isf(alpha_ci / 2 if bound == "two-sided" else alpha_ci)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        if bound_type == "log":
            ratio = np.where(H > 0, se / H, 0.0)
            lo, hi = H * np.exp(-z * ratio), H * np.exp(z * ratio)
        else:
            lo, hi = np.maximum(H - z * se, 0.0), H + z * se
    if bound == "lower":
        return lo
    if bound == "upper":
        return hi
    return np.stack([lo, hi], axis=-1)


@refuses_fit_bayes(
    "CauseSpecificAndersenGill",
    NO_FINITE_BASELINE,
    "Use CauseSpecificNHPP.fit_bayes, each cause's intensity with a "
    "parametric form, or ProportionalIntensityNHPP.fit_bayes on one "
    "cause's events for its covariates' effects.",
)
@names_its_missing_bounds
class CauseSpecificAndersenGill(SummedCriteriaMixin, SerialisableMixin):
    """
    Recurrent events of several types (failure modes) with covariates and
    a baseline left unspecified: an Andersen-Gill model for each type,

    .. math::
        \\lambda_k(t \\mid Z) = \\lambda_{0k}(t)\\, e^{\\beta_k' Z(t)}.

    Each type is fitted by :data:`~surpyval.recurrent.AndersenGill` to its
    own events, every item at risk of it over its whole observation
    window (another type's event is, for this type, a time at which
    nothing happened). The fitted per-type models, each a
    :class:`~surpyval.recurrent.regression.recurrent_cox.RecurrentCoxModel`,
    are in ``models[event]``; the methods here take the type as ``event``
    after the covariates ``Z``, and ``total_`` in front sums over the
    types. It is the semi-parametric counterpart of
    :class:`CauseSpecificProportionalIntensity`, as ``AndersenGill`` is of
    ``ProportionalIntensityNHPP``.

    The standard errors are robust, each item a cluster, so they hold when
    an item's events, of one type or of several, are more alike than the
    covariates explain; read that way each type's ``cif`` is the mean
    number of its events (Lin, Wei, Yang and Ying 2000). Each type's fit
    is R's ``coxph(Surv(start, stop, event == k) ~ ... + cluster(id))``.

    Attributes
    ----------
    event_types : list
        The event types, in a fixed order.
    models : dict
        Each type's fitted ``RecurrentCoxModel``.
    feature_names : list of str or None
        The covariates' column names (a DataFrame ``Z``, or the
        ``_from_df`` forms), which name the coefficients; ``None`` for an
        array ``Z``, whose coefficients are ``coef_0``, ``coef_1``, ...
    tie_method : str
        How tied event times were handled.

    Examples
    --------
    Four pumps watched for 60 months, two of them (3 and 4) in harsh
    service. Each failure is of the seal (``"a"``) or the bearing
    (``"b"``); the ``c=1`` rows end each pump's record:

    >>> from surpyval.recurrent import CauseSpecificAndersenGill
    >>> x = [20, 45, 60, 30, 60, 8, 15, 31, 40, 60, 12, 25, 38, 60]
    >>> i = [1, 1, 1, 2, 2, 3, 3, 3, 3, 3, 4, 4, 4, 4]
    >>> c = [0, 0, 1, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 1]
    >>> e = ["a", "b", None, "a", None, "a", "a", "b", "a", None,
    ...      "a", "a", "b", None]
    >>> harsh = [0] * 5 + [1] * 9
    >>> model = CauseSpecificAndersenGill.fit(x, harsh, i=i, c=c, e=e)
    >>> model
    Cause-specific Andersen-Gill (Cox baseline per type) with causes: \
['a', 'b']

    Every pump is watched for as long, so each type's rate ratio is its
    ratio of counts, as for a constant baseline: seal failures 2 and 5
    (2.5), bearing failures 1 and 2 (2):

    >>> model.coefficients()["exp(coef)"].round(2)
    event  covariate
    a      coef_0       2.5
    b      coef_0       2.0
    Name: exp(coef), dtype: float64

    The expected number of failures of a pump in harsh service by month
    60, of each type and in total:

    >>> model.cif(60, [1], "a").round(2), model.cif(60, [1], "b").round(2)
    (np.float64(2.5), np.float64(1.0))
    >>> model.total_cif(60, [1]).round(2)
    np.float64(3.5)

    The likelihood is the types' own, summed (they are separate
    factors), and the information criteria count the parameters of
    every type and the events of any type:

    >>> from surpyval.recurrent import CauseSpecificAndersenGill
    >>> x = [20, 45, 60, 30, 60, 8, 15, 31, 40, 60, 12, 25, 38, 60]
    >>> i = [1, 1, 1, 2, 2, 3, 3, 3, 3, 3, 4, 4, 4, 4]
    >>> c = [0, 0, 1, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 1]
    >>> e = ["a", "b", None, "a", None, "a", "a", "b", "a", None,
    ...      "a", "a", "b", None]
    >>> harsh = [0] * 5 + [1] * 9
    >>> model = CauseSpecificAndersenGill.fit(x, harsh, i=i, c=c, e=e)
    >>> each = [model.models[k].neg_ll() for k in model.event_types]
    >>> bool(abs(model.neg_ll() - sum(each)) < 1e-12)
    True
    >>> bool(abs(model.aic() - (2 * 2 + 2 * model.neg_ll())) < 1e-12)
    True
    """

    _optimises = "partial likelihood"

    # What the fit made of the data it was given (from a SurpyvalData:
    # how the terminal flags a were read), shown by the repr; empty
    # for a fit from arrays.
    notes: tuple = ()

    event_types: list
    models: dict
    # Each type's item labels, in the order of its Cox fit's cluster
    # codes (not saved: a restored model refuses the bounds that need
    # them).
    _items: dict
    # The joint robust covariance of every type's coefficients (types in
    # order, each type's coefficients in order).
    _joint: npt.NDArray

    # -- fitting -----------------------------------------------------------

    @classmethod
    def _fit_rows(
        cls,
        rows_of: Any,
        event_types: list,
        names: list[str] | None,
        tie_method: str,
        tol: float,
        center: bool,
    ) -> CauseSpecificAndersenGill:
        """Fit each type to ``rows_of(cause)``, its start-stop rows."""
        models, items = {}, {}
        # One aliasing warning for the fits of every type (principle 22)
        with collect_aliased() as aliased:
            for cause in event_types:
                rows = rows_of(cause)
                if not (rows["c"] == 0).any():
                    # (a type's events all dropped by the row checks)
                    raise ValueError(
                        f"Event type {cause!r} has no events left to fit."
                    )
                with refused_in(f"event type {cause!r}"):
                    models[cause] = fit_layout(
                        ANDERSEN_GILL,
                        rows,
                        None,
                        tie_method,
                        tol,
                        center,
                        names,
                    )
                items[cause] = pd.factorize(rows["i"], sort=False)[1]
        warn_collected(aliased, "in the fit of each event type")
        out = cls()
        out.event_types = list(event_types)
        out.models = models
        out._items = items
        out._joint = out._joint_covariance()
        return out

    @classmethod
    @ambiguous_item_ids("a regression's fit(x, Z, c, n)")
    @dataframe_covariates
    @takes_unit
    @accepts_recurrent_surpyval_data
    def fit(
        cls,
        x: npt.ArrayLike,
        Z: npt.ArrayLike,
        i: npt.ArrayLike | None = None,
        c: npt.ArrayLike | None = None,
        n: npt.ArrayLike | None = None,
        e: npt.ArrayLike | None = None,
        tie_method: str = "efron",
        tol: float = 1e-10,
        center: bool = False,
    ) -> CauseSpecificAndersenGill:
        """
        Fit the model to an event log with each event's type.

        The arguments are those of :meth:`AndersenGill.fit
        <surpyval.recurrent.regression.recurrent_cox.AndersenGill.fit>`,
        with the type ``e`` of each row as
        :meth:`CauseSpecificProportionalIntensity.fit` takes it. Each type
        is fitted by ``AndersenGill.fit`` to the same rows with the rows
        of another type's events read as ``c = 1``.

        Parameters
        ----------
        x : array_like
            Each item's event times and, flagged ``c = 1``, the end of its
            observation. An item is observed from 0 (for a later entry, or
            a break in observation, use :meth:`fit_tvc`). Or a
            ``SurpyvalData`` with each row's unit ``i`` and type ``e``,
            which holds the data: ``fit(data)``, with the other data
            arguments left out.
        Z : array_like
            The covariates, one row per row of ``x``: those in force over
            the interval that ends at the row's time (they may change from
            one row of an item to the next), or a DataFrame, whose column
            names then name the coefficients. A missing value is refused.
        i : array_like, optional
            The item each row belongs to. Default: one item.
        c : array_like, optional
            0 for an event, 1 for the end of an item's observation.
            Default: every row an event.
        n : array_like, optional
            Must be 1 on every row; a row is one event of one item.
        e : array_like
            The event type of each row; ``None`` / ``NaN`` on the
            end-of-observation rows. A mark may be any hashable label.
            Required. An event row without a type warns and counts
            towards no type.
        tie_method : str, optional
            How tied event times are handled within each type, as
            ``CoxPH.fit``: ``"efron"`` (default), ``"breslow"``,
            ``"exact"`` or ``"kalbfleisch-prentice"``.
        tol : float, optional
            The convergence tolerance of each type's Newton-Raphson
            search, as ``CoxPH.fit``.
        center : bool, optional
            ``False`` (default) reports each baseline at ``Z = 0``;
            ``True`` at the covariate means, as ``CoxPH.fit``.

        Returns
        -------
        CauseSpecificAndersenGill

        Examples
        --------
        Type ``"a"``'s fit is the Andersen-Gill fit of its events alone,
        each pump still watched to month 60:

        >>> from surpyval.recurrent import (
        ...     AndersenGill, CauseSpecificAndersenGill,
        ... )
        >>> x = [20, 45, 60, 30, 60, 8, 15, 31, 40, 60, 12, 25, 38, 60]
        >>> i = [1, 1, 1, 2, 2, 3, 3, 3, 3, 3, 4, 4, 4, 4]
        >>> c = [0, 0, 1, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 1]
        >>> e = ["a", "b", None, "a", None, "a", "a", "b", "a", None,
        ...      "a", "a", "b", None]
        >>> harsh = [0] * 5 + [1] * 9
        >>> model = CauseSpecificAndersenGill.fit(x, harsh, i=i, c=c, e=e)
        >>> alone = AndersenGill.fit(
        ...     [20, 60, 30, 60, 8, 15, 40, 60, 12, 25, 60],
        ...     [0] * 4 + [1] * 7,
        ...     i=[1, 1, 2, 2, 3, 3, 3, 3, 4, 4, 4],
        ...     c=[0, 1, 0, 1, 0, 0, 0, 1, 0, 0, 1],
        ... )
        >>> model.models["a"].params.round(4), alone.params.round(4)
        (array([0.9163]), array([0.9163]))
        """
        nrow = numeric_column(x, "x").shape[0]
        marks, types = _marked_failures(c, e, nrow)

        def rows_of(cause: Any) -> dict:
            return rows_from_event_times(
                x, Z, i, _flags_for(c, marks, cause), n
            )

        return cls._fit_rows(
            rows_of, types, frame_names(Z), tie_method, tol, center
        )

    @classmethod
    @dataframe_covariates
    @takes_unit
    def fit_tvc(
        cls,
        i: npt.ArrayLike,
        xl: npt.ArrayLike,
        xr: npt.ArrayLike,
        c: npt.ArrayLike,
        Z: npt.ArrayLike,
        n: npt.ArrayLike | None = None,
        e: npt.ArrayLike | None = None,
        tie_method: str = "efron",
        tol: float = 1e-10,
        center: bool = False,
    ) -> CauseSpecificAndersenGill:
        """
        Fit the model to start-stop rows: each row an interval ``(xl,
        xr]`` of item ``i``'s history with the covariates ``Z`` in force
        over it, ending in an event of type ``e`` (``c = 0``) or not
        (``c = 1``), as :meth:`AndersenGill.fit_tvc
        <surpyval.recurrent.regression.recurrent_cox.AndersenGill.fit_tvc>`
        takes them. Each type is fitted to the same rows with the rows
        that end in another type's event read as ending in none: for that
        type they are a change of row and nothing more. An item is not at
        risk before its first row (a delayed entry) or in a gap between
        rows.

        Parameters
        ----------
        i, xl, xr, c, Z : array_like
            One value (one row of ``Z``) per interval.
        n : array_like, optional
            Accepted for a uniform interface (the arguments of
            :meth:`CauseSpecificProportionalIntensity.fit_tvc`); every row
            stands for one, so anything but 1 is refused.
        e : array_like
            The type of the event ending each ``c = 0`` row; ``None`` /
            ``NaN`` on the other rows. Required.
        tie_method, tol, center
            As for :meth:`fit`.

        Returns
        -------
        CauseSpecificAndersenGill

        Examples
        --------
        Two pumps watched for 20 months, one at high load from month 10
        and the other up to it:

        >>> from surpyval.recurrent import CauseSpecificAndersenGill
        >>> i = [1, 1, 1, 1, 1, 2, 2, 2, 2, 2]
        >>> xl = [0, 6, 10, 13, 17, 0, 3, 7, 10, 16]
        >>> xr = [6, 10, 13, 17, 20, 3, 7, 10, 16, 20]
        >>> c = [0, 1, 0, 0, 1, 0, 0, 1, 0, 1]
        >>> e = ["motor", None, "seal", "seal", None, "seal", "motor", None,
        ...      "seal", None]
        >>> high_load = [0, 0, 1, 1, 1, 1, 1, 1, 0, 0]
        >>> model = CauseSpecificAndersenGill.fit_tvc(
        ...     i, xl, xr, c, high_load, e=e
        ... )
        >>> model.event_types
        ['motor', 'seal']
        >>> model.models["seal"].params.round(4)
        array([1.0986])
        """
        nrow = numeric_column(xr, "xr").shape[0]
        if n is not None and not np.all(numeric_column(n, "n", nrow) == 1):
            raise ValueError(
                "`n` must be 1 on every row: each row is one interval of "
                "one item, ending in at most one event. Give each event a "
                "row of its own, and each item its own label in `i`."
            )
        marks, types = _marked_failures(c, e, nrow)

        def rows_of(cause: Any) -> dict:
            return checked_rows(i, xl, xr, _flags_for(c, marks, cause), Z)

        return cls._fit_rows(
            rows_of, types, frame_names(Z), tie_method, tol, center
        )

    @classmethod
    def _frame(
        cls,
        fit: Any,
        df: Any,
        columns: dict[str, str | None],
        Z_cols: str | list[str],
        fit_options: dict[str, Any],
    ) -> CauseSpecificAndersenGill:
        from surpyval.utils.covariates import numeric_columns
        from surpyval.utils.dataframe import as_pandas as _as_pandas

        df = require_frame(_as_pandas(df))
        for name in (*columns, "Z"):
            if name in fit_options:
                suffix = "_cols" if name == "Z" else "_col"
                raise TypeError(
                    f"{fit.__name__}_from_df() got an unexpected keyword "
                    f"argument '{name}'; name the column with "
                    f"'{name}{suffix}'"
                )
        arrays: dict[str, Any] = {}
        for arg, column in columns.items():
            if column is None:
                continue
            if arg == "e":
                check_columns(df, e_col=column)
                arrays[arg] = df[column].to_numpy(dtype=object)
                continue
            arrays[arg] = frame_column(
                df, column, f"{arg}_col", time=arg in ("x", "xl", "xr")
            )
        names = [Z_cols] if isinstance(Z_cols, str) else list(Z_cols)
        check_columns(df, Z_cols=names)
        arrays["Z"] = numeric_columns(df, names)
        with covariate_columns(names):
            model = fit(**arrays, **fit_options)
        model.feature_names = [str(name) for name in names]
        return model

    @classmethod
    @ambiguous_item_ids(
        "a competing-risks regression's fit_from_df(df, x_col, Z_cols, "
        "e_col, c_col)",
        column=True,
    )
    @takes_unit
    @takes_terminal_column
    def fit_from_df(
        cls,
        df: Any,
        x_col: str,
        Z_cols: str | list[str],
        e_col: str,
        i_col: str | None = None,
        c_col: str | None = None,
        n_col: str | None = None,
        **fit_options: Any,
    ) -> CauseSpecificAndersenGill:
        """
        :meth:`fit` from the columns of a DataFrame: the column names in
        place of the arrays (``Z_cols`` a column name or a list of them,
        which then name the coefficients), every other option
        (``tie_method``, ``tol``, ``center``, ``unit``) passed on.

        Examples
        --------
        >>> import pandas as pd
        >>> from surpyval.recurrent import CauseSpecificAndersenGill
        >>> log = pd.DataFrame({
        ...     "month": [20, 45, 60, 30, 60, 8, 15, 31, 40, 60, 12, 25,
        ...               38, 60],
        ...     "pump": [1, 1, 1, 2, 2, 3, 3, 3, 3, 3, 4, 4, 4, 4],
        ...     "c": [0, 0, 1, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 1],
        ...     "mode": ["a", "b", None, "a", None, "a", "a", "b", "a",
        ...              None, "a", "a", "b", None],
        ...     "harsh": [0] * 5 + [1] * 9,
        ... })
        >>> model = CauseSpecificAndersenGill.fit_from_df(
        ...     log, x_col="month", Z_cols="harsh", e_col="mode",
        ...     i_col="pump", c_col="c",
        ... )
        >>> model.coefficients()["coef"].round(4)
        event  covariate
        a      harsh        0.9163
        b      harsh        0.6931
        Name: coef, dtype: float64
        """
        columns: dict[str, str | None] = {
            "x": x_col,
            "e": e_col,
            "i": i_col,
            "c": c_col,
            "n": n_col,
        }
        return cls._frame(cls.fit, df, columns, Z_cols, fit_options)

    @classmethod
    @takes_unit
    def fit_tvc_from_df(
        cls,
        df: Any,
        i_col: str,
        xl_col: str,
        xr_col: str,
        c_col: str,
        Z_cols: str | list[str],
        e_col: str,
        n_col: str | None = None,
        **fit_options: Any,
    ) -> CauseSpecificAndersenGill:
        """
        :meth:`fit_tvc` from the columns of a DataFrame: the column names
        in place of the arrays, every other option passed on.

        Examples
        --------
        >>> import pandas as pd
        >>> from surpyval.recurrent import CauseSpecificAndersenGill
        >>> df = pd.DataFrame({
        ...     "pump": [1, 1, 1, 1, 1, 2, 2, 2, 2, 2],
        ...     "start": [0, 6, 10, 13, 17, 0, 3, 7, 10, 16],
        ...     "stop": [6, 10, 13, 17, 20, 3, 7, 10, 16, 20],
        ...     "c": [0, 1, 0, 0, 1, 0, 0, 1, 0, 1],
        ...     "mode": ["motor", None, "seal", "seal", None, "seal",
        ...              "motor", None, "seal", None],
        ...     "high_load": [0, 0, 1, 1, 1, 1, 1, 1, 0, 0],
        ... })
        >>> model = CauseSpecificAndersenGill.fit_tvc_from_df(
        ...     df, "pump", "start", "stop", "c", "high_load", "mode"
        ... )
        >>> model.models["seal"].parameter_names
        ['high_load']
        """
        columns: dict[str, str | None] = {
            "i": i_col,
            "xl": xl_col,
            "xr": xr_col,
            "c": c_col,
            "e": e_col,
            "n": n_col,
        }
        return cls._frame(cls.fit_tvc, df, columns, Z_cols, fit_options)

    # -- the fit as a whole ------------------------------------------------

    @property
    def feature_names(self) -> list[str] | None:
        """The covariates' names, as the types' models have them."""
        return self.models[self.event_types[0]].feature_names

    @feature_names.setter
    def feature_names(self, names: list[str] | None) -> None:
        for cause in self.event_types:
            self.models[cause].feature_names = names

    @property
    def tie_method(self) -> str:
        """How tied event times were handled (the same for every type)."""
        return self.models[self.event_types[0]].tie_method

    @property
    def n_items(self) -> int:
        """The number of items."""
        return max(self.models[k].n_items for k in self.event_types)

    @property
    def maximum(self) -> str:
        """What the types' fits reached: the worst of the per-type
        models' ``maximum`` (principles 12 and 13).

        Examples
        --------
        >>> from surpyval.recurrent import CauseSpecificAndersenGill
        >>> CauseSpecificAndersenGill.fit(
        ...     [5, 9, 12, 3, 6, 8, 12], [0, 0, 0, 1, 1, 1, 1],
        ...     i=[1, 1, 1, 2, 2, 2, 2], c=[0, 0, 1, 0, 0, 0, 1],
        ...     e=["a", "b", None, "a", "a", "b", None],
        ... ).maximum
        'verified'
        """
        return combined_maximum(
            self.models[k].maximum for k in self.event_types
        )

    @property
    def maximum_gap(self) -> "float | None":
        """The most the log-likelihood can be below its maximum, where
        that is proven of every type's fit (:attr:`maximum`
        ``"verified"``); otherwise ``None``."""
        return combined_gap(self.models[k] for k in self.event_types)

    @property
    def aliased(self) -> npt.NDArray:
        """The columns of ``Z`` whose coefficients the data cannot
        determine in some event type's fit (``nan`` in that type's
        ``params``); one warning names them."""
        found = sorted(
            {int(j) for k in self.event_types for j in self.models[k].aliased}
        )
        return np.array(found, dtype=int)

    def _parts(self) -> list:
        return [self.models[k] for k in self.event_types]

    def _ic_terms(self) -> tuple[float, float]:
        # The coefficients estimated over every type, and the number of
        # events of any type.
        k_total, n_total = 0.0, 0.0
        for cause in self.event_types:
            model = self.models[cause]
            k_total += (model.aic() - 2 * model.neg_ll()) / 2
            n_total += model.n_events
        return k_total, n_total

    def __repr__(self) -> str:
        return (
            "Cause-specific Andersen-Gill (Cox baseline per type) with "
            f"causes: {self.event_types}" + notes_text(self)
        )

    # -- uncertainty -------------------------------------------------------

    def _check_cause(self, cause: Any) -> None:
        if cause not in self.models:
            raise unknown_cause_error(cause, self.event_types)

    def _has_data(self) -> bool:
        return getattr(self, "_items", None) is not None and all(
            hasattr(self.models[k].cox, "_fit_data") for k in self.event_types
        )

    def _refuse_without_data(self, what: str) -> None:
        if not self._has_data():
            raise ValueError(
                f"{what} need each item's rows, which a model restored "
                "with from_dict / from_json does not carry. Refit on the "
                f"data with {_NAME}.fit (or fit_tvc)."
            )

    def _joint_covariance(self) -> npt.NDArray:
        """Every type's coefficients' robust covariance together: the sum
        over the items of the outer product of each item's influence (its
        dfbeta) on all of them."""
        labels = pd.unique(
            np.concatenate(
                [
                    np.asarray(self._items[k], dtype=object)
                    for k in self.event_types
                ]
            )
        )
        position = {label: j for j, label in enumerate(labels)}
        blocks, lost = [], []
        for cause in self.event_types:
            model = self.models[cause]
            size = model.params.size
            try:
                dfbeta = np.asarray(
                    model.cox.compute_residuals("dfbeta"), dtype=float
                ).reshape(-1, size)
            except (ValueError, np.linalg.LinAlgError):
                dfbeta = np.full((model._cluster.size, size), np.nan)
            D = np.zeros((labels.size, size))
            where = np.array(
                [position[v] for v in self._items[cause][model._cluster]],
                dtype=int,
            )
            np.add.at(D, where, np.nan_to_num(dfbeta))
            blocks.append(D)
            lost.append(np.isnan(np.diag(model.covariance())))
        D = np.hstack(blocks)
        out = D.T @ D
        missing = np.concatenate(lost)
        out[missing, :] = np.nan
        out[:, missing] = np.nan
        return out

    @says_its_state
    def covariance(self) -> npt.NDArray:
        """
        The robust covariance of every type's coefficients together, each
        item a cluster: the types in ``event_types`` order and each type's
        coefficients in order. Its diagonal blocks are the types' own
        robust covariances (``models[event].covariance()``); the others
        are the covariances between the types' estimates, which the
        items' shared histories make other than 0. It is R's
        ``coxph(... + strata(type) + cluster(id))$var`` on the types' rows
        stacked, each type with coefficients of its own. An aliased
        coefficient's row and column are ``nan``.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval.recurrent import CauseSpecificAndersenGill
        >>> x = [20, 45, 60, 30, 60, 8, 15, 31, 40, 60, 12, 25, 38, 60]
        >>> i = [1, 1, 1, 2, 2, 3, 3, 3, 3, 3, 4, 4, 4, 4]
        >>> c = [0, 0, 1, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 1]
        >>> e = ["a", "b", None, "a", None, "a", "a", "b", "a", None,
        ...      "a", "a", "b", None]
        >>> harsh = [0] * 5 + [1] * 9
        >>> model = CauseSpecificAndersenGill.fit(x, harsh, i=i, c=c, e=e)
        >>> cov = model.covariance()
        >>> cov.shape
        (2, 2)
        >>> bool(np.isclose(cov[0, 0], model.models["a"].covariance()[0, 0]))
        True
        """
        return np.array(self._joint, dtype=float)

    @says_its_state
    def standard_errors(self) -> npt.NDArray:
        """
        The robust standard errors of every type's coefficients, in the
        order of :meth:`covariance` (the square roots of its diagonal;
        ``nan`` for an aliased coefficient).

        Examples
        --------
        >>> from surpyval.recurrent import CauseSpecificAndersenGill
        >>> x = [20, 45, 60, 30, 60, 8, 15, 31, 40, 60, 12, 25, 38, 60]
        >>> i = [1, 1, 1, 2, 2, 3, 3, 3, 3, 3, 4, 4, 4, 4]
        >>> c = [0, 0, 1, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 1]
        >>> e = ["a", "b", None, "a", None, "a", "a", "b", "a", None,
        ...      "a", "a", "b", None]
        >>> harsh = [0] * 5 + [1] * 9
        >>> model = CauseSpecificAndersenGill.fit(x, harsh, i=i, c=c, e=e)
        >>> model.standard_errors().round(3)
        array([0.141, 0.707])
        """
        var = np.diag(self._joint)
        with np.errstate(invalid="ignore"):
            return np.sqrt(np.where(var >= 0, var, np.nan))

    def coefficients(self, alpha_ci: float = 0.05) -> pd.DataFrame:
        """
        The coefficient table: one row per event type and covariate, each
        type's ``models[event].summary(alpha_ci)`` stacked. ``exp(coef)``
        is the rate ratio of that type's events for one more unit of the
        covariate; ``se(coef)`` is the robust standard error (each item a
        cluster) with the Wald interval, ``z`` and ``p`` that follow from
        it, and ``naive se(coef)`` the model-based one beside it.

        Parameters
        ----------
        alpha_ci : float, optional
            The intervals' total tail probability. Default 0.05.

        Returns
        -------
        pandas.DataFrame
            Indexed by ``(event, covariate)``.

        Examples
        --------
        >>> from surpyval.recurrent import CauseSpecificAndersenGill
        >>> x = [20, 45, 60, 30, 60, 8, 15, 31, 40, 60, 12, 25, 38, 60]
        >>> i = [1, 1, 1, 2, 2, 3, 3, 3, 3, 3, 4, 4, 4, 4]
        >>> c = [0, 0, 1, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 1]
        >>> e = ["a", "b", None, "a", None, "a", "a", "b", "a", None,
        ...      "a", "a", "b", None]
        >>> harsh = [0] * 5 + [1] * 9
        >>> model = CauseSpecificAndersenGill.fit(x, harsh, i=i, c=c, e=e)
        >>> table = model.coefficients()
        >>> table[["coef", "se(coef)", "naive se(coef)"]].round(3)
        ... # doctest: +NORMALIZE_WHITESPACE
                          coef  se(coef)  naive se(coef)
        event covariate
        a     coef_0     0.916     0.141           0.837
        b     coef_0     0.693     0.707           1.225
        """
        check_alpha_ci(alpha_ci)
        tables, events = [], []
        for cause in self.event_types:
            table = self.models[cause].summary(alpha_ci)
            tables.append(table)
            events += [cause] * len(table)
        stacked = pd.concat(tables)
        stacked.index = pd.MultiIndex.from_arrays(
            [event_labels(events), list(stacked.index)],
            names=["event", "covariate"],
        )
        return stacked

    def summary(self, alpha_ci: float = 0.05) -> pd.DataFrame:
        """The fitted coefficients of every type with their robust
        standard errors and intervals: :meth:`coefficients` (the model
        has no other parameters; its baselines are step functions).
        """
        check_alpha_ci(alpha_ci)
        return self.coefficients(alpha_ci)

    # -- prediction --------------------------------------------------------

    def cif(self, x: npt.ArrayLike, Z: npt.ArrayLike, event: Any) -> Any:
        """
        The expected number of events of type ``event`` by age ``x`` of an
        item with covariates ``Z``: that type's model's ``cif(x, Z)``, its
        cumulative baseline scaled by the covariates. It is 0 before the
        type's first event time and holds its last value after the last.

        Parameters
        ----------
        x : array_like
            The times.
        Z : array_like
            One covariate row (used for every time) or one per time.
        event : hashable
            The event type; one of ``event_types``.

        Examples
        --------
        >>> from surpyval.recurrent import CauseSpecificAndersenGill
        >>> x = [20, 45, 60, 30, 60, 8, 15, 31, 40, 60, 12, 25, 38, 60]
        >>> i = [1, 1, 1, 2, 2, 3, 3, 3, 3, 3, 4, 4, 4, 4]
        >>> c = [0, 0, 1, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 1]
        >>> e = ["a", "b", None, "a", None, "a", "a", "b", "a", None,
        ...      "a", "a", "b", None]
        >>> harsh = [0] * 5 + [1] * 9
        >>> model = CauseSpecificAndersenGill.fit(x, harsh, i=i, c=c, e=e)
        >>> model.cif([30, 60], [1], "a").round(3)
        array([2.143, 2.5  ])
        """
        self._check_cause(event)
        return self.models[event].cif(x, Z)

    @keeps_query_shape
    def total_cif(self, x: npt.ArrayLike, Z: npt.ArrayLike) -> Any:
        """
        The expected number of events of any type by ``x`` of an item with
        covariates ``Z``: the sum of the types' :meth:`cif`.

        Examples
        --------
        >>> from surpyval.recurrent import CauseSpecificAndersenGill
        >>> x = [20, 45, 60, 30, 60, 8, 15, 31, 40, 60, 12, 25, 38, 60]
        >>> i = [1, 1, 1, 2, 2, 3, 3, 3, 3, 3, 4, 4, 4, 4]
        >>> c = [0, 0, 1, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 1]
        >>> e = ["a", "b", None, "a", None, "a", "a", "b", "a", None,
        ...      "a", "a", "b", None]
        >>> harsh = [0] * 5 + [1] * 9
        >>> model = CauseSpecificAndersenGill.fit(x, harsh, i=i, c=c, e=e)
        >>> model.total_cif([30, 60], [1]).round(3)
        array([2.143, 3.5  ])
        """
        total: Any = None
        for cause in self.event_types:
            value = np.asarray(self.models[cause].cif(x, Z), dtype=float)
            total = value if total is None else total + value
        return total

    def _wald_that_stays(self, name: str, given: dict) -> Any:
        """Which Wald bounds of a fit with no finite maximum do not depend
        on what ran off (``utils.wald_maximum``): those of one type whose
        own fit has one, as each type is fitted alone."""
        event = given.get("event")
        parts = self.event_types if event is None else [event]
        return stays_in_every_part(
            [self.models[k] for k in parts if k in self.models], name, given
        )

    @wald_needs_a_maximum
    def cif_cb(
        self,
        x: npt.ArrayLike,
        Z: npt.ArrayLike,
        event: Any,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        bound_type: str = "log",
        method: str = "wald",
        n_boot: int | None = None,
        random_state: Any = None,
    ) -> Any:
        """
        Robust confidence bounds on the expected number of events of type
        ``event`` (:meth:`cif`), each item a cluster: that type's model's
        ``cif_cb`` (Lin, Wei, Yang and Ying 2000).

        Parameters
        ----------
        x : array_like
            The times.
        Z : array_like
            One covariate row (used for every time) or one per time.
        event : hashable
            The event type; one of ``event_types``.
        alpha_ci : float, optional
            The total tail probability. Default 0.05.
        bound : {'two-sided', 'lower', 'upper'}, optional
            Two-sided bounds put ``[lower, upper]`` on the last axis.
        bound_type : {'log', 'plain'}, optional
            ``"log"`` (the default) for a normal bound on the log of the
            curve; ``"plain"`` for one on the curve, cut at 0.
        method : ('wald', 'bootstrap'), optional
            ``'wald'`` (the default) is the robust bound;
            ``'bootstrap'`` the case bootstrap's percentile interval, the
            items drawn with replacement with all of their rows (that
            type's model's ``cif_cb(method='bootstrap')``). The baseline
            has no likelihood for a likelihood-ratio bound, which is
            refused.
        n_boot, random_state : optional
            The number of resamples (1000 if left out) and their seed, with
            ``method='bootstrap'``; refused with the Wald bound.

        Examples
        --------
        >>> from surpyval.recurrent import CauseSpecificAndersenGill
        >>> x = [20, 45, 60, 30, 60, 8, 15, 31, 40, 60, 12, 25, 38, 60]
        >>> i = [1, 1, 1, 2, 2, 3, 3, 3, 3, 3, 4, 4, 4, 4]
        >>> c = [0, 0, 1, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 1]
        >>> e = ["a", "b", None, "a", None, "a", "a", "b", "a", None,
        ...      "a", "a", "b", None]
        >>> harsh = [0] * 5 + [1] * 9
        >>> model = CauseSpecificAndersenGill.fit(x, harsh, i=i, c=c, e=e)
        >>> model.cif_cb(60, [1], "a").round(2)
        array([1.89, 3.3 ])
        """
        check_alpha_ci(alpha_ci)
        self._check_cause(event)
        self._refuse_without_data("The robust bounds on cif")
        method = check_bound_method(
            self,
            "cif_cb",
            method,
            ("wald", "bootstrap"),
            lr="the baseline has no likelihood to profile",
        )
        return self.models[event].cif_cb(
            x,
            Z,
            alpha_ci=alpha_ci,
            bound=bound,
            bound_type=bound_type,
            method=method,
            n_boot=n_boot,
            random_state=random_state,
        )

    def _scaled_influence(
        self, cause: Any, t: npt.NDArray, Z: npt.ArrayLike
    ) -> tuple[npt.NDArray, npt.NDArray, npt.NDArray, npt.NDArray]:
        """One type's curve at ``t`` (and ``Z``), each item's influence
        on it (the item labels and an items-by-queries array), and where
        the curve is undefined (``nan``)."""
        from surpyval.recurrent.regression._robust_baseline import (
            cumulative_hazard_influence,
        )

        model = self.models[cause]
        cox = model.cox
        H = np.atleast_1d(np.asarray(model.cif(t, Z), dtype=float))
        rows = covariate_rows(cox._prepare_Z(Z), cox._covariate_width())
        log_risk = np.atleast_1d(np.asarray(cox._log_risk(rows), float))
        size = max(t.size, log_risk.size)
        tq = np.broadcast_to(t, (size,))
        rows = np.broadcast_to(rows, (size, rows.shape[1]))
        log_risk = np.broadcast_to(log_risk, (size,))
        H = np.broadcast_to(H, (size,))
        codes, influence, _ = cumulative_hazard_influence(
            cox, model._cluster, tq, rows, None
        )
        with np.errstate(over="ignore", invalid="ignore"):
            scaled = np.exp(log_risk)[None, :] * influence
        labels = np.asarray(self._items[cause], dtype=object)[codes]
        return H, labels, scaled, np.isnan(tq + log_risk)

    @keeps_query_shape
    @wald_needs_a_maximum
    def total_cif_cb(
        self,
        x: npt.ArrayLike,
        Z: npt.ArrayLike,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        bound_type: str = "log",
        method: str = "wald",
        n_boot: int | None = None,
        random_state: Any = None,
    ) -> Any:
        """
        Robust confidence bounds on the expected number of events of any
        type (:meth:`total_cif`), each item a cluster.

        The types are fitted to the same items, whose events of one type
        may be correlated with their events of another. So the variance
        of the total is the sum over the items of the square of each
        item's influence on it, the sum of its influences on the types'
        curves (each the influence ``models[event].cif_cb`` squares): the
        infinitesimal jackknife of the total, which holds whatever the
        dependence between the types within an item. It is not the sum of
        the types' variances, which would take the types' estimates as
        independent. A model with one type has the total's bounds equal
        to that type's. The arguments are those of :meth:`cif_cb`, without
        ``event``.

        ``method='bootstrap'`` is the case bootstrap's percentile interval
        (Efron and Tibshirani 1993, ch. 13; Davison and Hinkley 1997,
        section 3.8): the items, each with all of its rows, are drawn
        with replacement ``n_boot`` times (1000 if left out, seeded by
        ``random_state``), every type's model is refitted to the same
        resample, so the dependence between the types within an item is
        kept, and the bounds at each time are the levels of the refits'
        total. A refit's total is missing, and left out of that time's
        interval, where a type's curve is (see ``cif_cb``).

        Examples
        --------
        >>> from surpyval.recurrent import CauseSpecificAndersenGill
        >>> x = [20, 45, 60, 30, 60, 8, 15, 31, 40, 60, 12, 25, 38, 60]
        >>> i = [1, 1, 1, 2, 2, 3, 3, 3, 3, 3, 4, 4, 4, 4]
        >>> c = [0, 0, 1, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 1]
        >>> e = ["a", "b", None, "a", None, "a", "a", "b", "a", None,
        ...      "a", "a", "b", None]
        >>> harsh = [0] * 5 + [1] * 9
        >>> model = CauseSpecificAndersenGill.fit(x, harsh, i=i, c=c, e=e)
        >>> model.total_cif_cb(60, [1]).round(2)
        array([2.87, 4.27])
        """
        check_option("bound", bound, ("two-sided", "lower", "upper"))
        check_option("bound_type", bound_type, ("log", "plain"))
        check_alpha_ci(alpha_ci)
        method = check_bound_method(
            self,
            "total_cif_cb",
            method,
            ("wald", "bootstrap"),
            lr="the baselines have no likelihood to profile",
        )
        self._refuse_without_data("The bounds on total_cif")
        if method == "bootstrap":
            return self._bootstrap_total_cb(
                x, Z, alpha_ci, bound, n_boot, random_state
            )
        refuse_unused_bootstrap_options(n_boot, random_state, method)
        aliased = self.aliased
        if aliased.size:
            raise ValueError(
                "The robust bounds on total_cif need each item's influence "
                "on every coefficient, and the coefficients of column(s) "
                f"{aliased.tolist()} of Z cannot be estimated from these "
                "data in some type's fit. Refit without those columns."
            )
        t = np.atleast_1d(np.asarray(x, dtype=float)).ravel()
        total: Any = 0.0
        undefined: Any = False
        influence: dict = {}
        for cause in self.event_types:
            H, labels, scaled, nan = self._scaled_influence(cause, t, Z)
            total = total + H
            undefined = undefined | nan
            for label, row in zip(labels, scaled):
                influence[label] = influence.get(label, 0.0) + row
        stacked = np.array(list(influence.values()), dtype=float)
        with np.errstate(over="ignore", invalid="ignore"):
            se = np.sqrt(np.sum(stacked**2, axis=0))
        se = np.where(undefined, np.nan, se)
        return _bounds(total, se, alpha_ci, bound, bound_type)

    def _bootstrap_total_cb(
        self,
        x: npt.ArrayLike,
        Z: npt.ArrayLike,
        alpha_ci: float,
        bound: str,
        n_boot: Any,
        random_state: Any,
    ) -> npt.NDArray:
        """``total_cif_cb(method='bootstrap')``: the items drawn with
        replacement once for every type, each type's Cox model refitted to
        its rows of them (``_cox_bootstrap.cox_resampling``), and the
        percentile interval of the refits' total."""
        from surpyval._bootstrap import (
            Resample,
            Resampling,
            check_n_boot,
            percentile_interval,
        )
        from surpyval.univariate.regression.proportional_hazards._cox_bootstrap import (  # noqa: E501
            WITHOUT_ALIASED,
            cox_resampling,
            curve_draws,
            last_time,
        )

        n_boot = check_n_boot(1000 if n_boot is None else n_boot)
        causes = list(self.event_types)
        models = [self.models[k] for k in causes]
        # The items, coded across the types (each type's model codes its
        # own), and each type's slice of the rows.
        labels = [
            np.asarray(self._items[k], dtype=object)[m._cluster]
            for k, m in zip(causes, models)
        ]
        everything = np.concatenate(labels)
        _, units = np.unique(everything.astype(str), return_inverse=True)
        ends = np.cumsum([lab.size for lab in labels])
        slices = [slice(a, b) for a, b in zip(np.r_[0, ends[:-1]], ends)]
        each = [cox_resampling(m.cox) for m in models]
        counts = np.concatenate([r.counts for r in each])

        def refit(resample: Resample) -> list:
            return [
                r.refit(Resample(resample.counts[part], resample.drawn))
                for r, part in zip(each, slices)
            ]

        cox = models[0].cox
        t = np.atleast_1d(np.asarray(x, dtype=float)).ravel()
        rows = covariate_rows(cox._prepare_Z(Z), cox._covariate_width())
        check_paired_rows(t.size, rows.shape[0], grid=False)
        size = max(t.size, rows.shape[0])
        t = np.broadcast_to(t, (size,))
        rows = np.broadcast_to(rows, (size, rows.shape[1]))
        # Past the model's last time the curves hold their values there.
        q = np.minimum(t, max(last_time(m.cox, None) for m in models))

        def total(fits: list) -> npt.NDArray:
            return np.sum(
                [np.asarray(f.Hf(q, rows), dtype=float) for f in fits], axis=0
            )

        p = rows.shape[1]
        # (the robust bound is refused with an aliased column)
        alternative = None if self.aliased.size else "method='wald'"
        if alternative and wald_is_nan():
            alternative = "a fit without the covariate that runs off"
        draws = curve_draws(
            Resampling(counts, refit, units=units.ravel()),
            q,
            np.tile(rows != 0, len(causes)),
            "Hf",
            n_boot,
            random_state,
            total,
            lambda fits: np.concatenate(
                [np.isnan(np.asarray(f.params, dtype=float)) for f in fits]
            ),
            lambda fits: max(last_time(f, None) for f in fits),
            [f"{k}: {j}" for k in causes for j in range(p)],
            np.concatenate(
                [np.isnan(np.asarray(m.cox.params, float)) for m in models]
            ),
            alternative=alternative,
        )
        estimate = total([m.cox for m in models])
        return percentile_interval(
            draws,
            alpha_ci,
            bound,
            estimate,
            nan_skip=True,
            instead=alternative or WITHOUT_ALIASED,
            alternative=alternative,
        )

    # -- simulation --------------------------------------------------------

    def _simulate_xicn(
        self, T: Any, Z: Any, items: Any, random_state: Any
    ) -> dict[str, Any]:
        """Each item's events of every type in ``(0, T]``, each type drawn
        from its own model (one generator, the types in order), and an
        end-of-observation row at ``T``."""
        from surpyval.utils.rng import as_generator

        rng = as_generator(random_state)
        xs, ids, marks = [], [], []
        last = None
        for cause in self.event_types:
            draw = self.models[cause]._simulate_xicn(T, Z, items, rng)
            event = draw["c"] == 0
            xs.append(draw["x"][event])
            ids.append(draw["i"][event])
            marks += [cause] * int(event.sum())
            last = draw
        assert last is not None
        n_items = int(items)
        x = np.concatenate(xs + [np.full(n_items, float(T))])
        i = np.concatenate(ids + [np.arange(1, n_items + 1)])
        c = np.r_[np.zeros(len(marks), dtype=int), np.ones(n_items, int)]
        e = np.empty(x.size, dtype=object)
        e[: len(marks)] = marks
        # An item with an event at T has no time at risk after it
        at_end = {int(v) for v in i[(c == 0) & (x == T)]}
        keep = ~((c == 1) & np.isin(i, list(at_end)))
        order = np.lexsort((c[keep], x[keep], i[keep]))
        return {
            "x": x[keep][order],
            "i": i[keep][order],
            "c": c[keep][order],
            "n": np.ones(int(keep.sum()), dtype=int),
            "e": e[keep][order],
        }

    def time_terminated_simulation_data(
        self,
        T: float,
        Z: npt.ArrayLike,
        items: int = 1,
        random_state: Any = None,
    ) -> Any:
        """
        Draw ``items`` event histories with each event's type, each
        observed from age 0 to ``T``, at the covariates ``Z``.

        Each type's events are drawn from its own model
        (``models[event].time_terminated_simulation_data``: at each of its
        baseline's event times, an item has an event of that type with
        probability the step of its :meth:`cif` there), the types one
        after another from one generator, and pooled: the types are
        independent given the covariates, so each type's expected count by
        ``t`` is its :meth:`cif` and the total's :meth:`total_cif`.
        Read with the robust bounds, the model is one of mean counts; the
        draws take it as a model of how the events arise.

        Parameters
        ----------
        T : float
            The end of each item's observation.
        Z : array_like
            One covariate row, used for every item.
        items : int, optional
            The number of histories. Default 1.
        random_state : optional
            ``None`` (the default) draws from numpy's global generator; an
            int or a ``numpy.random.Generator`` gives a stream of its own.

        Returns
        -------
        SurpyvalData
            ``x``, ``i``, ``c``, ``n`` and the type ``e`` of each event
            (``None`` on the end rows), items numbered from 1, ready for
            :meth:`fit`.

        Examples
        --------
        >>> from surpyval.recurrent import CauseSpecificAndersenGill
        >>> x = [20, 45, 60, 30, 60, 8, 15, 31, 40, 60, 12, 25, 38, 60]
        >>> i = [1, 1, 1, 2, 2, 3, 3, 3, 3, 3, 4, 4, 4, 4]
        >>> c = [0, 0, 1, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 1]
        >>> e = ["a", "b", None, "a", None, "a", "a", "b", "a", None,
        ...      "a", "a", "b", None]
        >>> harsh = [0] * 5 + [1] * 9
        >>> model = CauseSpecificAndersenGill.fit(x, harsh, i=i, c=c, e=e)
        >>> data = model.time_terminated_simulation_data(
        ...     60, [1], items=200, random_state=1
        ... )
        >>> sorted(set(data.e[data.c == 0]))
        ['a', 'b']
        """
        from surpyval.utils.recurrent_utils import handle_xicn

        data = handle_xicn(**self._simulate_xicn(T, Z, items, random_state))
        return data.to_surpyval_data()

    def time_terminated_simulation(
        self,
        T: float,
        Z: npt.ArrayLike,
        items: int = 1,
        random_state: Any = None,
    ) -> Any:
        """
        The mean cumulative function of the events of every type in
        ``items`` histories drawn as
        :meth:`time_terminated_simulation_data`, summarised by
        ``NonParametricCounting``; its expectation is :meth:`total_cif`
        at ``Z``. For one type's, simulate from ``models[event]``.

        Examples
        --------
        >>> from surpyval.recurrent import CauseSpecificAndersenGill
        >>> x = [20, 45, 60, 30, 60, 8, 15, 31, 40, 60, 12, 25, 38, 60]
        >>> i = [1, 1, 1, 2, 2, 3, 3, 3, 3, 3, 4, 4, 4, 4]
        >>> c = [0, 0, 1, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 1]
        >>> e = ["a", "b", None, "a", None, "a", "a", "b", "a", None,
        ...      "a", "a", "b", None]
        >>> harsh = [0] * 5 + [1] * 9
        >>> model = CauseSpecificAndersenGill.fit(x, harsh, i=i, c=c, e=e)
        >>> mcf = model.time_terminated_simulation(
        ...     60, [1], items=4000, random_state=1
        ... )
        >>> round(float(mcf.mcf(60)), 1), model.total_cif(60, [1]).round(1)
        (3.5, np.float64(3.5))
        """
        from surpyval.recurrent.simulation import fit_mcf

        draws = self._simulate_xicn(T, Z, items, random_state)
        draws.pop("e")
        return fit_mcf(draws)

    # -- saving ------------------------------------------------------------

    def to_dict(self) -> dict:
        """
        Serialise the model to a plain, strict-JSON dictionary: the event
        types, each type's ``RecurrentCoxModel`` dictionary and the joint
        robust covariance. The restored model gives the same coefficients,
        covariances, tables and curves; the robust bounds on the curves
        need each item's rows, which are not kept, so it refuses them
        (refit on the data), as a restored ``AndersenGill`` model does.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval.recurrent import CauseSpecificAndersenGill
        >>> x = [20, 45, 60, 30, 60, 8, 15, 31, 40, 60, 12, 25, 38, 60]
        >>> i = [1, 1, 1, 2, 2, 3, 3, 3, 3, 3, 4, 4, 4, 4]
        >>> c = [0, 0, 1, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 1]
        >>> e = ["a", "b", None, "a", None, "a", "a", "b", "a", None,
        ...      "a", "a", "b", None]
        >>> harsh = [0] * 5 + [1] * 9
        >>> model = CauseSpecificAndersenGill.fit(x, harsh, i=i, c=c, e=e)
        >>> restored = CauseSpecificAndersenGill.from_dict(model.to_dict())
        >>> bool(np.allclose(restored.total_cif([30, 60], [1]),
        ...                  model.total_cif([30, 60], [1])))
        True
        """
        out = {
            "model": _NAME,
            "event_types": to_native(list(self.event_types)),
            "models": [self.models[k].to_dict() for k in self.event_types],
            "joint_covariance": np.asarray(self._joint, dtype=float).tolist(),
        }
        return stamp_schema(out)

    @classmethod
    def from_dict(cls, model_dict: dict) -> CauseSpecificAndersenGill:
        """
        Rebuild a model from a :meth:`to_dict` dictionary.

        See Also
        --------
        to_dict, to_json, from_json
        """
        require_model_tag(
            model_dict,
            _NAME,
            "a cause-specific semi-parametric recurrent-event regression",
        )
        event_types = [label_from_native(v) for v in model_dict["event_types"]]
        out = cls()
        out.event_types = event_types
        out.models = {
            cause: RecurrentCoxModel.from_dict(sub)
            for cause, sub in zip(event_types, model_dict["models"])
        }
        out._items = None  # type: ignore[assignment]
        out._joint = dict_numbers(model_dict, "joint_covariance", True)
        return out
