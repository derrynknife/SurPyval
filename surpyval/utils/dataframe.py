"""``fit_from_df`` for every fitter (#511).

Each family's ``fit_from_df`` names the columns of a
:class:`pandas.DataFrame` in place of the arrays its ``fit`` takes, and
passes every other keyword on to ``fit``, so the two entry points give the
same model for the same data (principle 14). Every DataFrame entry point
names a column argument after the ``fit`` argument it fills, with a
``_col`` suffix (``_cols`` for a list of columns; principle 21):
``x_col``, ``c_col``, ``n_col``, ``xl_col``, ``xr_col``, ``tl_col``,
``tr_col``, ``i_col``, ``e_col`` and ``Z_cols`` (and the Binomial's
``n_trials_col``, its trials per row).

The columns are read as they are and handed to ``fit``, which does all
the checking: a missing value is treated exactly as the same value in an
array would be (Conventions, "Missing values"). A duration or date column
is refused, since its storage ticks would be read as numbers (#480).
"""

from __future__ import annotations

import functools
import inspect
import types
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any, TypeVar

import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    # Imported where it is used: every fitter imports this module (#470).
    import pandas as pd

from surpyval.utils import is_missing_event, refuse_time_values
from surpyval.utils.deprecation import ambiguous_item_ids
from surpyval.utils.recurrent_data import takes_terminal_column
from surpyval.utils.units import takes_unit


class fitter_method:
    """A method that binds to the fitter it is called on, instance or class.

    Most fitters are instances (``Weibull``, ``KaplanMeier``, ``CrowAMSAA``)
    whose ``fit`` is an instance method; a few are classes whose ``fit`` is
    a class method (``SurvivalTree``, ``RandomSurvivalForest``) or works
    both ways (``MixtureModel``). The shared ``fit_from_df`` calls
    ``self.fit`` either way.
    """

    def __init__(self, func: Callable[..., Any]) -> None:
        self.func = func
        functools.update_wrapper(self, func)  # type: ignore[arg-type]

    def __get__(self, obj: Any, objtype: Any = None) -> Any:
        return types.MethodType(self.func, objtype if obj is None else obj)


def as_pandas(df: Any) -> Any:
    """A Polars or Arrow table as a :class:`pandas.DataFrame`; anything
    else as it is.

    Every DataFrame entry point (``fit_from_df``, ``from_dataframe``)
    reads its frame through :func:`require_frame`, which calls this, so a
    Polars ``DataFrame`` (or ``LazyFrame``) and a PyArrow ``Table`` or
    ``RecordBatch`` are taken wherever a pandas frame is, and give the
    same fit: the table is converted once, on entry, with its own
    ``to_pandas``. Neither library is imported here: the object's own
    module says what it is, so a pandas user never loads them (and
    neither is a dependency). A null reads as a missing value, as pandas
    reads one.
    """
    module = type(df).__module__.partition(".")[0]
    if module == "polars":
        if hasattr(df, "collect"):  # a LazyFrame
            df = df.collect()
        return df.to_pandas()
    if module == "pyarrow" and hasattr(df, "to_pandas"):
        return df.to_pandas()
    return df


def require_frame(df: Any) -> pd.DataFrame:
    import pandas as pd

    df = as_pandas(df)
    if not isinstance(df, pd.DataFrame):
        raise ValueError(
            "df must be a pandas DataFrame (a Polars DataFrame or a "
            f"PyArrow Table is converted), got {type(df).__name__}"
        )
    return df


def frame_column(
    df: pd.DataFrame, name: Any, arg: str, time: bool = False
) -> npt.NDArray:
    """The column ``name`` of ``df`` as an array, for argument ``arg``.

    A name that is not a column raises a ``ValueError`` naming the
    argument and the columns there are; ``time=True`` also refuses
    durations and dates (#480).
    """
    if name not in df.columns:
        raise ValueError(
            f"{arg}={name!r} is not a column of the DataFrame; its columns "
            f"are {list(df.columns)}"
        )
    column = df[name]
    if time:
        refuse_time_values(column, arg)
    return column.to_numpy()


def check_columns(df: pd.DataFrame, **named: Any) -> None:
    """Refuse a column argument naming no column of ``df``, with the
    message of :func:`frame_column` (#571, #663): ``check_columns(df,
    x_col="time", c_col=None, Z_cols=["age", "zz"])``. An argument left
    at ``None`` is skipped; a list (``Z_cols``) is checked entry by
    entry."""
    columns = list(df.columns)
    for arg, name in named.items():
        if name is None:
            continue
        if isinstance(name, (list, tuple)):
            unknown = [k for k in name if k not in df.columns]
            if len(unknown) == 1:
                raise ValueError(
                    f"{arg} entry {unknown[0]!r} is not a column of the "
                    f"DataFrame; its columns are {columns}"
                )
            if unknown:
                listed = ", ".join(repr(k) for k in unknown)
                raise ValueError(
                    f"{arg} entries {listed} are not columns of the "
                    f"DataFrame; its columns are {columns}"
                )
        elif name not in df.columns:
            raise ValueError(
                f"{arg}={name!r} is not a column of the DataFrame; its "
                f"columns are {columns}"
            )


def frame_columns(
    df: pd.DataFrame, names: Any, arg: str, time: bool = False
) -> npt.NDArray:
    """Several columns (a name or a list of names) as a 2-D array."""
    names = [names] if isinstance(names, str) else list(names)
    return np.column_stack([frame_column(df, k, arg, time) for k in names])


def refuse_column_names(options: Mapping[str, Any], *names: str) -> None:
    """Refuse a ``fit_from_df`` column passed by the ``fit`` argument's
    name (``x`` for ``x_col``), which would otherwise reach ``fit`` as an
    option, with Python's ``TypeError`` for an unknown argument."""
    for name in names:
        if name in options:
            raise TypeError(
                "fit_from_df() got an unexpected keyword argument "
                f"'{name}'; name the column with '{name}_col'"
            )


F = TypeVar("F", bound=Callable[..., Any])


def column_arguments(*names: str) -> Callable[[F], F]:
    """
    Decorate a ``fit_from_df`` that passes its other keywords on to
    ``fit`` so that a column passed by the ``fit`` argument's name
    (``c="event"``) raises a ``TypeError`` naming the ``_col`` argument
    (``c_col``), rather than reaching ``fit`` as a column label.

    Examples
    --------
    >>> from surpyval.utils.dataframe import column_arguments
    >>> @column_arguments("x")
    ... def fit_from_df(df, x_col, **fit_options):
    ...     return df[x_col]
    >>> fit_from_df({"t": 1}, x="t")  # doctest: +NORMALIZE_WHITESPACE
    Traceback (most recent call last):
    ...
    TypeError: fit_from_df() got an unexpected keyword argument 'x'; name
    the column with 'x_col'
    """

    def decorate(func: F) -> F:
        where = func.__qualname__

        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            if kwargs:
                for old in sorted(kwargs.keys() & set(names)):
                    raise TypeError(
                        f"{where}() got an unexpected keyword argument "
                        f"{old!r}; name the column with '{old}_col'"
                    )
            return func(*args, **kwargs)

        return wrapper  # type: ignore[return-value]

    return decorate


def refuse_recurrent_column_names(
    options: Mapping[str, Any], *extra: str
) -> None:
    """
    Refuse a recurrent ``fit_from_df`` column passed by its ``fit`` name
    (``c="ev"`` for ``c_col="ev"``, #658): it reached ``fit`` as a scalar
    and failed there with a bare ``IndexError``. A number for ``tl`` /
    ``tr`` is still passed on (``fit`` takes a scalar window), and only a
    column label there is refused. ``extra`` are further per-row
    arguments of the host's ``fit`` (``"Z"`` for the regressions, named
    ``Z_cols`` here).
    """
    refuse_column_names(options, "x", "i", "c", "n")
    for name in ("tl", "tr"):
        if isinstance(options.get(name), str):
            refuse_column_names(options, name)
    for name in extra:
        if name in options:
            raise TypeError(
                f"fit_from_df() got an unexpected keyword argument "
                f"'{name}'; name the columns with '{name}_cols'"
            )


def _fitter_name(fitter: Any) -> str:
    name = getattr(fitter, "name", None)
    if not isinstance(name, str):
        cls = fitter if inspect.isclass(fitter) else type(fitter)
        name = cls.__name__.rstrip("_")
    return name


def call_fit(
    fitter: Any,
    arrays: dict[str, Any],
    arg_names: dict[str, str],
    fit_options: dict[str, Any],
    method: str = "fit",
) -> Any:
    """``fitter.fit(**arrays, **fit_options)``, refusing a column that its
    ``fit`` has no argument for (``arg_names`` maps each ``fit`` argument to
    the ``fit_from_df`` argument that named its column). ``method`` names
    another method to call in its place (``"fit_bayes"``)."""
    params: Mapping[str, inspect.Parameter]
    try:
        params = inspect.signature(getattr(fitter, method)).parameters
    except (TypeError, ValueError):  # pragma: no cover - builtins only
        params = {}
    takes_any = any(p.kind is p.VAR_KEYWORD for p in params.values())
    for key in arrays:
        if params and not takes_any and key not in params:
            raise ValueError(
                f"{_fitter_name(fitter)}.{method} takes no `{key}`, so "
                f"{method}_from_df cannot use the column given as "
                f"`{arg_names.get(key, key)}`"
            )
    for key in fit_options:
        if key in arrays:
            raise ValueError(
                f"`{key}` is read from the DataFrame; name its column "
                f"with `{arg_names.get(key, key)}` rather than passing it "
                "as an option"
            )
    return getattr(fitter, method)(**arrays, **fit_options)


def _truncation(df: pd.DataFrame, value: Any, arg: str) -> npt.NDArray:
    """A truncation column (or a scalar applying to every row)."""
    if isinstance(value, str):
        return frame_column(df, value, arg, time=True).astype(float)
    if np.isscalar(value):
        return np.full(len(df), value, dtype=float)
    raise ValueError(f"`{arg}` must be a scalar or a column label string")


def exact_or_range_frame(
    df: pd.DataFrame,
    x_col: Any,
    xl_col: Any,
    xr_col: Any,
    c_col: Any = None,
    blank_is_infinite: bool = False,
) -> tuple[pd.DataFrame, Any, Any, Any]:
    """
    The frame and time columns a ``fit_from_df`` reads, where ``x_col`` is
    given with ``xl_col`` and/or ``xr_col``: each row is an exact time in
    ``x_col`` or a range in ``xl_col`` and ``xr_col`` (the other blank),
    read as :func:`~surpyval.utils.data_formats.exact_or_range` reads
    them. Returns ``(df, None, xl_col, xr_col)``: a copy of the frame
    without the rows that give both (left out, with a warning), its
    ``xl_col`` and ``xr_col`` holding each row's ``[lower, upper]``
    (``[t, t]`` for an exact time) and its ``c_col`` the flags read
    (2 on a range with different ends, as a two-column ``x`` is flagged),
    so the fit reads the frame as it reads ``xl_col`` and ``xr_col``.
    Anything else is returned as it is.
    """
    if x_col is None or (xl_col is None and xr_col is None):
        return df, x_col, xl_col, xr_col
    from surpyval.utils.data_formats import exact_or_range

    x = frame_column(df, x_col, "x_col", time=True)
    xl = None if xl_col is None else frame_column(df, xl_col, "xl_col", True)
    xr = None if xr_col is None else frame_column(df, xr_col, "xr_col", True)
    c = None if c_col is None else frame_column(df, c_col, "c_col")
    bounds, flags, keep = exact_or_range(x, xl, xr, c, blank_is_infinite)
    out = df.copy() if keep is None else df.iloc[np.flatnonzero(keep)].copy()
    names = []
    for given, side in ((xl_col, "lower"), (xr_col, "upper")):
        name = given
        if name is None:
            # The end not given gets a column of its own
            name = f"{x_col}_{side}"
            while name in out.columns:
                name = f"_{name}"
        names.append(name)
    out[names[0]] = bounds[:, 0]
    out[names[1]] = bounds[:, 1]
    if flags is not None:
        out[c_col] = flags.astype(int)
    return out, None, names[0], names[1]


class UnivariateDataFrameMixin:
    """``fit_from_df`` for a fitter of one lifetime per row.

    The host's ``fit`` takes ``x`` (and, where it has them, ``c``, ``n``
    and ``t``); every other ``fit`` option is passed through.
    """

    @fitter_method
    @takes_unit
    def fit_from_df(
        self,
        df: pd.DataFrame | None = None,
        /,
        x_col: str | None = None,
        c_col: str | None = None,
        n_col: str | None = None,
        xl_col: str | None = None,
        xr_col: str | None = None,
        tl_col: str | float | None = None,
        tr_col: str | float | None = None,
        w_col: str | None = None,
        **fit_options: Any,
    ) -> Any:
        r"""
        Fit to data held in the columns of a :class:`pandas.DataFrame`.

        The column names are passed in place of the arrays :meth:`fit`
        takes; every other :meth:`fit` option can be passed as a keyword.
        The columns are handed to :meth:`fit` as they are, so the result,
        and the treatment of a missing value, is that of :meth:`fit` on
        the same arrays.

        Parameters
        ----------

        df : DataFrame
            DataFrame of data to be used to create surpyval model: the
            first argument (or ``df=`` by keyword). Where the DataFrame
            is given first, a keyword ``df`` is an option of
            :meth:`fit` as any other (the degrees of freedom of
            ``RoystonParmar``'s spline:
            ``RoystonParmar.fit_from_df(frame, x_col="x", df=2)``).

        x_col : string, optional
            column name for the column in df containing the variable data.
            If not provided must provide both xl_col and xr_col.

        c_col : string, optional
            column name for the column in df containing the censor flag of x.
            If not provided assumes all values of x are observed.

        n_col : string, optional
            column name in for the column in df containing the counts of x.
            If not provided assumes each x is one observation.

        xl_col : string, optional
            column name for the column in df containing the left interval for
            interval censored data. If left interval is -Inf, assumes left
            censored. If xl[i] == xr[i] assumes observed. Provided with
            xr_col; provided with x_col too, each row is an exact time in
            x_col or a range in xl_col and xr_col, the other blank (a row
            giving both is left out, with a warning).

        xr_col : string, optional
            column name for the column in df containing the right interval
            for interval censored data. If right interval is Inf, assumes
            right censored. If xl[i] == xr[i] assumes observed. Provided
            with xl_col; with x_col, as for xl_col.

        tl_col : string or scalar, optional
            If a string, the column of the left truncation of each row. If
            a number, every row is left truncated at that value (a constant
            truncation). If not provided, x is not left truncated.

        tr_col : string or scalar, optional
            If a string, the column of the right truncation of each row. If
            a number, every row is right truncated at that value. If not
            provided, x is not right truncated.

        w_col : string, optional
            column name for the sampling, propensity or censoring weights,
            passed to :meth:`fit` as ``w`` (for the fitters that take it).

        fit_options : dict, optional
            Every other option of :meth:`fit` (``how``, ``offset``,
            ``fixed``, ``dist``, ...), passed to it unchanged.

        Returns
        -------

        model
            The model :meth:`fit` returns.

        Raises
        ------
        ValueError
            If ``df`` is not a DataFrame, a name is not one of its columns,
            a row has none of ``x_col``, ``xl_col`` and ``xr_col``, or a
            column is given that :meth:`fit` has no argument for.

        Notes
        -----
        Every DataFrame entry point names its columns with a ``_col``
        suffix (principle 21).

        Examples
        --------
        >>> import surpyval as surv
        >>> from surpyval.datasets import load_bofors_steel
        >>> df = load_bofors_steel()
        >>> model = surv.Weibull.fit_from_df(
        ...     df, x_col='x', n_col='n', offset=True
        ... )
        >>> print(model)
        Parametric SurPyval Model
        =========================
        Distribution        : Weibull
        Fitted by           : MLE
        Data                : 389 units: 389 events at 10 unique times
        Offset (gamma)      : 39.76557772434183
        Parameters          :
             alpha: 7.141983615103902
              beta: 2.62047590823775
        >>> km = surv.KaplanMeier.fit_from_df(df, x_col='x', n_col='n')
        >>> km.sf([45, 48]).round(4)
        array([0.5861, 0.2571])
        """
        if df is None:
            # The DataFrame by keyword, as before. With the DataFrame
            # given first, ``df=`` is fit's own option (a spline's
            # degrees of freedom), and stays among the options.
            if "df" not in fit_options:
                raise ValueError(
                    "fit_from_df needs the DataFrame holding the data as "
                    "its first argument: fit_from_df(frame, x_col=...)."
                )
            df = fit_options.pop("df")
        df = require_frame(df)
        refuse_column_names(
            fit_options, "x", "c", "n", "xl", "xr", "tl", "tr", "w"
        )
        df, x_col, xl_col, xr_col = exact_or_range_frame(
            df, x_col, xl_col, xr_col, c_col
        )
        arrays: dict[str, Any] = {}
        names = {"x": "x_col", "c": "c_col", "n": "n_col"}
        names["t"] = "tl_col` / `tr_col"
        if x_col is not None:
            arrays["x"] = frame_column(df, x_col, "x_col", time=True)
        elif xl_col is not None and xr_col is not None:
            arrays["x"] = np.column_stack(
                [
                    frame_column(df, xl_col, "xl_col", time=True),
                    frame_column(df, xr_col, "xr_col", time=True),
                ]
            )
            names["x"] = "xl_col` / `xr_col"
        else:
            raise ValueError(
                "Name the column of times with `x_col`, or the interval "
                "ends with both `xl_col` and `xr_col`"
            )
        arrays["x"] = arrays["x"].astype(float)
        if c_col is not None:
            arrays["c"] = frame_column(df, c_col, "c_col")
        if n_col is not None:
            arrays["n"] = frame_column(df, n_col, "n_col")
        if w_col is not None:
            arrays["w"] = frame_column(df, w_col, "w_col")
            names["w"] = "w_col"
        if tl_col is not None or tr_col is not None:
            rows = len(df)
            arrays["t"] = np.column_stack(
                [
                    (
                        np.full(rows, -np.inf)
                        if tl_col is None
                        else _truncation(df, tl_col, "tl_col")
                    ),
                    (
                        np.full(rows, np.inf)
                        if tr_col is None
                        else _truncation(df, tr_col, "tr_col")
                    ),
                ]
            )
        return call_fit(self, arrays, names, fit_options)


class RecurrentDataFrameMixin:
    """``fit_from_df`` for a recurrent-event fitter: an event log with one
    row per event (or end of observation) and a column of unit ids."""

    @fitter_method
    @ambiguous_item_ids("fit_from_df(df, x_col, c_col, n_col)", column=True)
    @column_arguments("x", "i", "c", "n")
    @takes_unit
    @takes_terminal_column
    def fit_from_df(
        self,
        df: pd.DataFrame,
        x_col: str,
        i_col: str | None = None,
        c_col: str | None = None,
        n_col: str | None = None,
        tl_col: str | None = None,
        tr_col: str | None = None,
        **fit_options: Any,
    ) -> Any:
        """
        Fit to an event log held in the columns of a
        :class:`pandas.DataFrame`.

        The column names are passed in place of the arrays :meth:`fit`
        takes, with the names every recurrent ``fit_from_df`` uses
        (``CauseSpecificNHPP.fit_from_df`` too); every other :meth:`fit`
        option (``how``, ``dist``, ``init``, ``windows``, ...) is passed to
        it unchanged. The columns are handed to :meth:`fit` as they are,
        so the result, and the refusal of a missing value in a unit's
        history, is that of :meth:`fit` on the same arrays.

        Parameters
        ----------
        df : pandas.DataFrame
            The event log.
        x_col : str
            Column of event (and end-of-observation) times.
        i_col : str, optional
            Column of item / unit ids. Defaults to a single item.
        c_col : str, optional
            Column of censoring flags (0 an event, 1 the end of a unit's
            observation).
        n_col : str, optional
            Column of event counts per row.
        tl_col, tr_col : str, optional
            Columns of per-row left / right truncation (the start and end
            of each unit's observation window), for a fitter whose
            :meth:`fit` takes ``tl`` / ``tr``.
        a_col : str, optional
            Column of terminal flags: 1 where the row's event ended the
            unit's history for good, 0 or blank elsewhere (a blank event
            on a unit's last row is read as 1). It does not change the
            fit: the model's ``notes`` say that each terminal event is
            fitted as an event followed by the end of that unit's
            observation.
        **fit_options
            Every other option of :meth:`fit`.

        Returns
        -------
        model
            The model :meth:`fit` returns.

        Raises
        ------
        ValueError
            If ``df`` is not a DataFrame, a name is not one of its columns,
            or a column is given that :meth:`fit` has no argument for.
        TypeError
            If a column is named with :meth:`fit`'s argument (``c=`` for
            ``c_col=``, likewise ``x``, ``i``, ``n``, and ``tl`` / ``tr``
            given a column label); a number for ``tl`` / ``tr`` is passed
            on to :meth:`fit`.

        Examples
        --------
        >>> import pandas as pd
        >>> from surpyval.recurrent import CrowAMSAA
        >>> log = pd.DataFrame({
        ...     "hours": [120, 380, 610, 700, 90, 400, 520, 650],
        ...     "truck": [1, 1, 1, 1, 2, 2, 2, 2],
        ...     "c": [0, 0, 0, 1, 0, 0, 0, 1],
        ... })
        >>> model = CrowAMSAA.fit_from_df(
        ...     log, x_col="hours", i_col="truck", c_col="c"
        ... )
        >>> model.params.round(4)
        array([260.1738,   1.1522])
        """
        df = require_frame(df)
        refuse_recurrent_column_names(fit_options)
        columns = {
            "x": x_col,
            "i": i_col,
            "c": c_col,
            "n": n_col,
            "tl": tl_col,
            "tr": tr_col,
        }
        arrays = read_columns(df, columns)
        names = {k: f"{k}_col" for k in columns}
        return call_fit(self, arrays, names, fit_options)


class RecurrentBayesDataFrameMixin:
    """``fit_bayes_from_df`` for a recurrent-event fitter with a
    ``fit_bayes``: the columns of an event log, read as
    :meth:`RecurrentDataFrameMixin.fit_from_df` reads them."""

    @fitter_method
    @ambiguous_item_ids(
        "fit_bayes_from_df(df, x_col, c_col, n_col)", column=True
    )
    @column_arguments("x", "i", "c", "n")
    @takes_unit
    @takes_terminal_column
    def fit_bayes_from_df(
        self,
        df: pd.DataFrame,
        x_col: str,
        i_col: str | None = None,
        c_col: str | None = None,
        n_col: str | None = None,
        tl_col: str | None = None,
        tr_col: str | None = None,
        **fit_options: Any,
    ) -> Any:
        """
        :meth:`fit_bayes` on an event log held in the columns of a
        :class:`pandas.DataFrame`.

        The column names are passed in place of the arrays
        :meth:`fit_bayes` takes, with the names :meth:`fit_from_df` uses;
        every other option of :meth:`fit_bayes` (``priors``, ``method``,
        ``importance``, ``points``, ``windows``) is passed to it
        unchanged. The columns are handed to :meth:`fit_bayes` as they
        are, so the posterior, and the refusal of a missing value in a
        unit's history, is that of :meth:`fit_bayes` on the same arrays.

        Parameters
        ----------
        df : pandas.DataFrame
            The event log.
        x_col : str
            Column of event (and end-of-observation) times.
        i_col : str, optional
            Column of item / unit ids. Defaults to a single item.
        c_col : str, optional
            Column of censoring flags (0 an event, 1 the end of a unit's
            observation).
        n_col : str, optional
            Column of event counts per row.
        tl_col, tr_col : str, optional
            Columns of per-row left / right truncation.
        a_col : str, optional
            Column of terminal flags, as for :meth:`fit_from_df`.
        **fit_options
            Every other option of :meth:`fit_bayes`.

        Returns
        -------
        surpyval.recurrent.bayes.BayesianRecurrence
            The posterior :meth:`fit_bayes` returns.

        Examples
        --------
        >>> import pandas as pd
        >>> import surpyval as sp
        >>> from surpyval.recurrent import CrowAMSAA
        >>> log = pd.DataFrame({
        ...     "hours": [120, 380, 610, 700, 90, 400, 520, 650],
        ...     "truck": [1, 1, 1, 1, 2, 2, 2, 2],
        ...     "c": [0, 0, 0, 1, 0, 0, 0, 1],
        ... })
        >>> model = CrowAMSAA.fit_bayes_from_df(
        ...     log, x_col="hours", i_col="truck", c_col="c",
        ...     priors={"beta": sp.prior.between(0.5, 2.0)})
        >>> model.method
        'grid'
        """
        df = require_frame(df)
        refuse_recurrent_column_names(fit_options)
        columns = {
            "x": x_col,
            "i": i_col,
            "c": c_col,
            "n": n_col,
            "tl": tl_col,
            "tr": tr_col,
        }
        arrays = read_columns(df, columns)
        names = {k: f"{k}_col" for k in columns}
        return call_fit(self, arrays, names, fit_options, "fit_bayes")


_TIME_ARGS = frozenset({"x", "xl", "xr", "tl", "tr"})


def read_columns(
    df: pd.DataFrame, columns: dict[str, str | None]
) -> dict[str, Any]:
    """Each named column (``fit`` argument -> column name) as an array."""
    return {
        key: frame_column(df, name, f"{key}_col", time=key in _TIME_ARGS)
        for key, name in columns.items()
        if name is not None
    }


# The ``fit_from_df`` arguments that are neither columns nor options of
# ``fit``: the fitter, the frame and (where a method calls ``super()``) the
# class cell.
_NOT_OPTIONS = frozenset({"self", "cls", "__class__", "df"})
# The name of a ``fit_from_df``'s ``**`` options, passed on to ``fit``.
_PASSED_ON = "fit_options"

ColumnReader = Callable[["pd.DataFrame", Any, str], Any]


def fit_argument(name: str) -> str:
    """The ``fit`` argument a ``fit_from_df`` column argument fills: its
    name less the ``_col`` (or ``_cols``) suffix (principle 21).

    Examples
    --------
    >>> from surpyval.utils.dataframe import fit_argument
    >>> fit_argument("x_col"), fit_argument("Z_cols")
    ('x', 'Z')
    """
    for suffix in ("_cols", "_col"):
        if name.endswith(suffix):
            return name[: -len(suffix)]
    raise ValueError(f"{name!r} is not a column argument (*_col, *_cols)")


def is_column_argument(name: str) -> bool:
    return name.endswith(("_col", "_cols"))


def read_column(df: pd.DataFrame, name: Any, arg: str) -> Any:
    """The column (or, for a ``*_cols`` argument, the columns) ``arg``
    names, as :func:`fit_from_columns` reads it by default: a time (``x``,
    ``xl``, ``xr``, ``tl``, ``tr``) refuses durations and dates, and
    covariates (``Z_cols``) are read as floats."""
    key = fit_argument(arg)
    time = key in _TIME_ARGS
    if arg.endswith("_cols"):
        values = frame_columns(df, name, arg, time)
        return values.astype(float) if key == "Z" else values
    return frame_column(df, name, arg, time)


def named_columns(df: pd.DataFrame, names: Any, arg: str) -> pd.DataFrame:
    """The columns ``names`` (one name or a list) as a frame of their
    own, each under its name: a reader for :func:`fit_from_columns`, for
    a ``fit`` that names its covariates by the frame's columns."""
    import pandas as pd

    listed = [names] if isinstance(names, str) else list(names)
    return pd.DataFrame({k: frame_column(df, k, arg) for k in listed})


def float_columns(df: pd.DataFrame, names: Any, arg: str) -> npt.NDArray:
    """The columns ``names`` as a 2-D float array: a reader for
    :func:`fit_from_columns` (a multivariate fit's times, one column per
    series)."""
    time = fit_argument(arg) in _TIME_ARGS
    return frame_columns(df, names, arg, time).astype(float)


def _is_scalar_window(name: str, value: Any) -> bool:
    """Whether ``value`` is a number given for a truncation column
    (``tl_col=0``): every row's, passed to ``fit`` as it is."""
    return name in ("tl_col", "tr_col") and not isinstance(value, str)


def fit_from_columns(
    fitter: Any,
    arguments: Mapping[str, Any],
    method: str = "fit",
    *,
    read: Mapping[str, ColumnReader] | None = None,
    to: Mapping[str, str] | None = None,
    design: bool = False,
    drop_missing: bool = False,
    optional: bool = False,
) -> Any:
    """
    The fit a ``fit_from_df`` makes: ``fitter.fit`` (or ``method``) on
    the columns its arguments name.

    ``arguments`` are the ``fit_from_df``'s own (its ``locals()``,
    called first thing): ``df``, the frame (a Polars or Arrow table is
    converted, :func:`as_pandas`); each ``<name>_col`` (``<name>_cols``
    for several) names the column(s) read for ``fit``'s argument
    ``<name>``, and is skipped when it is ``None`` (a number for a
    truncation, ``tl_col`` or ``tr_col``, is every row's, passed on as
    it is); the ``fit_options``
    mapping (its ``**fit_options``) and every other argument are passed to
    ``fit`` as they are. So a ``fit_from_df`` declares only its
    signature, and what is particular to it:

    read
        A reader ``(df, value, argument) -> array`` for a column argument
        not read as :func:`read_column` reads it (a cause column, a
        scalar truncation, a pair of columns).
    to
        The ``fit`` argument of a column argument not named after it
        (``{"state_col": "s"}``).
    design
        Read the covariates through a design (``Z_cols`` or a
        ``formula``, which is then not passed to ``fit``), as the
        univariate regressions do: the model is given the covariates'
        ``feature_names``, its ``formula`` and the design it predicts
        from a frame by; ``drop_missing`` leaves out the rows with a
        missing covariate, and ``optional`` lets a model without
        covariates (a frailty model's) be fitted with neither.

    Every named column is checked first (:func:`check_columns`), so a
    name that is not a column is refused naming its argument, whichever
    it is; ``fit`` then refuses a column it has no argument for, and an
    option that is also a column (:func:`call_fit`). A covariate
    column's name names its coefficient in an aliasing warning.

    Examples
    --------
    >>> import pandas as pd
    >>> from surpyval.utils.dataframe import fit_from_columns
    >>> class Fitter:
    ...     def fit(self, x, c=None, how="MLE"):
    ...         return x.tolist(), None if c is None else c.tolist(), how
    ...     def fit_from_df(self, df, x_col, c_col=None, how="MLE"):
    ...         return fit_from_columns(self, locals())
    >>> frame = pd.DataFrame({"t": [1.0, 2.0], "flag": [0, 1]})
    >>> Fitter().fit_from_df(frame, "t", c_col="flag")
    ([1.0, 2.0], [0, 1], 'MLE')
    >>> Fitter().fit_from_df(frame, "time")  # doctest: +NORMALIZE_WHITESPACE
    Traceback (most recent call last):
    ...
    ValueError: x_col='time' is not a column of the DataFrame; its columns
    are ['t', 'flag']
    """
    arguments = dict(arguments)
    df = require_frame(arguments["df"])
    readers = dict(read or {})
    renames = dict(to or {})
    columns: dict[str, Any] = {}
    options: dict[str, Any] = {}
    for name, value in arguments.items():
        if name in _NOT_OPTIONS:
            continue
        if name == _PASSED_ON:
            options.update(value)
        elif is_column_argument(name):
            if value is not None:
                columns[name] = value
        else:
            options[name] = value
    check_columns(
        df,
        **{
            name: value
            for name, value in columns.items()
            if name not in readers and not _is_scalar_window(name, value)
            # (a design names its own missing covariates)
            and not (design and name == "Z_cols")
        },
    )
    frame_design = None
    if design:
        # Local import: the regression package imports this module.
        from surpyval.univariate.regression.regression_data import (
            FrameDesign,
        )

        frame_design = FrameDesign(
            df,
            columns.pop("Z_cols", None),
            options.pop("formula", None),
            drop_missing=drop_missing,
            optional=optional,
        )
        df = frame_design.rows
    arrays: dict[str, Any] = {}
    names: dict[str, str] = {}
    for name, value in columns.items():
        key = renames.get(name) or fit_argument(name)
        if _is_scalar_window(name, value):
            arrays[key] = value
        else:
            arrays[key] = readers.get(name, read_column)(df, value, name)
        names[key] = name
    if frame_design is not None:
        if frame_design.Z is not None:
            arrays["Z"] = frame_design.Z
            names["Z"] = "Z_cols"
        return frame_design.fit(
            lambda **kwargs: call_fit(fitter, kwargs, names, options, method),
            **arrays,
        )
    covariates = columns.get("Z_cols")
    if covariates is None or "Z_cols" in readers:
        return call_fit(fitter, arrays, names, options, method)
    # Local import, as above.
    from surpyval.univariate.regression._aliasing import covariate_columns

    listed = [covariates] if isinstance(covariates, str) else list(covariates)
    with covariate_columns(listed):
        return call_fit(fitter, arrays, names, options, method)


def regression_fit_from_df(
    fitter: Any,
    df: pd.DataFrame,
    x_col: str,
    Z_cols: str | list[str],
    columns: dict[str, str | None],
    fit_options: dict[str, Any],
    method: str = "fit",
) -> Any:
    df = require_frame(df)
    arrays = read_columns(df, {"x": x_col, **columns})
    arrays["Z"] = frame_columns(df, Z_cols, "Z_cols").astype(float)
    names = {k: f"{k}_col" for k in arrays} | {"Z": "Z_cols"}
    # An aliasing warning names the columns (#502).
    from surpyval.univariate.regression._aliasing import covariate_columns

    columns_named = [Z_cols] if isinstance(Z_cols, str) else list(Z_cols)
    with covariate_columns(columns_named):
        return call_fit(fitter, arrays, names, fit_options, method)


class RecurrentRegressionDataFrameMixin:
    """``fit_from_df`` for a recurrent-event regression: an event log with
    a column of unit ids and covariate columns."""

    @fitter_method
    @ambiguous_item_ids(
        "a regression's fit_from_df(df, x_col, Z_cols, c_col)", column=True
    )
    @column_arguments("x", "i", "c", "n")
    @takes_unit
    @takes_terminal_column
    def fit_from_df(
        self,
        df: pd.DataFrame,
        x_col: str,
        Z_cols: str | list[str],
        i_col: str | None = None,
        c_col: str | None = None,
        n_col: str | None = None,
        tl_col: str | None = None,
        tr_col: str | None = None,
        **fit_options: Any,
    ) -> Any:
        """
        Fit to an event log held in the columns of a
        :class:`pandas.DataFrame`.

        The column names are passed in place of the arrays :meth:`fit`
        takes, with the names every recurrent and regression
        ``fit_from_df`` uses; every other :meth:`fit` option is passed to
        it unchanged. The columns are handed to :meth:`fit` as they are,
        so the result, and the refusal of a missing value in a unit's
        history, is that of :meth:`fit` on the same arrays.

        Parameters
        ----------
        df : pandas.DataFrame
            The event log.
        x_col : str
            Column of event (and end-of-observation) times.
        Z_cols : str or list of str
            Column(s) of the covariates, constant within a unit, in the
            order of the fitted coefficients.
        i_col : str, optional
            Column of item / unit ids. Defaults to a single item.
        c_col : str, optional
            Column of censoring flags (0 an event, 1 the end of a unit's
            observation).
        n_col : str, optional
            Column of event counts per row.
        tl_col, tr_col : str, optional
            Columns of per-row left / right truncation.
        a_col : str, optional
            Column of terminal flags: 1 where the row's event ended the
            unit's history for good, 0 or blank elsewhere (a blank event
            on a unit's last row is read as 1). It does not change the
            fit: the model's ``notes`` say that each terminal event is
            fitted as an event followed by the end of that unit's
            observation.
        **fit_options
            Every other option of :meth:`fit` (``dist``, ``init``, ...).

        Returns
        -------
        ProportionalIntensityModel
            The model :meth:`fit` returns.

        Raises
        ------
        ValueError
            If ``df`` is not a DataFrame or a name is not one of its
            columns.
        TypeError
            If a column is named with :meth:`fit`'s argument (``c=`` for
            ``c_col=``, ``Z=`` for ``Z_cols=``, ...).

        Examples
        --------
        >>> import pandas as pd
        >>> from surpyval.recurrent import ProportionalIntensityHPP
        >>> log = pd.DataFrame({
        ...     "hours": [120, 380, 610, 700, 90, 200, 330, 400, 520],
        ...     "truck": [1, 1, 1, 1, 2, 2, 2, 2, 2],
        ...     "c": [0, 0, 0, 1, 0, 0, 0, 0, 1],
        ...     "load": [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        ... })
        >>> model = ProportionalIntensityHPP.fit_from_df(
        ...     log, x_col="hours", Z_cols="load", i_col="truck", c_col="c"
        ... )
        >>> model.coeffs.round(4)
        array([0.5849])
        """
        from surpyval.utils.dataframe import as_pandas as _as_pandas

        df = _as_pandas(df)
        refuse_recurrent_column_names(fit_options, "Z")
        columns = {
            "i": i_col,
            "c": c_col,
            "n": n_col,
            "tl": tl_col,
            "tr": tr_col,
        }
        return regression_fit_from_df(
            self, df, x_col, Z_cols, columns, fit_options
        )

    @fitter_method
    @ambiguous_item_ids(
        "a regression's fit_bayes_from_df(df, x_col, Z_cols, c_col)",
        column=True,
    )
    @column_arguments("x", "i", "c", "n")
    @takes_unit
    @takes_terminal_column
    def fit_bayes_from_df(
        self,
        df: pd.DataFrame,
        x_col: str,
        Z_cols: str | list[str],
        i_col: str | None = None,
        c_col: str | None = None,
        n_col: str | None = None,
        tl_col: str | None = None,
        tr_col: str | None = None,
        **fit_options: Any,
    ) -> Any:
        """
        :meth:`fit_bayes` on an event log held in the columns of a
        :class:`pandas.DataFrame`.

        The column names are passed in place of the arrays
        :meth:`fit_bayes` takes, with the names :meth:`fit_from_df` uses;
        every other option of :meth:`fit_bayes` (``priors``, ``method``,
        ``importance``, ``points``, ``baseline``) is passed to it
        unchanged. The columns are handed to :meth:`fit_bayes` as they
        are, so the posterior, and the refusal of a missing value in a
        unit's history, is that of :meth:`fit_bayes` on the same arrays.
        A coefficient is named by its covariate's column in ``priors``
        and in the result.

        Parameters
        ----------
        df : pandas.DataFrame
            The event log.
        x_col : str
            Column of event (and end-of-observation) times.
        Z_cols : str or list of str
            Column(s) of the covariates, constant within a unit, in the
            order of the fitted coefficients.
        i_col : str, optional
            Column of item / unit ids. Defaults to a single item.
        c_col : str, optional
            Column of censoring flags (0 an event, 1 the end of a unit's
            observation).
        n_col : str, optional
            Column of event counts per row.
        tl_col, tr_col : str, optional
            Columns of per-row left / right truncation.
        a_col : str, optional
            Column of terminal flags, as for :meth:`fit_from_df`.
        **fit_options
            Every other option of :meth:`fit_bayes`.

        Returns
        -------
        surpyval.recurrent.bayes.BayesianProportionalIntensity
            The posterior :meth:`fit_bayes` returns.

        Examples
        --------
        >>> import pandas as pd
        >>> import surpyval as sp
        >>> from surpyval.recurrent import ProportionalIntensityHPP
        >>> log = pd.DataFrame({
        ...     "hours": [120, 380, 610, 700, 90, 200, 330, 400, 520],
        ...     "truck": [1, 1, 1, 1, 2, 2, 2, 2, 2],
        ...     "c": [0, 0, 0, 1, 0, 0, 0, 0, 1],
        ...     "load": [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        ... })
        >>> model = ProportionalIntensityHPP.fit_bayes_from_df(
        ...     log, x_col="hours", Z_cols="load", i_col="truck",
        ...     c_col="c", priors={"load": sp.prior.between(-2.0, 2.0)})
        >>> model.method
        'grid'
        """
        from surpyval.utils.dataframe import as_pandas as _as_pandas

        df = _as_pandas(df)
        refuse_recurrent_column_names(fit_options, "Z")
        columns = {
            "i": i_col,
            "c": c_col,
            "n": n_col,
            "tl": tl_col,
            "tr": tr_col,
        }
        return regression_fit_from_df(
            self, df, x_col, Z_cols, columns, fit_options, "fit_bayes"
        )


class RegressionDataFrameMixin:
    """``fit_from_df`` for the survival trees and forest: covariate
    columns or a formula, and the univariate time columns."""

    @fitter_method
    @column_arguments("x", "c", "n", "xl", "xr", "tl", "tr", "e")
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
        e_col: str | None = None,
        **fit_options: Any,
    ) -> Any:
        """
        Fit to data held in the columns of a :class:`pandas.DataFrame`.

        The column names are passed in place of the arrays :meth:`fit`
        takes, with the names of every regression ``fit_from_df``; every
        other :meth:`fit` option is passed to it unchanged. The columns
        are handed to :meth:`fit` as they are, so the result, and the
        treatment of a missing covariate, is that of :meth:`fit` on the
        same arrays. The fitted model keeps the covariate names as
        ``feature_names`` (and the ``formula``): its split descriptions
        and feature importances are named by them, and it predicts from a
        DataFrame by them.

        Parameters
        ----------
        df : pandas.DataFrame
            The data.
        x_col : str, optional
            Column of observed times. Required unless ``xl_col`` and
            ``xr_col`` are given.
        Z_cols : str or list of str, optional
            Column(s) of the covariates, in the order :meth:`fit` reads
            them (the columns of ``Z``). Exactly one of ``Z_cols`` and
            ``formula`` must be given.
        c_col : str, optional
            Column of censoring flags.
        n_col : str, optional
            Column of counts.
        tl_col, tr_col : str, optional
            Columns of left / right truncation.
        xl_col, xr_col : str, optional
            Columns of the left and right ends of each observation's
            interval, in place of ``x_col`` (with ``c_col`` giving the
            censoring of each row, as for :meth:`fit` with ``xl``/``xr``).
            Given with ``x_col``, each row is an exact time in ``x_col``
            or a range in these, the other blank.
        formula : str, optional
            A ``formulaic`` formula for the covariates, e.g.
            ``"age + C(sex)"``, as for the regression models'
            ``fit_from_df``: categoricals get reference-level columns and
            the intercept is dropped. Its columns are the features.
        e_col : str, optional
            Column of the cause of each failure, a blank cell for a
            right-censored row, passed to :meth:`fit` as ``e`` (a
            ``SurvivalTree`` grown with causes; a model whose ``fit`` takes
            no ``e`` refuses it).
        **fit_options
            Every other option of :meth:`fit`.

        Returns
        -------
        model
            The model :meth:`fit` returns, with ``feature_names`` (and
            ``formula``) set.

        Raises
        ------
        ValueError
            If ``df`` is not a DataFrame, a name is not one of its
            columns, or the times or covariates are not given exactly
            once.

        Examples
        --------
        >>> import numpy as np
        >>> import pandas as pd
        >>> from surpyval.ml import SurvivalTree
        >>> rng = np.random.default_rng(0)
        >>> df = pd.DataFrame({"z": rng.uniform(0, 1, 60)})
        >>> df["x"] = rng.weibull(2, 60) * np.where(df["z"] > 0.5, 5, 20)
        >>> tree = SurvivalTree.fit_from_df(
        ...     df, x_col="x", Z_cols="z", random_state=0
        ... )
        >>> tree.sf(10.0, [[0.2], [0.8]]).round(3)
        array([0.486, 0.029])
        >>> tree.feature_names
        ['z']
        >>> tree.sf(10.0, pd.DataFrame({"z": [0.2, 0.8]})).round(3)
        array([0.486, 0.029])
        """
        df = require_frame(df)
        if (Z_cols is None) == (formula is None):
            raise ValueError(
                "Give the covariates exactly once: as `Z_cols` (columns) "
                "or as `formula`"
            )
        df, x_col, xl_col, xr_col = exact_or_range_frame(
            df, x_col, xl_col, xr_col, c_col
        )
        intervals = xl_col is not None or xr_col is not None
        if (x_col is not None) == intervals or (
            intervals and (xl_col is None or xr_col is None)
        ):
            raise ValueError(
                "Give the times exactly once: as `x_col`, or as the "
                "interval ends `xl_col` and `xr_col` together"
            )
        columns = {
            "x": x_col,
            "xl": xl_col,
            "xr": xr_col,
            "c": c_col,
            "n": n_col,
            "tl": tl_col,
            "tr": tr_col,
        }
        arrays = read_columns(df, columns)
        if e_col is not None:
            arrays["e"] = cause_column(df, e_col)
        model_spec = None
        if Z_cols is not None:
            names = [Z_cols] if isinstance(Z_cols, str) else list(Z_cols)
            Z = frame_columns(df, names, "Z_cols").astype(float)
        else:
            # Local import: the regression package imports this module.
            from surpyval.univariate.regression.regression_data import (
                design_matrix_from_df,
            )

            Z, names, model_spec = design_matrix_from_df(df, None, formula)
        # A DataFrame Z: ``fit`` keeps its column names as feature_names.
        import pandas as pd

        arrays["Z"] = pd.DataFrame(np.asarray(Z, dtype=float), columns=names)
        arg_names = {k: f"{k}_col" for k in arrays} | {
            "Z": "Z_cols" if formula is None else "formula"
        }
        model = call_fit(self, arrays, arg_names, fit_options)
        model.formula = formula
        model._model_spec = model_spec
        return model


def cause_column(df: pd.DataFrame, e_col: str) -> npt.NDArray:
    """The column of causes, a blank / NaN cell read as ``None`` (a
    censored row), as ``CompetingRisksProportionalHazards.fit_from_df``
    reads it."""
    e = frame_column(df, e_col, "e_col").astype(object).copy()
    e[[is_missing_event(v) for v in e]] = None
    return e
