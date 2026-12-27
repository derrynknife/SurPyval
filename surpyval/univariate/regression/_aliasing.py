"""Covariate columns a regression cannot estimate: aliased coefficients
(#476).

A constant column (where the model already has an intercept, or within
each stratum of a stratified Cox fit) or a column that is a linear
combination of others leaves the likelihood flat along some combination
of the coefficients, so their separate values are not determined. The
fits used to accept such data: a Cox coefficient ran off to 5.5e14 and
every prediction was nan, and the parametric fits split the effect
between the collinear columns wherever their optimiser stopped, silently.

As R's ``coxph`` and ``lm`` do, such a coefficient is *aliased*: the fit
runs on the other columns, reports ``nan`` for it (its standard error and
p-value too), predicts as though it were 0, and says so with one warning
naming the columns. The columns are taken in order, so it is the later of
two collinear columns that is aliased, as in R.
"""

import contextlib
import contextvars
import functools
import inspect
import warnings
from collections.abc import Callable, Iterator
from typing import Any, NamedTuple, TypeVar

import numpy as np
import numpy.typing as npt

from surpyval.utils.warnings import caller_stacklevel

#: ``(names, quiet)`` for the fit in progress: the names of the columns of
#: ``Z`` (from ``fit_from_df``) for the warning, and the columns it need
#: not name because the caller has warned of them already (a formula's
#: declared level with no rows, #377).
_COLUMNS: contextvars.ContextVar = contextvars.ContextVar(
    "surpyval_covariate_columns", default=(None, ())
)

#: ``{term: its columns' names}`` of the formula of the fit in progress.
_TERMS: contextvars.ContextVar = contextvars.ContextVar(
    "surpyval_formula_terms", default=None
)

#: Where set (a list), :func:`warn_aliased` records ``(columns, how)``
#: there instead of warning: a model fitted as several fits of the same
#: covariates (one per cause) warns once, for all of them.
_COLLECT: contextvars.ContextVar = contextvars.ContextVar(
    "surpyval_aliased_collect", default=None
)

_EPS = float(np.finfo(float).eps)
#: How many times the last digits of the numbers it is found from a
#: remainder can be, and be their rounding: some for the numbers as given (a
#: sum rounded once or twice) and some for the arithmetic here.
_DIGITS = 16.0
#: The least eigenvalue of the scaled information that a fit can solve with:
#: its inverse keeps two digits.
_SOLVED = 100.0 * _EPS

F = TypeVar("F", bound=Callable[..., Any])


@contextlib.contextmanager
def collect_aliased() -> Iterator[list]:
    """Collect the aliasing warnings of the fits inside the block, to be
    given as one with :func:`warn_collected`."""
    found: list = []
    token = _COLLECT.set(found)
    try:
        yield found
    finally:
        _COLLECT.reset(token)


def warn_collected(found: list, where: str) -> None:
    """One warning for the aliased columns ``found`` by
    :func:`collect_aliased` (their union), saying ``where`` (e.g. "in the
    fits of causes 'a' and 'b'")."""
    if not found:
        return
    columns = sorted({j for cols, _ in found for j in cols})
    warn_aliased(columns, f"{found[0][1]}, {where}")


@contextlib.contextmanager
def covariate_columns(
    names: "list[str] | None", Z: Any = None, model_spec: Any = None
) -> Iterator[None]:
    """Name the columns of ``Z`` for an aliasing warning raised inside the
    block (``fit_from_df`` wraps its call to ``fit`` in this). Where the
    formula's ``model_spec`` recorded a declared level with no rows (#377)
    -- warned of already, and arriving as a column of zeros -- the
    all-zero columns of ``Z`` are left out of the warning."""
    quiet: tuple = ()
    states = getattr(model_spec, "encoder_state", None) or {}
    if Z is not None and any(
        "empty_levels" in state for _, state in states.values()
    ):
        Z_arr = np.asarray(Z, dtype=float)
        if Z_arr.ndim == 2 and Z_arr.shape[0] > 0:
            quiet = tuple(np.flatnonzero(np.all(Z_arr == 0, axis=0)))
    token = _COLUMNS.set((None if names is None else list(names), quiet))
    terms = _TERMS.set(formula_terms(names, model_spec))
    try:
        yield
    finally:
        _TERMS.reset(terms)
        _COLUMNS.reset(token)


def formula_terms(
    names: "list[str] | None", model_spec: Any
) -> "dict[str, list[str]] | None":
    """The columns each term of a formula has among ``names`` (a category's
    are one per level but one), or ``None`` without a formula."""
    structure = getattr(model_spec, "structure", None)
    if names is None or structure is None:
        return None
    known = {str(name) for name in names}
    terms = {
        str(term): [str(c) for c in columns if str(c) in known]
        for term, _, columns in structure
    }
    return {term: columns for term, columns in terms.items() if columns}


def fit_terms() -> "dict[str, list[str]] | None":
    """The terms of the formula of the fit in progress, each with the names
    of its columns, or ``None`` where it has no formula."""
    return _TERMS.get()


def fit_columns() -> "list[str] | None":
    """The names of the columns of ``Z`` for the fit in progress (set by
    :func:`covariate_columns`: ``fit_from_df``, a formula, or a DataFrame
    ``Z``, :func:`dataframe_covariates`), or ``None``; they name the
    coefficients (#614)."""
    names, _ = _COLUMNS.get()
    return None if names is None else [str(name) for name in names]


def dataframe_covariates(fit: F) -> F:
    """Decorate a regression ``fit`` so that a :class:`pandas.DataFrame`
    ``Z`` is fitted as ``fit_from_df`` fits its columns (#614): as its
    values, with its column names naming the coefficients
    (:func:`fit_columns`) and an aliasing warning's columns, and kept as
    the model's ``feature_names``, by which it then reads a DataFrame of
    new covariates. Any other ``Z`` is passed as it is."""
    signature = inspect.signature(fit)

    @functools.wraps(fit)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        try:
            bound = signature.bind_partial(*args, **kwargs)
        except TypeError:
            # The fit's own refusal of a wrong argument
            return fit(*args, **kwargs)
        Z = bound.arguments.get("Z")
        if Z is None or type(Z).__name__ != "DataFrame":
            return fit(*args, **kwargs)
        from surpyval.utils.covariates import numeric_columns

        names = [str(column) for column in Z.columns]
        try:
            # C order, as an array Z is: the fit is then the array's,
            # to the last digit
            values = np.ascontiguousarray(Z.to_numpy(dtype=float))
        except (ValueError, TypeError):
            # Names the columns that are not numeric
            numeric_columns(Z, list(dict.fromkeys(Z.columns)))
            raise
        bound.arguments["Z"] = values
        with covariate_columns(names):
            model = fit(*bound.args, **bound.kwargs)
        if getattr(model, "feature_names", None) is None:
            try:
                model.feature_names = names
            except AttributeError:
                pass
        return model

    return wrapper  # type: ignore[return-value]


def _last_digits(Z: npt.NDArray) -> npt.NDArray:
    """What a last digit of each column of ``Z`` is, as a share of its size:
    that of a double, or of a single where the numbers are singles
    (``float32``, made doubles since). A copy in other units is then a
    combination only to a single's rounding. Any number of few binary digits
    is a single too: a year, the square of one given in halves or quarters,
    and a reading in 128ths of a degree are exact and stay doubles."""
    few = np.all(16.0 * Z == np.round(16.0 * Z), axis=0)
    # (four of a single's 24 binary digits unused in every number: rounding to
    # one uses them all)
    with np.errstate(all="ignore"):
        grid = 2.0 ** (20.0 - np.ceil(np.log2(np.max(np.abs(Z), axis=0))))
        few |= np.all(grid * Z == np.round(grid * Z), axis=0)
    with np.errstate(over="ignore"):
        single = np.all(Z == Z.astype(np.float32), axis=0) & ~few
    return np.where(single, float(np.finfo(np.float32).eps), _EPS)


def constant_columns(
    Z: npt.ArrayLike, groups: "npt.ArrayLike | None" = None
) -> npt.NDArray:
    """Mask of the columns of ``Z`` that are constant within every group
    of ``groups`` (the whole of ``Z`` when ``None``), to rounding: their
    range in each group is within a few of the last digits of their largest
    magnitude, however many rows there are."""
    Z = np.atleast_2d(np.asarray(Z, dtype=float))
    size = np.max(np.abs(Z), axis=0) if Z.size else np.zeros(Z.shape[1])
    tol = _DIGITS * _EPS * size
    if groups is None:
        return (
            np.ptp(Z, axis=0) <= tol if Z.size else np.ones(Z.shape[1], bool)
        )
    groups = np.asarray(groups)
    out = np.ones(Z.shape[1], dtype=bool)
    for g in np.unique(groups):
        out &= np.ptp(Z[groups == g], axis=0) <= tol
    return out


class Rows(NamedTuple):
    """The covariate rows that an information matrix is summed from
    (:func:`aliased_columns`)."""

    #: The covariates as given: their size says what their last digit is.
    Z: npt.NDArray
    #: The group of each row, where the model has an intercept in each (a
    #: baseline for each stratum, say); one for them all where ``None``.
    groups: "npt.NDArray | None" = None
    #: Whether there is an intercept at all.
    intercept: bool = True
    #: Columns of the model's own, which come before those of ``Z``.
    beside: "npt.NDArray | None" = None


def _less_group_means(
    Z: npt.NDArray, groups: "npt.NDArray | None"
) -> npt.NDArray:
    """``Z`` less the mean of each group, taken from one of its rows first,
    so that rows that are alike are left with exactly the same."""
    if groups is None:
        away = Z - Z[0]
        return away - away.mean(axis=0)
    _, first, at = np.unique(groups, return_index=True, return_inverse=True)
    at = np.ravel(at)
    away = Z - Z[first[at]]
    size = np.bincount(at)
    for j in range(Z.shape[1]):
        away[:, j] -= (np.bincount(at, weights=away[:, j]) / size)[at]
    return away


class _Residuals:
    """The columns of ``rows`` at ``at``, taken in order, each asked whether
    it adds to those kept before it (:meth:`adds`)."""

    def __init__(self, rows: Rows, at: npt.NDArray) -> None:
        Z = np.asarray(rows.Z, dtype=float)[:, at]
        self.first = 0
        if rows.beside is not None:
            self.first = rows.beside.shape[1]
            Z = np.column_stack([rows.beside, Z])
        # What a last digit of each column is
        self.size = np.max(np.abs(Z), axis=0) * _last_digits(Z)
        self.C = _less_group_means(Z, rows.groups) if rows.intercept else Z
        self.Q = np.zeros((len(Z), 0))
        self.R = np.zeros((0, 0))
        self.sizes = np.zeros(0)
        for j in range(self.first):
            self._adds(j)

    def adds(self, k: int) -> bool:
        """Whether column ``k`` is more than a combination of the columns
        kept so far, which it then joins."""
        return self._adds(self.first + k)

    def _adds(self, j: int) -> bool:
        column = self.C[:, j]
        left, on = column, np.zeros(self.Q.shape[1])
        for _ in range(2):
            # (twice: the first leaves a share of the column's own rounding)
            step = self.Q.T @ left
            left, on = left - self.Q @ step, on + step
        by = np.linalg.solve(self.R, on) if on.size else on
        # Each entry is known to its last digit, and so is that of each
        # column it is made of, times the share it has in it
        rounding = float(self.size[j] + np.abs(by) @ self.sizes)
        if not np.max(np.abs(left)) > _DIGITS * rounding:
            return False
        length = float(np.linalg.norm(left))
        self.Q = np.column_stack([self.Q, left / length])
        self.R = np.block(
            [[self.R, on[:, None]], [np.zeros((1, on.size)), length]]
        )
        self.sizes = np.append(self.sizes, self.size[j])
        return True


def aliased_columns(
    gram: npt.ArrayLike,
    rows: "Rows | npt.NDArray",
    constant: npt.NDArray,
    spread: "npt.ArrayLike | None" = None,
) -> npt.NDArray:
    """The indices of the aliased columns.

    ``gram`` is the ``p x p`` information the fit has about the
    coefficients: the Gram matrix of the centred covariates for a
    parametric model, the risk-set covariance summed over the event times
    (the information at ``beta = 0``) for Cox. ``rows`` are the covariates
    it is summed from, as given (:class:`Rows`; an array alone is of a model
    with one intercept). ``constant`` marks the columns aliased outright
    (:func:`constant_columns`). The others are scaled by their ``spread``
    (default the diagonal of ``gram``) so that the units of a column do
    not matter, and then taken in order, each kept only if it adds to
    the columns kept before it.

    Whether it does is asked of the rows. In ``gram`` they are squared, and
    half the digits are lost: the cube of a year is 2e-6 of itself away
    from a combination of the year and its square, and 5e-12 there. So the
    column is a combination of the others where what they leave of it, row
    by row, is no more than the last digits of the numbers it was found
    from (:class:`_Residuals`), whatever the number of rows. ``gram`` has
    its say too, as a fit solves with it: a column whose addition leaves its
    least eigenvalue below ``_SOLVED`` cannot be told from a combination
    by the fit (a fifth power of a year), unless those before had left it
    there, nor can one that varies only
    where the likelihood does not look.

    The rows are asked only where ``gram`` is near singular, or a column is
    so far from 0 that its last digit is not small beside its spread.
    """
    gram = np.atleast_2d(np.asarray(gram, dtype=float))
    constant = np.asarray(constant, dtype=bool)
    if not isinstance(rows, Rows):
        rows = Rows(rows)
    p = gram.shape[0]
    rest = np.flatnonzero(~constant)
    if rest.size == 0:
        return np.arange(p)
    scale = np.diag(gram) if spread is None else np.asarray(spread, float)
    scale = scale[rest]
    good = np.isfinite(scale) & (scale > 0)
    aliased: list[int] = np.flatnonzero(constant).tolist()
    aliased += rest[~good].tolist()
    rest = rest[good]
    if rest.size == 0:
        return np.array(sorted(aliased), dtype=int)
    root = np.sqrt(scale[good])
    G = gram[np.ix_(rest, rest)] / np.outer(root, root)
    if not np.all(np.isfinite(G)):
        return np.array(sorted(aliased), dtype=int)
    G = 0.5 * (G + G.T)
    eig = np.linalg.eigvalsh(G)
    top = float(eig[-1])
    if top <= 0:
        return np.array(sorted(aliased + rest.tolist()), dtype=int)
    Z = np.asarray(rows.Z, dtype=float)[:, rest]
    with np.errstate(divide="ignore", invalid="ignore"):
        digit = float(
            np.max(
                np.max(np.abs(Z), axis=0) / np.std(Z, axis=0) * _last_digits(Z)
            )
        )
    # The most that rounding can leave of a zero eigenvalue: of the sums,
    # and of the rows themselves
    doubt = max(_SOLVED, len(Z) * _EPS, rest.size * (_DIGITS * digit) ** 2)
    # (``spread`` can be far more than ``gram`` sees, as with strata at very
    # different levels: ``top`` is then far below 1, and the rounding is not)
    if eig[0] > max(top, 1.0) * doubt:
        return np.array(sorted(aliased), dtype=int)
    residuals = _Residuals(rows, rest)
    kept: list[int] = []
    before = top
    for k in range(rest.size):
        trial = kept + [k]
        least = float(np.min(np.linalg.eigvalsh(G[np.ix_(trial, trial)])))
        # The least eigenvalue falls a little with any column. Where those
        # before left it near the limit, one that hardly moves it is not the
        # one to blame
        solved = least > min(
            top * _SOLVED, max(before / 2, top * _SOLVED / 10)
        )
        if solved and residuals.adds(k):
            kept, before = trial, least
        else:
            aliased.append(int(rest[k]))
    return np.array(sorted(aliased), dtype=int)


def describe_columns(columns: "npt.ArrayLike") -> str:
    """``"7"``, or ``"7 ('prio')"`` when the columns are named."""
    names, _ = _COLUMNS.get()
    out = []
    for j in np.asarray(columns, dtype=int).tolist():
        if names is not None and j < len(names):
            out.append(f"{j} ({names[j]!r})")
        else:
            out.append(str(j))
    return ", ".join(out)


def warn_aliased(columns: "npt.ArrayLike", how: str) -> None:
    """One warning naming the aliased ``columns`` of ``Z``; ``how`` says
    in what sense they are redundant for this model."""
    _, quiet = _COLUMNS.get()
    shown = [j for j in np.asarray(columns, int).tolist() if j not in quiet]
    if not shown:
        return
    collector = _COLLECT.get()
    if collector is not None:
        collector.append((shown, how))
        return
    warnings.warn(
        "Covariate column(s) {} of Z cannot be estimated: {}. Their "
        "coefficients are aliased -- reported as nan, with nan standard "
        "errors and p-values, as R reports NA -- and the model is fitted "
        "on the other columns, whose estimates are unaffected; "
        "predictions take an aliased coefficient as 0. Remove the "
        "column(s) from Z to fit without this warning.".format(
            describe_columns(shown), how
        ),
        UserWarning,
        stacklevel=caller_stacklevel(),
    )


def aliased_bound(
    model: Any,
    name: str,
    bound: str,
    check: "Callable[[], Any] | None" = None,
) -> Any:
    """``param_cb``'s answer on a coefficient the fit aliased, or ``None``
    for any other parameter. An aliased coefficient was not estimated --
    the fit reports it as ``nan`` and lists its column in
    ``model.aliased`` -- so it has no bound by any method: ``nan`` on
    each side asked for (``bound``), with one warning that says so and
    what to do, the same whatever ``method``. Called by each
    regression's ``param_cb`` once ``name``, ``bound`` and ``method`` are
    checked (a method the model does not offer is refused by name first,
    aliased coefficient or not) and before any method runs, so no
    method's own nan (a Wald variance, a held parameter's profile,
    bootstrap refits with no value) answers in its place. The caller
    gives a one-sided answer the shape its methods give (this returns a
    length-1 array).

    ``check`` is called first on an aliased coefficient, and only there:
    it refuses what the asked method refuses on an estimated one (an
    ``n_boot`` or a seed that is not one, data the model does not keep),
    in the method's own words, with nothing refitted (#1985). A
    ``param_cb`` with such a method passes it.

    Which parameters are aliased coefficients: a model that can report
    another parameter as ``nan`` names them exactly, by the columns in
    ``aliased``, with ``_aliased_parameters()`` (``JointFrailty``, whose
    ``alpha`` is ``nan`` when ``theta`` is estimated at 0; also the
    shared frailty and discrete-time models, whose layout fixes it).
    ``BinomialRegression`` maps its index to the column itself. Elsewhere a
    parameter is taken by its value: the models differ in how a
    coefficient's name maps to a column of ``Z`` (by position after the
    baseline parameters, per cause, per submodel, or by a data frame's
    column names), and their fits put ``nan`` in ``params`` only at the
    coefficients of the columns they list in ``aliased`` (each model's
    ``expand`` of the kept columns' estimates). A parameter held
    ``fixed`` is left to the method, and a non-finite variance or a
    failed search is not a ``nan`` estimate, so neither is taken for
    aliasing."""
    if not _is_aliased(model, name):
        return None
    if check is not None:
        check()
    return not_estimated_bound(name, bound)


def _is_aliased(model: Any, name: str) -> bool:
    """Whether the parameter ``name`` is a coefficient the fit aliased,
    found as :func:`aliased_bound` says."""
    aliased = getattr(model, "aliased", None)
    if aliased is None or np.size(aliased) == 0:
        return False
    names = list(model.parameter_names)
    params = np.ravel(np.asarray(model.params, dtype=float))
    if params.size != len(names):
        return False
    exact = getattr(model, "_aliased_parameters", None)
    if callable(exact):
        return name in exact()
    return bool(np.isnan(params[names.index(name)])) and name not in (
        getattr(model, "fixed", None) or ()
    )


def aliased_rows(model: Any, out: Any, names: "list[str]") -> Any:
    """``param_cb(name=None)``'s table ``out`` (a row per name of
    ``names``, the model's ``parameter_names``) with the rows of the
    coefficients the fit aliased (found as :func:`aliased_bound` finds
    them) set to ``nan``, and one warning naming them
    (:func:`warn_not_estimated`); ``out`` unchanged, and no warning,
    where none is aliased."""
    rows = [k for k, name in enumerate(names) if _is_aliased(model, name)]
    if not rows:
        return out
    out = np.array(out, dtype=float)
    out[rows] = np.nan
    warn_not_estimated([names[k] for k in rows])
    return out


def not_estimated_bound(name: str, bound: str) -> Any:
    """The bound on the coefficient ``name``, which the caller knows the
    fit aliased: ``nan`` on each side asked for (``bound``; a length-1
    array one-sided), with :func:`aliased_bound`'s one warning. For a
    model whose aliased coefficients :func:`aliased_bound` cannot find in
    ``parameter_names`` and ``params`` (a coefficient bounded at a
    quantile level, or one kept apart from the baseline's ``params``)."""
    warn_not_estimated([name])
    return np.full(2 if bound == "two-sided" else 1, np.nan)


def warn_not_estimated(names: "list[str]") -> None:
    """One warning that the coefficients ``names``, which the fit
    aliased, have no confidence bound by any method and are answered
    with ``nan``: for one coefficient asked by name
    (:func:`aliased_bound`), or for the aliased rows of a table of every
    coefficient's bounds, which the caller sets to ``nan``. Nothing for
    no names."""
    names = list(names)
    if not names:
        return
    if len(names) == 1:
        text = (
            "The coefficient {!r} was not estimated: its covariate column "
            "is aliased (constant, or a combination of the other columns; "
            "see model.aliased), so the data say nothing about it and it "
            "has no confidence bound by any method. nan is returned. "
            "Remove the column from Z, or combine it with the columns it "
            "repeats, and refit to bound the other coefficients without "
            "this warning.".format(names[0])
        )
    else:
        text = (
            "The coefficients {} were not estimated: their covariate "
            "columns are aliased (constant, or combinations of the other "
            "columns; see model.aliased), so the data say nothing about "
            "them and they have no confidence bound by any method. nan is "
            "returned for each. Remove the columns from Z, or combine them "
            "with the columns they repeat, and refit to bound the other "
            "coefficients without this warning.".format(
                ", ".join(repr(name) for name in names)
            )
        )
    warnings.warn(text, UserWarning, stacklevel=caller_stacklevel())


def expand(values: npt.ArrayLike, kept: npt.NDArray, p: int) -> Any:
    """``values`` for the ``kept`` columns placed in a length-``p`` vector
    with ``nan`` at the aliased ones."""
    out = np.full(p, np.nan)
    out[kept] = np.asarray(values, dtype=float)
    return out
