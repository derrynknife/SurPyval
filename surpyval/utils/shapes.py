"""Shape in, shape out: the query-shape rule of every model function.

A function evaluated at query points -- times ``x``, or probabilities
for ``qf`` -- returns a result of the query's shape (Design Principles,
principle 7):

- a scalar query (a Python number or a 0-d array) gives a numpy scalar;
- a 1-D query (list, tuple or array) gives a 1-D array of its length,
  and a 2-D query an array of its 2-D shape;
- an empty query gives an empty array of its shape.

A confidence bound adds its own trailing axis: a two-sided bound has
shape ``query_shape + (2,)`` (``[lower, upper]`` on the last axis), a
one-sided bound ``query_shape``.

Most functions are written for a flat 1-D array of points. Rather than
each handling the other shapes, :func:`flatten_query` hands them the
flat array and a function restoring the query's shape to the result,
and :func:`keeps_query_shape` does the same for a method whose first
argument is the query.
"""

import functools
import inspect
from collections.abc import Callable
from typing import Any, TypeVar

import numpy as np
import numpy.typing as npt

from surpyval.utils.certain import asking, is_a_bound
from surpyval.utils.warnings import ignoring_warnings

F = TypeVar("F", bound=Callable[..., Any])


def numeric_array(x: Any, name: str = "x") -> npt.NDArray:
    """``x`` (a query, or an array of data) as a float array. One that is
    not numbers is refused naming the argument, ``name`` (principle 2); it
    was numpy's bare "could not convert string to float: 'a'".

    Examples
    --------
    >>> from surpyval.utils.shapes import numeric_array
    >>> numeric_array(["1", 2.5])
    array([1. , 2.5])
    >>> numeric_array(["a", 2.5], "p")
    Traceback (most recent call last):
    ...
    ValueError: 'p' must be numbers (or strings of numbers); got ['a', 2.5].
    >>> numeric_array([[1, 2], [3]], "x")
    Traceback (most recent call last):
    ...
    ValueError: 'x' must be a regular array, every row the same length; got [[1, 2], [3]].
    """  # noqa: E501
    try:
        return np.asarray(x, dtype=float)
    except (TypeError, ValueError) as error:
        shown = repr(x.tolist() if isinstance(x, np.ndarray) else x)
        if len(shown) > 60:
            shown = shown[:57] + "..."
        if "inhomogeneous" in str(error):
            raise ValueError(
                f"'{name}' must be a regular array, every row the same "
                f"length; got {shown}."
            ) from None
        raise ValueError(
            f"'{name}' must be numbers (or strings of numbers); got {shown}."
        ) from None


def flatten_query(
    x: npt.ArrayLike, point_ndim: int = 0, name: str = "x"
) -> "tuple[npt.NDArray, Callable[..., Any]]":
    """
    The query as a flat array of points, and a function giving a result
    computed on that array the query's shape.

    Parameters
    ----------
    x : array_like
        The query: a scalar, or an array of any shape.
    point_ndim : int, optional
        The number of trailing axes that make up one point: 0 (the
        default) for times or probabilities, 1 for a copula, whose
        points are ``(x1, x2)`` pairs, so an ``(m, 2)`` query is ``m``
        points and a ``(2,)`` query is one.
    name : str, optional
        The name of the query argument, for the refusal of a query that
        is not numbers.

    Returns
    -------
    flat : ndarray
        The points as a float array of shape ``(n,)`` (``(n, 2)`` for a
        copula's pairs).
    restore : callable
        ``restore(result, axis=0)`` takes a result with one entry per
        point on its axis ``axis`` (the first by default; any other axes
        are its own, such as the ``[lower, upper]`` of a two-sided bound,
        or the covariate rows of a survival tree's grid, whose points are
        on the last axis) and gives it the query's shape in place of that
        axis: a numpy scalar for a scalar query. A result whose axis is
        not one per point (a regression model evaluated at one time for
        several covariate rows, say) is returned unchanged.

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval.utils.shapes import flatten_query
    >>> flat, restore = flatten_query([[1, 2], [3, 4]])
    >>> flat
    array([1., 2., 3., 4.])
    >>> restore(flat ** 2)
    array([[ 1.,  4.],
           [ 9., 16.]])
    >>> flat, restore = flatten_query(3)
    >>> restore(flat * 2)
    np.float64(6.0)
    >>> restore(np.array([[0.1, 0.9]]))  # a two-sided bound at one point
    array([0.1, 0.9])
    """
    # A duration would be read in its storage ticks (#480)
    from surpyval.utils import refuse_time_values

    refuse_time_values(x, name)
    arr = numeric_array(x, name)
    if point_ndim and arr.shape == (0,):
        # ``[]``: no points, not one point of no coordinates
        shape, flat = arr.shape, arr.reshape((0,) * (point_ndim + 1))
    elif point_ndim:
        shape = arr.shape[: arr.ndim - point_ndim]
        # (not -1, which cannot be worked out with no coordinates)
        count = int(np.prod(shape))
        flat = arr.reshape((count,) + arr.shape[arr.ndim - point_ndim :])
    else:
        shape = arr.shape
        flat = arr.reshape(-1)
    n = flat.shape[0]

    def restore(result: Any, axis: int = 0) -> Any:
        out = np.asarray(result)
        if out.ndim == 0:
            # One value for every point (a constant): the query's shape.
            out = np.broadcast_to(out, shape).copy()
        else:
            ax = axis % out.ndim
            if out.shape[ax] != n:
                return result
            out = out.reshape(out.shape[:ax] + shape + out.shape[ax + 1 :])
        return out[()] if out.ndim == 0 else out

    return flat, restore


def _plain(value: Any) -> str:
    """A number as the user would write it (no numpy repr)."""
    try:
        return f"{float(value):g}"
    except (TypeError, ValueError):
        return repr(value)


def keeps_query_shape(
    method: "F | None" = None, *, point_ndim: int = 0
) -> Any:
    """
    Decorate a method whose first argument is the query so that it sees
    the query flat (see :func:`flatten_query`) and its result has the
    query's shape. The query may be passed by position or by name.
    ``point_ndim`` is as for :func:`flatten_query`: use
    ``@keeps_query_shape(point_ndim=1)`` for a copula's ``(x1, x2)``
    points.

    The wrapper is one more frame between a warning raised in the method
    and the caller: a warning meant for the caller's line needs a
    ``stacklevel`` one higher than without it (3 raised in the method
    itself).

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval.utils.shapes import keeps_query_shape
    >>> class Model:
    ...     @keeps_query_shape
    ...     def sf(self, x):
    ...         return np.exp(-np.atleast_1d(x))
    >>> Model().sf(0.0)
    np.float64(1.0)
    >>> Model().sf(x=[[0.0], [0.0]])
    array([[1.],
           [1.]])
    """

    def decorate(method: F) -> F:
        signature = inspect.signature(method)
        names = list(signature.parameters)
        noted = is_a_bound(method.__name__)
        name = names[1]
        # where the covariate rows are, among what follows the query
        z_at = names.index("Z") - 2 if "Z" in names[2:] else None

        @functools.wraps(method)
        def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
            if args:
                x, args = args[0], args[1:]
            elif name in kwargs:
                x = kwargs.pop(name)
            else:
                # No query: the method's own default, or its own error.
                return method(self, *args, **kwargs)
            if x is None:
                # A query left to its default (the fitted times, say).
                return method(self, x, *args, **kwargs)
            if point_ndim and args and np.ndim(x) == 0:
                # A point's coordinates given as separate arguments,
                # ``sf(50, 20)``: Python's "takes 2 positional arguments
                # but 3 were given" did not say how to pass them (#663).
                point = ", ".join(_plain(v) for v in (x, *args))
                raise TypeError(
                    f"{method.__name__}() takes the points as one array, a "
                    "row per point and a column per series: "
                    f"{method.__name__}([[{point}]]), not "
                    f"{method.__name__}({point})."
                )
            flat, restore = flatten_query(x, point_ndim, name)
            # A row-by-time grid has its points on the last axis.
            axis = -1 if kwargs.get("grid") else 0

            if flat.shape[0] == 0:

                def call(points: npt.NDArray) -> Any:
                    rest, named = args, kwargs
                    if len(points) and z_at is not None:
                        # (a table of no rows has none for the one point)
                        if "Z" in kwargs:
                            named = {**kwargs, "Z": _a_row(kwargs["Z"])}
                        elif len(args) > z_at:
                            row = _a_row(args[z_at])
                            rest = (*args[:z_at], row, *args[z_at + 1 :])
                    return method(self, points, *rest, **named)

                return restore(_of_no_points(call, flat, axis), axis=axis)
            # (called from here, so that a warning's stacklevel holds)
            if noted:
                asked = (self, flat, *args)
                with asking(signature, method.__name__, asked, kwargs):
                    out = method(self, flat, *args, **kwargs)
                return restore(out, axis=axis)
            return restore(method(self, flat, *args, **kwargs), axis=axis)

        return wrapper  # type: ignore[return-value]

    return decorate if method is None else decorate(method)


def _a_row(Z: Any) -> Any:
    """``Z``, or one row of missing values of its width where it is a
    table of covariates with no rows."""
    if np.ndim(Z) != 2 or np.shape(Z)[0] or not np.shape(Z)[1]:
        return Z
    if hasattr(Z, "reindex"):  # a DataFrame, by its columns' names
        return Z.reindex([0])
    return np.full((1, np.shape(Z)[1]), np.nan)


def _of_no_points(
    call: Callable[[npt.NDArray], Any], none: npt.NDArray, axis: int
) -> Any:
    """``call(none)``, the result at no points: an empty array of the
    shape a result has, with no warning, as there is no value to warn of.

    A method that cannot be evaluated at none (one row of covariates is
    paired with one time, or bounds are gathered from a list of them) is
    asked for one missing point instead, and none of its result returned.
    Its first error stands where that is refused too, or gives a value for
    each of several covariate rows, which no times cannot be paired with.
    """
    with ignoring_warnings():
        try:
            return call(none)
        except (ValueError, IndexError) as error:
            one = np.full((1,) + (none.shape[1:] or ()), np.nan)
            try:
                out = np.asarray(call(one))
            except Exception:
                raise error from None
            if out.ndim == 0 or out.shape[axis] > 1:
                raise
            return np.take(out, [], axis=axis)


def check_paired_rows(
    n_x: int, n_rows: int, grid: bool = True, at: str = "time"
) -> None:
    """Refuse covariate rows that cannot be paired with the times.

    A regression model's ``sf(x, Z)`` pairs row ``i`` of ``Z`` with
    ``x[i]``: one row is used at every time, and one time for every row.
    Any other count was a raw numpy broadcast error (#488). ``grid`` says
    whether the method has ``grid=True`` to point to, and ``at`` what
    the values are: ``"time"``, or ``"probability"`` for a quantile
    function's ``p``.

    Examples
    --------
    >>> from surpyval.utils.shapes import check_paired_rows
    >>> check_paired_rows(3, 1)
    >>> check_paired_rows(3, 4)  # doctest: +ELLIPSIS
    Traceback (most recent call last):
    ...
    ValueError: Z has 4 covariate rows for 3 times: ...
    >>> check_paired_rows(3, 2, at="probability")  # doctest: +ELLIPSIS
    Traceback (most recent call last):
    ...
    ValueError: Z has 2 covariate rows for 3 probabilities: ...
    """
    if n_rows in (1, n_x) or n_x == 1:
        return
    if at == "probability":
        many, name, each = "probabilities", "p", "the quantiles of each row"
    else:
        many, name, each = "times", "x", "a survival curve per subject"
    hint = (
        f" For every {at} for every row -- {each}, of "
        f"shape (len(Z),) + {name}.shape -- pass grid=True."
        if grid
        else f" Evaluate one row at a time for every {at} for every row."
    )
    raise ValueError(
        f"Z has {n_rows} covariate rows for {n_x} {many}: a regression "
        f"model pairs row i of Z with the {at} {name}[i], and uses a single "
        f"row at every {at} (or a single {at} for every row).{hint}"
    )


def paired_shape(x: Any, n: int) -> tuple[int, ...]:
    """The shape to give ``n`` values found at the query ``x``: the
    query's own, or ``(n,)`` where one time (or probability) was paired
    with ``n`` covariate rows, as :func:`flatten_query` leaves them.

    Examples
    --------
    >>> from surpyval.utils.shapes import paired_shape
    >>> paired_shape([[1.0, 2.0]], 2)
    (1, 2)
    >>> paired_shape(1.0, 3)
    (3,)
    """
    shape = np.shape(x)
    return shape if np.prod(shape, dtype=int) == n else (n,)


def on_grid(
    paired: Callable[..., Any], x: npt.ArrayLike, rows: npt.ArrayLike
) -> npt.NDArray:
    """``paired(x, Z)``, a function of times paired with covariate rows,
    at every time ``x`` (flat, ``n`` of them) for every row of ``rows``
    (``m`` of them): an ``(m, n)`` array whose row ``i`` is the function
    of row ``i`` at the times (#488).

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval.utils.shapes import on_grid
    >>> on_grid(lambda x, Z: x * Z[:, 0], [1.0, 2.0, 3.0], [[1.0], [10.0]])
    array([[ 1.,  2.,  3.],
           [10., 20., 30.]])
    """
    x = np.asarray(x, dtype=float).reshape(-1)
    rows = np.asarray(rows, dtype=float)
    m, n = rows.shape[0], x.shape[0]
    out = paired(np.tile(x, m), np.repeat(rows, n, axis=0))
    return np.asarray(out, dtype=float).reshape(m, n)


def covariate_rows(Z: npt.ArrayLike, n_covariates: int) -> npt.NDArray:
    """Numeric covariates ``Z`` as an ``(m, p)`` array of rows: a scalar
    or a 1-D array of ``p`` values is one row, and for a one-covariate
    model a 1-D array is one value per row."""
    Z = np.asarray(Z, dtype=float)
    if Z.ndim == 0:
        return Z.reshape(1, 1)
    if Z.ndim == 1:
        return Z.reshape(-1, 1) if n_covariates == 1 else Z.reshape(1, -1)
    return Z


def one_value_per_row(Z: Any, n_covariates: int) -> Any:
    """``Z`` with several values in a 1-D array, for a model of one
    covariate, as a column: one value per row, as :func:`covariate_rows`
    reads it. Any other ``Z`` is returned as it is: a single value
    (``[0.5]``) is one row in either shape.

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval.utils.shapes import one_value_per_row
    >>> one_value_per_row(np.array([0.0, 1.0]), 1).shape
    (2, 1)
    >>> one_value_per_row(np.array([0.0, 1.0]), 2).shape
    (2,)
    """
    if n_covariates == 1 and np.ndim(Z) == 1 and np.size(Z) > 1:
        return np.asarray(Z).reshape(-1, 1)
    return Z
