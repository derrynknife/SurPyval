"""
The recodes of a pandas ``"string"`` column in a formula.

A formula reads a ``"string"`` column as the numbers it spells, also after
a recode (``dose.where(dose != "4", "3")``). What type a recode by
``case_when``, ``map``, ``apply`` or ``transform`` gives depends on the
version of pandas and on how it stores the text: text can become
``object`` (pandas 2) or ``str`` (pandas 3.0), and numbers with a missing
value among them ``object``, which a formula codes as categories: another
model, without a word (#2446).

:func:`formula_frame` gives a formula a frame whose ``"string"`` columns
keep their type for text, and give a type of numbers for numbers, on every
version. This is done where the recode is made, as it cannot be told
afterwards: a column of text that the user gives, or asks for
(``dose.astype(object)``), or that every version of pandas gives
(``case_when`` with a number for a text), is coded as categories.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pandas as pd


def is_pandas_string(values: Any) -> bool:
    """Whether a column has the pandas ``string`` type, with ``pandas.NA``
    for a missing value, which ``formulaic`` reads as numbers. It codes the
    text of ``object`` and ``category`` columns, and of the ``str`` type
    pandas 3 gives text by default, as categories."""
    dtype = values.dtype
    return isinstance(dtype, pd.StringDtype) and dtype.na_value is pd.NA


class _Column(pd.Series):
    """A Series whose recodes of ``"string"`` text stay ``"string"``."""

    @property
    def _constructor(self) -> Callable[..., Any]:
        return _Column

    @property
    def _constructor_expanddim(self) -> Callable[..., Any]:
        return _Frame

    def _typed(self, out: Any) -> Any:
        """``out``, computed value by value from this column: with this
        column's type if it is text, and with a type of numbers if it is
        numbers (pandas can leave both as ``object``, which is coded as
        categories)."""
        if not (
            is_pandas_string(self)
            and isinstance(out, pd.Series)
            and (out.dtype == object or isinstance(out.dtype, pd.StringDtype))
        ):
            return out
        holds = pd.api.types.infer_dtype(out, skipna=True)
        if holds in ("string", "empty"):
            return out.astype(self.dtype)
        if holds == "boolean":
            return out.astype("boolean")
        if holds == "integer":
            try:
                return out.astype("Int64")
            except OverflowError:
                return out.astype("Float64")
        if holds in ("floating", "mixed-integer-float"):
            return out.astype("Float64")
        return out

    def case_when(self, caselist: Any) -> Any:
        if is_pandas_string(self) and isinstance(caselist, list):
            caselist = [self._case(case) for case in caselist]
        return super().case_when(caselist)

    def _case(self, case: Any) -> Any:
        """A condition and its replacement, a text as a column of this
        one's type (pandas 2 takes a text on its own for ``object``)."""
        if not isinstance(case, tuple) or len(case) != 2:
            return case  # (pandas says what is wrong with it)
        condition, new = case
        if callable(new):
            new = new(self)
        if isinstance(new, str):
            new = pd.Series([new] * len(self), self.index, self.dtype)
        return condition, new

    def map(self, arg: Any, *args: Any, **kwargs: Any) -> Any:
        out = super().map(arg, *args, **kwargs)
        # (by a dict or a Series, no pandas gives "string")
        return self._typed(out) if callable(arg) else out

    def apply(self, func: Any, *args: Any, **kwargs: Any) -> Any:
        out = super().apply(func, *args, **kwargs)
        # (without by_row, the function had the column and not its values)
        by_value = callable(func) and kwargs.get("by_row", True)
        return self._typed(out) if by_value else out


class _Frame(pd.DataFrame):
    """A DataFrame of :class:`_Column`."""

    @property
    def _constructor(self) -> Callable[..., Any]:
        return _Frame

    @property
    def _constructor_sliced(self) -> Callable[..., Any]:
        return _Column

    def map(self, func: Any, *args: Any, **kwargs: Any) -> Any:
        out = super().map(func, *args, **kwargs)
        kept = {
            i: self.iloc[:, i]._typed(out.iloc[:, i])
            for i in range(self.shape[1])
        }
        return pd.concat(kept, axis=1).set_axis(self.columns, axis=1)


def formula_frame(df: pd.DataFrame) -> pd.DataFrame:
    """``df`` for a formula to read: itself, but if it has a
    ``"string"`` column, as a frame whose recodes of one keep its type.
    """
    if any(isinstance(dtype, pd.StringDtype) for dtype in df.dtypes):
        return _Frame(df)
    return df
