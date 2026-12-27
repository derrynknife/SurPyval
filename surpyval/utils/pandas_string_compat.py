"""
The recodes of a pandas ``"string"`` column in a formula, on pandas 2.

A formula reads a ``"string"`` column as the numbers it spells, also after
a recode (``dose.where(dose != "4", "3")``). On pandas 2, ``case_when``
with text, and ``map`` and ``apply`` (so ``transform``) with a function
that gives text, turn such a column into one of dtype ``object``, whose
text a formula codes as categories: another model, without a word (#2446).
pandas 3 keeps ``"string"``.

:func:`formula_frame` gives a formula, on pandas 2, a frame whose columns
keep it as pandas 3 does. The type is kept where the recode is made, as it
cannot be told afterwards: an ``object`` column that the user gives, or
asks for (``dose.astype(object)``), or that every version of pandas gives
(``case_when`` with a number for a text), is coded as categories on both.

Nothing here is used on pandas 3, so the module can go with pandas 2.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pandas as pd

#: Whether the installed pandas turns such a recode into ``object``
RECODES_LOSE_STRING = int(pd.__version__.split(".")[0]) < 3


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

    def _as_text(self, out: Any) -> Any:
        """``out``, computed value by value from this column, with this
        column's type if it is text."""
        if (
            is_pandas_string(self)
            and isinstance(out, pd.Series)
            and out.dtype == object
            and pd.api.types.infer_dtype(out, skipna=True)
            in ("string", "empty")
        ):
            return out.astype(self.dtype)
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
        # (by a dict or a Series, pandas 3 gives no "string" either)
        return self._as_text(out) if callable(arg) else out

    def apply(self, func: Any, *args: Any, **kwargs: Any) -> Any:
        out = super().apply(func, *args, **kwargs)
        # (without by_row, the function had the column and not its values)
        by_value = callable(func) and kwargs.get("by_row", True)
        return self._as_text(out) if by_value else out


class _Frame(pd.DataFrame):
    """A DataFrame of :class:`_Column`."""

    @property
    def _constructor(self) -> Callable[..., Any]:
        return _Frame

    @property
    def _constructor_sliced(self) -> Callable[..., Any]:
        return _Column


def formula_frame(df: pd.DataFrame) -> pd.DataFrame:
    """``df`` for a formula to read: itself, but on pandas 2, if it has a
    ``"string"`` column, as a frame whose recodes of one keep its type."""
    if RECODES_LOSE_STRING and any(
        isinstance(dtype, pd.StringDtype) for dtype in df.dtypes
    ):
        return _Frame(df)
    return df
