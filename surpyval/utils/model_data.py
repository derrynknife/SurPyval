"""A recurrent model's data, as users see it and as the fits work on it.

The recurrent fits work on an
:class:`~surpyval.utils.event_history_data.EventHistoryData` inside,
which a fitted model keeps as ``_event_data``. What ``model.data`` hands
users is the same histories as a :class:`~surpyval.SurpyvalData` with
each row's unit ``i``, the one container for several rows per unit
(from v0.31), built from the kept data when it is first read
(:class:`RecurrentData`). The package's own code reads a model's data
through :func:`event_data`, never ``model.data``, so no number depends
on the rows.

- :class:`RecurrentData`, the ``data`` of a recurrent model class;
- :func:`event_data`, the model's data as the fits work on it;
- :func:`as_event_history`, data a user hands a diagnostic (a model's
  ``data``, or any ``SurpyvalData`` with units) in that form.
"""

from __future__ import annotations

from typing import Any

from surpyval.utils.event_history_data import EventHistoryData
from surpyval.utils.surpyval_data import SurpyvalData

__all__ = ["RecurrentData", "as_event_history", "event_data"]

# Where a model keeps the rows ``data`` gave, once worked out.
_ROWS = "_data_rows"


def as_event_history(data: Any, what: str = "data") -> Any:
    """``data`` as the fits work on it: an ``EventHistoryData`` as it is,
    a ``SurpyvalData`` with units ``i`` read as each unit's history (as a
    recurrent ``fit`` reads it), and anything else (``None``, a model's
    own kind of data) as it is. ``what`` names the caller in a
    refusal."""
    if isinstance(data, SurpyvalData) and data.i is not None:
        from surpyval.utils.history_rows import event_history_from_rows

        return event_history_from_rows(data, what)
    return data


def event_data(model: Any) -> Any:
    """``model``'s data as the fits work on it (``None`` where it has
    none): what a recurrent model's fit kept; any other model's ``data``
    as it is."""
    held = getattr(model, "__dict__", {})
    if "_event_data" in held:
        return held["_event_data"]
    if isinstance(held.get("data"), EventHistoryData):
        return held["data"]  # a model pickled before v0.31
    if isinstance(getattr(type(model), "data", None), RecurrentData):
        return None  # never given data (it would raise AttributeError)
    return getattr(model, "data", None)


class RecurrentData:
    """
    The ``data`` of a recurrent model class: the histories it was fitted
    to as a :class:`~surpyval.SurpyvalData` with each row's unit ``i``
    (``None`` where it has none).

    Setting it keeps what the fits work on as ``_event_data``: an
    ``EventHistoryData`` as it is, rows with units read as each unit's
    history (as ``fit`` reads them), anything else (``None``) as it is.
    Reading it builds the rows from the kept histories
    (``to_surpyval_data()``, which checks they read back the same) the
    first time, and keeps them: a fit, and its bootstrap refits, never
    pays for rows nobody reads. A model pickled before v0.31, which kept
    an ``EventHistoryData`` as ``data``, reads the same way.
    """

    def __set_name__(self, owner: type, name: str) -> None:
        self.name = name

    def __get__(self, obj: Any, owner: type | None = None) -> Any:
        if obj is None:
            return self
        held = obj.__dict__
        if _ROWS in held:
            return held[_ROWS]
        if "_event_data" in held:
            kept = held["_event_data"]
        elif "data" in held:
            kept = held["data"]  # pickled before v0.31
        else:
            raise AttributeError(
                f"{type(obj).__name__!r} object has no attribute 'data'"
            )
        rows = (
            kept.to_surpyval_data()
            if isinstance(kept, EventHistoryData)
            else kept
        )
        held[_ROWS] = rows
        return rows

    def __set__(self, obj: Any, value: Any) -> None:
        held = obj.__dict__
        held.pop(_ROWS, None)
        held.pop("data", None)
        if isinstance(value, SurpyvalData) and value.i is not None:
            held["_event_data"] = as_event_history(value)
            held[_ROWS] = value
        else:
            held["_event_data"] = value

    def __delete__(self, obj: Any) -> None:
        held = obj.__dict__
        if "_event_data" not in held and "data" not in held:
            raise AttributeError("data")
        for key in (_ROWS, "_event_data", "data"):
            held.pop(key, None)
