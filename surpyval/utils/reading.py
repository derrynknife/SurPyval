"""One reading of a measurement: a number, or the range ``(low, high)`` it is
known to lie in.

An instrument that reads nothing below 2.8 says ``(-inf, 2.8)``, one at the end
of its scale ``(12, inf)``, and one that shows whole numbers ``(2.5, 3.5)`` for
a 3. What a user may write for a reading is read here and nowhere else
(:func:`checked`); everything else has a float, or a tuple of two floats with
``low < high``. Several readings as an array (:func:`as_array`) are ``(n,)``
where each is a number, and ``(n, 2)``, ``[low, high]`` with the number twice,
where one of them is a range, as an interval censored ``x`` is.

A model that takes each reading as a number refuses the others
(:func:`refuse_ranges`).
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np
import numpy.typing as npt

from surpyval.utils.ids import plain_ids

#: What a reading may be, for the message where it is not.
MUST_BE = (
    "one finite number, or the range it lies in, a tuple (low, high) with low "
    "below high: (-inf, 2.8) for one known only to be below 2.8"
)


def _number(value: Any) -> float | None:
    """``value`` as a float (infinite, it may be), or None."""
    if isinstance(value, (bool, np.bool_)):
        return None
    try:
        number = float(value) if np.ndim(value) == 0 else None
    except (TypeError, ValueError):
        return None
    return None if number is None or np.isnan(number) else number


def checked(value: Any) -> float | tuple[float, float] | None:
    """The reading ``value``, as a float or as ``(low, high)``; None where it
    is neither (:data:`MUST_BE`): a list of two may be two readings. A range
    of no width is the number."""
    if np.ndim(value) == 0:
        number = _number(value)
        return number if number is not None and np.isfinite(number) else None
    if not isinstance(value, tuple) or len(value) != 2:
        return None
    low, high = (_number(v) for v in value)
    if low is None or high is None or not low <= high:
        return None
    if low == high:
        return low if np.isfinite(low) else None
    # (anything at all is no reading)
    return None if np.isinf(low) and np.isinf(high) else (low, high)


def is_range(reading: Any) -> bool:
    """Whether a checked reading is a range."""
    return isinstance(reading, tuple)


def as_array(readings: Iterable[Any]) -> npt.NDArray:
    """Checked readings as an array: ``(n,)``, or ``(n, 2)`` with a range
    among them."""
    readings = list(readings)
    if not any(is_range(r) for r in readings):
        return np.array(readings, dtype=float)
    return np.array(
        [r if is_range(r) else (r, r) for r in readings], dtype=float
    )


def as_list(readings: npt.NDArray) -> list:
    """:func:`as_array` back: a float or a tuple for each."""
    if readings.ndim == 1:
        return readings.tolist()
    return [
        low if low == high else (low, high) for low, high in readings.tolist()
    ]


def limits(readings: npt.NDArray) -> tuple[npt.NDArray, npt.NDArray]:
    """The lower and the upper limits of an array of readings, one twice
    where it is a number."""
    if readings.ndim == 1:
        return readings, readings
    return readings[:, 0], readings[:, 1]


def possible(readings: npt.NDArray) -> npt.NDArray:
    """A number that each reading may be: its value, or an end of its range,
    the upper unless that is open (then 1, or the lower if that is more)."""
    low, high = limits(readings)
    return np.where(np.isfinite(high), high, np.maximum(low, 1.0))


def ranges(readings: npt.NDArray) -> npt.NDArray:
    """The mask of the ranges in an array of readings."""
    low, high = limits(readings)
    return low < high


def to_json(reading: Any) -> Any:
    """A checked reading as strict JSON has it: an open end is None."""
    if not is_range(reading):
        return reading
    return [None if np.isinf(v) else v for v in reading]


def from_json(value: Any) -> Any:
    """:func:`to_json` back."""
    if not isinstance(value, list):
        return float(value)
    low, high = value
    return (
        -np.inf if low is None else float(low),
        np.inf if high is None else float(high),
    )


def any_in_json(rows: Iterable[Any]) -> bool:
    """Whether one of ``rows``, each a list of ``[age, reading]`` as
    :func:`to_json` writes them, has a range."""
    return any(isinstance(value, list) for row in rows for _, value in row)


def refuse_ranges(units: dict, what: str) -> None:
    """Refuse the readings ``units``, ``{unit: {age: reading}}``, where one of
    them is a range, for ``what``, which takes numbers."""
    found = [
        (unit, age, reading)
        for unit, readings in units.items()
        for age, reading in readings.items()
        if is_range(reading)
    ]
    if not found:
        return
    unit, age, (low, high) = found[0]
    unit = plain_ids([unit])[0]
    raise ValueError(
        f"{what} takes each reading as a number, and {len(found)} "
        + ("is a range" if len(found) == 1 else "are ranges")
        + f" (unit {unit!r}'s at {age:g}: ({low:g}, {high:g})). A joint model "
        "takes them (JointPH, WeibullJointPH; JointAFT, WeibullJointAFT). "
        "Leaving them out, or a limit in their place, would bias the result: "
        "low readings, or high ones, are what they have in common."
    )
