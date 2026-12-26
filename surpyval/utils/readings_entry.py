"""Readings as the input of the fits that take repeated readings per unit:
a :class:`~surpyval.utils.measurements.Measurements`, or a
:class:`~surpyval.utils.surpyval_data.SurpyvalData` that holds them as
``data.m``.

- The degradation fitters (``DegradationAnalysis``, ``WienerProcess``,
  ``GammaProcess``) take them as their first argument, in place of the
  arrays ``x``, ``y`` and ``i`` (:func:`takes_readings`).
- The joint models take them as their ``markers`` (or ``m``), matched to
  the life rows by unit (:func:`takes_joint_readings`,
  :func:`markers_by_row`).
"""

from __future__ import annotations

import functools
import inspect
import warnings
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any, TypeVar

import numpy as np

from surpyval.utils.ids import plain_ids
from surpyval.utils.reading import refuse_ranges

F = TypeVar("F", bound=Callable[..., Any])


def _plural(k: int, word: str) -> str:
    return f"{k} {word}" + ("" if k == 1 else "s")


def one_measurement(m: Any, what: str, data: bool = False) -> dict:
    """The one measurement's readings ``{i: {x: value}}`` of ``m``;
    refused where ``m`` holds several, naming them and how to keep one
    (``data.with_measurement`` where they came from a SurpyvalData,
    ``m.with_measurement`` otherwise)."""
    names = m.names
    if len(names) > 1:
        keep = (
            "data.with_measurement(name), or leave them out with "
            'data.without("m")'
            if data
            else "m.with_measurement(name)"
        )
        raise ValueError(
            f"{what} takes one measurement, and the readings hold "
            f"{len(names)} ({', '.join(map(str, names))}): keep one with "
            f"{keep} (or fit them together, a joint model of several "
            "markers: JointPH(Weibull, {name: path_model, ...}))."
        )
    return m[names[0]]


def _id_array(ids: list) -> np.ndarray:
    """The units as a one-dimensional array, one per reading (an object
    array where an id is a tuple, which numpy would otherwise spread
    over a second dimension)."""
    if any(isinstance(k, tuple) for k in ids):
        out = np.empty(len(ids), dtype=object)
        out[:] = ids
        return out
    return np.asarray(ids)


def _warn_no_readings(units: list) -> None:
    from surpyval.utils.warnings import caller_stacklevel, named

    if not units:
        return
    warnings.warn(
        f"{_plural(len(units), 'unit')} "
        + ("has" if len(units) == 1 else "have")
        + f" no readings: {named(units)}. "
        + ("It is" if len(units) == 1 else "They are")
        + " left out of the fit, which fits each unit's readings; check "
        "the ids match (text '1' and the number 1 differ).",
        UserWarning,
        stacklevel=caller_stacklevel(),
    )


def _refuse_lost(data: Any) -> None:
    """Refuse what a degradation fit has no place for: counts, weights,
    truncation, event types, time-varying covariates, states and units
    of several rows (the readings are per unit)."""
    from surpyval.utils.surpyval_data import (
        _distinct_states,
        lost_message,
        several_rows_clause,
    )

    lost = []
    if np.any(np.asarray(data.n) != 1):
        lost.append("counts")
    if data.w is not None:
        lost.append("weights")
    if np.isfinite(np.asarray(data.tl, dtype=float)).any():
        lost.append("left truncation")
    if np.isfinite(np.asarray(data.tr, dtype=float)).any():
        lost.append("right truncation")
    if data.e is not None:
        lost.append("event types")
    if data.time_varying_covariates is not None:
        lost.append("time-varying covariates")
    if len(_distinct_states(data)) > 1:
        lost.append("states")
    several = several_rows_clause(data)
    if several is not None:
        lost.append(several)
    if lost:
        raise ValueError(lost_message(lost, False))


def degradation_readings(source: Any, what: str) -> tuple:
    """``(x, y, i, Z, names)`` of a degradation fit from ``source``, a
    Measurements or a SurpyvalData holding ``m``: one row per reading,
    grouped by unit (in the order of the Measurements' units, or of the
    data's rows) and in time order within a unit. ``Z`` is the data's
    covariates, each unit's row repeated on each of its readings (None
    without), and ``names`` their names (None where unnamed).

    A unit with no readings is left out, with a warning naming it; from a
    SurpyvalData, only the readings of units in its rows are used (a unit
    with readings and no rows was warned of when the readings were
    attached)."""
    from surpyval.utils.measurements import Measurements

    Z_rows = None
    names = None
    if isinstance(source, Measurements):
        store = one_measurement(source, what)
        units = list(store)
    else:
        data = source
        if data.m is None:
            raise ValueError(
                f"{what} fits the readings taken on each unit, and the "
                "SurpyvalData holds none: attach them with "
                "SurpyvalData(..., i=..., m=Measurements(...)), or pass the "
                "Measurements itself."
            )
        _refuse_lost(data)
        store = one_measurement(data.m, what, data=True)
        units = (
            plain_ids(data.ids)
            if data.ids is not None
            else list(range(len(data.x)))
        )
        if data.Z is not None:
            Z_rows = dict(zip(units, np.asarray(data.Z, dtype=float)))
            names = (
                None
                if data.covariate_names is None
                else [str(n) for n in data.covariate_names]
            )
    x: list = []
    y: list = []
    i: list = []
    Z: list = []
    empty = []
    for unit in units:
        readings = store.get(unit, {})
        if not readings:
            empty.append(unit)
            continue
        for t, value in sorted(readings.items()):
            x.append(t)
            y.append(value)
            i.append(unit)
            if Z_rows is not None:
                Z.append(Z_rows[unit])
    refuse_ranges({unit: store.get(unit, {}) for unit in units}, what)
    _warn_no_readings(empty)
    if not x:
        raise ValueError(f"{what} has no readings to fit.")
    return (
        np.asarray(x, dtype=float),
        np.asarray(y, dtype=float),
        _id_array(i),
        None if Z_rows is None else np.asarray(Z, dtype=float),
        names,
    )


def data_censoring(source: Any, i: np.ndarray) -> dict | None:
    """``censored_units="data"`` read from ``source``: ``{unit: x}`` for
    each right-censored row (``c = 1``) of a SurpyvalData whose unit has
    readings in ``i``, a unit still running at its ``x`` (None where
    there is none). Observed, left and interval censored rows are left
    to the threshold. Refused for a Measurements, which has no
    censoring."""
    from surpyval.utils.measurements import Measurements

    if isinstance(source, Measurements):
        raise ValueError(
            "censored_units='data' reads the censoring of a SurpyvalData "
            "holding the readings, and a Measurements has none: list the "
            "units still running as censored_units (or {unit: time} for "
            "the time each was last known to be running)."
        )
    data = source
    units = (
        plain_ids(data.ids)
        if data.ids is not None
        else list(range(len(data.x)))
    )
    x = np.asarray(data.x, dtype=float)
    if x.ndim == 2:
        x = x[:, 0]
    seen = set(np.asarray(i, dtype=object).tolist())
    out = {
        unit: float(time)
        for unit, time, c in zip(units, x, np.asarray(data.c))
        if c == 1 and unit in seen
    }
    return out or None


def _is_readings(value: Any) -> bool:
    from surpyval.utils.measurements import Measurements
    from surpyval.utils.surpyval_data import SurpyvalData

    return isinstance(value, (Measurements, SurpyvalData))


def takes_readings(method: F) -> F:
    """Let a degradation fit take the readings as a Measurements, or a
    SurpyvalData holding them (``data.m``), in place of its arrays ``x``,
    ``y`` and ``i``: ``WienerProcess.fit(m, threshold=100)``. ``y``, ``i``
    and ``Z`` are then left out (a SurpyvalData's covariates are each
    unit's stress, held over its readings). With arrays, ``y``, ``i`` and
    ``threshold`` are needed, as before."""
    signature = inspect.signature(method)

    @functools.wraps(method)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        try:
            bound = signature.bind_partial(*args, **kwargs)
        except TypeError:
            return method(*args, **kwargs)
        arguments = bound.arguments
        x = arguments.get("x")
        what = "This fit"
        if not _is_readings(x):
            missing = [
                name
                for name in ("x", "y", "i", "threshold")
                if arguments.get(name) is None
            ]
            if missing:
                raise TypeError(
                    "This fit needs "
                    + ", ".join(repr(name) for name in missing)
                    + ": the readings as arrays x (times), y (values) and "
                    "i (units), or as a Measurements (or a SurpyvalData "
                    "holding them as m) in place of x, y and i; and the "
                    "failure threshold."
                )
            return method(*args, **kwargs)
        given = [
            name for name in ("y", "i", "Z") if arguments.get(name) is not None
        ]
        if given:
            kind = type(x).__name__
            raise TypeError(
                f"x is a {kind}, which holds the readings and their units: "
                "leave out "
                + ", ".join(repr(name) for name in given)
                + " (or pass arrays x, y and i)."
                + (
                    " The stress is each unit's covariates in a "
                    "SurpyvalData (SurpyvalData(..., i=..., Z=..., m=...)); "
                    "a stress that changes during a unit's test is given "
                    "with arrays, one row per reading."
                    if "Z" in given
                    else ""
                )
            )
        if arguments.get("threshold") is None:
            raise TypeError(
                "This fit needs 'threshold', the degradation level at which "
                "a unit has failed."
            )
        x_arr, y_arr, i_arr, Z, names = degradation_readings(x, what)
        arguments["x"], arguments["y"], arguments["i"] = x_arr, y_arr, i_arr
        if Z is not None:
            arguments["Z"] = Z
        if (
            isinstance(arguments.get("censored_units"), str)
            and arguments["censored_units"] == "data"
        ):
            arguments["censored_units"] = data_censoring(x, i_arr)

        def fit() -> Any:
            return method(*bound.args, **bound.kwargs)

        if names is None:
            model = fit()
        else:
            from surpyval.univariate.regression._aliasing import (
                covariate_columns,
            )

            with covariate_columns(names):
                model = fit()
            _name_stress(model, names)
        from surpyval.utils.surpyval_data import with_data_unit

        return with_data_unit(model, x)

    setattr(wrapper, "_takes_readings", True)
    return wrapper  # type: ignore[return-value]


def _name_stress(model: Any, names: list) -> None:
    """Record the stress columns' names on a degradation model, as its
    ``fit_from_df`` does, so it reads a DataFrame of stress by name."""
    try:
        model.Z_cols = list(names)
    except AttributeError:
        return
    life = getattr(model, "life_model", None)
    if life is not None and hasattr(life, "feature_names"):
        from surpyval.univariate.regression import (
            parametric_regression_model as prm,
        )

        if isinstance(life, prm.ParametricRegressionModel):
            life.feature_names = list(names)


def readings_column(m_col: Any, y_col: Any, default: str = "y") -> Any:
    """The readings' column of a degradation ``fit_from_df``: ``m_col``,
    or its other name ``y_col`` (giving both is a TypeError); ``default``
    where neither is given."""
    if m_col is not None and y_col is not None:
        raise TypeError(
            "m_col and y_col name the same column (the readings' values; "
            "y_col is its other name): give one."
        )
    if m_col is not None:
        return m_col
    return default if y_col is None else y_col


# -- the joint models ---------------------------------------------------------


def markers_by_row(
    markers: Any, i: Any, x: Any, several: list | None = None
) -> Any:
    """The joint fit's ``markers`` as one ``{age: value}`` per row of
    ``x``: a Measurements is matched to the rows by unit, ``i`` (a unit
    with no readings gets ``{}``, as from a SurpyvalData; a unit with
    readings and no row is warned of and its readings are not used); any
    other ``markers`` is returned as it is, and then ``i`` must be left
    out. With ``several`` (the names of a model's markers), each row's
    readings are ``{name: {age: value}}`` of the Measurements' named
    measurements (those it holds of ``several``)."""
    from surpyval.utils.item_history import checked_id
    from surpyval.utils.measurements import Measurements, attached
    from surpyval.utils.warnings import named

    if not isinstance(markers, Measurements):
        if i is not None:
            raise TypeError(
                "i matches a Measurements' readings to the rows by unit; "
                "markers given as a list are one {age: value} per row, in "
                "the rows' order: leave i out, or give the readings as a "
                "Measurements."
            )
        return markers
    if several is None:
        store = one_measurement(markers, "The joint model")
    else:
        missing = [name for name in several if name not in markers.names]
        if missing:
            raise ValueError(
                f"The readings hold no measurement {missing!r}; the model's "
                f"markers are {list(several)!r} and the readings' "
                f"measurements {list(markers.names)!r}."
            )
        stores = {name: markers[name] for name in several}
    if i is None:
        raise TypeError(
            "The readings (a Measurements) are matched to the rows by "
            "unit, never by position: give each row's unit as i=."
        )
    rows = len(np.atleast_1d(np.asarray(x, dtype=float)))
    values = i.tolist() if isinstance(i, np.ndarray) else list(i)
    ids = [checked_id(v) for v in values]
    if len(ids) != rows:
        raise ValueError(
            f"'i' must hold one unit per row ({rows}); got {len(ids)}."
        )
    seen: dict = {}
    for k in ids:
        seen[k] = seen.get(k, 0) + 1
    repeated = [k for k, count in seen.items() if count > 1]
    if repeated:
        raise ValueError(
            "The joint model takes one row per unit, with the unit's "
            f"readings; unit{'s' if len(repeated) > 1 else ''} "
            f"{named(repeated)} {'have' if len(repeated) > 1 else 'has'} "
            "several rows in i."
        )
    # The readings of a unit with no row are warned of, as when they are
    # attached to a SurpyvalData
    attached(SimpleNamespace(ids=ids), markers)
    if several is not None:
        from surpyval.univariate.joint._multi import ByMarker

        return [
            ByMarker({name: dict(stores[name].get(k, {})) for name in several})
            for k in ids
        ]
    return [dict(store.get(k, {})) for k in ids]


def _take_marker_unit(arguments: dict, x: Any, readings: Any) -> None:
    """Set a joint fit's ``marker_unit`` to its readings' own unit, from
    a Measurements of one measurement (given, or held by the data as
    ``data.m``) that has one; a different ``marker_unit`` given beside
    it is refused (a label only: nothing is converted)."""
    from surpyval.utils.measurements import Measurements
    from surpyval.utils.surpyval_data import SurpyvalData
    from surpyval.utils.units import normalise_unit, same_unit

    held = None
    if isinstance(x, SurpyvalData) and x.m is not None:
        held = x.m
    elif isinstance(readings, Measurements):
        held = readings
    if held is None or len(held.names) != 1:
        return
    unit = held.units[held.names[0]]
    if unit is None:
        return
    given = normalise_unit(arguments.get("marker_unit"))
    if given is None:
        arguments["marker_unit"] = unit
    elif not same_unit(given, unit):
        raise ValueError(
            f"The readings are in {unit!r}, but marker_unit={given!r} was "
            "given to the fit: a model is in the unit of its readings (no "
            "conversion is made), so leave marker_unit out, or convert the "
            "readings."
        )


def takes_joint_readings(method: F) -> F:
    """Let a joint fit take its readings as ``m`` (the other name of
    ``markers``; giving both is a TypeError), and a Measurements beside
    a SurpyvalData without readings: they are attached to the data
    (``data.m``) and fitted as from data holding them. A fit with a
    ``marker_unit`` takes it from the readings where they have one
    (:func:`_take_marker_unit`)."""
    signature = inspect.signature(method)

    @functools.wraps(method)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        try:
            bound = signature.bind_partial(*args, **kwargs)
        except TypeError:
            return method(*args, **kwargs)
        arguments = bound.arguments
        m = arguments.pop("m", None)
        given = "m"
        if m is not None:
            if arguments.get("markers") is not None:
                raise TypeError(
                    "markers and m are one argument (m is its other name): "
                    "give one."
                )
            arguments["markers"] = m
        else:
            given = "markers"
        readings = arguments.get("markers")
        from surpyval.utils.measurements import Measurements
        from surpyval.utils.surpyval_data import SurpyvalData

        x = arguments.get("x")
        if getattr(arguments.get("self"), "takes_several_markers", False):
            # a model of several markers: its fit takes the readings and
            # their units by marker
            from surpyval.univariate.joint.joint_ph import marker_units

            arguments["marker_unit"] = marker_units(
                arguments.get("marker_unit"),
                list(arguments["self"].markers),
                readings,
                x,
            )
            if isinstance(x, SurpyvalData) and readings is not None:
                if x.m is not None:
                    raise TypeError(
                        "x is a SurpyvalData, which holds the readings "
                        f"(data.m): leave out {given!r} (or pass arrays "
                        "rather than a SurpyvalData)."
                    )
                if isinstance(readings, Measurements):
                    data = x[np.arange(len(x.x))]
                    data.m = readings
                    arguments["x"] = data
                    del arguments["markers"]
            return method(*bound.args, **bound.kwargs)
        if "marker_unit" in signature.parameters:
            _take_marker_unit(arguments, x, readings)
        if isinstance(x, SurpyvalData) and readings is not None:
            if x.m is not None:
                raise TypeError(
                    "x is a SurpyvalData, which holds the readings (data.m): "
                    f"leave out {given!r} (or pass arrays rather than a "
                    "SurpyvalData)."
                )
            if isinstance(readings, Measurements):
                one_measurement(readings, "The joint model")
                data = x[np.arange(len(x.x))]
                data.m = readings
                arguments["x"] = data
                del arguments["markers"]
        return method(*bound.args, **bound.kwargs)

    return wrapper  # type: ignore[return-value]
