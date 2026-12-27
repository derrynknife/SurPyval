"""Every internal entry point of the recurrent fits reads its data as a
public ``fit`` does: a ``SurpyvalData`` with units (a model's ``data``, a
simulation's) through ``as_event_history``, in one decorator on every
``_fit_from_recurrent_data`` and one method of the Bayes targets. Given
the rows, each gives what it gives the event histories they read as."""

import inspect
import warnings

import numpy as np
import pytest

import surpyval.recurrent as R
from surpyval import SurpyvalData
from surpyval.recurrent.bayes import (
    ProportionalIntensityTarget,
    RecurrenceTarget,
)
from surpyval.utils.model_data import as_event_history

x = np.array([1.0, 2.0, 3.0, 5.0, 6.0, 8.0, 10.0, 10.0, 4.0, 9.0, 12.0])
i = np.array([1, 1, 1, 1, 2, 2, 2, 1, 3, 3, 3])
c = np.array([0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 1])
e = np.array(
    ["a", "b", "a", "b", "a", "b", None, None, "a", "b", None], dtype=object
)
Z = np.array([[0.0]] * 4 + [[1.0]] * 3 + [[0.0]] + [[1.0]] * 3)

FITTERS = sorted(
    name
    for name in dir(R)
    if not name.startswith("_")
    and hasattr(getattr(R, name), "_fit_from_recurrent_data")
    and hasattr(getattr(R, name), "fit")
)

_BUILT = {
    "ChangePoint": lambda: R.ChangePoint(R.CrowAMSAA, tau=5.0),
    "EffortClock": lambda: R.EffortClock(
        R.CrowAMSAA, ([4.0, 8.0, 12.0], [1.0, 2.0, 1.0])
    ),
    "SplineNHPP": lambda: R.SplineNHPP(knots=1),
}


def _fitter(name):
    return _BUILT[name]() if name in _BUILT else getattr(R, name)


def _rows(fitter):
    """The rows with what the fitter's ``fit`` takes, in hours."""
    takes = set(inspect.signature(fitter.fit).parameters)
    extra = {}
    if "Z" in takes:
        extra["Z"] = Z
    if "e" in takes:
        extra["e"] = e
    return SurpyvalData(x, c, i=i, unit="hours", **extra)


def _same(a, b, where="model"):
    """``a`` and ``b`` hold the same values, bit for bit."""
    if isinstance(a, dict):
        assert isinstance(b, dict) and a.keys() == b.keys(), where
        for k in a:
            _same(a[k], b[k], f"{where}[{k!r}]")
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b), where
        for k, (p, q) in enumerate(zip(a, b)):
            _same(p, q, f"{where}[{k}]")
    elif isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        np.testing.assert_array_equal(a, b, err_msg=where)
    elif isinstance(a, float) and np.isnan(a):
        assert isinstance(b, float) and np.isnan(b), where
    else:
        assert a == b, where


def _fit(fitter, data):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fitter._fit_from_recurrent_data(data)


def test_every_fitter_is_covered():
    assert len(FITTERS) == 27


@pytest.mark.parametrize("name", FITTERS)
def test_a_fit_from_the_rows_is_the_fit_from_the_histories(name):
    fitter = _fitter(name)
    rows = _rows(fitter)
    histories = as_event_history(rows)
    from_rows = _fit(fitter, rows)
    from_histories = _fit(fitter, histories)
    assert from_rows.unit == from_histories.unit == "hours"
    _same(from_rows.to_dict(), from_histories.to_dict())
    assert from_rows.data == from_histories.data


def test_every_internal_fit_reads_its_data_in_the_one_place():
    # Each _fit_from_recurrent_data (an override too) is wrapped by the
    # decorator that reads the data, so none can be reached without it.
    import sys

    import surpyval.recurrent  # noqa: F401

    classes = {
        cls
        for name, module in list(sys.modules.items())
        if name.startswith("surpyval.")
        for cls in vars(module).values()
        if isinstance(cls, type)
    }
    found = set()
    for cls in classes:
        if not cls.__module__.startswith("surpyval."):
            continue
        for attr in (
            "_fit_from_recurrent_data",
            "_fit_penalised_from_recurrent_data",
        ):
            if attr in vars(cls):
                method = vars(cls)[attr]
                method = getattr(method, "__func__", method)
                assert getattr(
                    method, "reads_event_history", False
                ), f"{cls.__qualname__}.{attr}"
                found.add(f"{cls.__qualname__}.{attr}")
    assert len(found) >= 15, sorted(found)


def test_the_bayes_targets_read_the_rows_as_the_histories():
    rows = SurpyvalData(x, c, i=i, unit="hours")
    histories = as_event_history(rows)
    params = [2.0, 0.9]
    a = RecurrenceTarget(R.CrowAMSAA, rows)
    b = RecurrenceTarget(R.CrowAMSAA, histories)
    assert a.data.equals(b.data)
    assert a.neg_ll(params) == b.neg_ll(params)

    rows = SurpyvalData(x, c, i=i, Z=Z, unit="hours")
    histories = as_event_history(rows)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mle = R.ProportionalIntensityNHPP.fit(histories)
    a = ProportionalIntensityTarget(mle, rows)
    b = ProportionalIntensityTarget(mle, histories)
    assert a.data.equals(b.data)
    np.testing.assert_array_equal(a.Z_items, b.Z_items)
    theta = a.start()
    assert a.neg_ll(theta) == b.neg_ll(theta)


def test_a_simulation_refits_as_it_is_drawn():
    # A simulation returns rows with units; a private refit takes them as
    # they are, as the calibration studies do.
    truth = R.GoelOkumoto.from_params([40.0, 0.04])
    rows = truth.time_terminated_simulation_data(60.0, random_state=1)
    assert isinstance(rows, SurpyvalData)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a = R.ChangePoint(R.GoelOkumoto)._fit_from_recurrent_data(rows)
        b = R.ChangePoint(R.GoelOkumoto)._fit_from_recurrent_data(
            as_event_history(rows)
        )
    _same(a.to_dict(), b.to_dict())


def test_rows_without_units_are_refused_as_before():
    with pytest.raises((AttributeError, TypeError, ValueError)):
        R.CrowAMSAA._fit_from_recurrent_data(SurpyvalData(x, c))
