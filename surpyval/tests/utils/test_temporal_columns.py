"""Polars and Arrow durations and dates are refused as numpy's are.

A Polars ``Duration`` or ``Datetime`` Series, or an Arrow duration or
timestamp array, used to be read in its storage ticks (a day was 8.64e10
microseconds, and a Weibull fit to days came back with a scale of 2.7e11,
without a word), as were numpy durations and dates given to
``MultivariateSurpyvalData``. Each data class now refuses them as
Conventions says, naming the argument and how to convert. Neither
library is needed: their cases skip where it is not installed.
"""

import datetime

import numpy as np
import pandas as pd
import pytest

import surpyval as sp
from surpyval import SurpyvalData
from surpyval.multivariate import MultivariateSurpyvalData
from surpyval.recurrent import CrowAMSAA

DAYS = [1.0, 2.0, 3.0, 5.0]
DURATIONS = "holds durations"
DATES = "holds dates or times"


def _polars():
    pl = pytest.importorskip("polars")
    return pl


def _arrow():
    return pytest.importorskip("pyarrow")


def _durations():
    td = [datetime.timedelta(days=d) for d in DAYS]
    return [
        pytest.param(
            lambda: np.array([1, 2, 3, 5], dtype="timedelta64[D]"), id="np"
        ),
        pytest.param(lambda: pd.Series(td), id="pandas"),
        pytest.param(
            lambda: _arrow() and pd.Series(td, dtype="duration[ns][pyarrow]"),
            id="pandas-arrow",
        ),
        pytest.param(lambda: _polars().Series(td), id="polars"),
        pytest.param(lambda: _arrow().array(td), id="arrow"),
        pytest.param(lambda: _arrow().chunked_array([td]), id="arrow-chunked"),
    ]


def _dates():
    days = [datetime.date(2020, 1, k) for k in (1, 2, 4, 8)]
    stamps = [datetime.datetime(2020, 1, k) for k in (1, 2, 4, 8)]
    times = [datetime.time(k) for k in (1, 2, 4, 8)]
    return [
        pytest.param(lambda: np.array(stamps, dtype="datetime64[s]"), id="np"),
        pytest.param(lambda: pd.Series(stamps), id="pandas"),
        pytest.param(lambda: _polars().Series(stamps), id="polars-datetime"),
        pytest.param(lambda: _polars().Series(days), id="polars-date"),
        pytest.param(lambda: _polars().Series(times), id="polars-time"),
        pytest.param(lambda: _arrow().array(stamps), id="arrow-timestamp"),
        pytest.param(lambda: _arrow().array(days), id="arrow-date"),
        pytest.param(lambda: _arrow().array(times), id="arrow-time"),
    ]


@pytest.mark.parametrize("make", _durations())
def test_surpyval_data_refuses_durations(make):
    with pytest.raises(ValueError, match=DURATIONS) as info:
        SurpyvalData(x=make())
    assert str(info.value).startswith("'x'")
    with pytest.raises(ValueError, match=f"'tl' {DURATIONS}"):
        SurpyvalData(x=[2.0, 3, 4, 6], tl=make())


@pytest.mark.parametrize("make", _dates())
def test_surpyval_data_refuses_dates(make):
    with pytest.raises(ValueError, match=DATES) as info:
        SurpyvalData(x=make())
    assert "dates_to_durations" in str(info.value)


@pytest.mark.parametrize("make", _durations())
def test_a_fit_refuses_durations(make):
    # Before: Weibull.fit of a Polars Duration gave a scale of 2.7e11
    with pytest.raises(ValueError, match=DURATIONS):
        sp.Weibull.fit(make())


@pytest.mark.parametrize("make", _durations())
def test_a_recurrent_fit_refuses_durations(make):
    with pytest.raises(ValueError, match=DURATIONS):
        CrowAMSAA.fit(make(), i=[1, 1, 2, 2])


@pytest.mark.parametrize("make", _durations())
def test_multivariate_data_refuses_durations(make):
    with pytest.raises(ValueError, match=f"'x' {DURATIONS}"):
        MultivariateSurpyvalData([make(), DAYS])


@pytest.mark.parametrize("make", _dates())
def test_multivariate_data_refuses_dates(make):
    with pytest.raises(ValueError, match=f"'x' {DATES}"):
        MultivariateSurpyvalData([DAYS, make()])


def test_multivariate_data_refuses_numpy_arrays_and_frames_of_them():
    # Before: read as numbers (1 day as 1.0, a date as 1.58e15)
    with pytest.raises(ValueError, match=f"'x' {DURATIONS}"):
        MultivariateSurpyvalData(
            np.array([[1, 2], [3, 4]], dtype="timedelta64[D]")
        )
    with pytest.raises(ValueError, match=f"'x' {DURATIONS}"):
        MultivariateSurpyvalData(
            pd.DataFrame({"a": DAYS, "b": pd.to_timedelta(DAYS, unit="D")})
        )
    x = [[1.0, 2.0], [3.0, 4.0]]
    t = np.zeros((2, 2, 2), dtype="timedelta64[D]")
    with pytest.raises(ValueError, match=f"'t' {DURATIONS}"):
        MultivariateSurpyvalData(x, t=t)
    with pytest.raises(ValueError, match=f"'xl' {DATES}"):
        MultivariateSurpyvalData(
            x,
            c=[[2, 0], [0, 0]],
            xl=np.array([["2020-01-01"] * 2] * 2, dtype="datetime64[D]"),
            xr=x,
        )


def test_a_polars_frame_of_durations_is_refused():
    pl = _polars()
    frame = pl.DataFrame({"a": DAYS, "b": pl.Series(DAYS).cast(pl.Duration)})
    with pytest.raises(ValueError, match=f"'x' {DURATIONS}"):
        MultivariateSurpyvalData(frame)


def test_numbers_from_each_library_are_still_read():
    pl, pa = _polars(), _arrow()
    expected = SurpyvalData(x=DAYS)
    assert SurpyvalData(x=pl.Series(DAYS)) == expected
    assert SurpyvalData(x=pa.array(DAYS)) == expected
    data = MultivariateSurpyvalData([pl.Series(DAYS), pa.array(DAYS)])
    np.testing.assert_array_equal(data.x, np.column_stack([DAYS, DAYS]))


def test_the_message_says_how_to_convert_a_polars_series():
    pl = _polars()
    series = pl.Series([datetime.timedelta(days=d) for d in DAYS])
    with pytest.raises(ValueError, match="Polars Series") as info:
        SurpyvalData(x=series)
    assert "total_seconds()" in str(info.value)
    # ... and what it suggests works
    days = (series.dt.total_seconds() / 86400).to_numpy()
    assert SurpyvalData(x=days) == SurpyvalData(x=DAYS)
