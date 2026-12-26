"""A reading known as a range: how it is written, kept and saved, and who
refuses it."""

import json

import numpy as np
import pandas as pd
import pytest

from surpyval import (
    DegradationAnalysis,
    ItemLifetime,
    LandmarkCox,
    Measurements,
    SurpyvalData,
    WienerProcess,
)
from surpyval.utils.reading import as_array, as_list, checked, ranges

BELOW = (-np.inf, 2.8)
READINGS = {0.0: 2.1, 30.0: BELOW, 60.0: (2.5, 3.5), 90.0: (4.0, np.inf)}


@pytest.mark.parametrize(
    "given, kept",
    [
        (3, 3.0),
        (np.float64(3), 3.0),
        ((3, 3), 3.0),
        ((np.float64(2), 3), (2.0, 3.0)),
        ((-np.inf, 2.8), BELOW),
        ((12, np.inf), (12.0, np.inf)),
    ],
)
def test_what_a_reading_may_be(given, kept):
    found = checked(given)
    assert found == kept and type(found) is type(kept)
    if isinstance(kept, tuple):
        assert all(type(end) is float for end in found)


@pytest.mark.parametrize(
    "given",
    [
        np.inf,
        np.nan,
        None,
        True,
        "ab",
        (3, 2),
        (np.nan, 2),
        (None, 2.8),
        (True, 3),
        (-np.inf, np.inf),
        (np.inf, np.inf),
        (1, 2, 3),
        ((1, 2), (3, 4)),
        # (two readings, it may be)
        [1, 2],
        np.array([1.0, 2.0]),
    ],
)
def test_what_it_may_not_be(given):
    assert checked(given) is None
    said = (
        r"at (age )?0 must be one finite number, or .* a tuple \(low, high\)"
    )
    with pytest.raises(ValueError, match=said):
        ItemLifetime("A", right_censored=100, markers={0: given})
    with pytest.raises(ValueError, match=said):
        Measurements({"A": {0: given, 1: 2.0}})


def test_the_refusal_of_a_missing_reading_says_what_one_below_a_limit_is():
    with pytest.raises(ValueError, match="which is a range up to that limit"):
        ItemLifetime("A", right_censored=100, markers={0: np.nan})


def test_readings_as_an_array():
    numbers = as_array([1.0, 2.0])
    assert numbers.shape == (2,) and not ranges(numbers).any()
    some = as_array(READINGS.values())
    assert some.shape == (4, 2)
    assert ranges(some).tolist() == [False, True, True, True]
    assert as_list(some) == list(READINGS.values())


def _data():
    return SurpyvalData.from_items(
        [
            ItemLifetime("A", right_censored=100, markers=READINGS),
            ItemLifetime("B", observed=80, markers={0: 2.0, 40: 2.2}),
        ]
    )


def test_a_record_keeps_a_range_and_saves_it():
    item = _data().to_items()[0]
    assert item.markers == READINGS
    text = item.to_json()
    json.loads(text, parse_constant=pytest.fail)
    assert ItemLifetime.from_json(text) == item
    later = item.update_markers(95, (3, np.inf))
    assert later.markers[95.0] == (3.0, np.inf)


def test_a_dataset_keeps_a_range_and_saves_it():
    data = _data()
    assert data.markers["A"] == READINGS
    assert data.censor_at(50).markers == {
        "A": {0.0: 2.1, 30.0: BELOW},
        "B": {0.0: 2.0, 40.0: 2.2},
    }
    text = data.to_json()
    saved = json.loads(text, parse_constant=pytest.fail)
    # (v0.36, schema 8, would fail on it without saying why)
    assert saved["schema"] == 9
    assert SurpyvalData.from_json(text) == data
    numbers = SurpyvalData.from_items([data.to_items()[1]])
    assert "schema" not in numbers.to_dict()


def test_measurements_with_ranges():
    m = Measurements({"wear": {"A": READINGS}}, units={"wear": "mm"})
    text = json.dumps(m.to_dict(), allow_nan=False)
    assert Measurements.from_dict(json.loads(text)) == m
    data = SurpyvalData([100, 80], c=[1, 0], i=["A", "B"], m=m)
    assert data.to_dict()["schema"] == 9
    assert SurpyvalData.from_dict(data.to_dict()) == data


def test_a_table_has_two_columns_of_limits():
    m = Measurements({"A": READINGS, "B": {0: 2.0}})
    df = m.to_dataframe()
    assert list(df.columns) == ["i", "x", "low", "high"]
    assert df["low"].tolist() == [2.1, -np.inf, 2.5, 4.0, 2.0]
    assert df["high"].tolist() == [2.1, 2.8, 3.5, np.inf, 2.0]
    for pair in (("low", "high"), ["low", "high"]):
        back = Measurements.from_dataframe(
            df, i_col="i", x_col="x", m_col=pair
        )
        assert back == m
    # (numbers alone keep the one column)
    assert "value" in Measurements({"A": {0: 2.0}}).to_dataframe().columns
    # a column whose name is a tuple is one column
    named = pd.DataFrame({"i": ["A"], "x": [0.0]})
    named[("m", "mm")] = [2.0]
    one = Measurements.from_dataframe(
        named, i_col="i", x_col="x", m_col=("m", "mm")
    )
    assert one == Measurements({"A": {0: 2.0}})


def test_a_table_with_a_blank_end_is_refused():
    df = Measurements({"A": READINGS}).to_dataframe()
    df.loc[1, "low"] = np.nan
    with pytest.raises(ValueError, match="1 blank cell, in rows 1"):
        Measurements.from_dataframe(
            df, i_col="i", x_col="x", m_col=("low", "high")
        )
    with pytest.raises(ValueError, match=r"or the two \(low, high\)"):
        Measurements.from_dataframe(
            df, i_col="i", x_col="x", m_col=("low", "high", "x")
        )


@pytest.mark.parametrize("model", [DegradationAnalysis, WienerProcess])
def test_a_degradation_fit_refuses_a_range_and_names_the_joint_model(model):
    m = Measurements(
        {k: {0: 1.0, 10: 2.0, 20: 3.1 + k, 30: (3, 4)} for k in range(4)}
    )
    kwargs = {"threshold": 5.0}
    said = r"4 are ranges \(unit 0's at 30: \(3, 4\)\)\. A joint model takes"
    with pytest.raises(ValueError, match=said):
        model.fit(m, **kwargs)


def test_a_landmark_model_refuses_a_range_and_names_the_joint_model():
    rng = np.random.default_rng(1)
    x = rng.weibull(2.0, 30) * 100 + 10
    readings = {k: {0: float(rng.normal())} for k in range(30)}
    readings[7][5.0] = BELOW
    data = SurpyvalData(x, i=range(30), m=readings)
    said = r"A landmark model .*1 is a range \(unit 7's at 5: \(-inf, 2.8\)\)"
    with pytest.raises(ValueError, match=said):
        LandmarkCox.fit(data, at=[5.0, 20.0], horizon=40.0)
