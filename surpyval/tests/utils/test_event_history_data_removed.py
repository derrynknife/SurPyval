"""EventHistoryData left the public interface in v0.31 (deprecated in
v0.30): a SurpyvalData with each row's unit ``i`` is the one container
for several rows per unit. A fitted recurrent model's ``data``, and what
the simulations return, are one; the fits keep the EventHistoryData they
work on as ``_event_data`` (``event_data(model)``), so no number moves.
``surpyval.EventHistoryData``, ``surpyval.handle_xicn`` and
``Items.event_history_data()`` say what replaces them."""

import pickle
import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval import SurpyvalData
from surpyval.recurrent import GeneralizedRenewal
from surpyval.utils.event_history_data import EventHistoryData
from surpyval.utils.model_data import event_data
from surpyval.utils.notation import Items
from surpyval.utils.recurrent_utils import handle_xicn

X = [2.0, 5.0, 8.0, 3.0, 9.0]
I = [1, 1, 1, 2, 2]  # noqa: E741 - the package's name for the unit ids
C = [0, 0, 1, 0, 1]


@pytest.mark.parametrize("name", ["EventHistoryData", "handle_xicn"])
def test_the_top_level_names_say_what_replaces_them(name):
    with pytest.raises(AttributeError) as caught:
        getattr(sp, name)
    message = str(caught.value)
    assert "removed in v0.31" in message
    assert "SurpyvalData(x, c, n, i=i" in message
    assert not hasattr(sp, name)
    assert name not in sp.__all__
    with pytest.raises(ImportError, match="removed in v0.31"):
        exec(f"from surpyval import {name}", {})


def test_star_import_no_longer_gets_them():
    namespace: dict = {}
    with warnings.catch_warnings():
        # the data functions deprecated by date warn on a star import
        warnings.simplefilter("ignore", FutureWarning)
        exec("from surpyval import *", namespace)
    assert "EventHistoryData" not in namespace
    assert "handle_xicn" not in namespace


def test_items_event_history_data_names_surpyval_data():
    items = Items.parse("A: 5, 9, 12+")
    with pytest.raises(AttributeError, match="removed in v0.31") as caught:
        items.event_history_data()
    assert "Items.surpyval_data()" in str(caught.value)


def _fitted():
    return sp.CrowAMSAA.fit(
        [1, 3, 5, 2, 4, 6],
        i=[1, 1, 1, 2, 2, 2],
        c=[0, 0, 1, 0, 0, 1],
        tl=[0.5, 0.5, 0.5, 1, 1, 1],
    )


def test_a_models_data_is_the_rows_of_the_histories_it_fitted():
    model = _fitted()
    kept = event_data(model)
    assert isinstance(kept, EventHistoryData)
    assert isinstance(model.data, SurpyvalData)
    assert model.data is model.data  # built once
    assert model.data.equals(kept.to_surpyval_data(), rtol=0)
    # item_ids means what it meant: the units, once each.
    assert model.data.item_ids == kept.item_ids == [1, 2]
    assert list(model.data.i) == [1, 1, 1, 2, 2, 2]
    # tl is the late entry on each unit's first row only.
    tl = np.asarray(model.data.tl, dtype=float)
    assert tl[0] == 0.5 and tl[3] == 1.0
    assert np.all(np.isneginf(tl[[1, 2, 4, 5]]))


def test_a_model_from_parameters_has_none():
    model = sp.CrowAMSAA.from_params([2.0, 1.5])
    assert event_data(model) is None
    assert getattr(model, "data", None) is None


def test_refitting_the_data_gives_the_same_model():
    model = _fitted()
    again = sp.CrowAMSAA.fit(model.data)
    assert np.array_equal(again.params, model.params)
    assert event_data(again).equals(event_data(model), rtol=0)


def test_pickles_keep_the_histories_and_read_old_ones():
    model = _fitted()
    model.data  # the rows, once built, travel too
    back = pickle.loads(pickle.dumps(model))
    assert event_data(back).equals(event_data(model), rtol=0)
    assert back.data.equals(model.data, rtol=0)
    # A model pickled before v0.31 kept its EventHistoryData as data.
    old = pickle.loads(pickle.dumps(model))
    held = old.__dict__
    held["data"] = held.pop("_event_data")
    held.pop("_data_rows")
    assert event_data(old) is held["data"]
    assert old.data.equals(model.data, rtol=0)


def test_a_saved_event_history_data_reads_as_surpyval_data():
    data = handle_xicn(X, i=I, c=C)
    for read in (sp.from_dict(data.to_dict()), sp.from_json(data.to_json())):
        assert isinstance(read, SurpyvalData)
        assert read.equals(data.to_surpyval_data(), rtol=0)


def _renewal_simulation():
    truth = GeneralizedRenewal.from_params([10.0, 2.0], 0.5, kijima="i")
    return truth.time_terminated_simulation_data(T=100, items=3)


def test_simulations_return_surpyval_data_that_refits_as_before():
    model = sp.CrowAMSAA.from_params([2.0, 1.5])
    rows = model.count_terminated_simulation_data(
        events=5, items=2, random_state=1
    )
    held = handle_xicn(**model._simulate_count_xicn(5, 2, 1))
    assert isinstance(rows, SurpyvalData)
    assert rows.equals(held.to_surpyval_data(), rtol=0)
    assert rows.item_ids == [1, 2]
    a = sp.CrowAMSAA.fit(rows)
    b = sp.CrowAMSAA.fit(held)
    assert np.array_equal(a.params, b.params)
    np.random.seed(0)
    assert isinstance(_renewal_simulation(), SurpyvalData)


@pytest.mark.parametrize(
    "run",
    [
        lambda: sp.CrowAMSAA.fit(X, i=I, c=C).data,
        lambda: sp.HPP.fit(X, i=I, c=C).data,
        lambda: sp.NonParametricCounting.fit(X, i=I, c=C).data,
        lambda: sp.GeneralizedRenewal.fit(X, i=I, c=C).data,
        lambda: sp.CrowAMSAA.fit(SurpyvalData(X, C, i=I)).data,
        lambda: sp.CrowAMSAA.fit(
            [3.0, 7.0, 4.0],
            i=[1, 1, 2],
            windows={1: [(0, 5), (6, 10)], 2: [(0, 8)]},
        ).data,
        lambda: _renewal_simulation(),
    ],
)
def test_the_fits_and_simulations_warn_nobody(run):
    np.random.seed(0)
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        run()
