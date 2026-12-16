"""Model dictionaries made from a class's declaration.

A class using ``SerialisableMixin`` that declares ``_model_tag``,
``_model_kind`` and ``_fields`` gets its ``to_dict`` and ``from_dict``
from them (``surpyval.serialisation.declared_to_dict`` and
``declared_from_dict``). These tests pin the machinery on a class of their
own, the text the converted models write (recorded from the hand-written
methods they replaced), and the older layouts they still read.
"""

import json
from typing import ClassVar

import numpy as np
import pandas as pd
import pytest

import surpyval as sp
from surpyval import recurrent as rc
from surpyval.degradation.rul import InducedFailureDistribution
from surpyval.serialisation import (
    ARRAY,
    FLOAT,
    INT,
    NAN,
    Entry,
    Field,
    Maximum,
    SerialisableMixin,
    declared_to_dict,
)
from surpyval.tests._helpers import json_round_trip


class Toy(SerialisableMixin):
    _model_tag = "Toy"
    _model_kind = "a toy model"
    _dict_notes = "The toy's notes."
    _fields: ClassVar[tuple[Entry, ...]] = (
        Field("params", ARRAY),
        Field("n", INT, default=0),
        Field("rate", FLOAT, attr="_rate", old_keys=("old_rate",)),
        Field("stopped_at", NAN, default=np.nan),
        Field("extra", optional=True),
        Maximum(),
    )

    def __init__(self):
        self.extra = None
        self.maximum = "unknown"


class LaterToy(Toy):
    _model_tag = "LaterToy"
    _model_kind = "a later toy model"
    _schema_version = 3
    _fields = Toy._fields + (Field("new", optional=True, since=5),)


def toy(**attrs):
    model = Toy()
    model.params = np.array([1.0, 2.0])
    model.n = 3
    model._rate = 0.5
    model.stopped_at = np.nan
    for name, value in attrs.items():
        setattr(model, name, value)
    return model


def test_keys_are_written_in_the_declared_order():
    d = toy(extra="kept", maximum="verified").to_dict()
    assert list(d) == [
        "model",
        "params",
        "n",
        "rate",
        "stopped_at",
        "extra",
        "maximum",
        "schema",
    ]
    assert d["model"] == "Toy" and d["stopped_at"] is None
    assert d["schema"] == 1


def test_an_optional_field_left_empty_is_left_out():
    d = toy().to_dict()
    assert "extra" not in d
    # (and "unknown" is not written as the maximum)
    assert "maximum" not in d


def test_a_round_trip_reads_every_field_back():
    restored = Toy.from_dict(json_round_trip(toy(extra=[1, 2]).to_dict()))
    np.testing.assert_array_equal(restored.params, [1.0, 2.0])
    assert restored.n == 3 and isinstance(restored.n, int)
    assert restored._rate == 0.5
    assert np.isnan(restored.stopped_at)
    assert restored.extra == [1, 2]
    assert restored.maximum == "unknown"


def test_an_older_dictionary_reads_with_defaults_and_old_keys():
    old = {"model": "Toy", "params": [1.0], "old_rate": 2.0}
    restored = Toy.from_dict(old)
    assert restored.n == 0
    assert restored._rate == 2.0
    assert np.isnan(restored.stopped_at)
    # an optional field missing leaves the attribute as the class made it
    assert restored.extra is None


def test_a_missing_entry_is_refused_naming_it():
    with pytest.raises(ValueError, match="'rate'"):
        Toy.from_dict({"model": "Toy", "params": [1.0]})


def test_another_class_dictionary_is_refused():
    with pytest.raises(ValueError, match="Must create a toy model"):
        Toy.from_dict({"model": "Other", "params": [1.0], "rate": 1.0})


def test_the_class_and_field_versions_are_the_least_stamped():
    model = LaterToy()
    model.params, model.n, model._rate = np.array([1.0]), 1, 0.5
    model.stopped_at = 2.0
    assert model.to_dict()["schema"] == 3
    model.new = "value"
    assert model.to_dict()["schema"] == 5


def test_to_dict_is_documented_with_its_keys():
    doc = Toy.to_dict.__doc__
    assert "The toy's notes." in doc
    for key in ("params", "n", "rate", "stopped_at", "extra", "maximum"):
        assert f"``{key}``" in doc
    assert "a toy model" in Toy.from_dict.__doc__


def test_a_class_writing_its_own_to_dict_keeps_it():
    class Own(Toy):
        _model_tag = "Own"
        _model_kind = "an own model"
        _fields = Toy._fields

        def to_dict(self):
            out = declared_to_dict(self)
            out["own"] = True
            return out

    model = Own()
    model.params, model.n, model._rate = np.array([1.0]), 1, 0.5
    model.stopped_at = 1.0
    assert model.to_dict()["own"] is True
    assert Own.from_dict(model.to_dict()).n == 1


# -- The text the converted models write ------------------------------------
#
# Recorded from the hand-written to_dict each declaration replaced: the
# dictionaries are the same, key for key and byte for byte.

GOLDEN = {
    "jm": (
        lambda: rc.JelinskiMoranda.from_params([20, 0.01], n=15),
        '{"model": "JelinskiMorandaModel", "params": [20.0, 0.01], "n": 15, '
        '"how": "from_params", "maximum": "not applicable", "schema": 1}',
    ),
    "lv": (
        lambda: rc.LittlewoodVerrall.from_params([3.0, 10.0, 2.0], n=20),
        '{"model": "LittlewoodVerrallModel", "params": [3.0, 10.0, 2.0], '
        '"psi": "linear", "n": 20, "how": "from_params", "covariance": null, '
        '"maximum": "not applicable", "schema": 1}',
    ),
    "crow": (
        lambda: rc.CrowAMSAA.from_params([260.0, 1.2]),
        '{"model": "ParametricRecurrenceModel", "dist": "Crow-AMSAA", '
        '"params": [260.0, 1.2], "how": "from_params", "covariance": null, '
        '"maximum": "not applicable", "schema": 1}',
    ),
    "induced": (
        lambda: InducedFailureDistribution(
            np.array([1.5, 2.5, np.inf]), 10.0, "linear", stress=[1.0]
        ),
        '{"model": "InducedFailureDistribution", "samples": [1.5, 2.5, null], '
        '"threshold": 10.0, "path_name": "linear", "stress": [1.0], '
        '"schema": 1}',
    ),
}


@pytest.mark.parametrize("name", sorted(GOLDEN))
def test_the_text_written_is_that_of_the_hand_written_method(name):
    make, text = GOLDEN[name]
    model = make()
    assert model.to_json() == text
    # and it is read back to the same text
    assert sp.from_json(text).to_json() == text


# -- Older layouts still read -----------------------------------------------

rng = np.random.default_rng(7)
Z = rng.normal(size=(30, 2))
X = rng.weibull(1.5, 30) * 10 * np.exp(-0.3 * Z[:, 0])
C = (rng.uniform(size=30) < 0.2).astype(int)


def test_additive_hazards_reads_a_covariance_saved_as_cov():
    model = sp.AdditiveHazards.fit(X, Z, C)
    d = model.to_dict()
    old = {("cov" if k == "covariance" else k): v for k, v in d.items()}
    restored = sp.from_dict(old)
    np.testing.assert_allclose(restored.covariance(), model.covariance())


def test_aalen_reads_a_penalty_saved_as_coef_penalty():
    model = sp.AalenAdditive.fit(X, Z, C, penalizer=0.1)
    d = model.to_dict()
    old = {
        ("coef_penalty" if k == "penalizer" else k): v for k, v in d.items()
    }
    assert sp.from_dict(old).penalizer == 0.1


def test_royston_parmar_reads_a_dictionary_without_sizes():
    model = sp.RoystonParmar.fit(X, C)
    d = model.to_dict()
    for key in ("n", "n_events", "_neg_ll", "ic_n", "maximum"):
        d.pop(key, None)
    restored = sp.from_dict(d)
    assert restored.n == 0 and restored.n_events == 0
    assert restored.maximum == "unknown"
    np.testing.assert_allclose(restored.sf([5.0]), model.sf([5.0]))


def test_an_mcf_saved_with_a_nan_variance_has_none():
    log = pd.DataFrame(
        {"x": [1.0, 3, 5, 2, 4], "i": [1, 1, 1, 2, 2], "c": [0, 0, 1, 0, 1]}
    )
    model = rc.NonParametricCounting.fit_from_df(
        log, x_col="x", i_col="i", c_col="c"
    )
    d = model.to_dict()
    d["var"] = float("nan")
    assert sp.from_dict(d).var is None


def test_a_littlewood_verrall_dictionary_without_its_form_is_linear():
    d = json.loads(GOLDEN["lv"][1])
    for key in ("psi", "how"):
        d.pop(key)
    restored = sp.from_dict(d)
    assert restored.psi_form == "linear" and restored.how == "from_params"
