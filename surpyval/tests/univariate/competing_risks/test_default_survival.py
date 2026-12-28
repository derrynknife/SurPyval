"""The survival of all causes that ``CompetingRisks`` gives by default is
Kaplan-Meier's, which adds up to 1 with the cumulative incidences
(docs/proofs/nonparametric, Theorem 7; #2512)."""

import copy
import inspect
import pickle
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

import surpyval as sp

CR = sp.CompetingRisks
KM, NA = "Kaplan-Meier", "Nelson-Aalen"

#: Failures in ties, with and without what else a row can have; the first is
#: the example of #2512.
TIES = {"x": [10] * 6 + [20, 30, 40, 50], "e": list("aaabbb") + list("abab")}
DATA = {
    "ties": TIES,
    "running": {
        "x": [3, 3, 3, 5, 5, 8, 8, 9, 12, 12],
        "e": ["a", "b", None, "a", "a", "b", None, "b", "a", None],
    },
    "counts": {
        "x": [1, 2, 2, 3, 4, 4],
        "e": ["a", "a", "b", None, "b", "a"],
        "n": [3, 2, 4, 5, 1, 2],
    },
    "late entry": {
        "x": [4, 5, 5, 7, 8, 9, 9],
        "e": ["a", "b", "a", "b", None, "a", "b"],
        "tl": [0, 1, 2, 3, 3, 4, 6],
    },
    "weights": {
        "x": [1, 2, 2, 3, 4, 5, 5, 6, 7, 8, 9, 10],
        "e": ["a", "b", "a", None] * 3,
        "w": [1.5, 0.5, 1, 2, 1, 1, 0.5, 1.5, 1, 1, 2, 1],
    },
    "weights and late entry": {
        "x": [3, 4, 4, 5, 6, 7, 7, 8, 9, 10, 11, 12],
        "e": ["a", "b", "a"] * 4,
        "w": [1.5, 0.5, 1, 2, 1, 1, 0.5, 1.5, 1, 1, 2, 1],
        "tl": [0, 0, 0, 1, 1, 2, 3, 3, 4, 5, 6, 7],
    },
}


def fit(data, **kwargs):
    with warnings.catch_warnings():
        # (few effective units)
        warnings.simplefilter("ignore")
        return CR.fit(**data, **kwargs)


def times(data):
    x = np.unique(np.asarray(data["x"], dtype=float))
    return np.concatenate([[0.0], x, x + 0.25, [1e3]])


@pytest.mark.parametrize("name", list(DATA))
def test_the_parts_add_up_to_1(name):
    model, t = fit(DATA[name]), times(DATA[name])
    assert model.how == KM
    parts = model.cif(t, "a") + model.cif(t, "b")
    np.testing.assert_allclose(model.sf(t) + parts, 1.0, atol=1e-14)
    np.testing.assert_allclose(model.ff(t), parts, atol=1e-14)
    with np.errstate(divide="ignore"):
        np.testing.assert_allclose(model.Hf(t), -np.log(model.sf(t)))


@pytest.mark.parametrize("name", list(DATA))
def test_the_incidences_hang_on_neither(name):
    """Nor do their bounds, to the last bit."""
    data = DATA[name]
    t = times(data)[: len(np.unique(data["x"])) + 1]
    new, old = fit(data), fit(data, how=NA)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for cause in ("a", "b"):
            for function in ("cif", "iif"):
                got, was = (getattr(m, function)(t, cause) for m in (new, old))
                np.testing.assert_array_equal(got, was)
            for scale in ("log-log", "plain"):
                np.testing.assert_array_equal(
                    new.cb(t, cause, bound_type=scale),
                    old.cb(t, cause, bound_type=scale),
                )
            if "w" in data:  # (which has no such standard error)
                continue
            np.testing.assert_array_equal(
                np.ravel(new.rmtl(cause, t[-1])),
                np.ravel(old.rmtl(cause, t[-1])),
            )


def test_nelson_aalen_is_there_to_be_asked_for():
    model = fit(TIES, how=NA)
    share = np.array([6 / 10, 1 / 4, 1 / 3, 1 / 2, 1.0])
    np.testing.assert_allclose(
        model.sf([10, 20, 30, 40, 50]), np.exp(-np.cumsum(share)), rtol=1e-14
    )
    assert model.sf(10) + model.cif(10, "a") + model.cif(10, "b") > 1.148


@pytest.mark.parametrize("name", ["ties", "late entry", "weights"])
@pytest.mark.parametrize("cause", [None, "a"])
@pytest.mark.parametrize("on", ["sf", "ff", "Hf"])
def test_the_bounds_are_kaplan_meiers_to_the_end(name, cause, on):
    """At the last time too, where the survival can be 0 and its cumulative
    hazard infinite; for one cause with the others as running units."""
    data = {k: v for k, v in DATA[name].items() if k != "e"}
    e = np.array(DATA[name]["e"], dtype=object)
    failed = np.array([v is not None and cause in (None, v) for v in e])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        single = sp.KaplanMeier.fit(**data, c=np.where(failed, 0, 1))
        t = np.unique(np.asarray(data["x"], dtype=float))
        scales = ("log-log", "plain", "logit", "peto")
        for scale in scales[: 3 if "w" in data else 4]:
            np.testing.assert_allclose(
                fit(DATA[name]).cb(t, cause, on=on, bound_type=scale),
                single.cb(t, on=on, bound_type=scale),
                rtol=1e-9,
                atol=1e-12,
            )


def test_after_the_last_unit_failed():
    model = fit(TIES)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert model.sf(50) == 0 and model.ff(50) == 1
        assert model.Hf(50) == np.inf and model.Hf(60) == np.inf
        assert model.cb(50, on="sf")[0] == 0 and model.cb(50, on="ff")[1] == 1
        again = sp.from_dict(model.to_dict())
        assert again.how == KM and again.sf(50) == 0


def test_a_curve_that_ends_before_an_entry_is_said_once():
    """By the fit, whichever survival it gives; the bounds do not say it
    again at every call."""
    data = {"x": [1, 3, 4, 5, 6], "e": ["a", "b", "a", None, "b"]}
    with pytest.warns(UserWarning, match="reaches 0 at 1") as caught:
        model = CR.fit(**data, tl=[0, 2, 2, 2, 2])
    assert len(caught) == 1
    assert model.sf(1) == 0 and model.maximum == "no finite maximum"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model.cb([1, 3, 6], on="sf")
        model.cb([1, 3, 6], "a", on="Hf")
        figure, ax = plt.subplots()
        model.plot(stacked=True, ax=ax)
        plt.close(figure)


def test_every_way_to_a_model_has_the_default():
    for constructor in (CR.fit, CR.fit_from_df):
        assert inspect.signature(constructor).parameters["how"].default == KM
    model = fit(TIES)
    frame = pd.DataFrame({"t": TIES["x"], "why": TIES["e"]})
    one = CR.fit_from_df(frame, "t", "why")
    e = np.array(TIES["e"], dtype=object)
    two = CR.fit(sp.SurpyvalData(TIES["x"], e=e))
    for other in (one, two, copy.deepcopy(model)):
        assert other.how == KM
        np.testing.assert_array_equal(other.sf([10, 20]), model.sf([10, 20]))


def test_a_saved_model_keeps_its_own():
    """One saved before its ``how`` was is Nelson-Aalen's."""
    new, old = fit(TIES), fit(TIES, how=NA)
    t = [10, 20, 50]
    for model in (new, old):
        for back in (
            sp.from_dict(model.to_dict()),
            pickle.loads(pickle.dumps(model)),
        ):
            assert back.how == model.how
            np.testing.assert_array_equal(back.sf(t), model.sf(t))
    saved = old.to_dict()
    del saved["method"]
    back = sp.from_dict(saved)
    assert back.how == NA
    np.testing.assert_array_equal(back.sf(t), old.sf(t))
