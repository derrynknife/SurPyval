"""The covariance of a fit that is not at a maximum comes with the same
warning from every model (``utils.covariance_state``), and with the numbers
as they are."""

import copy
import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval.recurrent import CrowAMSAA

X = [3.1, 4.7, 5.2, 6.8, 7.7, 8.1, 9.4, 10.6]
Z = [[0.3], [-1.1], [0.6], [1.4], [-0.2], [-0.9], [0.1], [0.8]]

FITS = {
    "distribution": lambda: sp.Weibull.fit(X),
    "regression": lambda: sp.WeibullPH.fit(X, Z=Z),
    "Cox": lambda: sp.CoxPH.fit(X, Z=Z),
    "process": lambda: CrowAMSAA.fit(X),
    "spline": lambda: sp.RoystonParmar.fit(X),
}


def told(call):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = call()
    return np.asarray(out, dtype=float), caught


@pytest.mark.parametrize("which", FITS)
@pytest.mark.parametrize("name", ["covariance", "standard_errors"])
def test_the_same_words_and_the_same_numbers(which, name):
    model = copy.copy(FITS[which]())
    want, caught = told(getattr(model, name))
    assert not caught
    for state in ("no finite maximum", "unverified"):
        model.maximum = state
        found, caught = told(getattr(model, name))
        np.testing.assert_array_equal(found, want)
        (said,) = caught
        text = str(said.message)
        assert f"is not at a maximum (model.maximum is {state!r})" in text
        assert "its standard errors mean little" in text
        assert said.filename == __file__


def test_a_table_that_reads_them_does_not_repeat_it():
    model = copy.copy(FITS["regression"]())
    model.maximum = "unverified"
    caught = told(lambda: model.summary().to_numpy(dtype=float))[1]
    assert not any("mean little" in str(w.message) for w in caught)


def _frailty_rows():
    """Six groups that differ (a variance above 0, and no nan with it)."""
    rng = np.random.default_rng(3)
    groups = np.repeat(np.arange(6), 5)
    u = np.array([0.1, 0.3, 0.8, 1.5, 3.0, 6.0])[groups]
    x = np.round(10 * (rng.exponential(1, 30) / u) ** 0.7, 2) + 0.01
    return {"x": x, "groups": groups}


FRAILTY = {
    "frailty": lambda: sp.WeibullFrailty.fit(**_frailty_rows()),
    "mixed effects": lambda: sp.CoxMixedEffects.fit(
        **_frailty_rows(), Z=np.random.default_rng(4).normal(size=(30, 1))
    ),
    "competing risks": lambda: sp.CompetingRisksFrailty.fit(
        Z=None, e=["a", "b"] * 15, **_frailty_rows()
    ),
}


CAUSES = {
    "causes, Cox": lambda: sp.CompetingRisksProportionalHazards.fit(
        X, Z=Z, e=["a", "b"] * 4
    ),
    "one cause": lambda: sp.FineGray.fit(X, Z=Z, e=["a", "b"] * 4, event="a"),
}


@pytest.mark.parametrize("which", [*FRAILTY, *CAUSES])
def test_the_frailty_and_the_competing_risks_models_say_it_too(which):
    """Those of competing risks, whose covariance is called through
    ``value_method``, said nothing."""
    model = copy.copy({**FRAILTY, **CAUSES}[which]())
    names = [
        name
        for name in ("covariance", "standard_errors")
        if hasattr(type(model), name)
    ]
    assert "covariance" in names
    for name in names:
        want, caught = told(getattr(model, name))
        assert np.all(np.isfinite(want)) and not caught
        model.maximum, before = "unverified", model.maximum
        found, caught = told(getattr(model, name))
        model.maximum = before
        np.testing.assert_array_equal(found, want)
        assert len(caught) == 1
        assert "is not at a maximum" in str(caught[0].message)
