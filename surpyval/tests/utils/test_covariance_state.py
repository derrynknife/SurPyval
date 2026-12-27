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
