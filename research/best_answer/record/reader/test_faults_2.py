"""What a second reading of the shared part found at bed296d6."""

import numpy as np
import pytest

import surpyval as sp
from surpyval.univariate.competing_risks import ParametricCompetingRisks

X = [4, 7, 9, 12, 15]
pytestmark = pytest.mark.filterwarnings("ignore")


def _limited_share():
    return sp.Weibull.fit([*X, 20, 20, 20], c=[0] * 5 + [1] * 3, lfp=True), {
        "lfp_p": 0.99
    }


def _zeros():
    return sp.Weibull.fit([0, 0, *X], zi=True), {"f0": 0.9}


def _intensity():
    model = sp.recurrent.ProportionalIntensityHPP.fit(
        [3, 8, 9, 4, 11], Z=[[0], [0], [0], [1], [1]], i=[1, 1, 1, 2, 2]
    )
    return model, {"coeffs": np.array([9.0])}


@pytest.mark.parametrize("fit", [_limited_share, _zeros, _intensity])
def test_a_parameter_kept_beside_params_was_changed(fit):
    model, change = fit()
    assert model.maximum_check().status == "proven"
    for name, value in change.items():
        assert hasattr(model, name)
        setattr(model, name, value)
    assert model.maximum_check().status != "proven"


def test_a_parts_parameters_were_changed():
    model = ParametricCompetingRisks.fit(
        [1, 2, 3, 4, 6, 8], list("ababab"), dist=sp.Weibull
    )
    model.models["b"].params = np.array([1.0, 9.0])
    assert model.maximum_check().status != "proven"


def test_the_same_fit_in_another_unit_is_as_proven():
    model = sp.Weibull.fit(X).rescale_time(24)
    assert model.maximum == "verified"
    assert model.maximum_check().status == "proven"
