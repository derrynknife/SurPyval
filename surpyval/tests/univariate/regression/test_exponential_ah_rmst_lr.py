"""The likelihood-ratio ``rmst_cb`` of an ExponentialAH (#2008).

The hazard at a row is constant, so the restricted mean falls as it rises
and its bounds are read from the hazard's. A region that reaches a hazard of
0 has an upper bound of ``tau``; the search for it never ended.
"""

import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval.tests._helpers import no_warnings, quietly
from surpyval.tests.conformance.registry import CASE_BY_NAME
from surpyval.univariate.regression._likelihood_ratio import rmst_cb_lr
from surpyval.univariate.regression.additive_hazards._constant_hazard import (
    restricted_mean,
)

DATA = CASE_BY_NAME["NormalAH"].data()


@pytest.fixture(scope="module", params=[False, True], ids=["at 0", "centred"])
def model(request):
    return quietly(sp.ExponentialAH.fit, **DATA, center=request.param)


def test_an_upper_bound_open_at_tau_is_tau():
    model = quietly(sp.ExponentialAH.fit, **DATA)
    row = [0.0, -0.5]
    got = no_warnings(model.rmst_cb, 5.0, row, method="lr")
    hazard = model.cb(1.0, row, on="hf", method="lr")
    # (the region holds a negative hazard at the row)
    assert np.ravel(hazard)[0] < 0
    np.testing.assert_array_equal(np.ravel(got)[1], 5.0)
    h = np.ravel(hazard)[1]
    np.testing.assert_allclose(
        np.ravel(got)[0], (1 - np.exp(-5.0 * h)) / h, rtol=1e-10
    )


@pytest.mark.parametrize("alpha_ci", [0.2, 0.01])
def test_it_is_what_the_search_on_the_mean_finds(model, alpha_ci):
    # The search on the restricted mean itself, where it does end
    rows, taus = np.array([[1.0, 1.0]]), np.array([5.0])
    inside = np.zeros(1, dtype=bool)
    got = no_warnings(
        model.rmst_cb, taus, rows, method="lr", alpha_ci=alpha_ci
    )
    assert got[0, 1] < 5.0
    model._lr_searches = None
    searched = rmst_cb_lr(model, taus, rows, alpha_ci, "two-sided", inside)
    np.testing.assert_allclose(got, searched, rtol=1e-6)


def test_the_sides_are_the_other_way_round(model):
    row = [1.0, 1.0]
    both = np.ravel(model.rmst_cb(5.0, row, method="lr", alpha_ci=0.1))
    for k, bound in enumerate(("lower", "upper")):
        one = model.rmst_cb(5.0, row, method="lr", alpha_ci=0.05, bound=bound)
        np.testing.assert_allclose(np.ravel(one)[0], both[k], rtol=1e-6)
    # Past one half a one-sided bound is the other side's
    far = quietly(
        model.rmst_cb, 5.0, row, method="lr", alpha_ci=0.95, bound="lower"
    )
    np.testing.assert_allclose(np.ravel(far)[0], both[1], rtol=1e-6)


def test_each_horizon_and_row_is_its_own():
    model = quietly(sp.ExponentialAH.fit, **DATA)
    taus = np.array([0.0, 5.0, 12.0, 5.0])
    rows = np.array([[1.0, 1.0], [1.0, 1.0], [1.0, 1.0], [0.0, 0.5]])
    got = model.rmst_cb(taus, rows, method="lr")
    np.testing.assert_array_equal(got[0], 0.0)
    for i in (1, 2, 3):
        alone = model.rmst_cb(taus[i], rows[i], method="lr")
        np.testing.assert_allclose(got[i], np.ravel(alone), rtol=1e-9)


def test_a_row_with_no_restricted_mean_is_nan():
    model = quietly(sp.ExponentialAH.fit, **DATA)
    beta = model.params[1:]
    out = -10.0 * beta / (beta @ beta)  # a hazard well below 0
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        got = model.rmst_cb(5.0, [out, [1.0, 1.0]], method="lr")
    assert len(caught) == 1 and "1 of the 2 pairs" in str(caught[0].message)
    assert np.isnan(got[0]).all() and np.isfinite(got[1]).all()


def test_the_restricted_mean_of_a_constant_hazard():
    tau = np.full(5, 3.0)
    h = np.array([0.7, 1e-18, 0.0, -0.4, 1e300])
    np.testing.assert_allclose(
        restricted_mean(h, tau),
        [(1 - np.exp(-2.1)) / 0.7, 3.0, 3.0, 3.0, 1e-300],
        rtol=1e-14,
    )
