"""The likelihood-ratio ``rmst_cb`` of an ExponentialAH (#2008).

The hazard at a row is constant, so the restricted mean falls as it rises
and its bounds are read from the hazard's. A region that reaches a hazard of
0 has an upper bound of ``tau``; the search for it never ended.
"""

import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval._likelihood_ratio.search import _PsiBoundSearch
from surpyval.tests._helpers import (
    no_warnings,
    quietly,
    search_from_the_estimate,
)
from surpyval.tests.conformance.registry import CASE_BY_NAME
from surpyval.univariate.regression._likelihood_ratio import (
    lr_search,
    rmst_cb_lr,
)
from surpyval.univariate.regression.additive_hazards._constant_hazard import (
    _reaches_0,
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
    # (the region holds a hazard of 0 at the row, and below)
    assert np.ravel(hazard)[0] == 0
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


@pytest.fixture(scope="module")
def stopping_short():
    """A verified fit on which the search from the estimate for the upper end
    of the hazard's interval stops short, and says so."""
    r = np.random.default_rng([2008, 4])
    Z = np.column_stack([r.normal(size=60), r.random(60) > 0.5]).astype(float)
    r.uniform(size=60)
    x = r.exponential(1 / np.maximum(0.06 + Z @ [0.03, 0.03], 0.01))
    end = np.quantile(x, 0.8)
    x, c = np.minimum(x, end), (x > end).astype(int)
    return sp.ExponentialAH.fit(x, Z, c=c, center=True), Z


@pytest.mark.parametrize(
    "row, alpha_ci, want", [("max", 0.01, 3.64515), ("mean", 0.05, 8.03875)]
)
def test_an_end_of_the_hazard_not_confirmed_is_not_used(
    stopping_short, row, alpha_ci, want, monkeypatch
):
    model, Z = stopping_short
    assert model.maximum == "verified"
    row = getattr(Z, row)(axis=0)
    asked = {"method": "lr", "alpha_ci": alpha_ci}
    # Over the convex region nothing is left in doubt (#1884)
    hazard = no_warnings(model.cb, 1.0, row, on="hf", **asked)
    got = no_warnings(model.rmst_cb, 20.0, row, **asked)
    # (by a convex search over the region, written apart)
    np.testing.assert_allclose(np.ravel(got)[0], want, rtol=1e-5)
    read = restricted_mean(np.ravel(hazard)[1:], np.array([20.0]))
    np.testing.assert_allclose(read[0], want, rtol=1e-5)
    # By the search from the estimate, as where the likelihood is not concave,
    # which stays here where it stopped. (Gone on from the point that the
    # check finds it comes to the second's end,
    # ``test_an_end_of_the_hazard_that_the_search_goes_on_to``, #2470.)
    search_from_the_estimate(monkeypatch)
    monkeypatch.setattr(_PsiBoundSearch, "_gone_on", lambda *a: None)
    monkeypatch.setattr(model, "_lr_searches", None)  # (what it has kept)
    with pytest.warns(RuntimeWarning, match="not confirmed"):
        hazard = model.cb(1.0, row, on="hf", **asked)
    got = no_warnings(model.rmst_cb, 20.0, row, **asked)
    np.testing.assert_allclose(np.ravel(got)[0], want, rtol=1e-5)
    read = restricted_mean(np.ravel(hazard)[1:], np.array([20.0]))
    assert read[0] > 1.003 * want


def test_an_end_of_the_hazard_that_the_search_goes_on_to(
    stopping_short, monkeypatch
):
    model, Z = stopping_short
    row = Z.mean(axis=0)
    asked = {"on": "hf", "method": "lr", "alpha_ci": 0.05}
    convex = no_warnings(model.cb, 1.0, row, **asked)
    search_from_the_estimate(monkeypatch)
    monkeypatch.setattr(model, "_lr_searches", None)  # (what it has kept)
    searched = no_warnings(model.cb, 1.0, row, **asked)
    np.testing.assert_allclose(searched, convex, rtol=1e-6)


def test_a_hazard_of_0_in_the_region_is_seen():
    from scipy.stats import chi2

    model = quietly(sp.ExponentialAH.fit, **DATA)
    search = lr_search(model, reported=False)
    crit = chi2.ppf(0.95, 1)
    for row, low in (([0.0, -0.5], True), ([1.0, 1.0], False)):
        hazard = np.ravel(model.cb(1.0, row, on="hf", method="lr"))
        assert (hazard[0] == 0) == low
        assert _reaches_0(search, np.array(row), crit) == low


def test_a_missing_covariate_is_nan_and_no_more():
    model = quietly(sp.ExponentialAH.fit, **DATA)
    rows = [[np.nan, 1.0], [1.0, 1.0]]
    got = no_warnings(model.rmst_cb, 5.0, rows, method="lr")
    assert np.isnan(got[0]).all() and np.isfinite(got[1]).all()
