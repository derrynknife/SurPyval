"""Bounds of an additive hazards model at a covariate row where some
parameters the data allow give a negative hazard (#1884).

The support is kept at the observations, so such parameters are in the
likelihood region and among the refits, but at the row they make no
distribution. A bound ends at the edge of its function's range there. Of the
likelihood-ratio bounds only those on ``sf``, ``ff`` and ``Hf`` did: at 95%
``hf`` had a lower end of -0.061 and ``df`` of -0.083. A bootstrap bound on
the survival over a window (``cs_cb``) reached 1.09."""

import numpy as np
import pytest
from scipy.stats import chi2

import surpyval as sp
from surpyval.tests._helpers import (
    no_warnings,
    quietly,
    search_from_the_estimate,
)
from surpyval.tests.conformance.registry import CASE_BY_NAME
from surpyval.univariate.regression._likelihood_ratio import lr_search
from surpyval.univariate.regression.additive_hazards._constant_hazard import (
    _reaches_0,
)

DATA = CASE_BY_NAME["NormalAH"].data()
ROW, X = [0.0, -0.5], 5.0


@pytest.fixture(params=["region", "search"])
def fitted(request, monkeypatch):
    """The fit, its bounds read from its convex region, or searched for from
    the estimate."""
    if request.param == "search":
        search_from_the_estimate(monkeypatch)
    model = quietly(sp.ExponentialAH.fit, **DATA)
    return model, request.param


@pytest.mark.parametrize("alpha_ci", [0.2, 0.05, 0.01])
def test_a_likelihood_ratio_bound_ends_at_the_range(fitted, alpha_ci):
    model, _ = fitted
    # (the region holds parameters with a hazard of 0 there, and below)
    crit = chi2.ppf(1 - alpha_ci, 1)
    assert _reaches_0(lr_search(model, False), np.array(ROW), crit)
    asked = {"method": "lr", "alpha_ci": alpha_ci}
    got = {
        on: np.ravel(no_warnings(model.cb, X, ROW, on=on, **asked))
        for on in ("hf", "Hf", "sf", "ff", "df")
    }
    h = got["hf"][1]
    assert h > model.hf(X, ROW)
    # The hazard is the same at every time: everything follows from it
    want = {
        "hf": [0, h],
        "Hf": [0, h * X],
        "sf": [np.exp(-h * X), 1],
        "ff": [0, -np.expm1(-h * X)],
        "df": [0, h * np.exp(-h * X) if h * X < 1 else np.exp(-1) / X],
    }
    for on, ends in want.items():
        np.testing.assert_allclose(got[on], ends, rtol=1e-6)
        assert not np.any(np.signbit(got[on]))
    for on in ("hf", "df"):
        low = no_warnings(model.cb, X, ROW, on=on, bound="lower", method="lr")
        assert low == 0


def test_a_time_with_no_upper_bound_is_said_to_have_none():
    # A hazard of 0 is in the region, so the median has no upper end, as the
    # mean has none; the search ended at 3.2e8, "not confirmed"
    model = quietly(sp.ExponentialAH.fit, **DATA)
    h = np.ravel(model.cb(X, ROW, on="hf", method="lr"))[1]
    for call, H in (
        (lambda: model.quantile_cb(0.5, ROW, method="lr"), np.log(2)),
        (lambda: model.mean_cb(ROW, method="lr"), 1.0),
    ):
        got = np.ravel(no_warnings(call))
        np.testing.assert_allclose(got, [H / h, np.inf], rtol=1e-6)


@pytest.mark.parametrize("method", ["bootstrap", "bca"])
@pytest.mark.parametrize("name", ["Exponential", "Weibull", "Gamma"])
def test_a_bootstrap_bound_stays_in_the_range(name, method):
    model = quietly(sp.AH(getattr(sp, name)).fit, **DATA)
    asked = {"method": method, "n_boot": 60, "random_state": 1}
    lo, hi = np.ravel(quietly(model.cs_cb, 2.0, 3.0, ROW, **asked))
    assert 0 < lo < 1 and hi == 1  # 1.04 to 1.09
    # and at a row where no refit has a negative hazard nothing moves
    H = -np.log(np.ravel(quietly(model.cs_cb, 2.0, 3.0, [1.0, 1.5], **asked)))
    assert np.all(H > 0)
    for on in ("hf", "Hf", "df", "sf"):
        ends = np.ravel(quietly(model.cb, X, ROW, on=on, **asked))
        assert np.all(ends >= 0) and (on != "sf" or np.all(ends <= 1))
