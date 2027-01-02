"""Gamma processes fitted to readings without a maximum: where the reported
shape stops, and that a bootstrap does not search for one."""

import warnings

import numpy as np
import pytest

from surpyval.degradation import GammaProcess
from surpyval.utils.no_maximum import estimates_only, fit_anyway


def test_a_line_but_for_rounding_ends_no_lower_than_a_million():
    # increments of 1.5 a unit of time to rounding, in steps of 5.5 or so
    x = np.array([3.1, 8.3, 14.7, 2.2, 9.9, 13.4])
    i = np.repeat([0, 1], 3)
    y = 1.5 * x
    with pytest.warns(UserWarning, match="No finite maximum"):
        model = GammaProcess.fit(x, y, i, 30.0)
    assert model.maximum == "no finite maximum"
    # it was a million a step: 1.9e5 here, where 0.36 had 1e6
    np.testing.assert_allclose(model.alpha, 1e6, rtol=1e-12)
    np.testing.assert_allclose(model.alpha / model.beta, 1.5, rtol=1e-12)
    with pytest.warns(UserWarning, match="No finite maximum"):
        fine = GammaProcess.fit(x / 1e3, y, i, 30.0)
    # and still a million a step where the steps are short
    assert fine.alpha > 1e8


@pytest.mark.parametrize("refit", [estimates_only, fit_anyway])
def test_a_refit_proven_without_a_maximum_is_not_searched(refit, monkeypatch):
    # one unit that did not move, and one that did, drawn twice
    x = np.tile([2.0, 4.0], 3)
    y = np.array([1.0, 1.0, 2.135, 6.196, 2.135, 6.196])
    i = np.repeat([0, 1, 2], 2)

    def search(*args, **kwargs):
        raise AssertionError("searched")

    monkeypatch.setattr(GammaProcess, "_censored_fit", search)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with refit():
            model = GammaProcess.fit(x, y, i, 30.0)
    assert model.maximum == "no finite maximum"
    np.testing.assert_allclose(model.alpha / model.beta, 4.061 / 2, rtol=1e-9)
    # the life at that limit, one time all but for a thousandth
    at = (30.0 - model.y0) / (4.061 / 2)
    np.testing.assert_allclose(model.qf([0.025, 0.975]), at, rtol=1e-3)


def test_a_bootstrap_counts_them_as_without_a_maximum():
    x = np.tile([2.0, 4.0], 3)
    y = np.array([1.0, 1.0, 2.135, 6.196, 2.752, 5.010])
    i = np.repeat([0, 1, 2], 2)
    model = GammaProcess.fit(x, y, i, 30.0)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.cb(20.0, method="bootstrap", n_boot=60, random_state=5)
    said = " ".join(str(w.message) for w in caught)
    assert "28 with no finite maximum, kept at the estimate" in said
    assert "unverified maximum" not in said
