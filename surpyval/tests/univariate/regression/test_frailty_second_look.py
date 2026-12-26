"""A frailty fit that ends at a variance of 0 is searched once more from a
large one: the likelihood can have a higher peak there (#2372)."""

import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval.univariate.regression.frailty import frailty_fitter as ff

#: Its highest log-likelihood at each variance falls from -24.384 at 0 to
#: -24.71 at 0.6, and rises to -22.899 at 3.13
ISSUE = {
    "x": [3.1, 6.1, 5.1, 12.1, 18.1, 10.1, 2.1, 5.1, 7.1, 0.1],
    "Z": np.array([[0, 1, 0, 1, 0, 0, 1, 1, 1, 0]]).T,
    "groups": [0, 0, 0, 1, 1, 1, 2, 2, 2, 3],
    "tl": [0, 1, 1, 1, 1, 0, 0, 1, 1, 0],
}
C = [0, 1, 0, 0, 0, 0, 0, 1, 0, 0]


def weibull():
    return sp.WeibullFrailty.fit(c=C, **ISSUE)


def causes():
    event = [None if c else "a" for c in C]
    rows = dict(ISSUE)
    x, Z = rows.pop("x"), rows.pop("Z")
    return sp.CompetingRisksFrailty.fit(x, Z, event, **rows)


def told(fit):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = fit()
    return model, " ".join(str(w.message) for w in caught)


@pytest.mark.parametrize("fit", [weibull, causes])
def test_the_higher_peak_is_found(fit):
    model, said = told(fit)
    np.testing.assert_allclose(model.theta, 3.13326, rtol=1e-4)
    np.testing.assert_allclose(-model._neg_ll, -22.899306, atol=1e-5)
    assert model.maximum == "not proven" and "boundary 0" not in said


@pytest.mark.parametrize("fit", [weibull, causes])
def test_where_it_takes_too_long_the_check_finds_it(monkeypatch, fit):
    monkeypatch.setattr(ff, "MOST_ROWS_TO_LOOK_AGAIN", 5)
    model, said = told(fit)
    assert model.theta == 0 and ff.NOT_LOOKED in said
    check = model.maximum_check()
    assert check.status == "beaten"
    np.testing.assert_allclose(check.params[-1], 3.13326, rtol=1e-4)
    np.testing.assert_allclose(check.by, 1.485084, atol=1e-5)


def test_what_the_note_on_a_variance_of_0_says_was_tried():
    # groups that are alike, with late entry: nothing is proven
    x, groups = np.tile([1.4, 1.9, 2.7], 8), np.repeat(np.arange(8), 3)
    by = {"groups": groups, "tl": np.r_[np.ones(12), np.zeros(12)]}
    model, said = told(lambda: sp.WeibullFrailty.fit(x, **by))
    assert model.theta == 0 and model.maximum == "not proven"
    assert ff.LOOKED in said and ff.NOT_LOOKED not in said
    # a proof is of every variance
    model, said = told(lambda: sp.WeibullFrailty.fit(x, groups=groups))
    assert model.maximum == "verified" and model.theta == 0
    assert ff.LOOKED not in said and ff.NOT_LOOKED not in said


def test_from_where_it_looks():
    assert ff.looks_again("gamma", 5000, 2) == 2
    assert ff.looks_again("positive_stable", 10, 2) == pytest.approx(2 / 3)
    assert ff.looks_again("gamma", 5001, 2) is None
    assert ff.looks_again("gamma", 10, 1) is None


def test_a_fit_at_0_is_not_left_for_a_search_that_ran_off(monkeypatch):
    """With every group late a search can end higher far out."""
    x = [3.246, 1.661, 8.41, 4.747, 2.499, 8.774]
    x += [6.721, 12.163, 1.188, 1.152, 2.39, 7.933]
    fitter = ff.FrailtyFitter.create(sp.Weibull, "inverse_gaussian")
    model, _ = told(
        lambda: fitter.fit(x, groups=np.repeat(np.arange(6), 2), tl=1.0)
    )
    assert model.theta == 0 and model.maximum == "local maximum"
    assert fitter._higher_peak(model) is None
    # it did end higher, and was turned down for that
    monkeypatch.setattr(ff._Search, "ran_off", lambda self, u: None)
    theta, _, by = fitter._higher_peak(model)
    assert theta > 1 and by > 1e-6
