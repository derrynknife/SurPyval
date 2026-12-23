"""An offset fit with no finite maximum names the limit it runs to (#2043).

As its offset runs to minus infinity a LogLogistic tends to a Logistic, and
the warning said so of every offset fit that ran off: that a Logistic "fits
these data at least as well", and to fit one instead. On truncated data the
likelihood can rise towards another limit, a power law, and no Logistic
then fits as well: on these 25 lives it lies 0.0071 below.
"""

import warnings

import numpy as np
import pytest
from scipy.optimize import minimize_scalar

import surpyval as sp

X = [23.368, 20.749, 22.988, 19.58, 28.374, 44.667, 35.45, 23.301, 20.062]
X += [38.834, 67.422, 33.872, 55.209, 25.072, 24.025, 19.239, 20.366, 21.394]
X += [44.29, 32.578, 20.296, 26.694, 35.169, 42.516, 23.857]
TL = 18.867


def _said(fit):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = fit()
    (text,) = [str(w.message) for w in caught]
    return model, text


def _power_law(x, tl):
    """The least negative log-likelihood of ``((x - g) / (tl - g))**-k``."""

    def neg_ll(u):
        g = tl - np.exp(u)
        logs = np.log((x - g) / (tl - g))
        k = x.size / logs.sum()
        return -(np.log(k) - np.log(x - g) - k * logs).sum()

    return minimize_scalar(neg_ll, bounds=(-3, 12), method="bounded").fun


def test_a_scale_falling_to_0_is_said_to_and_no_other_family_is_named():
    model, text = _said(lambda: sp.LogLogistic.fit(X, offset=True, tl=TL))
    assert model.maximum == "no finite maximum"
    assert "as alpha (112.3) falls to 0" in text
    assert "a power law on the window the data are truncated to" in text
    assert "Logistic distribution" not in text
    assert "surpyval.Logistic" not in text
    assert "likelihood-ratio bounds are measured from this fit, and " in text
    assert "such as cb and quantile_cb, can be short" in text
    # The power law is what the fit comes up to, and the Logistic is below
    limit = _power_law(np.array(X), TL)
    assert 0 < model.neg_ll() - limit < 1e-6
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        other = sp.Logistic.fit(X, tl=TL)
    assert other.neg_ll() - model.neg_ll() == pytest.approx(0.0071, abs=1e-4)
    # so the likelihood-ratio bounds are measured from the right level
    reference = model._lr_extended()._lr_reference_nll()
    assert reference == pytest.approx(limit, abs=1e-6)


def test_the_familys_limit_is_named_where_it_fits_as_well():
    # A long left tail, which no LogNormal has
    share = (np.arange(1, 41) - 0.5) / 40
    x = np.round(50 + 5 * np.log(-np.log1p(-share)), 3)
    model, text = _said(lambda: sp.LogNormal.fit(x, offset=True))
    assert model.maximum == "no finite maximum"
    assert "run on" in text or "runs on" in text
    assert "fit surpyval.Normal instead" in text
    assert "measured from the Normal fit, the best the LogNormal" in text
    assert "such as cb and quantile_cb, can be short" in text
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert sp.Normal.fit(x).neg_ll() <= model.neg_ll() + 1e-6


def test_a_limit_with_no_maximum_of_its_own_is_not_advised():
    # Lives past a window's start as an Exponential's: the offset runs off,
    # and so does a Logistic's mean
    rng = np.random.default_rng([2043, 30])
    n = int(rng.integers(12, 60))
    x = np.round(10.0 + rng.exponential(9, n), 3)
    model, text = _said(lambda: sp.LogLogistic.fit(x, offset=True, tl=10.0))
    assert model.maximum == "no finite maximum"
    assert "run on" in text and "surpyval.Logistic" not in text
    assert "compare their fits (surpyval.fit_best)" in text


def test_a_parameter_falling_to_0_without_an_offset_says_so_too():
    # An Exponential on lives in the later half of their window
    x = [6.0, 7.0, 8.0, 9.0, 9.5]
    model, text = _said(lambda: sp.Exponential.fit(x, tr=10.0))
    assert model.maximum == "no finite maximum"
    assert "falls to 0, towards a limit of the family" in text
    assert "no worse at a thousandth of it" in text


def test_a_family_with_no_limit_of_its_own_says_that_no_bound_means_anything():
    # The median's lower bound is minus infinity, and the search for it
    # stops at -5e7 with no word of its own
    rng = np.random.default_rng(0)
    x = np.round(20 + 9 * rng.exponential(1, 40), 3)
    model, text = _said(lambda: sp.Rayleigh.fit(x, offset=True, tl=20.0))
    assert model.maximum == "no finite maximum"
    assert "their standard errors and bounds are meaningless" in text
    assert "likelihood-ratio" not in text
