"""An offset fit with no finite maximum names the limit it runs to (#2043).

As its offset runs to minus infinity a LogLogistic tends to a Logistic, and
the warning said so of every offset fit that ran off: that a Logistic "fits
these data at least as well", and to fit one instead. On truncated data the
likelihood can rise towards another limit, a power law, and no Logistic
then fits as well: on these 25 lives it lies 0.0071 below.
"""

import re
import warnings

import numpy as np
import pytest
from scipy.optimize import minimize_scalar

import surpyval as sp
from surpyval.univariate.parametric.optimised_fit import OptimisedFitMixin
from surpyval.utils.no_maximum import fit_anyway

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


def _said_of(monkeypatch, fit, **found):
    """As ``_said``, the LogLogistic's search having ``found`` the
    parameters named there on their way to a limit. Which it finds so where
    it stops, or whether any, can hang on the last digits, which differ
    between processors and versions of numpy; what is said of them, and
    whether a Logistic is advised, does not."""
    search = OptimisedFitMixin._fit_numerically

    def as_found(self, *args, **kwargs):
        results = search(self, *args, **kwargs)
        if self.name == "LogLogistic" and "_runaway" in results:
            results.update({"_runaway": [], "_falling_to_0": [], **found})
            results.update(_runaway_by_limit=False, _warning=None)
        return results

    with monkeypatch.context() as patch:
        patch.setattr(OptimisedFitMixin, "_fit_numerically", as_found)
        return _said(fit)


def _power_law(x, tl):
    """The least negative log-likelihood of ``((x - g) / (tl - g))**-k``."""

    def neg_ll(u):
        g = tl - np.exp(u)
        logs = np.log((x - g) / (tl - g))
        k = x.size / logs.sum()
        return -(np.log(k) - np.log(x - g) - k * logs).sum()

    return minimize_scalar(neg_ll, bounds=(-3, 12), method="bounded").fun


def _on_a_window():
    return sp.LogLogistic.fit(X, offset=True, tl=TL)


def test_a_scale_falling_to_0_is_said_to(monkeypatch):
    model, text = _said_of(monkeypatch, _on_a_window, _falling_to_0=["alpha"])
    assert model.maximum == "no finite maximum"
    assert re.search(r"as alpha \([^)]*\) falls to 0", text)
    assert "a power law on the window the data are truncated to" in text
    assert "surpyval.Logistic" not in text


def test_no_other_family_is_named_where_the_limit_is_a_power_law():
    # The whole fit: alpha "falls to 0", or "runs on" on some processors
    model, text = _said(_on_a_window)
    assert model.maximum == "no finite maximum"
    assert "as alpha (" in text
    assert "Logistic distribution" not in text
    assert "surpyval.Logistic" not in text
    assert "likelihood-ratio bounds are measured from this fit, and " in text
    assert "such as cb and quantile_cb, can be short" in text
    # The power law is what the fit comes up to (to within rounding, on
    # either side of it), and the Logistic is below
    limit = _power_law(np.array(X), TL)
    assert model.neg_ll() == pytest.approx(limit, rel=0, abs=1e-6)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # (which is refused, as it runs to a law of its own)
        with fit_anyway():
            other = sp.Logistic.fit(X, tl=TL)
    assert other.neg_ll() - model.neg_ll() == pytest.approx(0.0071, abs=1e-4)
    # so the likelihood-ratio bounds are measured from the right level
    reference = model._lr_extended()._lr_reference_nll()
    assert reference == pytest.approx(limit, abs=1e-6)


def _anyway(dist, x):
    """Data proven to have no peak, fitted all the same."""
    with fit_anyway():
        return dist.fit(x, offset=True)


def test_the_familys_limit_is_named_where_it_fits_as_well():
    # A long left tail, which no LogNormal has
    share = (np.arange(1, 41) - 0.5) / 40
    x = np.round(50 + 5 * np.log(-np.log1p(-share)), 3)
    model, text = _said(lambda: _anyway(sp.LogNormal, x))
    assert model.maximum == "no finite maximum"
    assert "run on" in text or "runs on" in text
    assert "fit surpyval.Normal instead" in text
    assert "measured from the Normal fit, the best the LogNormal" in text
    assert "such as cb and quantile_cb, can be short" in text
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert sp.Normal.fit(x).neg_ll() <= model.neg_ll() + 1e-6


def _past_a_window():
    """An offset fit to lives past a window's start as an Exponential's:
    the offset runs off, and so does a Logistic's mean."""
    rng = np.random.default_rng([2043, 30])
    n = int(rng.integers(12, 60))
    x = np.round(10.0 + rng.exponential(9, n), 3)
    return sp.LogLogistic.fit(x, offset=True, tl=10.0)


def test_a_limit_with_no_maximum_of_its_own_is_not_advised(monkeypatch):
    model, text = _said_of(
        monkeypatch, _past_a_window, _runaway=["gamma", "beta"]
    )
    assert model.maximum == "no finite maximum"
    assert "run on" in text and "surpyval.Logistic" not in text
    assert "compare their fits (surpyval.fit_best)" in text


def test_nor_is_it_where_the_search_ends_in_rounding():
    # The whole fit: its offset stops at about -3.5e5, where the last digits
    # decide whether the search finds that it runs off. Where it does not,
    # the limit past the Logistic says so (test_offset_past_the_logistic.py)
    model, text = _said(_past_a_window)
    assert model.maximum == "no finite maximum"
    assert "surpyval.Logistic" not in text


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
