"""Likelihood-ratio bounds of a limited-failure model far in the tail, where
the survival could be nearly 0 (#2043).

Where the level allows that every unit fails (a limited share of 1), the
least survival is that of the plain model, S(t). The searches hold the share
1e-9 below 1, which adds 1e-9 to it: the lower bound on a survival of
1.9e-17 was 1e-9, and the upper bound on the hazard there 0.95 for 2.45,
with no warning.
"""

import warnings

import numpy as np
import pytest
from scipy.optimize import minimize
from scipy.stats import chi2

import surpyval as sp
from surpyval._likelihood_ratio.engine import LikelihoodRatioSearches
from surpyval._likelihood_ratio.search import _PsiBoundSearch
from surpyval.tests._helpers import no_warnings, quietly
from surpyval.univariate import _direct_lr
from surpyval.univariate.parametric._likelihood_ratio_extended import (
    ExtendedLikelihoodRatio,
)


@pytest.fixture(scope="module")
def data():
    # 40 units: a few never fail, and the test stops at the 93% quantile
    rng = np.random.default_rng(100)
    x = 10 * rng.weibull(2.0, 40)
    x[rng.uniform(size=40) > 0.93] = np.inf
    end = np.quantile(x[np.isfinite(x)], 0.93)
    return np.minimum(x, end), (x > end).astype(int)


@pytest.fixture(scope="module")
def model(data):
    return quietly(sp.Weibull.fit, *data, lfp=True)


def _furthest(data, model, of):
    """The greatest ``of(H, beta)``, ``H`` the plain Weibull's cumulative
    hazard, over the part of the 95% region with a share of 1, searched
    from several of its points."""
    x, c = data
    failed = c == 0

    def neg_ll(at):
        z = at[1] * (np.log(x) - at[0])
        slope = np.log(at[1]) - np.log(x)
        return -np.sum(np.where(failed, slope + z, 0) - np.exp(z))

    most = model.neg_ll() + chi2.ppf(0.95, 1) / 2
    best = -np.inf
    for scale in (0.9, 1.0, 1.1, 1.3):
        for shape in (0.7, 1.0, 1.3):
            found = minimize(
                lambda at: -of(at),
                [np.log(model.params[0] * scale), model.params[1] * shape],
                method="SLSQP",
                constraints={
                    "type": "ineq",
                    "fun": lambda at: most - neg_ll(at),
                },
                bounds=[(None, None), (0.1, 20)],
                options={"ftol": 1e-13, "maxiter": 300},
            )
            if most - neg_ll(found.x) > -1e-8:
                best = max(best, -found.fun)
    return best


@pytest.mark.parametrize("t", [32.0, 42.0])
def test_the_bounds_with_every_unit_failing(data, model, t):
    assert 0.9 < model.lfp_p < 0.99

    def log_cumulative(at):
        return at[1] * (np.log(t) - at[0])

    H = np.exp(_furthest(data, model, log_cumulative))
    assert np.exp(-H) < 1e-8
    sf = no_warnings(model.cb, t, method="lr")
    np.testing.assert_allclose(sf[0], np.exp(-H), rtol=1e-5)
    np.testing.assert_allclose(
        no_warnings(model.cb, t, on="Hf", method="lr")[1], H, rtol=1e-6
    )
    lower = no_warnings(
        model.cb, t, alpha_ci=0.025, bound="lower", method="lr"
    )
    np.testing.assert_allclose(lower, sf[0], rtol=1e-6)

    def log_hazard(at):
        return np.log(at[1] / t) + log_cumulative(at)

    np.testing.assert_allclose(
        no_warnings(model.cb, t, on="hf", method="lr")[1],
        np.exp(_furthest(data, model, log_hazard)),
        rtol=1e-6,
    )


def test_the_conditional_survival_and_the_quantile(data, model):
    # The least survival over a window is that with a share of 1 too, and so
    # is the least time by which all but 2e-10 have failed (it was infinite:
    # no share 1e-9 short of 1 gets there)
    def log_hazard_over(at):
        log_H = at[1] * (np.log([22.0, 42.0]) - at[0])
        return np.log(np.diff(np.exp(log_H))[0])

    least = np.exp(-np.exp(_furthest(data, model, log_hazard_over)))
    assert least < 1e-12
    both = no_warnings(model.cs_cb, 20.0, 22.0, method="lr")
    np.testing.assert_allclose(both[0], least, rtol=1e-5)
    # (a one-sided level past one half is the other side's)
    one = {"alpha_ci": 0.975, "bound": "upper", "method": "lr"}
    np.testing.assert_allclose(
        quietly(model.cs_cb, 20.0, 22.0, **one), least, rtol=1e-5
    )

    survivors = 2e-10

    def sooner(at):
        return -(at[0] + np.log(-np.log(survivors)) / at[1])

    lower, upper = no_warnings(model.quantile_cb, 1 - survivors, method="lr")
    np.testing.assert_allclose(
        lower, np.exp(-_furthest(data, model, sooner)), rtol=1e-6
    )
    assert upper == np.inf


def test_with_units_dead_on_arrival_and_with_the_share_held(data, model):
    x, c = data
    t = 42.0
    both = quietly(
        sp.Weibull.fit, np.r_[x, 0, 0], np.r_[c, 0, 0], lfp=True, zi=True
    )
    lower = no_warnings(both.cb, t, method="lr")[0]
    assert 0 < lower < 1e-16
    held = quietly(sp.Weibull.fit, x, c, lfp=True, fixed={"lfp_p": 0.95})
    assert no_warnings(held.cb, t, method="lr")[0] >= 0.05


def test_a_value_not_confirmed_leaves_the_others_right(monkeypatch):
    # With units dead on arrival as well: the search of the second quantile
    # with a share of 1 is not confirmed. Its end was left infinite in
    # silence, and the first's with it, at 37.110. The right ends are the
    # region's by a likelihood written apart from the package's. (The bounds
    # of the model with a share of 1 are solved now, and right to more digits.
    # So they are asked for first, and then the searches'.)
    x = np.array(
        "4.329 .907 16.765 9.521 16.765 13.964 4.757 11.683 16.765 16.765 "
        "3.247 11.678 8.693 16.765 4.657 12.377 16.765 7.474 10.54 16.765 "
        "7.076 4.646 10.176 12.183 12.589 15.991 10.806 10.54 13.656 8.028 "
        "4.297 12.781 15.229 1.765 9.119 16.765 7.636 1.868 16.765 8.536 "
        "11.273 9.016 11.277 10.298 11.357 6.51 11.194 7.026 0 0 0 0".split(),
        dtype=float,
    )
    c = (x == 16.765).astype(int)
    model = quietly(sp.Weibull.fit, x, c=c, lfp=True, zi=True)
    kwds = {"alpha_ci": 0.01, "method": "lr"}
    solved = no_warnings(model.quantile_cb, [1 - 1e-8, 1 - 2e-10], **kwds)
    np.testing.assert_allclose(solved[:, 0], [37.0278083, 39.9061592], 1e-8)
    assert np.isinf(solved[:, 1]).all()
    monkeypatch.setattr(_direct_lr, "_LEAST_CRIT", np.inf)
    # (gone on from the point that the check finds, the search comes to the
    # right ends too, #2470)
    model = quietly(sp.Weibull.fit, x, c=c, lfp=True, zi=True)
    searched = no_warnings(model.quantile_cb, [1 - 1e-8, 1 - 2e-10], **kwds)
    np.testing.assert_allclose(searched, solved, rtol=1e-7)
    # and where it stays where it stopped, it says so
    monkeypatch.setattr(_PsiBoundSearch, "_gone_on", lambda *a: None)
    model = quietly(sp.Weibull.fit, x, c=c, lfp=True, zi=True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        both = model.quantile_cb([1 - 1e-8, 1 - 2e-10], **kwds)
    np.testing.assert_allclose(both[:, 0], [37.028, 39.906], rtol=3e-5)
    assert np.isinf(both[:, 1]).all()
    said = [str(w.message) for w in caught]
    assert len(said) == 1 and "qf for 1 of 2 value(s)" in said[0]
    assert "not confirmed" in said[0]
    alone = no_warnings(model.quantile_cb, 1 - 1e-8, **kwds)
    np.testing.assert_allclose(alone[0], both[0, 0], rtol=1e-9)


def test_a_band_end_not_confirmed_is_taken_and_warned_of(model, monkeypatch):
    # (no fit is known whose band meets this, so the plain model's search is
    # made to say it: its lower end was then dropped in silence)
    right = no_warnings(model.cb, 42.0, method="lr")
    search = LikelihoodRatioSearches._cb_lr_at

    def not_confirmed(self, t, on, crit, bound, unsettled=None):
        if not isinstance(self, ExtendedLikelihoodRatio):
            unsettled.append((0, -1.0))
        return search(self, t, on, crit, bound, unsettled)

    monkeypatch.setattr(LikelihoodRatioSearches, "_cb_lr_at", not_confirmed)
    with pytest.warns(RuntimeWarning, match=r"at t = \[42.0\].*not confirmed"):
        band = model.cb(42.0, method="lr")
    np.testing.assert_array_equal(band, right)
