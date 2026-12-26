"""Frailty fits whose groups all entered late: the likelihood can be highest
as the hazards grow without end, and the fit says so (#2362)."""

import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval.univariate.regression.frailty import _late_groups as lg
from surpyval.univariate.regression.frailty.frailty_fitter import (
    FrailtyFitter,
)

#: Ten groups of one, all running at the age 1. The best log-likelihood rises
#: with the rate, to -20.643648 as it grows without end
PAST = np.array([0.05, 0.1, 0.1, 0.2, 0.3, 0.5, 1, 3, 20, 60])
ROWS = {
    "x": 1 + PAST,
    "groups": np.arange(10),
    "tl": 1.0,
    "entry_selects": "groups",
}


def told(fit):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = fit()
    return model, [str(w.message) for w in caught]


def lomax(kappa):
    """The best log-likelihood of ``ROWS`` with an Exponential and a gamma
    at ``kappa = 1 + nu / rate``: the time past the entry is Lomax."""
    s = np.log1p(PAST / kappa).sum()
    n = PAST.size
    return n * np.log(n / s) - n * np.log(kappa) - s - n


def test_the_likelihood_of_the_example_rises_with_the_rate():
    at = 1 + np.geomspace(1e-9, 1e6, 400)
    assert np.all(np.diff([lomax(k) for k in at]) < 0)
    model, _ = told(lambda: sp.ExponentialFrailty.fit(**ROWS))
    np.testing.assert_allclose(-model._neg_ll, lomax(1.0), atol=1e-6)


@pytest.mark.parametrize(
    "dist, family",
    [
        (sp.Exponential, "gamma"),
        (sp.Exponential, "inverse_gaussian"),
        (sp.Weibull, "gamma"),
        (sp.LogNormal, "gamma"),
        (sp.LogNormal, "inverse_gaussian"),
    ],
)
def test_a_fit_that_ran_off_says_so(dist, family):
    """These said "not proven" and warned of nothing."""
    model, said = told(lambda: FrailtyFitter.create(dist, family).fit(**ROWS))
    assert model.maximum == "no finite maximum"
    assert model.maximum_exists is not True
    said = [m for m in said if m.startswith("No finite maximum: ")]
    assert len(said) == 1
    assert "every group entered late (tl)" in said[0]
    assert "is not known" in said[0] and "entry_selects='units'" in said[0]


def test_competing_risks_that_ran_off():
    fit = sp.CompetingRisksFrailty.fit
    rows = {**ROWS, "distribution": sp.Exponential}
    x = rows.pop("x")
    model, said = told(lambda: fit(x, None, ["a", "b"] * 5, **rows))
    assert model.maximum == "no finite maximum"
    assert sum("every group entered late" in m for m in said) == 1
    # one group followed from the start, and the hazards cannot grow so
    rows["tl"] = np.r_[0.0, np.ones(9)]
    model, said = told(lambda: fit(x, None, ["a", "b"] * 5, **rows))
    assert model.maximum == "not proven"
    assert not any("every group entered late" in m for m in said)


def _sample(seed, late):
    """Twelve groups of three, that all lived to the age ``late``."""
    rng = np.random.default_rng([2026122620, seed])
    x = []
    while len(x) < 36:
        ages = 10 * (rng.exponential(1, 3) / rng.gamma(2, 0.5)) ** 0.7
        if np.all(ages > late):
            x += ages.tolist()
    return {"x": np.array(x), "groups": np.repeat(np.arange(12), 3)}


@pytest.mark.parametrize("fitter", [sp.WeibullFrailty, sp.ExponentialFrailty])
def test_an_ordinary_fit_is_left_as_it_is(fitter):
    rows = _sample(0, 1.0)
    late = {"tl": 1.0, "entry_selects": "groups"}
    model, said = told(lambda: fitter.fit(**rows, **late))
    assert model.maximum == "not proven"
    assert not any("every group entered late" in m for m in said)
    # the same as from a search that does not look at the far end
    from surpyval.utils.no_maximum import estimates_only

    with estimates_only():
        plain, _ = told(lambda: fitter.fit(**rows, **late))
    np.testing.assert_allclose(model.dist_params, plain.dist_params)
    np.testing.assert_allclose(model.theta, plain.theta)


def climbed(name, neg_ll, at_entry=0.1, maximum="not proven"):
    return lg.Climbed(name, maximum, neg_ll, at_entry)


def settle(first, far=None, near=()):
    out, said = told(
        lambda: lg.settled(
            first, None if far is None else lambda: far, lambda: list(near)
        )
    )
    return (*out, [m.split(":")[0] for m in said])


def test_what_is_reported():
    """The rule, by itself: an ordinary peak is kept, below a higher far end
    as a local maximum."""
    usual, away = climbed("usual", 5.0), climbed("away", 4.0, 1e9)
    lower = climbed("away", 6.0, 1e9)
    local, none = "local maximum", "no finite maximum"
    assert settle(usual) == ("usual", "not proven", [])
    assert settle(usual, lower) == ("usual", "not proven", [])
    assert settle(usual, away) == ("usual", local, ["A local maximum"])
    # a far end no higher but for rounding is none
    level = climbed("away", 5.0 - 1e-8, 1e9)
    assert settle(usual, level) == ("usual", "not proven", [])
    # what ran off, with and without a peak elsewhere
    assert settle(away) == ("away", none, ["No finite maximum"])
    assert settle(away, None, [away]) == ("away", none, ["No finite maximum"])
    assert settle(away, None, [away, usual])[:2] == ("usual", local)
    assert settle(lower, None, [usual]) == ("usual", "not proven", [])
    bad = climbed("bad", 3.0, maximum="unverified")
    assert settle(away, None, [bad]) == ("away", none, ["No finite maximum"])
    assert settle(bad, away) == ("bad", "unverified", [])


def test_the_hazard_is_raised():
    t = np.array([0.5, 3.0])
    for dist, params in ((sp.Weibull, [4.0, 1.7]), (sp.Exponential, [0.2])):
        up = lg.with_raised_hazard(dist.name, np.array(params))
        np.testing.assert_allclose(
            dist.Hf(t, *up), lg.FAR * dist.Hf(t, *params), rtol=1e-9
        )
    assert lg.least_at_entry(np.array([0.0, np.inf])) == 0
    assert lg.least_at_entry(np.array([np.nan, 1.0])) == np.inf
    assert lg.least_at_entry(np.zeros(0)) == 0
