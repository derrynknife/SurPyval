"""Where every group entered late (``entry_selects="groups"``) the likelihood
can rise as the hazards grow without end, and a frailty fit that ran off so
says it (#2362)."""

import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval.univariate.regression.frailty._entry_interval import (
    RAN_OFF,
    told_of_run_off,
)
from surpyval.univariate.regression.frailty.frailty_fitter import (
    FrailtyFitter,
)

#: Ten groups of one, all running at the age 1. The best log-likelihood rises
#: with the rate, to -20.643648 as it grows without end
ROWS = {
    "x": 1 + np.array([0.05, 0.1, 0.1, 0.2, 0.3, 0.5, 1, 3, 20, 60]),
    "groups": np.arange(10),
    "tl": 1.0,
    "entry_selects": "groups",
}
CASES = [
    (sp.Exponential, "gamma"),
    (sp.Exponential, "inverse_gaussian"),
    (sp.Weibull, "gamma"),
    (sp.LogNormal, "gamma"),
    (sp.LogNormal, "inverse_gaussian"),
]


def told(fit):
    """A fit, and what it said of a search that ran off."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = fit()
    said = [str(w.message) for w in caught]
    return model, [m for m in said if "ran off to ever larger" in m]


def competing(tl, **options):
    rows = {**ROWS, "tl": tl, **options}
    return sp.CompetingRisksFrailty.fit(
        rows.pop("x"),
        None,
        ["a", "b"] * 5,
        distribution=sp.Exponential,
        **rows,
    )


def says_so(model, said):
    assert model.maximum == "no finite maximum"
    assert len(said) == 1
    assert said[0].startswith("No finite maximum: every group entered late")
    assert "are meaningless; use entry_selects='units'" in said[0]
    assert "a model without a frailty" in said[0]


@pytest.mark.parametrize("dist, family", CASES)
def test_a_fit_that_ran_off_says_so(dist, family):
    """These said "not proven", and nothing else."""
    fitter = FrailtyFitter.create(dist, family)
    says_so(*told(lambda: fitter.fit(**ROWS)))


def test_so_do_competing_risks_and_a_penalised_fit():
    says_so(*told(lambda: competing(1.0)))
    Z = np.array([[0, 1] * 5]).T
    fit = sp.ExponentialFrailty.fit
    says_so(*told(lambda: fit(Z=Z, penalizer=0.1, **ROWS)))


def test_the_estimates_are_those_of_the_search():
    model, _ = told(lambda: sp.ExponentialFrailty.fit(**ROWS))
    np.testing.assert_allclose(model._neg_ll, 20.643648, atol=1e-5)
    assert model.dist_params[0] > RAN_OFF


def test_a_fit_that_did_not_run_off_is_silent():
    # one group followed from the start: its likelihood falls to 0
    first = np.r_[0.0, np.ones(9)]
    # and every group late, but the hazards where they are best
    rng = np.random.default_rng([2026122618, 0])
    groups = np.repeat(np.arange(20), 3)
    x = 1 + 10 * rng.exponential(1, 60) ** (1 / 1.5)
    fits = (
        lambda: sp.ExponentialFrailty.fit(**{**ROWS, "tl": first}),
        lambda: sp.ExponentialFrailty.fit(
            **{**ROWS, "entry_selects": "units"}
        ),
        lambda: competing(first),
        lambda: competing(1.0, entry_selects="units"),
        lambda: sp.WeibullFrailty.fit(x, groups=groups, tl=1.0),
        lambda: sp.GammaFrailty.fit(x, groups=groups, tl=1.0),
    )
    for fit in fits:
        model, said = told(fit)
        assert not said and model.maximum != "no finite maximum"


@pytest.mark.parametrize("maximum", ["not proven", "unverified"])
def test_on_each_side_of_the_limit(maximum):
    one = np.full(3, 1.001 * RAN_OFF)
    with pytest.warns(UserWarning, match="No finite maximum: every group"):
        assert told_of_run_off(one, maximum) == "no finite maximum"
    # a single group below it is enough
    one[1] = 0.999 * RAN_OFF
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert told_of_run_off(one, maximum) == maximum
        # nor is it said twice
        assert told_of_run_off(2 * one, "no finite maximum") == (
            "no finite maximum"
        )
