"""Where every group entered late (``entry_selects="groups"``) the likelihood
can rise as the hazards grow without end, and a frailty fit that ran off so
says it (#2362)."""

import warnings

import numpy as np
import pytest
from autograd import grad
from autograd import numpy as anp

import surpyval as sp
from surpyval.univariate.regression import _fit_skeleton
from surpyval.univariate.regression.frailty._entry_interval import (
    ASKED_PAST,
    log_hazard,
    ran_off,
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
    (sp.Weibull, "lognormal"),
    (sp.Gompertz, "gamma"),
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
    assert model.dist_params[0] > 1e6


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


def test_large_groups_reach_large_sums_with_ordinary_hazards():
    """A hazard of 1 a unit at entry, 30,000 units a group: the best is at
    a rate of 0.1, which the search does not find by itself (#2368)."""
    rng = np.random.default_rng([9004, 1])
    x = 10 + rng.exponential(1, 240000) / 0.1
    groups = np.repeat(np.arange(8), 30000)
    model, said = told(
        lambda: sp.ExponentialFrailty.fit(x, groups=groups, tl=10.0)
    )
    assert not said and model.maximum == "not proven"
    np.testing.assert_allclose(model.dist_params, 0.1, rtol=0.01)
    assert np.all(np.isfinite(model.param_cb("failure_rate")))


@pytest.mark.parametrize("steps", [5, _fit_skeleton.FINISH_STEPS])
def test_no_difference_between_large_groups_is_no_variance_to_speak_of(
    steps, monkeypatch
):
    """The search went down to a variance of 7e-11 there, a likelihood 3e-6
    short, and the steps for the rest of the way ran out: "unverified", by
    the rounding of one processor and not of another. It goes on now, with
    fewer steps too, and the fit is that without a frailty, whose rate is the
    failures over the time watched."""
    monkeypatch.setattr(_fit_skeleton, "FINISH_STEPS", steps)
    rng = np.random.default_rng([9004, 1])
    x = 10 + rng.exponential(1, 240000) / 0.1
    groups = np.repeat(np.arange(8), 30000)
    model, _ = told(
        lambda: sp.ExponentialFrailty.fit(x, groups=groups, tl=10.0)
    )
    assert model.maximum == "not proven" and 0 <= model.theta < 1e-10
    rate = x.size / np.sum(x - 10)
    assert model.dist_params[0] == pytest.approx(rate, rel=1e-6)
    assert model.neg_ll() == pytest.approx(
        x.size * (1 - np.log(rate)), abs=2e-6
    )


def _asked(hazard, limit, late=True, baseline=sp.Exponential):
    """``ran_off`` of a likelihood that is ``limit`` far out, and 0 lower at
    a fit where the hazard at entry is ``hazard``."""

    def neg_ll(u):
        return anp.where(u[0] > 5, -limit, 0.0) + 0.0 * u[1]

    return ran_off(
        neg_ll,
        np.zeros(2),
        [(baseline, 0)],
        np.full(3, hazard),
        np.array([1.0, 1.0, 1.0 if late else 0.0]),
    )


def test_on_each_side_of_what_it_asks():
    above, below = 1.001 * ASKED_PAST, 0.999 * ASKED_PAST
    assert _asked(above, 1.0)
    assert not _asked(below, 1.0)
    # a group followed from the start, and a likelihood lower far out
    assert not _asked(above, 1.0, late=False)
    assert _asked(above, -0.5e-6)
    assert not _asked(above, -2e-6)
    # nor is a baseline whose hazards it is not known how to raise
    assert not _asked(above, 1.0, baseline=sp.Gumbel)


@pytest.mark.parametrize("family", ["inverse_gaussian", "gamma"])
def test_it_is_asked_with_the_variance_free(family):
    """The variance runs off with the rate, so the hazards are far from
    their end where the search stops."""
    rng = np.random.default_rng([2026122751])
    x = 1 + np.exp(rng.normal(0, 3, 12))
    model, said = told(
        lambda: FrailtyFitter.create(sp.Exponential, family).fit(
            x, groups=np.arange(12), tl=1.0
        )
    )
    says_so(model, said)


def _alive_at_10(seed):
    """Ten groups of three, all alive at the age 10."""
    x = []
    rng = np.random.default_rng([seed])
    while len(x) < 30:
        ages = 10 * rng.exponential(1, 3) / rng.gamma(0.5, 2.0)
        x += list(ages) if np.all(ages > 10) else []
    fitter = FrailtyFitter.create(sp.Weibull, "positive_stable")
    groups = np.repeat(np.arange(10), 3)
    return told(lambda: fitter.fit(x, groups=groups, tl=10.0))


def test_a_positive_stable_frailty_with_and_without_a_best():
    says_so(*_alive_at_10(2026122754))
    # large hazards are no sign of it for this law, whose mean is infinite:
    # far out the likelihood is lower than at this fit
    model, said = _alive_at_10(2026122756)
    assert not said and model.maximum == "not proven"
    alpha, beta = model.dist_params
    assert (10 / alpha) ** beta > ASKED_PAST


def test_a_hazard_past_the_largest_float_on_the_way_has_its_log():
    """``shape / scale`` is past it, the hazard is 6e7 (1e-311 has 34 bits of
    its digits left, so 1e-10 of the scale)."""
    x, params = np.array([1.05, 21.0]), np.array([4.69e-311, 0.0315])
    log_scale = np.log(4.69) - 311 * np.log(10)
    exact = (
        np.log(0.0315)
        - 0.0315 * log_scale
        + (0.0315 - 1) * np.array([np.log(1.05), np.log(21.0)])
    )
    with np.errstate(over="ignore"):
        assert np.all(np.isposinf(sp.Weibull.hf(x, *params)))
        for xp in (np, anp):
            found = log_hazard(sp.Weibull, x, params, xp)
            np.testing.assert_allclose(found, exact, rtol=1e-9)
        slope = grad(
            lambda b: anp.sum(log_hazard(sp.Weibull, x, [params[0], b], anp))
        )(params[1])
    np.testing.assert_allclose(
        slope, np.sum(1 / 0.0315 + np.log(x) - log_scale), rtol=1e-9
    )


def test_an_infinite_hazard_elsewhere():
    class NoLogs:
        support = (0, np.inf)

        @staticmethod
        def hf(x, top):
            return anp.where(x > 5, top, 2.0 * x)

    # one that is infinite at the first age, one of a law without its log,
    # and the ages beside them
    x = np.array([0.0, 1.0])
    with np.errstate(divide="ignore"):
        at_0 = log_hazard(sp.Weibull, x, [2.0, 0.5], np)
    np.testing.assert_allclose(at_0, [np.inf, 0.5 * np.log(0.125)])
    found = log_hazard(NoLogs, np.array([3.0, 7.0, 4.0]), [np.inf], np)
    np.testing.assert_array_equal(found, np.log([6.0, np.nan, 8.0]))


@pytest.mark.parametrize("family", ["gamma", "lognormal"])
def test_the_likelihood_there_is_finite(family):
    """It was infinite, and the search ended there with an error on some
    processors."""
    fitter = FrailtyFitter.create(sp.Weibull, family)
    data = told(lambda: fitter.fit(**ROWS))[0]._fit_data
    params, theta = [4.69019844e-311, 3.15031608e-02], 0.6280836116008518
    with np.errstate(all="ignore"):
        assert np.all(np.isposinf(sp.Weibull.hf(ROWS["x"], *params)))
        neg_ll = fitter._neg_ll_of(np.r_[params, theta], data, 0)
    assert 20 < neg_ll < 1000


def test_a_search_that_ended_where_no_larger_hazard_is_held():
    """At a scale near 1e-152 the scales further out are floats still, but
    their hazards are not: this said "unverified"."""
    fitter = FrailtyFitter.create(sp.Rayleigh, "lognormal")
    says_so(*told(lambda: fitter.fit(**ROWS)))
