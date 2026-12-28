"""The likelihood-ratio bounds of a Beta4 on failures at known ages, from the
region over the two ends of the support (``_beta4_region``), beside the
searches and beside an optimiser that knows nothing of either."""

import warnings

import numpy as np
import pytest
from scipy.optimize import minimize
from scipy.stats import beta as beta_dist
from scipy.stats import chi2

import surpyval as sp
from surpyval.univariate.parametric import _beta4_region as region
from surpyval.univariate.parametric.distributions.beta4 import Beta4_

CRIT = float(chi2.ppf(0.95, 1))


def lives(seed, n, shapes):
    return 2 + 8 * np.random.default_rng([2521, seed]).beta(*shapes, n)


def told(ask):
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        out = np.asarray(ask(), dtype=float)
    return out, [str(w.message) for w in said]


def left_to_the_searches(monkeypatch):
    monkeypatch.setattr(
        Beta4_,
        "_lr_extremes",
        lambda self, model, kind, at, crit, want: np.full(
            (np.size(at), 2), np.nan
        ),
    )


@pytest.mark.parametrize(
    "ask",
    [
        lambda m: m.cb([5.0], on="sf", method="lr"),
        lambda m: m.cb([4.0], on="Hf", method="lr", bound="upper"),
        lambda m: m.quantile_cb([0.5], method="lr"),
        lambda m: m.param_cb("alpha", method="lr"),
    ],
)
def test_the_same_as_the_searches(ask, monkeypatch):
    x = lives(3, 200, (3, 4))
    quick, said = told(lambda: ask(sp.Beta4.fit(x)))
    left_to_the_searches(monkeypatch)
    searched, said_then = told(lambda: ask(sp.Beta4.fit(x)))
    np.testing.assert_allclose(quick, searched, rtol=1e-6)
    assert said == said_then


def test_the_furthest_that_an_optimiser_finds():
    x = lives(7, 200, (2, 2))
    model = sp.Beta4.fit(x)
    level = -float(model.neg_ll()) - CRIT / 2
    low, high = region.extremes(model, "sf", [5.0], CRIT, (True, True))[0]

    def log_lik(u):
        alpha, beta, below, above = np.exp(u)
        a, b = x.min() - below, x.max() + above
        return beta_dist.logpdf(x, alpha, beta, a, b - a).sum()

    def survival(u):
        alpha, beta, below, above = np.exp(u)
        a, b = x.min() - below, x.max() + above
        return beta_dist.sf(5.0, alpha, beta, a, b - a)

    alpha, beta, a, b = model.params
    start = np.log([alpha, beta, x.min() - a, b - x.max()])
    held = {"type": "ineq", "fun": lambda u: log_lik(u) - level}
    rng = np.random.default_rng(1)
    for sign, end in ((1, low), (-1, high)):
        found = [
            minimize(
                lambda u: sign * survival(u),
                start + rng.normal(0, 0.1, 4),
                constraints=[held],
                method="SLSQP",
                options={"ftol": 1e-12, "maxiter": 500},
            )
            for _ in range(5)
        ]
        best = min(sign * survival(r.x) for r in found if r.success)
        assert sign * best == pytest.approx(end, abs=2e-7)


def test_an_end_of_the_support_given():
    x = lives(8, 60, (3, 4))
    model = sp.Beta4.fit(x, fixed={"b": 10.5})
    low, high = region.extremes(model, "sf", [5.0], CRIT, (True, True))[0]
    assert low < float(model.sf(5.0)) < high
    # held, the parameter has no bound of its own here
    assert np.isnan(
        region.extremes(model, "param", [3], CRIT, (True, True))
    ).all()


def test_left_to_the_searches_where_it_is_not_for():
    x = lives(3, 200, (3, 4))
    both = (True, True)

    def answers(model, at=5.0):
        found = region.extremes(model, "sf", [at], CRIT, both)
        return bool(np.isfinite(found).all())

    model = sp.Beta4.fit(x)
    assert answers(model)
    # outside the data the support can end on the way
    assert not answers(model, float(x.min()) - 0.1)
    # a level at which the region is the estimate
    assert np.isnan(region.extremes(model, "sf", [5.0], 0.0, both)).all()
    # a function that it does not know
    assert np.isnan(region.extremes(model, "hf", [5.0], CRIT, both)).all()
    # units that are not failures at a known age
    c = (x > np.quantile(x, 0.9)).astype(int)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert not answers(sp.Beta4.fit(np.minimum(x, 8.0), c=c))
        assert not answers(sp.Beta4.fit(x, fixed={"alpha": 3.0}))


def test_at_every_peak_the_shapes_follow_from_the_ends():
    """Theorem 3 of ``docs/proofs/beta4_ends.rst``."""
    x = lives(3, 200, (3, 4))
    alpha, beta, a, b = sp.Beta4.fit(x).params
    y = (x - a) / (b - a)
    h1, h2 = 1 / np.mean(1 / y), 1 / np.mean(1 / (1 - y))
    assert alpha == pytest.approx(1 + h1 / (1 - h1 - h2), rel=1e-5)
    assert beta == pytest.approx(1 + h2 / (1 - h1 - h2), rel=1e-5)


def test_a_thin_part_of_the_region_is_not_missed():
    """The region runs out to the ridge before the largest observation, whose
    deviance is 2.654, in a part thinner than the grid. The survival at the
    ninth decile goes on to 0.13104 there; the conditions of an extreme hold
    at 0.13010 as well, before it."""
    rng = np.random.default_rng([77, 86])
    n = int(rng.choice([25, 40, 60, 100, 200]))
    x = 2 + 8 * rng.beta(*10 ** rng.uniform(0.08, 0.9, 2), n)
    model = sp.Beta4.fit(x)
    top = min(t for _, t in model._lr_searches()._lr_ridges().values())
    assert top == pytest.approx(2.654, abs=1e-3)
    at = [np.quantile(x, 0.9)]
    found = region.extremes(model, "sf", at, 2.7, (True, True))
    assert np.isnan(found).all()


@pytest.mark.parametrize("scale", [1e-6, 1e6])
def test_the_same_in_any_units(scale):
    x = lives(8, 40, (3, 4))
    both = (True, True)
    model = sp.Beta4.fit(x, fixed={"b": 10.5})
    want = region.extremes(model, "qf", [0.1, 0.5], CRIT, both)
    model = sp.Beta4.fit(scale * x, fixed={"b": 10.5 * scale})
    found = region.extremes(model, "qf", [0.1, 0.5], CRIT, both)
    np.testing.assert_allclose(found / scale, want, rtol=1e-8)
