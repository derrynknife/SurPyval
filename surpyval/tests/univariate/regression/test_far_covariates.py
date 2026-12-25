"""PH and PO regressions whose baseline is searched at ``Z = 0``, with a
covariate far from there: a calendar year, a temperature in kelvin."""

import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval.univariate.regression import _far_start
from surpyval.univariate.regression.kinds import (
    ACCELERATED_FAILURE_TIME,
    PROPORTIONAL_HAZARD,
    PROPORTIONAL_ODDS,
)


def sample(k, mean, sd=1.0, n=60, slope=0.5):
    """Lives with a covariate of the ``mean`` and ``sd`` given, and one of 0
    and 1; those over 130 are still running there."""
    rng = np.random.default_rng([71, k, int(mean)])
    Z = np.c_[rng.normal(mean, sd, n), rng.integers(0, 2, n)]
    life = 100 * rng.weibull(rng.choice([1.0, 1.8, 3.0]), n)
    x = life * np.exp(-slope * rng.normal() * (Z[:, 0] - mean) / sd) + 0.1
    return np.minimum(x, 130.0), Z, (x > 130).astype(int)


def quietly(fitter, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fitter.fit(*args, **kwargs)


def odds_neg_ll(dist, x, Z, c, params):
    """Of a PO model, from its definition and the baseline's functions."""
    phi = np.exp(Z @ params[2:])
    log_F, log_S, log_f = (
        f(x, *params[:2]) for f in (dist.log_ff, dist.log_sf, dist.log_df)
    )
    log_D = np.logaddexp(log_F, np.log(phi) + log_S)
    rows = np.where(c == 0, log_f - 2 * log_D, log_S - log_D)
    return -np.sum(np.log(phi) + rows)


#: Fits some of which ended at a lower peak, with next to no effect of the
#: covariate, and the mean of that.
LOWER = [
    ("PO", "Weibull", 200),
    ("PO", "LogNormal", 200),
    ("PO", "Normal", 40),
    ("PO", "Gamma", 200),
    ("PO", "Gumbel", 200),
    ("PH", "Normal", 200),
    ("PH", "LogLogistic", 200),
]


@pytest.mark.parametrize("kind, name, mean", LOWER)
def test_the_higher_peak_is_found(kind, name, mean, monkeypatch):
    dist = getattr(sp, name)
    fitter = getattr(sp, kind)(dist)
    higher = 0
    for k in range(8):
        x, Z, c = sample(k, mean)
        model = quietly(fitter, x, Z, c=c)
        with monkeypatch.context() as patch:
            patch.setattr(_far_start, "_FAR", {})
            alone = quietly(fitter, x, Z, c=c)
        # never lower than the first start's answer, and the likelihood said
        # is the likelihood
        assert model.neg_ll() <= alone.neg_ll() + 1e-9
        if kind == "PO":
            got = odds_neg_ll(dist, x, Z, c, np.asarray(model.params))
            assert model.neg_ll() == pytest.approx(got, rel=1e-9)
        higher += model.neg_ll() < alone.neg_ll() - 0.1
    assert higher >= 1


@pytest.mark.parametrize("kind", ["PO", "PH"])
def test_covariates_near_0_are_searched_once(kind, monkeypatch):
    """A second start is not asked for, so nothing moves."""
    fitter = getattr(sp, kind)(sp.LogNormal)
    x, Z, c = sample(1, 2.0)
    model = quietly(fitter, x, Z, c=c)
    monkeypatch.setattr(
        _far_start, "_member", lambda *_: pytest.fail("a second start")
    )
    again = quietly(fitter, x, Z, c=c)
    assert again.params.tolist() == model.params.tolist()


def test_what_is_far():
    Z = np.array([[1.0, 5.0], [3.0, 5.0], [2.0, 5.0]])
    far = _far_start.is_far
    # (a constant column has no spread to be far in)
    assert not far(PROPORTIONAL_ODDS, Z)
    assert far(PROPORTIONAL_ODDS, Z + [2.0, 0.0])
    assert not far(PROPORTIONAL_HAZARD, Z + [2.0, 0.0])
    assert far(PROPORTIONAL_HAZARD, Z - [12.0, 0.0])
    # (the baseline of every AFT moves with its covariates)
    assert not far(ACCELERATED_FAILURE_TIME, Z + [1e3, 0.0])


@pytest.mark.parametrize(
    "kind, name", [("PO", "Weibull"), ("PO", "LogNormal"), ("PH", "LogNormal")]
)
def test_a_year_that_cannot_be_fitted_at_0_says_so(kind, name):
    """Where the baseline at Z = 0 that fits the data is out of floating
    point's reach, the fit says to have it at the means, which is better."""
    fitter = getattr(sp, kind)(getattr(sp, name))
    told = 0
    for k in range(10):
        x, Z, c = sample(k, 2010.0, sd=5.0)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model = fitter.fit(x, Z, c=c)
        said = [
            str(w.message) for w in caught if "center=True" in str(w.message)
        ]
        centred = quietly(fitter, x, Z, c=c, center=True)
        behind = model.neg_ll() - centred.neg_ll()
        if said:
            told += 1
            assert model.maximum == "unverified"
            assert "a covariate is far from 0" in said[0]
        elif model.maximum in ("verified", "not proven"):
            assert behind < 2.5
    assert told >= 1


@pytest.mark.parametrize("mean, sd", [(200.0, 1.0), (2010.0, 5.0)])
def test_the_size_of_the_weights_says_nothing(mean, sd):
    for k in range(4):
        x, Z, c = sample(k, mean, sd=sd)
        w = np.random.default_rng(k).uniform(0.5, 1.5, x.size)
        sizes = (1.0, 1e-3, 1e3)
        fits = [quietly(sp.WeibullPO, x, Z, c=c, w=v * w) for v in sizes]
        assert len({m.maximum for m in fits}) == 1
        if fits[0].maximum == "not proven":
            values = [m.neg_ll() / v for m, v in zip(fits, sizes)]
            np.testing.assert_allclose(values, values[0], rtol=1e-8)


def test_a_start_that_is_given_is_the_only_one(monkeypatch):
    x, Z, c = sample(1, 200.0)
    best = quietly(sp.WeibullPO, x, Z, c=c)
    monkeypatch.setattr(
        _far_start, "_member", lambda *_: pytest.fail("a second start")
    )
    model = quietly(sp.WeibullPO, x, Z, c=c, init=best.params)
    assert model.neg_ll() == pytest.approx(best.neg_ll(), abs=1e-6)
    quietly(sp.WeibullPO, x, Z, c=c, center=True)
