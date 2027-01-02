"""The starting point of an offset maximum-likelihood fit (#622)."""

import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval.utils.no_maximum import fit_anyway
from surpyval.utils.surpyval_data import SurpyvalData


def test_622_offset_interval_fit_in_a_lower_tail_window_is_searchable():
    # A start far below the data, with a tiny shape, puts every interval
    # in the distribution's lower tail. Its stand-in value was taken with
    # ``float`` of the bounds less the offset, which the search traces:
    # TypeError: float() argument must be ... not 'ArrayBox'.
    xl = np.array([7.3, 8.0, 10.2, 11.7, 12.4, 13.1, 13.9])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sp.LogNormal.fit(
            xl=xl, xr=xl + 0.7, offset=True, init=[-6.4e9, 22.6, 4e-10]
        )
    assert np.isfinite(model.neg_ll())
    assert model.gamma < xl.min()


OFFSET_FAMILIES = [
    sp.Weibull,
    sp.Gamma,
    sp.LogNormal,
    sp.LogLogistic,
    sp.Exponential,
    sp.Rayleigh,
    sp.ExpoWeibull,
]


def _seeds(dist, data):
    # (``_parameter_initialiser`` on code without ``_shifted_initialiser``)
    seed = getattr(dist, "_shifted_initialiser", dist._parameter_initialiser)
    return seed(data)


def _shifted(x, gamma, c=None, n=None):
    x = np.asarray(x, dtype=float) - gamma
    c = np.zeros(len(x), dtype=int) if c is None else np.asarray(c)
    n = np.ones(len(x)) if n is None else np.asarray(n)
    return SurpyvalData(x, c, n, group_and_sort=False)


@pytest.mark.parametrize("dist", OFFSET_FAMILIES, ids=lambda d: d.name)
def test_622_an_offset_start_is_one_distribution_at_its_offset(dist):
    # The start's other parameters are the distribution's own seeds for
    # the data shifted by the start's offset. The Weibull's were its
    # probability plot's, fitted with the plot's own offset (-5.1 for
    # data from 15.8 to 30) and kept when the offset was replaced by one
    # just below the data (15.3); the Exponential's rate was that of the
    # unshifted data.
    rng = np.random.default_rng(9)
    x = 14.3 + sp.Weibull.random(30, 10, 2.7, random_state=rng)
    data = SurpyvalData(x)
    init = dist._initial_guess(data, True, False, False, "Nelson-Aalen")
    gamma = init[0]
    assert gamma < x.min()
    expected = _seeds(dist, _shifted(data.x, gamma))
    np.testing.assert_allclose(init[1:], expected, rtol=1e-12)


@pytest.mark.parametrize(
    "dist", [sp.Weibull, sp.LogNormal, sp.Gamma], ids=lambda d: d.name
)
def test_622_an_interval_offset_start_is_shifted_by_its_own_offset(dist):
    # The seeds were taken from the imputed midpoints shifted by an
    # offset below *them*, and the offset then replaced by one below the
    # intervals' left ends.
    rng = np.random.default_rng(4)
    t = 20.0 + sp.Weibull.random(25, 10, 2.0, random_state=rng)
    xl = np.floor(t / 3.0) * 3.0
    data = SurpyvalData(xl=xl, xr=xl + 3.0)
    init = dist._initial_guess(data, True, False, False, "Nelson-Aalen")
    gamma = init[0]
    assert gamma < xl.min()
    mid = np.asarray(data.x, dtype=float).mean(axis=1)
    expected = _seeds(dist, _shifted(mid, gamma, n=np.asarray(data.n)))
    np.testing.assert_allclose(init[1:], expected, rtol=1e-12)


def test_622_a_left_skewed_weibull_offset_fit_is_not_a_garbage_point():
    # The issue's seed 14: 15 points between 22.1 and 30.5 with a long
    # left tail, on which the offset Weibull runs to its limit, the
    # Gumbel (log-likelihood -30.169). From the inconsistent start
    # (scale 1.7e5, shape 8.5e4 at an offset of 21.5; -1.3e7) BFGS
    # stopped at once at -4.8e6, and that point was returned as "No
    # finite maximum".
    rng = np.random.default_rng(14)
    n = int(rng.choice([15, 30, 100]))
    gamma = float(rng.uniform(0, 50))
    beta = float(rng.uniform(0.8, 4))
    x = gamma + sp.Weibull.random(n, 10, beta, random_state=rng)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        # (refused, as it is proven to have no peak)
        with fit_anyway():
            model = sp.Weibull.fit(x, offset=True)
    gumbel = sp.Gumbel.fit(x)
    assert model.maximum == "no finite maximum"
    assert len(rec) == 1
    assert "surpyval.Gumbel" in str(rec[0].message)
    # on the way to the limit: below the data, and within a hair of it
    assert model.gamma < x.min() - 100
    assert model.neg_ll() == pytest.approx(gumbel.neg_ll(), abs=0.01)


@pytest.mark.parametrize("dist", OFFSET_FAMILIES, ids=lambda d: d.name)
def test_622_an_offset_fit_refuses_a_failure_at_infinity(dist):
    # As the fit without an offset does. The offset fits took it in: the
    # Exponential returned a rate, the Weibull warned "MLE Failed" with an
    # infinite likelihood, the Gamma leaked RuntimeWarnings, and the
    # LogNormal raised with the Normal's message (from its start).
    from surpyval.univariate.parametric._fit_inputs import (
        OutsideSupportError,
    )

    x = [1.0, 2.0, 3.0, np.inf, 5.0]
    with pytest.raises(OutsideSupportError, match=f"offset {dist.name} "):
        dist.fit(x, offset=True)


def test_622_a_verified_maximum_is_kept_over_a_runaway_from_another_start():
    # A search from a start the user gave can run the offset onto the
    # first failure, where the likelihood is unbounded: its likelihood is
    # higher than at any maximum, and it replaced a verified maximum the
    # default start found.
    fitter: object = sp.Weibull
    model = sp.Weibull.fit(np.array([1.0, 2.0, 3.0, 5.0, 8.0]))
    verified = {"_neg_ll": 10.0, "_verified": True, "_runaway": []}
    runaway = {"_neg_ll": 5.0, "_verified": False, "_runaway": ["gamma"]}
    assert fitter._better_fit(model, verified, runaway, {}) is verified
    assert fitter._better_fit(model, runaway, verified, {}) is verified
    # otherwise the higher likelihood, as before
    better = {"_neg_ll": 9.0, "_verified": True, "_runaway": []}
    assert fitter._better_fit(model, verified, better, {}) is better


def _truncated_lives(seed, spread, censored, shift):
    rng = np.random.default_rng([seed, 2238])
    n = int(rng.integers(8, 60))
    tl = 5.0 + (3 * rng.random(n) if spread else np.zeros(n))
    life = rng.exponential(4.0, n)
    c = (life > 5).astype(int) if censored else np.zeros(n, dtype=int)
    return tl + np.where(c == 1, 5.0, life) + shift, c, tl + shift


@pytest.mark.parametrize("shift", [0.0, 1000.0])
@pytest.mark.parametrize("censored", [False, True])
@pytest.mark.parametrize("spread", [False, True])
def test_2238_a_truncated_exponentials_offset_is_at_its_maximum(
    spread, censored, shift
):
    # Every life truncated: the likelihood is the same at every offset
    # below the first truncation, and the search started there, stayed and
    # said "verified". With d failures and E(g) = sum(x - max(tl, g)) it is
    # d log(d / E) - d at its best rate, which rises with g as far as the
    # smallest value.
    for seed in range(8):
        x, c, tl = _truncated_lives(seed, spread, censored, shift)
        d, smallest = np.sum(c == 0), x.min()
        exposure = np.sum(x - np.maximum(tl, smallest))
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            model = sp.Exponential.fit(x, c=c, tl=tl, offset=True)
        assert model.maximum == "verified"
        # The search approaches the smallest value until the rise left is
        # below its tolerance, 1e-4 an observation (1e-6 on these data, as
        # on untruncated ones); where it stayed at its start it was 4e-4 to 0.1
        best = d * np.log(d / exposure) - d
        assert 0 <= best + model.neg_ll() + 1e-9 < 1e-5 * len(x)
        assert 0 <= smallest - model.gamma < 1e-4
        assert model.params[0] == pytest.approx(d / exposure, rel=1e-4)


def test_2238_a_start_where_the_offset_does_not_matter_is_not_verified():
    rng = np.random.default_rng(7)
    tl = 5 + 3 * rng.random(30)
    x = tl + rng.exponential(4.0, 30)
    model = sp.Exponential.fit(x, tl=tl, offset=True, init=[4.5, 0.25])
    assert model.maximum == "verified"
    assert model.gamma == pytest.approx(x.min(), abs=1e-4)
    # An offset given is not searched, and the rate is at its maximum
    given = sp.Exponential.fit(x, tl=tl, offset=True, fixed={"gamma": 4.5})
    assert given.maximum == "verified"


@pytest.mark.parametrize("before", ["truncated", "one from the start"])
def test_2238_units_censored_before_the_first_failure(before):
    # Between the last such unit's censoring and the next life's truncation
    # no life spans the offset: the likelihood is flat there too, short of
    # its rise to the first failure
    for seed in range(8):
        rng = np.random.default_rng([seed, 22380])
        tl = np.r_[8 + 3 * rng.random(12), 5.0, 5.5]
        x = np.r_[tl[:12] + rng.exponential(4.0, 12), 5.4, 6.0]
        c = np.r_[np.zeros(12, dtype=int), 1, 1]
        if before == "one from the start":
            tl[12] = -np.inf
        first = x[:12].min()
        exposure = np.sum(x[:12] - np.maximum(tl[:12], first))
        best = 12 * np.log(12 / exposure) - 12
        for start in ({}, {"init": [7.0, 0.25]}):
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                model = sp.Exponential.fit(x, c=c, tl=tl, offset=True, **start)
            assert model.maximum == "verified"
            assert 0 <= best + model.neg_ll() + 1e-9 < 1e-5 * len(x)
            assert model.gamma == pytest.approx(first, abs=1e-4)


def test_2238_most_units_censored_soon_after_their_entry():
    # The start lies past nine of the lives, and a rate seeded from the
    # data shifted by it was nan (IndexError)
    x = np.array(
        [5.3, 5.5, 7.4, 5.1, 5.8, 5.3, 6.5, 5.1, 5.5, 5.2, 5.9, 6.5, 7.0]
    )
    c = np.array([1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1])
    model = sp.Exponential.fit(x, c=c, tl=5.0, offset=True)
    # From 6.5 on: 2 failures in 0.9 + 0.5
    assert model.maximum == "verified"
    assert model.gamma == pytest.approx(6.5, abs=1e-4)
    assert model.params[0] == pytest.approx(2 / 1.4, rel=1e-4)


def test_2238_only_offsets_that_no_life_spans_do_not_matter():
    from surpyval.univariate.parametric.fitters.mle import _Judge

    tl = np.array([5.0, 6.0, 5.5])
    x = np.array([5.4, 9.0, 7.0])

    def judged(dist, params, tl, c=(0, 0, 0)):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = dist.fit(x, c=c, tl=tl, offset=True)

        def fun(values, *args):
            gamma, *rest = values
            return dist._neg_ll_func(model.surv_data, *rest, gamma, 0, 1)

        space = (lambda u: u, None, list(range(len(params))), None, None)
        judge = _Judge(
            fun, None, None, (True, False, False), None, 0, 1, space, {}, [],
            None, model,
        )  # fmt: skip
        return judge.offset_does_not_matter(np.array(params))

    assert judged(sp.Exponential, [4.0, 0.3], tl)
    assert not judged(sp.Exponential, [5.2, 0.3], tl)
    assert not judged(sp.Exponential, [4.0, 0.3], [5.0, -np.inf, 5.5])
    assert not judged(sp.Weibull, [4.0, 3.0, 1.5], tl)
    # Between the first life's end and the next one's truncation
    assert judged(sp.Exponential, [5.6, 0.3], [5.0, 6.0, 5.8], (1, 0, 0))
    assert not judged(sp.Exponential, [5.6, 0.3], [5.0, 5.5, 5.8], (1, 0, 0))
