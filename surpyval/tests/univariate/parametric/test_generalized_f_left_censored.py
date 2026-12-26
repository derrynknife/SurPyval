"""The GeneralizedF on data whose left censored rows are at one detection
limit.

The search starts from a generalised gamma fitted to a copy of the data on
which those rows are failures at the limit. On it the generalised gamma runs
off to a spike there, and from the spike the search ended up to 47 below the
best member's log-likelihood, with a warning that the likelihood has no
finite maximum.
"""

import warnings

import numpy as np
import pytest
from scipy import stats

from surpyval import GeneralizedF, GeneralizedGamma, SurpyvalData
from surpyval.univariate.parametric._fit_inputs import FitInputsMixin
from surpyval.utils.no_maximum import PASSED_CHECKS

#: 99 units, 36 of them below the detection limit, 6.44
LIMIT = 6.44
SEEN = """
8.39 15.49 17.04 12.12 8.32 10.22 10.97 25.01 15.95 11.17 9.41 8.14 13.9
8.44 12.23 8.17 7.59 10.46 7.11 8.92 6.75 11.84 10.71 14.56 10.34 8.97 9.03
17.16 7.35 16.44 10.33 11.79 8 12.46 7.88 16.54 12.9 12.9 7.05 9.24 9.5
13.62 13.03 17.31 14.23 6.88 7.24 16.87 10.29 15.37 8.43 11.44 9.23 15.64
9.49 6.51 14.39 18.6 7.37 11.48 7.02 7.02 13.65
"""


def _sample():
    seen = np.array(SEEN.split(), dtype=float)
    x = np.r_[np.full(99 - seen.size, LIMIT), seen]
    return x, np.r_[np.full(99 - seen.size, -1), np.zeros(seen.size, int)]


def _fit(x, c, dist=GeneralizedF, **options):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = dist.fit(x, c, **options)
    return model, [str(w.message) for w in caught]


def _log_likelihood(x, c, mu, sigma, Q, P):
    """From scipy's F distribution: with d = sqrt(Q^2 + 2 P), exp(d (ln x -
    mu) / sigma) has one, on 4 / (d^2 + Q d) and 4 / (d^2 - Q d) degrees of
    freedom."""
    d = np.sqrt(Q * Q + 2 * P)
    law = stats.f(4 / (d * d + Q * d), 4 / (d * d - Q * d))
    z = d * (np.log(x) - mu) / sigma
    density = law.logpdf(np.exp(z)) + z + np.log(d / sigma / x)
    return np.where(c == 0, density, law.logcdf(np.exp(z))).sum()


def test_the_best_member_is_found_and_no_limit_is_claimed():
    x, c = _sample()
    member = _log_likelihood(x, c, 2.3517162, 0.4814968, 1.3170493, 0.2641444)
    model, said = _fit(x, c)
    assert model.maximum in PASSED_CHECKS
    assert said == []
    assert -model.neg_ll() == pytest.approx(member, abs=1e-7)
    own = _log_likelihood(x, c, *model.params)
    assert own == pytest.approx(-model.neg_ll(), abs=1e-7)


def test_the_limit_named_is_the_better_of_the_two(monkeypatch):
    """From the spike the search ends below both limits of the family: as P
    runs to infinity (-226.758), which was named, and as P falls to 0, the
    generalised gamma's (-225.318)."""
    kept = FitInputsMixin._initial_guess
    monkeypatch.setattr(type(GeneralizedF), "_initial_guess", kept)
    x, c = _sample()
    model, said = _fit(x, c)
    inside = _fit(x, c, dist=GeneralizedGamma)[0]
    assert model.neg_ll() > inside.neg_ll() + 10
    assert model.maximum == "no finite maximum"
    assert len(said) == 1
    assert "highest in its limit as P falls to 0" in said[0]
    assert f"log-likelihood {-inside.neg_ll():.10g} against" in said[0]
    assert "fit surpyval.GeneralizedGamma instead" in said[0]


def test_every_method_starts_from_the_data_as_they_are():
    x, c = _sample()
    best = -_log_likelihood(x, c, 2.3517162, 0.4814968, 1.3170493, 0.2641444)
    held, said = _fit(x, c, fixed={"P": 0.5})
    assert held.maximum in PASSED_CHECKS
    assert said == []
    assert best < held.neg_ll() < best + 0.02
    # (maximum product of spacings has another best member, a near one)
    assert _fit(x, c, how="MPS")[0].neg_ll() < best + 0.5
    with_share, _ = _fit(x, c, lfp=True)
    assert with_share.neg_ll() < best + 1e-6


def _detection_limit_sample(seed):
    rng = np.random.default_rng([20261225, 31, seed])
    mu, sigma, Q = 2.0, rng.uniform(0.3, 0.8), rng.uniform(-1.0, 1.5)
    n, P = 60, rng.uniform(0.1, 1.5)
    d = np.sqrt(Q * Q + 2 * P)
    ratio = rng.f(4 / (d * d + Q * d), 4 / (d * d - Q * d), size=n)
    x = np.exp(mu + sigma / d * np.log(ratio)).round(2) + 0.01
    limit = np.quantile(x, rng.uniform(0.2, 0.45)).round(2)
    below = x <= limit
    return np.where(below, limit, x), np.where(below, -1, 0)


@pytest.mark.parametrize("seed", range(8))
def test_a_fit_is_as_likely_as_the_generalised_gamma_it_contains(seed):
    """The generalised gamma is the family's limit as P falls to 0: a fit
    below it is no maximum, and a limit below it is not where the
    likelihood is highest."""
    x, c = _detection_limit_sample(seed)
    model, said = _fit(x, c)
    inside = _fit(x, c, dist=GeneralizedGamma)[0]
    if model.maximum == "unverified":
        # (stopped beside the limit, and says that it is not sure)
        assert model.neg_ll() < inside.neg_ll() + 1e-3
        return
    assert model.neg_ll() < inside.neg_ll() + 1e-5
    if model.maximum == "no finite maximum":
        assert len(said) == 1
        assert "GeneralizedF likelihood" in said[0]
    else:
        assert said == []


def _start(x, c, zi=False):
    data = SurpyvalData(x, c)
    return GeneralizedF._initial_guess(data, False, zi, False, "Nelson-Aalen")


def test_coarse_intervals_are_not_searched_from_a_spike():
    # (on the copy, every failure at the middle of one of four intervals)
    x, c = _sample()
    low = np.floor(x[c == 0] / 6) * 6
    x, c = np.c_[low, low + 6], np.full(low.size, 2)
    assert abs(_start(x, c)[2]) < 100
    inside = _fit(x, c, dist=GeneralizedGamma)[0]
    assert _fit(x, c)[0].neg_ll() < inside.neg_ll() + 1e-5


def test_a_start_with_zeros_leaves_them_out():
    rng = np.random.default_rng(20261225)
    seen = 10.0 * np.exp(0.5 * rng.exponential(size=30)).round(3)
    x = np.r_[np.zeros(5), np.full(60, 10.0), seen]
    c = np.r_[np.zeros(5, int), np.full(60, -1), np.zeros(30, int)]
    start = _start(x, c, zi=True)
    assert np.isfinite(start).all()
    assert abs(start[2]) < 100
    np.testing.assert_array_equal(start[:4], _start(x[5:], c[5:]))


@pytest.mark.parametrize("kind", ["plain", "right", "left", "interval"])
def test_the_start_of_other_data_is_the_one_every_family_has(kind):
    rng = np.random.default_rng(20261225)
    x = np.exp(2.0 + 0.5 * rng.standard_normal(80)).round(2)
    c = np.zeros(80, int)
    if kind in ("right", "left"):
        c[rng.random(80) < 0.2] = 1 if kind == "right" else -1
    if kind == "interval":
        c[:] = 2
        x = np.c_[np.floor(x), np.floor(x) + 1.0]
    base = FitInputsMixin._initial_guess(
        GeneralizedF, SurpyvalData(x, c), False, False, False, "Nelson-Aalen"
    )
    np.testing.assert_array_equal(_start(x, c), base)
