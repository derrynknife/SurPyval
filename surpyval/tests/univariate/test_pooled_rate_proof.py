"""What ``pooled_rate`` says is proven of its maximum likelihood fit, against
a separate search over the mean and the spread. Seeds were fixed first."""

import warnings

import numpy as np
import pytest
from scipy.optimize import minimize

from surpyval import pooled_rate
from surpyval.univariate._pooled_rate_proof import (
    BetaBinomial,
    _Counts,
    prove_population,
    spread_runs_off,
)
from surpyval.utils.no_maximum import NoFiniteMaximumError

pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning")


def log_likelihood(kind, x, T, mean, spread):
    """Without the terms that depend on neither, a source and an event at a
    time (log-gammas lose their digits as the spread goes to 0)."""
    out = 0.0
    for events, size in zip(x, T):
        k = np.arange(int(events))
        if kind == "rate":
            A = mean * size
            out += np.sum(np.log1p(k * spread)) + events * np.log(A)
            out -= events * np.log1p(spread * A)
            out -= np.log1p(spread * A) / spread if spread > 0 else A
        else:
            out += np.sum(np.log(mean + k * spread))
            k = np.arange(int(size - events))
            out += np.sum(np.log(1 - mean + k * spread))
            out -= np.sum(np.log1p(np.arange(int(size)) * spread))
    return out


def highest(kind, x, T):
    """From a grid of starts, on the logs (and a logit)."""

    def parameters(t):
        mean = np.exp(t[0])
        return mean if kind == "rate" else mean / (1 + mean), np.exp(t[1])

    def fun(t):
        with np.errstate(all="ignore"):
            out = -log_likelihood(kind, x, T, *parameters(t))
        return out if np.isfinite(out) else 1e300

    pooled = x.sum() / T.sum()
    centre = np.log(pooled if kind == "rate" else pooled / (1 - pooled))
    best = 1e300
    for off in (-1.5, 0.0, 1.5):
        for spread in (-4.0, -1.0, 1.0, 3.0):
            res = minimize(fun, [centre + off, spread], method="Nelder-Mead")
            best = min(best, res.fun)
    return -best


def samples(kind):
    rng = np.random.default_rng(20261227)
    for _ in range(25):
        k = int(rng.integers(4, 13))
        a = rng.choice([0.2, 1.0, 10.0])
        if kind == "rate":
            T = np.exp(rng.uniform(0, 4, k))
            x = rng.poisson(rng.gamma(a, 1 / a, k) * T)
        else:
            T = np.round(np.exp(rng.uniform(0, 6, k)))
            x = rng.binomial(T.astype(int), rng.beta(a, 3 * a, k))
        if 0 < x.sum() < T.sum() or (kind == "rate" and x.sum() > 0):
            yield x.astype(float), T


@pytest.mark.parametrize("kind", ["rate", "probability"])
def test_a_verified_population_is_the_best(kind):
    proven = 0
    for x, T in samples(kind):
        if kind == "probability" and spread_runs_off(x, T):
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = pooled_rate(
                x, T, kind, method="MLE", n_boot=2, random_state=1
            )
        assert model.maximum == "verified" and model.maximum_gap <= 1e-6
        proven += 1
        of = model.population_params
        if kind == "rate":
            spread = 1 / of["shape"]
        else:
            spread = 1 / (of["a"] + of["b"])
        here = log_likelihood(kind, x, T, of["mean"], spread)
        assert highest(kind, x, T) <= here + 1e-5
        assert type(model).from_dict(model.to_dict()).maximum_gap == (
            model.maximum_gap
        )
    assert proven >= 20


@pytest.mark.parametrize("kind", ["rate", "probability"])
def test_another_population_is_not_proven(kind):
    x = np.array([2.0, 5, 9, 4, 0, 30])
    T = np.array([1000.0, 1200, 900, 1500, 800, 1100])
    model = pooled_rate(x, T, kind, method="MLE", n_boot=2, random_state=1)
    of = model.population_params
    spread = 1 / (of["shape"] if kind == "rate" else of["a"] + of["b"])
    assert prove_population(kind, x, T, of["mean"], spread).gap <= 1e-6
    for mean, by in ((1.05, 1.0), (1.0, 1.3), (1.0, 0.0)):
        told = prove_population(kind, x, T, mean * of["mean"], by * spread)
        assert told.gap is None


def test_no_spread_is_above_a_ceiling():
    rng = np.random.default_rng(5)
    at = np.r_[0.0, np.geomspace(1e-4, 50.0, 40)]
    for x, T in samples("probability"):
        if spread_runs_off(x, T) or x.sum() in (0, T.sum()):
            continue
        family = BetaBinomial(_Counts(x, T))
        best = family.ceilings(np.full((at.size, 1), rng.uniform()), at)
        room = family.above(best, np.tile(at, (at.size, 1)))
        room += (best.value + best.short)[:, None]
        assert np.all(
            room >= np.maximum(best.value[:-1], best.value[1:]) - 1e-9
        )


def test_sources_of_all_events_or_none_have_no_maximum():
    x, n = np.array([0.0, 3, 0, 0, 2]), np.array([5.0, 3, 5, 2, 2])
    with pytest.raises(NoFiniteMaximumError, match="0 of 5, 3 of 3.*'Bayes'"):
        pooled_rate(x, n, "probability", method="MLE")
    assert pooled_rate(x, n, "probability").pooled
    # The likelihood rises with the spread at every mean
    for mean in (0.1, 0.4, 0.8):
        rise = [
            log_likelihood("probability", x, n, mean, s)
            for s in np.geomspace(1e-3, 1e4, 30)
        ]
        assert np.all(np.diff(rise) > 0)
    # One source with both, and there is one
    x[0] = 1.0
    assert not spread_runs_off(x, n)
    model = pooled_rate(x, n, "probability", method="MLE", n_boot=2)
    assert model.maximum == "verified"
