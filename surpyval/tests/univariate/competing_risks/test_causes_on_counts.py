"""A cause on counts beside causes that act at any time.

A distribution on counts holds steady between two of them, so the other
causes have the same units to act on from one count to the next. A
``Geometric``'s survival fell between them instead, and with
``Geometric(0.3)`` a ``Weibull(5, 2)`` had an incidence of 0.274 in the end,
not 0.330. The references are the sums over the counts, each piece by a
closed form or a Gauss rule of its own."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from scipy import stats

import surpyval as sp
from surpyval.tests._helpers import no_warnings
from surpyval.univariate.competing_risks._assembly import integral_over_counts

X, W = np.polynomial.legendre.leggauss(24)


def _weibull(alpha, beta):
    life = stats.weibull_min(beta, scale=alpha)
    return life.pdf, life.sf


def _lognormal(mu, sigma):
    life = stats.lognorm(sigma, scale=np.exp(mu))
    return life.pdf, life.sf


def _incidence(counted, density, survivals, t, most=60_000):
    """``sum_k S(k) int_k^(k+1) f prod S_j``, to ``t``: the survival
    ``counted`` at a count, by 24 points a piece."""
    k = np.arange(0.0, min(np.floor(t) + 1.0, most))
    end = np.minimum(k + 1.0, t)
    at = (k + end)[:, None] / 2 + (end - k)[:, None] / 2 * X
    v = density(at)
    for sf in survivals:
        v = v * sf(at)
    return float((counted(k)[:, None] * v * W * (end - k)[:, None] / 2).sum())


def _model(**causes):
    return sp.ParametricCompetingRisks.from_fitted(causes)


GEOMETRIC = sp.Geometric.from_params([0.3])
WEIBULL = sp.Weibull.from_params([5.0, 2.0])


@pytest.mark.parametrize("t", [0.7, 1.0, 2.4, 6.0, 40.0])
def test_a_count_and_a_time(t):
    model = _model(g=GEOMETRIC, w=WEIBULL)
    f, sf = _weibull(5.0, 2.0)
    cycles = np.arange(1.0, np.floor(t) + 1.0)
    by_count = float(np.sum(0.3 * 0.7 ** (cycles - 1.0) * sf(cycles)))
    by_time = _incidence(lambda k: 0.7**k, f, [], t)
    np.testing.assert_allclose(no_warnings(model.cif, t, "g"), by_count)
    np.testing.assert_allclose(no_warnings(model.cif, t, "w"), by_time)
    np.testing.assert_allclose(by_count + by_time, model.ff(t), rtol=1e-13)


def test_the_end_of_it():
    model = _model(g=GEOMETRIC, w=WEIBULL)
    in_the_end = [model.cif(np.inf, cause) for cause in ("g", "w")]
    np.testing.assert_allclose(in_the_end, [0.670321, 0.329679], atol=5e-7)
    np.testing.assert_allclose(sum(in_the_end), 1.0, rtol=1e-13)


@pytest.mark.parametrize("p", [0.3, 0.01, 0.001])
def test_a_third_cause_and_many_counts(p):
    # (0.001: some 37,000 counts, past what the integral is split at)
    scale = 0.8 / p
    mu = np.log(scale)
    model = _model(
        g=sp.Geometric.from_params([p]),
        w=sp.Weibull.from_params([scale, 2.0]),
        l=sp.LogNormal.from_params([mu, 0.8]),
    )
    weibull, lognormal = _weibull(scale, 2.0), _lognormal(mu, 0.8)

    def counted(k):
        return np.exp(k * np.log1p(-p))

    for t in (0.73 * scale, 6.0 * scale):
        for cause, (f, _), (_, sf) in (
            ("w", weibull, lognormal),
            ("l", lognormal, weibull),
        ):
            np.testing.assert_allclose(
                no_warnings(model.cif, t, cause),
                _incidence(counted, f, [sf], t),
                rtol=1e-10,
            )
        total = sum(model.cif(t, cause) for cause in model.causes)
        np.testing.assert_allclose(total, model.ff(t), rtol=1e-12)
    # a time asked with others has its value on its own
    ages = np.array([0.4, 3.0, scale, 5.5 * scale, np.inf])
    np.testing.assert_array_equal(
        model.cif(ages, "w"), [model.cif(t, "w") for t in ages]
    )


@pytest.mark.parametrize(
    "others",
    [
        # a density with no bound where it starts, inside a count
        {"w": sp.Weibull.from_params([40.0, 0.5], gamma=3.5)},
        # a fall inside a count
        {
            "w": sp.Weibull.from_params([80.0, 2.0]),
            "l": sp.LogNormal.from_params([np.log(50.37), 1e-4]),
        },
        # supports that end, and one that begins below 0
        {"w": sp.Uniform.from_params([10.3, 90.7])},
        {"w": sp.Normal.from_params([20.0, 15.0])},
        {"w": sp.Weibull.from_params([80.0, 2.0], lfp_p=0.6, f0=0.05)},
    ],
)
@pytest.mark.parametrize(
    "counts",
    [
        sp.Geometric.from_params([0.01]),
        sp.Geometric.from_params([0.01], lfp_p=0.6),
        sp.DiscreteWeibull.from_params([0.999, 0.8]),
    ],
)
def test_incidences_add_up(counts, others):
    model = _model(g=counts, e=sp.Exponential.from_params([0.004]), **others)
    ages = np.array([0.5, 2.5, 50.3, 50.4, 88.0, 300.0])
    total = sum(no_warnings(model.cif, ages, c) for c in model.causes)
    np.testing.assert_allclose(total, model.ff(ages), rtol=1e-10, atol=1e-13)


def test_a_time_beside_two_counts():
    # (the two counts' hazards add at a count: #1781)
    model = _model(
        g=sp.Geometric.from_params([0.004]),
        p=sp.Poisson.from_params([400.0]),
        w=sp.Weibull.from_params([300.0, 2.0]),
    )
    f, _ = _weibull(300.0, 2.0)

    # the survival of the two counts together at each count, from 0 on: the
    # units left times one less the sum of the two hazards
    x = np.arange(0.0, 4000.0)
    poisson = stats.poisson(400.0)
    before = poisson.sf(x - 1)
    hazard = np.where(before > 0, poisson.pmf(x) / before, 1.0)
    together = np.cumprod(
        np.clip(1.0 - np.where(x > 0, 0.004, 0.0) - hazard, 0.0, 1.0)
    )

    def counted(k):
        return together[k.astype(int)]

    for t in (0.5, 77.7, 390.2, 2000.0):
        np.testing.assert_allclose(
            no_warnings(model.cif, t, "w"),
            _incidence(counted, f, [], t),
            rtol=1e-10,
        )


def test_a_mixture_on_counts_is_a_cause_on_counts():
    from surpyval.univariate.parametric import MixtureModel

    x = np.concatenate(
        [
            sp.Geometric.random(80, p, random_state=s)
            for s, p in enumerate((0.5, 0.004))
        ]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mixture = MixtureModel(dist=sp.Geometric, m=2).fit(x)
    model = _model(m=mixture, w=sp.Weibull.from_params([200.0, 2.0]))
    f, _ = _weibull(200.0, 2.0)
    ages = np.array([2.5, 100.0, 700.0])
    np.testing.assert_allclose(
        no_warnings(model.cif, ages, "w"),
        [_incidence(mixture.sf, f, [], t) for t in ages],
        rtol=1e-10,
    )
    total = model.cif(ages, "w") + model.cif(ages, "m")
    np.testing.assert_allclose(total, model.ff(ages), rtol=1e-10)


@pytest.mark.parametrize("p", [0.3, 0.001])
def test_the_mean_life(p):
    # 24% low for two Geometrics: the area under a curve that fell between
    # the counts
    two = _model(
        a=sp.Geometric.from_params([p]), b=sp.Geometric.from_params([p / 2])
    )
    # (their hazards add at a count: #1781)
    np.testing.assert_allclose(two.mean(), 1.0 / (p + p / 2), rtol=1e-12)
    scale = 0.8 / p
    model = _model(
        g=sp.Geometric.from_params([p]), w=sp.Weibull.from_params([scale, 2.0])
    )
    _, sf = _weibull(scale, 2.0)
    area = _incidence(lambda k: np.exp(k * np.log1p(-p)), sf, [], 12.0 * scale)
    np.testing.assert_allclose(model.mean(), area, rtol=1e-12)


def test_the_mean_of_a_heavy_tail():
    # sum_k k^-1.2 or so: past the counts that are added up
    model = _model(a=sp.BetaGeometric.from_params([1.2, 2.0]))
    np.testing.assert_allclose(
        model.mean(), sp.BetaGeometric.mean(1.2, 2.0), rtol=1e-5
    )
    never = _model(a=sp.BetaGeometric.from_params([0.9, 2.0]))
    assert never.mean() == np.inf


def test_quantiles_are_where_the_chance_is_reached():
    # (the root-finder stopped a rounding short of the count, at 1.9999...)
    model = _model(g=GEOMETRIC, w=WEIBULL)
    p = np.linspace(0.021, 0.981, 49)
    q = np.asarray(model.qf(p))
    assert np.all(model.ff(q) >= p * (1 - 1e-12))
    assert np.all(model.ff(q * (1 - 1e-9)) <= p * (1 + 1e-9))
    two = _model(a=GEOMETRIC, b=sp.Geometric.from_params([0.2]))
    q = np.asarray(two.qf(p))
    np.testing.assert_array_equal(q, np.ceil(np.log1p(-p) / np.log(0.5)))


def test_the_sum_stops_short_of_too_many_counts(monkeypatch):
    from surpyval.univariate.competing_risks import _assembly

    monkeypatch.setattr(_assembly, "_MOST_STEPS", 256)
    at = np.array([3.5, 1e9])
    value, reached = integral_over_counts(
        at, 0.0, [lambda k: np.ones(k.size)], None, lambda t: np.asarray(t)
    )
    np.testing.assert_array_equal(reached, [3.5, 256.0])
    np.testing.assert_allclose(value, [3.5, 256.0])
