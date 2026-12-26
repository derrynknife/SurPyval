"""The Bayesian fit of a fleet of degradation paths
(``DegradationAnalysis.fit_bayes``): the likelihood against the normal
density of the readings written out, the posterior against integration by
other means, its limits, the predictions, and what is refused."""

import json
import pickle

import numpy as np
import pandas as pd
import pytest
from scipy import integrate, stats
from scipy.special import logsumexp

import surpyval as sp
from surpyval.degradation import DegradationAnalysis
from surpyval.degradation import _fleet_posterior as fp
from surpyval.degradation._linear_passage import LinearPassage
from surpyval.degradation.path_bayes import (
    DegradationPopulation,
    PathTarget,
)
from surpyval.degradation.population import reml_estimate_woodbury

NAMES = ["a", "b", "sd_a", "sd_b", "corr_a_b", "sd_noise"]


def lognormal(median, sigma):
    return sp.LogNormal.from_params([np.log(median), sigma])


def fleet(units, seed, per=6, sd=(3.0, 0.03), rho=0.0, uneven=False):
    """``units`` units read ``per`` times to 1,000: a about 10, b about
    0.3, noise 3."""
    rng = np.random.default_rng(seed)
    x, y, i = [], [], []
    for k in range(units):
        t = np.linspace(1000.0 / per, 1000.0, per)
        if uneven:
            t = np.sort(rng.uniform(50.0, 1000.0, per))
        z = rng.standard_normal(2)
        a = 10.0 + sd[0] * z[0]
        b = 0.3 + sd[1] * (rho * z[0] + np.sqrt(1 - rho**2) * z[1])
        x.append(t)
        y.append(a + b * t + rng.normal(0.0, 3.0, per))
        i.append(np.full(per, k))
    return np.concatenate(x), np.concatenate(y), np.concatenate(i)


SMALL = dict(
    x=[1.0, 2, 3, 5, 1, 4, 2, 3, 4, 6, 3],
    y=[2.1, 2.7, 4.2, 5.8, 1.7, 5.3, 3.3, 3.9, 5.1, 7.6, 3.4],
    i=[0, 0, 0, 0, 1, 1, 2, 2, 2, 2, 3],
)
PRIORS = {
    "a": sp.Normal.from_params([1.0, 1.0]),
    "b": sp.Normal.from_params([1.0, 0.5]),
    "sd_a": sp.Gamma.from_params([2.0, 4.0]),
    "sd_b": lognormal(0.2, 0.6),
    "sd_noise": lognormal(0.3, 0.4),
}


@pytest.fixture(scope="module")
def small():
    return DegradationAnalysis.fit_bayes(**SMALL, threshold=10, priors=PRIORS)


@pytest.fixture(scope="module")
def five():
    x, y, i = fleet(5, 4)
    return DegradationAnalysis.fit_bayes(x, y, i, threshold=450)


def covariances(theta, t):
    """The covariance of the readings at ``t`` for rows of parameters."""
    sd_a, sd_b, corr, sd_noise = np.atleast_2d(theta)[:, 2:].T
    return (
        (sd_a**2)[:, None, None]
        + (corr * sd_a * sd_b)[:, None, None] * (t[:, None] + t)
        + (sd_b**2)[:, None, None] * np.outer(t, t)
        + (sd_noise**2)[:, None, None] * np.eye(t.size)
    )


def readings_log_density(theta, x, y, i):
    """The readings' density, written out."""
    theta = np.atleast_2d(theta)
    x, y, i = (np.asarray(v) for v in (x, y, i))
    out = np.zeros(len(theta))
    for unit in np.unique(i):
        t, v = x[i == unit], y[i == unit]
        L = np.linalg.cholesky(covariances(theta, t))
        e = v - theta[:, :1] - theta[:, 1:2] * t
        z = np.linalg.solve(L, e[..., None])[..., 0]
        out -= 0.5 * (z**2).sum(axis=1)
        out -= np.log(np.diagonal(L, axis1=1, axis2=2)).sum(axis=1)
        out -= 0.5 * t.size * np.log(2 * np.pi)
    return out


# -- the likelihood ---------------------------------------------------------
def test_the_likelihood_is_the_normal_density_of_the_readings():
    target = PathTarget("linear", **SMALL, threshold=10)
    rng = np.random.default_rng(0)
    theta = np.column_stack(
        [
            rng.normal(1, 1, 40),
            rng.normal(1, 1, 40),
            rng.uniform(0, 2, 40),
            rng.uniform(0, 2, 40),
            rng.uniform(-0.999, 0.999, 40),
            rng.uniform(0.05, 2, 40),
        ]
    )
    # (spreads of 0 are no edge)
    theta[0, 2] = theta[1, 3] = 0.0
    theta[2, 2:4] = 0.0
    want = readings_log_density(theta, **SMALL)
    np.testing.assert_allclose(target.log_lik(theta), want, rtol=1e-11)
    np.testing.assert_allclose(
        target.unit_log_lik(theta).sum(axis=1), want, rtol=1e-11
    )


def test_the_mean_is_integrated_out():
    # against the readings' density with the mean's own variance in theirs
    m, V = np.array([1.0, 0.7]), np.array([[0.8, 0.1], [0.1, 0.3]])
    target = PathTarget("linear", **SMALL, threshold=10)
    units = fp.Fleet(target.units, m, np.linalg.inv(V))
    s = fp.Spread(*(np.array([v]) for v in (0.6, 0.2, 0.4, 0.5)))
    found = units.conditional(s)
    x, y, i = (np.asarray(v, float) for v in SMALL.values())
    X = np.column_stack([np.ones(x.size), x])
    theta = np.array([[0, 0, 0.6, 0.2, np.tanh(0.4), 0.5]])
    W = covariances(theta, x)[0]
    W = np.where(i[:, None] == i, W, 0.0)
    want = stats.multivariate_normal(X @ m, W + X @ V @ X.T).logpdf(y)
    assert found.log_lik[0] == pytest.approx(want, rel=1e-12)
    P = np.linalg.inv(V) + X.T @ np.linalg.solve(W, X)
    h = np.linalg.inv(V) @ m + X.T @ np.linalg.solve(W, y)
    np.testing.assert_allclose(found.mean[:, 0], np.linalg.solve(P, h))
    C = np.linalg.inv(P)
    np.testing.assert_allclose(found.cov[:, 0], [C[0, 0], C[0, 1], C[1, 1]])


def test_many_units_read_at_times_of_their_own():
    # more sets of times than are worked on at once, and more points
    n = 2 * fp._AT_ONCE + 5
    rng = np.random.default_rng(3)
    x, i = rng.uniform(1, 10, 3 * n), np.repeat(np.arange(n), 3)
    y = 1 + rng.normal(1, 0.2, n)[i] * x + rng.normal(0, 0.3, x.size)
    target = PathTarget("linear", x, y, i, 10.0)
    m, V = np.array([1.0, 0.7]), np.array([[0.8, 0.1], [0.1, 0.3]])
    whole = fp.Fleet(target.units, m, np.linalg.inv(V))
    assert whole.n_designs == n
    points = fp._BLOCK + 2
    s = fp.Spread(*(np.full(points, v) for v in (0.6, 0.2, 0.4, 0.5)))
    s.sd_a[-1] = 0.9
    found = whole.conditional(s)
    X = np.column_stack([np.ones(x.size), x])
    for at, sd_a in ((0, 0.6), (-2, 0.6), (-1, 0.9)):
        theta = np.array([[0, 0, sd_a, 0.2, np.tanh(0.4), 0.5]])
        W = np.where(i[:, None] == i, covariances(theta, x)[0], 0.0)
        want = stats.multivariate_normal(X @ m, W + X @ V @ X.T).logpdf(y)
        assert found.log_lik[at] == pytest.approx(want, rel=1e-10)
        P = np.linalg.inv(V) + X.T @ np.linalg.solve(W, X)
        h = np.linalg.inv(V) @ m + X.T @ np.linalg.solve(W, y)
        np.testing.assert_allclose(found.mean[:, at], np.linalg.solve(P, h))
    # a unit of weight 2 is the unit twice
    twice = fp.Fleet([*target.units, *target.units[:40]], m, V)
    heavy = [
        u._replace(weight=2.0) if k < 40 else u
        for k, u in enumerate(target.units)
    ]
    one = fp.Spread(*(v[-1:] for v in s))
    for a, b in zip(
        twice.conditional(one), fp.Fleet(heavy, m, V).conditional(one)
    ):
        np.testing.assert_allclose(a, b, rtol=1e-11)


def test_a_large_spread_loses_no_digits():
    # as the spreads grow with the rest held, twice as large takes
    # 2 (J - 1) log 2 off: J = 3 units with lines of their own
    x, y, i = fleet(3, 1)
    units = fp.Fleet(PathTarget("linear", x, y, i, 450.0).units)
    size = 10.0 ** np.arange(4, 9)
    one = np.ones(size.size)
    at = units.conditional(fp.Spread(size, size, 0.3 * one, 3 * one)).log_lik
    np.testing.assert_allclose(np.diff(at), -4 * np.log(10), atol=1e-6)


# -- the posterior ------------------------------------------------------------
@pytest.fixture(scope="module")
def drawn():
    """The small fit by brute force: draws from the priors weighted by the
    density written out."""
    n = 400_000
    rng = np.random.default_rng(8)
    theta = np.column_stack(
        [
            rng.normal(1.0, 1.0, n),
            rng.normal(1.0, 0.5, n),
            rng.gamma(2.0, 0.25, n),
            0.2 * np.exp(0.6 * rng.standard_normal(n)),
            rng.uniform(-1, 1, n),
            0.3 * np.exp(0.4 * rng.standard_normal(n)),
        ]
    )
    return theta, readings_log_density(theta, **SMALL)


def test_the_posterior_against_draws_from_the_priors(small, drawn):
    theta, ll = drawn
    w = np.exp(ll - logsumexp(ll))
    count = 1.0 / np.sum(w**2)
    assert count > 3000
    want = logsumexp(ll) - np.log(len(ll))
    assert abs(small.log_evidence - want) < 4 / np.sqrt(count)
    for k, name in enumerate(NAMES):
        for q in (0.025, 0.25, 0.5, 0.75, 0.975):
            at = small.posterior.quantile(name, q)
            share = float(w @ (theta[:, k] <= at))
            se = np.sqrt(np.sum(w**2 * ((theta[:, k] <= at) - share) ** 2))
            assert abs(share - q) < 4 * se + 2e-3, (name, q, share)


def test_the_predictions_against_the_same_draws(small, drawn):
    theta, ll = drawn
    w = np.exp(ll - logsumexp(ll))
    rng = np.random.default_rng(3)
    z = rng.standard_normal((2, len(theta)))
    a = theta[:, 0] + theta[:, 2] * z[0]
    r = theta[:, 4]
    b = theta[:, 1] + theta[:, 3] * (r * z[0] + np.sqrt(1 - r**2) * z[1])
    with np.errstate(divide="ignore"):
        life = (10 - a) / b
    life = np.where(life > 0, life, np.where(a >= 10, 0.0, np.inf))

    def close(got, inside, weight):
        share = float(weight @ inside)
        se = np.sqrt(np.sum(weight**2 * (inside - share) ** 2))
        assert abs(got - share) < 4 * se + 1e-3, (got, share, se)

    for t in (6.0, 9.0, 14.0):
        close(small.ff(t), life <= t, w)
    close(0.9, life <= small.qf(0.9), w)
    # a unit with readings of its own: they weight its line, and the fleet
    t, v = np.array([1.0, 3.0]), np.array([2.9, 5.3])
    own = stats.norm.logpdf(v, a[:, None] + b[:, None] * t, theta[:, 5:])
    after = ll + own.sum(axis=1)
    after = np.exp(after - logsumexp(after))
    rul = small.predict_rul(t, v, random_state=0)
    lo, hi = rul.failure_time_interval
    close(0.025, life <= lo, after)
    close(0.975, life <= hi, after)
    close(0.5, life <= rul.failure_time, after)
    np.testing.assert_allclose(
        rul.posterior_mean, [after @ a, after @ b], atol=0.05
    )


def test_one_spread_against_integration():
    # everything but sd_b held: one dimension, by quadrature
    held = {"sd_a": 0.4, "corr_a_b": 0.0, "sd_noise": 0.3}
    model = DegradationAnalysis.fit_bayes(
        **SMALL,
        threshold=10,
        priors={k: sp.prior.fixed(v) for k, v in held.items()},
    )
    units = fp.Fleet(PathTarget("linear", **SMALL, threshold=10).units)

    def density(s):
        one = np.ones(1)
        at = fp.Spread(0.4 * one, s * one, 0 * one, 0.3 * one)
        return float(np.exp(units.conditional(at).log_lik[0]))

    def mass(to):
        cuts = [c for c in (0.05, 0.2, 0.5, 2.0) if c < to]
        return integrate.quad(density, 0, to, points=cuts, limit=200)[0]

    # (the density falls as a power: the rest past 1e4 is 1e-8 of it)
    whole = mass(2.0) + integrate.quad(density, 2.0, np.inf, limit=200)[0]
    for q in (0.025, 0.5, 0.975):
        at = float(model.posterior.quantile("sd_b", q))
        assert mass(at) / whole == pytest.approx(q, abs=1e-3)
    assert model.param_cri("sd_a").tolist() == [0.4, 0.4]


def test_flat_priors_peak_at_the_fits():
    """With every prior flat the posterior's peak is the maximum of the
    likelihood, and with the mean integrated out that of the restricted
    one."""
    x, y, i = fleet(12, 3, rho=0.4)
    target = PathTarget("linear", x, y, i, 450.0)
    best = target.mle.params
    at = target.log_lik(best[None])[0]
    want = DegradationAnalysis.fit(
        x, y, i, threshold=450, population_method="reml"
    )
    units = fp.Fleet(target.units)

    def restricted(theta):
        s = theta[:, 2:].T
        spread = fp.Spread(s[0], s[1], np.arctanh(s[2]), s[3])
        return units.conditional(spread).log_lik

    cov = want.path_param_cov
    sd = np.sqrt(np.diag(cov))
    reml = np.array(
        [
            *want.path_param_mean,
            *sd,
            cov[0, 1] / sd[0] / sd[1],
            np.sqrt(want.measurement_var),
        ]
    )
    for f, peak, moved in (
        (target.log_lik, best, range(6)),
        (restricted, reml, range(2, 6)),
    ):
        top = f(peak[None])[0]
        for k in moved:
            for step in (0.99, 1.01):
                near = peak.copy()
                near[k] *= step
                assert f(near[None])[0] < top + 1e-7, NAMES[k]
    s = fp.Spread(
        *(np.array([v]) for v in (*reml[2:4], np.arctanh(reml[4]), reml[5]))
    )
    np.testing.assert_allclose(
        units.conditional(s).mean[:, 0], reml[:2], rtol=1e-6
    )
    # and the log-likelihood is reml_estimate_woodbury's at its maximum
    design = [target.design(t) for t in target.times]
    fit = reml_estimate_woodbury(
        target.readings, design, cov, 9.0, design, reml=False
    )
    n = y.size
    assert at == pytest.approx(-fit[4] - 0.5 * n * np.log(2 * np.pi))


def test_many_units_agree_with_the_fit():
    x, y, i = fleet(150, 2)
    model = DegradationAnalysis.fit_bayes(x, y, i, threshold=450)
    mle = model.mle.params
    for name, value in zip(NAMES, mle):
        lo, hi = model.param_cri(name)
        assert abs(model.posterior.quantile(name, 0.5) - value) < 0.25 * (
            hi - lo
        )
    np.testing.assert_allclose(model.qf(0.5), model.mle.qf(0.5), rtol=2e-3)


@pytest.mark.parametrize("rho", [0.0, 0.95])
@pytest.mark.parametrize("spread", [0.0, 0.03])
def test_a_spread_of_nothing_is_no_edge(spread, rho):
    """Slopes that are all the same: the posterior of sd_b reaches down to
    0 with a density that is flat there, not one that piles up."""
    x, y, i = fleet(20, 6, sd=(3.0, spread), rho=rho)
    model = DegradationAnalysis.fit_bayes(x, y, i, threshold=450)
    assert model.diagnostics["integration_error"] <= fp.TOLERANCE
    lo, hi = model.param_cri("sd_b")
    if spread:
        assert 0.01 < lo < model.mle.params[NAMES.index("sd_b")] < hi
        return
    p = model.posterior
    k = NAMES.index("sd_b")
    share = [p.weights @ (p.points[:, k] < v) for v in (hi / 40, hi / 20)]
    assert share[1] / share[0] == pytest.approx(2.0, rel=0.1)


def test_two_lattices_of_other_sizes_agree(monkeypatch, small):
    monkeypatch.setattr(fp, "CELLS", (40, 40, 40, 30))
    finer = DegradationAnalysis.fit_bayes(**SMALL, threshold=10, priors=PRIORS)
    assert finer.log_evidence == pytest.approx(small.log_evidence, abs=2e-3)
    for name in NAMES:
        lo, hi = small.param_cri(name)
        got = finer.param_cri(name)
        assert np.max(np.abs(got - [lo, hi])) < 0.02 * (hi - lo), name


def test_the_units_of_measurement_change_nothing():
    x, y, i = fleet(6, 9, uneven=True)
    one = DegradationAnalysis.fit_bayes(x, y, i, threshold=450)
    two = DegradationAnalysis.fit_bayes(
        x * 3600.0, y * 1e-6, i, threshold=450e-6
    )
    np.testing.assert_allclose(two.qf([0.1, 0.5]) / 3600, one.qf([0.1, 0.5]))
    np.testing.assert_allclose(
        two.param_cri("sd_b") * 3600 / 1e-6, one.param_cri("sd_b"), rtol=1e-6
    )


# -- earlier fleets -----------------------------------------------------------
def test_an_earlier_fleet_is_as_if_fitted_together():
    x, y, i = fleet(9, 12)
    old = i < 5
    first = DegradationAnalysis.fit_bayes(x[old], y[old], i[old], 450)
    both = DegradationAnalysis.fit_bayes(x, y, i, 450)
    for prior in (first.as_prior(), sp.prior.from_model(first)):
        then = DegradationAnalysis.fit_bayes(
            x[~old], y[~old], i[~old], 450, priors=prior
        )
        for name in NAMES:
            lo, hi = both.param_cri(name)
            got = then.param_cri(name)
            assert np.max(np.abs(got - [lo, hi])) < 0.02 * (hi - lo), name
    # half its weight says less, and none of it is needed to be proper
    half = DegradationAnalysis.fit_bayes(
        x[~old],
        y[~old],
        i[~old],
        450,
        priors=sp.prior.from_model(first, weight=0.5),
    )
    assert np.diff(half.param_cri("b")) > np.diff(both.param_cri("b"))


def test_an_earlier_fleet_lets_one_unit_be_fitted():
    x, y, i = fleet(6, 13)
    old = i < 5
    first = DegradationAnalysis.fit_bayes(x[old], y[old], i[old], 450)
    alone = (x[~old], y[~old], i[~old])
    with pytest.raises(ValueError, match="it takes 3"):
        DegradationAnalysis.fit_bayes(*alone, 450)
    model = DegradationAnalysis.fit_bayes(
        *alone, 450, priors=sp.prior.from_model(first)
    )
    # the same unit, asked of the first fleet and in its own fit
    a = first.predict_rul(*alone[:2], random_state=0)
    b = model.predict_rul(unit=5, random_state=0)
    np.testing.assert_allclose(
        a.failure_time_interval, b.failure_time_interval, rtol=5e-3
    )


# -- the predictions ----------------------------------------------------------
def test_the_laws_at_many_points_are_the_law_at_each():
    rng = np.random.default_rng(1)
    n = 30
    mean = np.stack([rng.normal(10, 5, n), rng.normal(0.1, 0.2, n)])
    sd = np.stack([rng.uniform(0, 5, n), rng.uniform(0, 0.2, n)])
    sd[0, 0] = 0.0
    corr = rng.uniform(-1, 1, n)
    cov = np.stack([sd[0] ** 2, corr * sd[0] * sd[1], sd[1] ** 2])
    t = np.array([0.0, 1e-3, 5.0, 60.0, 1e5, np.inf, np.nan])
    for path in ("Linear", "Logarithmic", "LloydLipow"):
        for side in (1.0, -1.0):
            many = fp.PassageLaws(path, mean, cov, 15.0, side)
            for k in range(n):
                C = [[cov[0, k], cov[1, k]], [cov[1, k], cov[2, k]]]
                one = LinearPassage(path, mean[:, k], C, 15.0, side)
                np.testing.assert_allclose(
                    many.ff(t)[k], one.ff(t), atol=1e-13
                )
                assert many.nevers[k] == pytest.approx(one.never, abs=1e-13)
                np.testing.assert_allclose(
                    many.quantile(0.3)[k], one.qf([0.3])[0], rtol=1e-9
                )


@pytest.mark.parametrize("path", ["Linear", "Logarithmic", "LloydLipow"])
def test_the_latest_times_pass_no_largest_number(path):
    mean = np.array([[10.0, 10.0], [0.3, 0.3]])
    cov = np.array([[9.0, 9.0], [0.0, 0.0], [0.01, 400.0]])
    laws = fp.PassageLaws(path, mean, cov, 450.0, 1.0)
    with np.errstate(over="raise", invalid="raise"):
        late = laws.ff(np.array([1e-300, 1e300, 1.7e308]))
        laws.quantile(0.4)
    assert np.all(np.diff(late, axis=1) >= 0) and np.all(late <= 1)
    if path == "Linear":
        np.testing.assert_allclose(late[:, -1], 1 - laws.nevers)


def test_new_units_and_the_fleet(five):
    t = np.array([[1000.0, 1400.0], [2000.0, np.nan]])
    ff = five.ff(t)
    assert ff.shape == t.shape and np.isnan(ff[1, 1])
    np.testing.assert_allclose(five.sf(t), 1 - ff)
    p = np.array([0.0, 0.1, 0.5, np.nan])
    q = five.qf(p)
    assert q[0] == 0 or five.ff(0.0) == 0
    np.testing.assert_allclose(five.ff(q[1:3]), p[1:3], rtol=1e-9)
    assert np.isnan(q[3])
    # the predictive curve is the average of the fleets'
    draws = five.draw_models(400, random_state=1)
    each = np.array([m.ff(1400.0) for m in draws])
    assert abs(each.mean() - five.ff(1400.0)) < 4 * each.std() / 20
    band = five.cri([1000.0, 1400.0], on="ff")
    assert band.shape == (2, 2)
    np.testing.assert_allclose(
        five.cri([1000.0, 1400.0]), 1 - band[:, ::-1], atol=1e-12
    )
    lo, hi = np.quantile(each, [0.025, 0.975])
    np.testing.assert_allclose(band[1], [lo, hi], atol=0.05)
    B10 = five.quantile_cri(0.1)
    one = five.quantile_cri(0.1, alpha_ci=0.025, bound="lower")
    assert one == pytest.approx(B10[0]) and B10[0] < B10[1]
    # a share that some fleets never reach
    assert np.isinf(five.quantile_cri(0.9999)[1])
    assert np.isnan(five.quantile_cri([0.1, np.nan])[1]).all()


def test_the_remaining_life_counts_a_unit_once(five):
    target = five.target
    inside = five.predict_rul(unit=2, random_state=0)
    again = five.predict_rul(
        target.times[2], target.readings[2], random_state=0
    )
    age = target.times[2].max()
    assert inside.rul == pytest.approx(inside.failure_time - age)
    # as a new unit its readings are taken twice, which says more
    assert np.trace(again.posterior_cov) < np.trace(inside.posterior_cov)
    # the draws are of the law the numbers come from
    lo, hi = inside.failure_time_interval
    share = np.mean((inside.samples >= lo) & (inside.samples <= hi))
    assert share == pytest.approx(0.95, abs=0.01)


def test_a_units_readings_say_something_of_the_fleet(five):
    # one unit's life asked for with its readings is the same whether the
    # points are weighted by them or the fleet is fitted again with it
    x, y, i = fleet(5, 4)
    t = np.array([100.0, 200.0, 300.0])
    v = 12.0 + 0.36 * t + np.array([1.0, -2.0, 1.0])
    asked = five.predict_rul(t, v, random_state=0)
    whole = DegradationAnalysis.fit_bayes(
        np.append(x, t), np.append(y, v), np.append(i, [9, 9, 9]), 450
    ).predict_rul(unit=9, random_state=0)
    width = np.diff(whole.failure_time_interval)[0]
    for a, b in zip(asked.failure_time_interval, whole.failure_time_interval):
        assert abs(a - b) < 0.02 * width
    np.testing.assert_allclose(
        asked.posterior_mean, whole.posterior_mean, rtol=5e-3
    )


@pytest.mark.slow
def test_a_unit_that_surprises_the_fleet_is_fitted_with_it():
    x, y, i = fleet(8, 4)
    model = DegradationAnalysis.fit_bayes(x, y, i, threshold=450)
    t = np.array([100.0, 200.0, 300.0])
    v = 10.0 + 0.8 * t + np.array([1.0, -2.0, 1.0])
    asked = model.predict_rul(t, v, random_state=0)
    whole = DegradationAnalysis.fit_bayes(
        np.append(x, t), np.append(y, v), np.append(i, [9, 9, 9]), 450
    ).predict_rul(unit=9, random_state=0)
    np.testing.assert_allclose(
        asked.failure_time_interval, whole.failure_time_interval, rtol=1e-2
    )


def test_wider_than_with_the_fleet_as_known(five):
    x, y, i = fleet(5, 4)
    plain = DegradationAnalysis.fit(
        x, y, i, threshold=450, population_method="reml"
    )
    t, v = [100.0, 200.0], [42.0, 71.0]
    ours = five.predict_rul(t, v, random_state=0)
    theirs = plain.predict_rul(t, v, random_state=0)
    assert np.diff(ours.rul_interval) > 1.2 * np.diff(theirs.rul_interval)


@pytest.mark.parametrize(
    "path, shape",
    [("logarithmic", np.log), ("lloyd-lipow", lambda t: -1.0 / t)],
)
def test_the_other_paths_are_the_line_in_their_own_time(path, shape):
    rng = np.random.default_rng(2)
    x = np.tile([1.0, 2.0, 4.0, 8.0, 16.0], 4)
    i = np.repeat(np.arange(4), 5)
    g = shape(x)
    y = 5 + (2 + 0.2 * rng.normal(size=4))[i] * g + rng.normal(0, 0.1, 20)
    other = DegradationAnalysis.fit_bayes(x, y, i, 6.5, path=path)
    line = DegradationAnalysis.fit_bayes(g, y, i, 6.5)
    np.testing.assert_allclose(
        other.param_cri("sd_a"), line.param_cri("sd_a"), rtol=1e-6
    )
    b = other.param_cri("b")
    np.testing.assert_allclose(
        np.sort(np.abs(b)), np.sort(np.abs(line.param_cri("b"))), rtol=1e-6
    )
    assert 0 < other.ff(3.0) < other.ff(30.0) <= 1


# -- what is refused ----------------------------------------------------------
@pytest.mark.parametrize(
    "path, why",
    [
        ("quadratic", "3 parameters, so the spread between units has 6"),
        ("exponential", "not linear in its parameters"),
        ("power", "not linear in its parameters"),
        ("best", "name the path"),
    ],
)
def test_other_paths_are_refused_by_name(path, why):
    x, y, i = fleet(4, 1)
    with pytest.raises(ValueError, match=why):
        DegradationAnalysis.fit_bayes(x, y, i, 450, path=path)


def test_what_the_readings_do_not_determine_is_refused():
    fit = DegradationAnalysis.fit_bayes
    x, y, i = fleet(2, 1)
    with pytest.raises(ValueError, match="sd_a or sd_b.*it takes 3"):
        fit(x, y, i, 450)
    held = {"sd_a": lognormal(3, 0.5), "sd_b": lognormal(0.03, 0.5)}
    fit(x, y, i, 450, priors=held)
    with pytest.raises(ValueError, match="limit sd_b, the"):
        fit(x, y, i, 450, priors={"sd_a": held["sd_a"]})
    # two readings a unit: none to spare
    x, y, i = fleet(5, 1, per=2)
    with pytest.raises(ValueError, match="give sd_noise a proper prior"):
        fit(x, y, i, 450)
    fit(x, y, i, 450, priors={"sd_noise": lognormal(3, 0.3)})
    # every reading exactly on its line
    x = np.tile([1.0, 2.0, 3.0], 3)
    i = np.repeat([0, 1, 2], 3)
    with pytest.raises(ValueError, match="exactly on it"):
        fit(x, np.array([1.0, 2.0, 3.0])[i] * x, i, 9)
    with pytest.raises(ValueError, match="all at one time"):
        fit(
            np.ones(8),
            np.arange(8.0),
            np.repeat([0, 1, 2, 3], 2),
            9,
            priors={"sd_a": held["sd_a"], "sd_b": held["sd_b"]},
        )


def test_priors_that_are_refused():
    x, y, i = fleet(4, 1)

    def fit(priors, **kw):
        return DegradationAnalysis.fit_bayes(x, y, i, 450, priors=priors, **kw)

    with pytest.raises(ValueError, match="infinite mass next to 0"):
        fit({"sd_a": sp.prior.flat()})
    with pytest.raises(ValueError, match="prior on b must be normal"):
        fit({"b": lognormal(0.3, 0.1)})
    with pytest.raises(ValueError, match="b cannot be fixed"):
        fit({"b": sp.prior.fixed(0.3)})
    with pytest.raises(ValueError, match="No parameter 'sigma'"):
        fit({"sigma": sp.prior.around(3, between=(2, 4))})
    earlier = DegradationAnalysis.fit(x, y, i, 450)
    with pytest.raises(ValueError, match="DegradationAnalysis.fit_bayes"):
        sp.prior.from_model(earlier)
    first = DegradationAnalysis.fit_bayes(x, y, i, 450)
    with pytest.raises(ValueError, match="cannot depend on the spreads"):
        fit(first.as_prior(widen=2))
    with pytest.raises(ValueError, match="the same path"):
        fit(sp.prior.from_model(first), path="logarithmic")
    with pytest.raises(ValueError, match="depend on stress"):
        DegradationAnalysis.fit_bayes(x, y, i, 450, Z=np.ones(x.size))
    # one parameter's, or the mean's together, are normal and are taken
    fit(first.as_prior(param=["a", "b"]))
    fit({"sd_b": first.as_prior(param="sd_b")})


def test_questions_that_are_refused(five):
    with pytest.raises(ValueError, match="not finite.*quantile_cri"):
        five.mean()
    with pytest.raises(ValueError, match="No unit 17"):
        five.predict_rul(unit=17)
    with pytest.raises(ValueError, match="not both"):
        five.predict_rul([1.0], [2.0], unit=1)
    with pytest.raises(ValueError, match="Give the unit's readings"):
        five.predict_rul()
    with pytest.raises(ValueError, match="on must be|'on'"):
        five.cri(100.0, on="hf")
    assert not hasattr(five, "cb")
    with pytest.raises(ValueError, match="credible intervals"):
        five.cb(100.0)


def test_an_estimate_near_nothing_is_no_disagreement(recwarn):
    # the maximum-likelihood sd_b is near 0, far below its prior, and the
    # readings allow the prior's values all the same
    model = DegradationAnalysis.fit_bayes(
        **SMALL,
        threshold=10,
        priors={"sd_b": lognormal(0.2, 0.3), "sd_a": lognormal(0.4, 0.5)},
    )
    assert model.diagnostics["prior_conflict"] == []
    assert model.target.data_allow("b", 1.1)
    assert not model.target.data_allow("b", 5.0)
    assert not model.target.data_allow("sd_noise", 30.0)


# -- entry and saving ---------------------------------------------------------
def test_other_ways_in_and_saving(five):
    x, y, i = fleet(5, 4)
    df = pd.DataFrame({"t": x, "wear": y, "unit": i})
    frame = DegradationAnalysis.fit_bayes_from_df(
        df, "t", "wear", "unit", threshold=450
    )
    readings = sp.Measurements(
        {
            int(u): dict(zip(x[i == u].tolist(), y[i == u].tolist()))
            for u in np.unique(i)
        }
    )
    given = DegradationAnalysis.fit_bayes(readings, threshold=450)
    saved = sp.from_dict(json.loads(json.dumps(five.to_dict())))
    kept = pickle.loads(pickle.dumps(five))
    for other in (frame, given, saved, kept):
        assert other.ff(1400.0) == five.ff(1400.0)
        assert (
            other.predict_rul(unit=1, random_state=0).rul
            == five.predict_rul(unit=1, random_state=0).rul
        )
    text = five.summary()
    assert "flat on the standard deviation itself, from 0" in text
    assert "two offset lattices" in text


def test_the_population_at_given_parameters(five):
    model = five.at_params()
    assert isinstance(model, DegradationPopulation)
    assert model.parameter_names == NAMES
    assert model.ff(model.qf(0.4)) == pytest.approx(0.4)
    assert model.sf(1400.0) == pytest.approx(1 - model.ff(1400.0))
    lo, hi = five.function_cri(lambda m: m.path_param_mean[1])
    np.testing.assert_allclose([lo, hi], five.param_cri("b"), rtol=1e-9)
    with pytest.raises(ValueError, match="six numbers"):
        DegradationPopulation("linear", [1.0, 2.0], 9.0)


def test_the_checks_of_the_fit(five):
    report = five.diagnose(replicates=50)
    assert set(report.predictive) == {
        "spread of the units' slopes",
        "furthest reading from its line",
    }
    assert np.isfinite(five.loo().elpd)
