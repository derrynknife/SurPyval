"""The nested-frailty Poisson process: ``fit(..., frailty="gamma",
cluster=..., nested=True)``.

A cluster's likelihood is checked against a two-dimensional integral (the
item's frailty integrated inside the cluster's, both by adaptive
quadrature) and against mpmath; the fit against the shared-frailty models
at its two edges, differences and a search from random starts; the
predictions and the forecast against quadrature and simulation. The
designs, seeds, sizes and tolerances were fixed before they were first
run.
"""

import pickle
import warnings

import numpy as np
import pandas as pd
import pytest
from autograd import grad
from scipy import integrate, optimize, stats
from scipy.special import gammaln

import surpyval
from surpyval import forecasting
from surpyval._bootstrap import Resample
from surpyval.recurrent import (
    ChangePoint,
    CoxLewis,
    CrowAMSAA,
    Duane,
    GoelOkumoto,
    InflectionS,
    NestedFrailtyModel,
    ProportionalIntensityNHPP,
    SplineNHPP,
)
from surpyval.recurrent.nested_frailty import nested_log_moment
from surpyval.recurrent.shared_frailty import mixed_poisson_log_moment
from surpyval.utils.recurrent_utils import handle_xicn

SEED = 878_001


def _gamma_log_density(w, theta):
    """The log-density of ``w = log u``, ``u`` gamma of mean 1."""
    k = 1 / theta
    return k * w - k * np.exp(w) + k * np.log(k) - gammaln(k)


def _scaled_quad(log_f, theta):
    """``log`` of the integral of ``e^{log_f}`` over the line."""
    grid = np.linspace(-40, 12, 2601)
    values = np.array([log_f(w) for w in grid])
    peak, top = grid[np.argmax(values)], values.max()
    reach = 40 * max(1.0, theta)
    total = sum(
        integrate.quad(
            lambda w: np.exp(log_f(w) - top),
            a,
            b,
            epsabs=0,
            epsrel=1e-11,
            limit=300,
        )[0]
        for a, b in ((peak - reach, peak), (peak, peak + 15))
    )
    return top + np.log(total)


@pytest.mark.parametrize(
    "n, A, theta_c, theta_i",
    [
        ([2, 0], [1.5, 0.7], 0.4, 0.3),
        ([0, 0], [2.0, 5.0], 1.5, 0.6),
        ([9, 1], [4.0, 3.0], 0.2, 1.2),
    ],
)
def test_a_cluster_against_the_two_dimensional_integral(
    n, A, theta_c, theta_i
):
    def item(w, m, a):
        return _scaled_quad(
            lambda s: (
                m * (w + s)
                - a * np.exp(w + s)
                + _gamma_log_density(s, theta_i)
            ),
            theta_i,
        )

    # The items' integrals on Gauss-Legendre nodes of the cluster's
    node, weight = np.polynomial.legendre.leggauss(160)
    low, high = -30 * max(1.0, theta_c), 3.0
    w = 0.5 * (high - low) * node + 0.5 * (high + low)
    rows = _gamma_log_density(w, theta_c)
    for m, a in zip(n, A):
        rows = rows + np.array([item(v, m, a) for v in w])
    want = np.log(np.sum(weight * np.exp(rows)) * 0.5 * (high - low))
    got = nested_log_moment(n, A, [0] * len(n), theta_c, theta_i)[0]
    assert got == pytest.approx(want, abs=1e-6)


def test_clusters_against_high_precision():
    mp = pytest.importorskip("mpmath")
    rng = np.random.default_rng([SEED, 1])
    with mp.workdps(30):
        for _ in range(8):
            size = int(rng.integers(1, 5))
            A = np.exp(rng.uniform(-3, 4, size))
            a, b = np.exp(rng.uniform(np.log(1e-5), np.log(10), 2))
            n = rng.poisson(np.minimum(A * rng.gamma(1, 1, size), 200))
            ka, kb = 1 / mp.mpf(float(a)), 1 / mp.mpf(float(b))
            of = [(int(m), mp.mpf(float(e))) for m, e in zip(n, A)]

            def log_f(w):
                out = ka * w - ka * mp.exp(w) + ka * mp.log(ka)
                out -= mp.loggamma(ka)
                for m, e in of:
                    out += mp.loggamma(m + kb) - mp.loggamma(kb)
                    out += m * (w - mp.log(kb))
                    out -= (m + kb) * mp.log1p(e * mp.exp(w) / kb)
                return out

            grid = [mp.mpf(j) / 8 for j in range(-160, 64)]
            peak = max(grid, key=log_f)
            top = log_f(peak)
            wide = min(mp.mpf(1), mp.sqrt(mp.mpf(float(a))))
            points = [peak + q * wide for q in (-12, -4, -1, 0, 1, 4, 12)]
            points = [
                peak - 80 * max(1, float(a)),
                peak - 14,
                *points,
                peak + 14,
            ]
            total = mp.quad(lambda w: mp.exp(log_f(w) - top), points)
            want = float(top + mp.log(total))
            got = nested_log_moment(n, A, [0] * size, a, b)[0]
            assert got == pytest.approx(want, rel=1e-11, abs=1e-11)


def _even_log_moment(n, A, theta_c, theta_i):
    """One cluster's by an even rule over all of the integrand."""
    n, A = np.asarray(n, float), np.asarray(A, float)
    low = -80 - np.log1p(theta_i * A.max()) - 60 / (n.sum() + 1 / theta_c)
    w = np.arange(low, np.log1p(theta_c * (60 + 12 * n.sum())) + 3, 1 / 60)
    rows = _gamma_log_density(w, theta_c) + n.sum() * w
    rows -= np.sum(
        (n + 1 / theta_i)[:, None]
        * np.log1p(theta_i * A[:, None] * np.exp(w)),
        axis=0,
    )
    out = rows.max() + np.log(np.sum(np.exp(rows - rows.max())) / 60)
    return out + sum(np.log1p(theta_i * np.arange(int(m))).sum() for m in n)


@pytest.mark.parametrize("thetas", [(10.0, 1000.0), (1000.0, 10.0), (0.5, 3)])
@pytest.mark.parametrize("n", [[10, 10], [0, 3]])
def test_few_events_against_huge_exposures(n, thetas):
    # The integrand is flat for long before it falls (a second reader's case)
    A = [1e6, 3e7]
    got = nested_log_moment(n, A, [0, 0], *thetas)[0]
    assert got == pytest.approx(_even_log_moment(n, A, *thetas), abs=1e-7)


@pytest.mark.parametrize("theta", [1e-7, 0.02, 0.6, 5.0, 300.0])
def test_one_variance_at_zero_is_a_shared_frailty(theta):
    n, A = np.array([3, 0, 14, 1]), np.array([2.0, 0.4, 9.0, 6.0])
    site = [0, 0, 1, 1]
    np.testing.assert_allclose(
        nested_log_moment(n, A, site, theta, 0.0),
        mixed_poisson_log_moment([3, 15], [2.4, 15.0], theta),
        rtol=1e-11,
        atol=1e-11,
    )
    each = mixed_poisson_log_moment(n, A, theta)
    np.testing.assert_allclose(
        nested_log_moment(n, A, site, 0.0, theta),
        [each[:2].sum(), each[2:].sum()],
        rtol=1e-12,
    )


def test_one_item_a_cluster_is_symmetric_in_the_variances():
    # (v w is w v)
    for n, A in ((0, 3.0), (4, 2.0), (30, 11.0)):
        one = nested_log_moment([n], [A], [0], 0.3, 2.0)
        other = nested_log_moment([n], [A], [0], 2.0, 0.3)
        np.testing.assert_allclose(one, other, rtol=1e-10)


def _simulate(rng, clusters, items, theta_c, theta_i, coef=0.0):
    """A fleet from the definition: a frailty a cluster and one an item, a
    Poisson count over (0, end], and the times given the count."""
    x, i, c, Z, site = [], [], [], [], {}
    for g in range(clusters):
        v = rng.gamma(1 / theta_c, theta_c) if theta_c else 1.0
        for j in range(items):
            unit = g * items + j
            w = rng.gamma(1 / theta_i, theta_i) if theta_i else 1.0
            z, end = float(unit % 2), 60.0 + 20.0 * (unit % 3)
            n = rng.poisson(v * w * np.exp(coef * z) * (end / 20.0) ** 1.3)
            times = end * np.sort(rng.uniform(0, 1, n)) ** (1 / 1.3)
            x += [*times, end]
            i += [unit] * (n + 1)
            c += [0] * n + [1]
            Z += [[z]] * (n + 1)
            site[unit] = f"site {g}"
    return (
        {"x": np.array(x), "i": np.array(i), "c": np.array(c)},
        np.array(Z),
        site,
    )


def _nested(rows, site, fitter=CrowAMSAA, **kw):
    return fitter.fit(**rows, frailty="gamma", cluster=site, nested=True, **kw)


@pytest.fixture(scope="module")
def fleet():
    return _simulate(np.random.default_rng([SEED, 0]), 12, 4, 0.5, 0.4, 0.4)


@pytest.fixture(scope="module")
def model(fleet):
    rows, _, site = fleet
    return _nested(rows, site)


def _log_likelihood(model, rows, site, Z=None):
    """The marginal log-likelihood from the model's own functions and the
    checked cluster integrals."""
    x, i, c = rows["x"], rows["i"], rows["c"]
    total, n, A, of = 0.0, [], [], []
    for unit in np.unique(i):
        own = i == unit
        kw = {"frailty": 1.0}
        if Z is not None:
            kw["Z"] = Z[own][0]
        events = x[own][c[own] == 0]
        total += np.sum(np.log(model.iif(events, **kw)))
        n.append(events.size)
        A.append(float(model.cif(x[own].max(), **kw)))
        of.append(site[unit])
    return total + np.sum(
        nested_log_moment(n, A, of, model.theta_cluster, model.theta_item)
    )


@pytest.mark.parametrize("fitter", [CrowAMSAA, Duane, CoxLewis, GoelOkumoto])
def test_the_fit_is_at_a_peak_above_both_edges(fleet, fitter):
    rows, _, site = fleet
    if fitter is GoelOkumoto:
        # (failures that slow: it fits no others)
        end = np.array([rows["x"][rows["i"] == u].max() for u in rows["i"]])
        rows = {**rows, "x": end * (rows["x"] / end) ** 2.5}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got = _nested(rows, site, fitter)
    assert isinstance(got, NestedFrailtyModel)
    assert got.maximum == "not proven"
    assert got.log_likelihood == pytest.approx(
        _log_likelihood(got, rows, site), abs=1e-8
    )
    shared = fitter.fit(**rows, frailty="gamma")
    by_site = fitter.fit(**rows, frailty="gamma", cluster=site)
    assert got.log_likelihood > shared.log_likelihood
    assert got.log_likelihood > by_site.log_likelihood
    # the score, in the parameters' own units
    score = grad(got._lik)(got.params) * got.params
    np.testing.assert_allclose(score, 0.0, atol=1e-4)


def test_the_gradient_against_differences(fleet, model):
    from scipy.differentiate import derivative

    lik = model._lik
    for params in (model.params, [15.0, 1.0, 2.0, 0.05], [30, 1.5, 0.01, 1.0]):
        params = np.asarray(params, dtype=float)
        got = grad(lik)(params)
        for j in range(params.size):

            def along(values, j=j, params=params):
                out = []
                for value in np.ravel(values):
                    at = params.copy()
                    at[j] = value
                    out.append(float(lik(at)))
                return np.reshape(out, np.shape(values))

            slope = derivative(along, params[j], initial_step=0.1 * params[j])
            assert got[j] == pytest.approx(slope.df, rel=1e-6, abs=1e-6)


def test_no_higher_peak_from_random_starts(fleet, model):
    rng = np.random.default_rng([SEED, 2])
    best = model.log_likelihood
    for _ in range(20):
        start = np.log(model.params) + rng.uniform(-3, 3, 4) * [1, 0.3, 1, 1]
        res = optimize.minimize(
            lambda q: model._neg_ll(np.exp(q)), start, method="Nelder-Mead"
        )
        assert -res.fun <= best + 1e-7


def test_regression(fleet):
    rows, Z, site = fleet
    kw = dict(baseline=CrowAMSAA, frailty="gamma", cluster=site)
    got = ProportionalIntensityNHPP.fit(
        rows["x"], Z, rows["i"], rows["c"], nested=True, **kw
    )
    assert got.parameter_names == [
        "alpha",
        "beta",
        "theta_cluster",
        "theta_item",
        "coef_0",
    ]
    assert got.log_likelihood == pytest.approx(
        _log_likelihood(got, rows, site, Z), abs=1e-8
    )
    by_site = ProportionalIntensityNHPP.fit(
        rows["x"], Z, rows["i"], rows["c"], **kw
    )
    assert got.log_likelihood > by_site.log_likelihood
    assert np.all(np.isfinite(got.standard_errors()))
    # A covariate that repeats another is left out, as there
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        twice = ProportionalIntensityNHPP.fit(
            rows["x"], np.c_[Z, Z], rows["i"], rows["c"], nested=True, **kw
        )
    assert np.isnan(twice.params).sum() == 1
    assert twice.log_likelihood == pytest.approx(got.log_likelihood, abs=1e-6)
    ahead = got.forecast(30.0, age=[10.0, 10.0], Z=[[0.0], [1.0]])
    assert ahead.per_unit[1, 0] == pytest.approx(
        ahead.per_unit[0, 0] * np.exp(got.coeffs[0])
    )


def test_a_spline_for_the_baseline(fleet, model):
    rows, Z, site = fleet
    # with no knot inside it is the power law
    line = _nested(rows, site, SplineNHPP(0))
    assert line.log_likelihood == pytest.approx(model.log_likelihood, abs=1e-6)
    np.testing.assert_allclose(
        [line.theta_cluster, line.theta_item],
        [model.theta_cluster, model.theta_item],
        rtol=1e-3,
    )
    bent = _nested(rows, site, SplineNHPP(1))
    assert bent.log_likelihood >= line.log_likelihood
    again = surpyval.from_json(bent.to_json())
    np.testing.assert_array_equal(again.cif([10, 70]), bent.cif([10, 70]))
    # the data place the knots, for a regression too
    for knots in (SplineNHPP(1), SplineNHPP([np.log(9), np.log(50)])):
        got = ProportionalIntensityNHPP.fit(
            **rows,
            Z=Z,
            baseline=knots,
            frailty="gamma",
            cluster=site,
            nested=True,
        )
        assert got.log_likelihood == pytest.approx(
            _log_likelihood(got, rows, site, Z), abs=1e-8
        )


def test_recovery():
    # 300 clusters of 5: each variance within 4 of its standard errors
    rows, _, site = _simulate(
        np.random.default_rng([SEED, 3]), 300, 5, 0.5, 0.3
    )
    got = _nested(rows, site)
    errors = got.standard_errors()
    assert np.all(np.abs(got.params - [20, 1.3, 0.5, 0.3]) < 4 * errors)
    assert np.all(errors[2:] < 0.08)


@pytest.mark.parametrize("seed", [8, 9, 10])
def test_recovery_with_a_covariate(seed):
    # The same fleets, the odd items failing exp(0.4) times as often: each
    # parameter within 4 of its standard errors (seeds, sizes and rule
    # fixed before the first run)
    rows, Z, site = _simulate(
        np.random.default_rng([SEED, seed]), 300, 5, 0.5, 0.3, 0.4
    )
    got = ProportionalIntensityNHPP.fit(
        **rows,
        Z=Z,
        baseline=CrowAMSAA,
        frailty="gamma",
        cluster=site,
        nested=True,
    )
    errors = got.standard_errors()
    truth = [20, 1.3, 0.5, 0.3, 0.4]
    assert np.all(np.abs(got.params - truth) < 4 * errors)
    assert np.all(errors[2:] < 0.08)


# -- the edges ----------------------------------------------------------------
def _counts(counts, end=60.0):
    counts = np.asarray(counts)
    x = np.concatenate(
        [
            np.r_[end * ((np.arange(n) + 0.5) / max(n, 1)) ** 0.8, end]
            for n in counts
        ]
    )
    i = np.repeat(np.arange(counts.size), counts + 1)
    return {"x": x, "i": i, "c": (x == end).astype(int)}


@pytest.mark.parametrize(
    "counts, zero, message",
    [
        # the clusters' totals are alike, their items are not
        ([1, 9, 12, 0, 2, 8, 11, 1, 10], [True, False], "The clusters'"),
        # the items of a cluster are alike, the clusters are not
        ([1, 1, 2, 5, 5, 6, 12, 12, 11], [False, True], "The items'"),
        ([5, 5, 6, 4, 5, 6, 5, 4, 5], [True, True], "Both frailty"),
    ],
)
def test_a_variance_at_zero_is_todays_model(counts, zero, message):
    rows, site = _counts(counts), {j: j // 3 for j in range(9)}
    with pytest.warns(UserWarning, match=message):
        got = _nested(rows, site)
    pair = [got.theta_cluster, got.theta_item]
    assert [value == 0 for value in pair] == zero
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        shared = CrowAMSAA.fit(
            **rows, frailty="gamma", cluster=site if zero[1] else None
        )
    np.testing.assert_allclose(got.params[:2], shared.params[:2], rtol=1e-12)
    assert got.log_likelihood == pytest.approx(shared.log_likelihood, abs=1e-9)
    assert got.theta == pytest.approx(shared.theta, rel=1e-12)
    np.testing.assert_allclose(
        got.cif_cb([20.0, 50.0]), shared.cif_cb([20.0, 50.0]), rtol=1e-5
    )
    level = "item" if zero[0] else "cluster"
    if not all(zero):
        mine, theirs = got.frailties(of=level), shared.frailties()
        for name in ("events", "expected", "frailty"):
            np.testing.assert_allclose(mine[name], theirs[name], rtol=1e-9)
        for side in ("lower 95%", "upper 95%"):
            np.testing.assert_allclose(mine[side], theirs[side], rtol=1e-8)
    if zero[0]:
        for how, rtol in ((None, 1e-8), ("fit", 1e-5)):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                ahead = got.forecast([15.0, 40.0], uncertainty=how)
                there = shared.forecast([15.0, 40.0], uncertainty=how)
            assert ahead.uncertainty == there.uncertainty == how
            for name in ("expected", "variance", "per_unit", "probability"):
                np.testing.assert_allclose(
                    getattr(ahead, name), getattr(there, name), rtol=rtol
                )
            np.testing.assert_array_equal(ahead.lower, there.lower)
            np.testing.assert_array_equal(ahead.upper, there.upper)
    names = np.array(["theta_cluster", "theta_item"])[zero]
    for name in names:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            assert np.isnan(got.param_cb(name)).all()
            low, high = got.param_cb(name, method="lr")
        assert low == 0 and high > 0
    test = got.frailty_test()
    for name in names:
        assert test["p"][f"{name} = 0"] == 1.0


def test_clusters_without_an_event():
    rows, site = _counts([0, 0, 0, 0, 14, 11, 2, 0, 1]), None
    site = {j: j // 3 for j in range(9)}
    got = _nested(rows, site)
    sites = got.frailties(of="cluster")
    assert sites["events"].tolist() == [0, 25, 3]
    assert sites["frailty"][0] < sites["frailty"][2] < sites["frailty"][1]


# -- what the frailties are ---------------------------------------------------
def test_frailties_against_quadrature(model):
    items = model.frailties()
    sites = model.frailties(of="cluster")
    a, b = model.theta_cluster, model.theta_item
    label = sites.index[0]
    own = items[items["cluster"] == label]
    n, A = own["events"].to_numpy(), own["expected"].to_numpy()

    # the cluster's frailty given its items, on a fine even grid
    w = np.linspace(-30, 5, 70_001)
    rows = _gamma_log_density(w, a) + n.sum() * w
    rows -= np.sum(
        (n + 1 / b)[:, None] * np.log1p(b * A[:, None] * np.exp(w)), axis=0
    )
    p = np.exp(rows - rows.max())
    p /= p.sum()
    v, cdf = np.exp(w), np.cumsum(p)
    assert sites["frailty"][label] == pytest.approx(p @ v, rel=1e-9)
    ends = np.exp(np.interp([0.025, 0.975], cdf, w))
    np.testing.assert_allclose(
        sites.loc[label, ["lower 95%", "upper 95%"]].astype(float),
        ends,
        rtol=1e-3,
    )
    for j, unit in enumerate(own.index):
        shape, rate = n[j] + 1 / b, v * A[j] + 1 / b
        row = own.loc[unit]
        assert row["within"] == pytest.approx(p @ (shape / rate), rel=1e-9)
        assert row["frailty"] == pytest.approx(
            p @ (v * shape / rate), rel=1e-9
        )
        for q, side in ((0.025, "lower 95%"), (0.975, "upper 95%")):
            below = p @ stats.gamma.cdf(row[side] / v, shape, scale=1 / rate)
            assert below == pytest.approx(q, abs=1e-8)


def test_an_item_learns_from_its_neighbours():
    # Two items alike, on a bad site and on a good one
    rows, site = _counts([3, 14, 12, 9, 3, 0, 1, 2, 5, 6, 3, 9]), None
    site = {j: j // 4 for j in range(12)}
    f = _nested(rows, site).frailties()
    assert f["events"][0] == f["events"][4] == 3
    assert f["frailty"][0] > f["frailty"][4]


def test_the_forecast_against_simulation(fleet, model):
    rng = np.random.default_rng([SEED, 4])
    draws = 200_000
    ahead = model.forecast([10.0, 40.0], uncertainty=None)
    items = model.frailties()
    a, b = model.theta_cluster, model.theta_item
    rows, _, _ = fleet
    ends = np.array([rows["x"][rows["i"] == u].max() for u in items.index])
    total = np.zeros(draws)
    for label in model.cluster_ids:
        own = (items["cluster"] == label).to_numpy()
        n, A = items["events"][own].to_numpy(), items["expected"][own]
        A = A.to_numpy()
        w = np.linspace(-30, 5, 35_001)
        logs = _gamma_log_density(w, a) + n.sum() * w
        logs -= np.sum(
            (n + 1 / b)[:, None] * np.log1p(b * A[:, None] * np.exp(w)), axis=0
        )
        p = np.exp(logs - logs.max())
        v = np.exp(rng.choice(w, draws, p=p / p.sum()))
        mu = np.asarray(
            model.cif(ends[own] + 40.0, frailty=1.0)
            - model.cif(ends[own], frailty=1.0)
        )
        for m, e, ahead_of in zip(n, A, mu):
            u = v * rng.gamma(m + 1 / b, 1 / (v * e + 1 / b))
            total += rng.poisson(u * ahead_of)
    sd = np.sqrt(ahead.variance[1])
    assert ahead.expected[1] == pytest.approx(total.mean(), abs=0.02 * sd)
    assert sd == pytest.approx(total.std(), rel=0.02)
    for got, q in ((ahead.lower[1], 0.025), (ahead.upper[1], 0.975)):
        assert abs(got - np.quantile(total, q)) <= 1 + 0.03 * sd
    assert ahead.per_unit[:, 1].sum() == pytest.approx(ahead.expected[1])


def _with_variances(model, theta_c, theta_i):
    other = pickle.loads(pickle.dumps(model))
    other.params = np.r_[model.params[:2], theta_c, theta_i]
    return other


def _horizon_of(model, expected):
    """The age by which a new item has ``expected`` failures."""
    alpha, beta = model.params[:2]
    return alpha * expected ** (1 / beta)


@pytest.mark.parametrize("theta", [0.05, 0.59, 1.75, 6.0])
@pytest.mark.parametrize("expected", [30, 300, 1000, 3000, 30_000])
def test_a_long_forecast_is_the_negative_binomial(model, theta, expected):
    # (one variance at 0: a second reader found the ends up to 7% out)
    ends = stats.nbinom.ppf(
        [0.025, 0.975], 1 / theta, 1 / (1 + theta * expected)
    )
    for pair in ((theta, 0.0), (0.0, theta)):
        other = _with_variances(model, *pair)
        ahead = other.forecast(
            _horizon_of(other, expected), age=[0.0], uncertainty=None
        )
        assert ahead.lower[0] == pytest.approx(ends[0], abs=1)
        assert ahead.upper[0] == pytest.approx(ends[1], abs=1)


@pytest.mark.parametrize("pair", [(0.6, 1e-5), (0.6, 0.02), (1.75, 1.0)])
@pytest.mark.parametrize("expected", [100, 10_000])
def test_a_long_forecast_with_both_variances(model, pair, expected):
    other = _with_variances(model, *pair)
    ahead = other.forecast(
        _horizon_of(other, expected), age=[0.0], uncertainty=None
    )
    # given v the count is negative binomial; v on a fine grid
    w = np.linspace(-40, 5, 90_001)
    p = np.exp(_gamma_log_density(w, pair[0]))
    p, k = p / p.sum(), 1 / pair[1]
    chance = k / (k + np.exp(w) * expected)
    for end, q in ((ahead.lower[0], 0.025), (ahead.upper[0], 0.975)):
        assert p @ stats.nbinom.cdf(end, k, chance) >= q - 1e-6
        assert p @ stats.nbinom.cdf(end - 1, k, chance) < q + 1e-6


def test_item_intervals_do_not_jump_as_theta_item_goes_to_zero(model):
    at_zero = _with_variances(model, 0.5, 0.0).frailties()
    for theta in (1e-8, 1e-6, 1e-5):
        near = _with_variances(model, 0.5, theta).frailties()
        for side in ("lower 95%", "upper 95%"):
            np.testing.assert_allclose(near[side], at_zero[side], rtol=2e-3)


def test_forecasts_by_cluster_and_of_new_items(fleet, model):
    known = {"uncertainty": None}
    whole = model.forecast(30.0, **known)
    items = model.frailties()
    # one cluster's items, by their ids: the clusters' means add up, and
    # (independent) their variances
    parts = [
        model.forecast(
            30.0, units=items.index[items["cluster"] == label], **known
        )
        for label in model.cluster_ids
    ]
    assert sum(p.expected[0] for p in parts) == pytest.approx(
        whole.expected[0]
    )
    assert sum(p.variance[0] for p in parts) == pytest.approx(
        whole.variance[0]
    )
    # a new item of a new cluster: v w has mean 1 and variance theta
    new = model.forecast(30.0, age=[50.0], **known)
    mu = float(model.cif(80.0, frailty=1) - model.cif(50.0, frailty=1))
    assert new.expected[0] == pytest.approx(mu)
    assert new.variance[0] == pytest.approx(mu + mu**2 * model.theta)
    # two of one new cluster depend on each other, two of two do not
    a = model.theta_cluster
    pair = [
        model.forecast(30.0, age=[50.0] * 2, cluster=labels, **known).variance[
            0
        ]
        for labels in (["x", "x"], ["x", "y"])
    ]
    assert pair[1] == pytest.approx(2 * new.variance[0])
    assert pair[0] - pair[1] == pytest.approx(2 * mu**2 * a)
    # through the function too
    ahead = surpyval.forecast(model, horizon=30.0, **known)
    np.testing.assert_array_equal(ahead.upper, whole.upper)
    with pytest.raises(ValueError, match="units must name fitted items"):
        model.forecast(30.0, units=["nobody"])
    with pytest.raises(ValueError, match="goes without age"):
        model.forecast(30.0, age=[1.0], units=[0])


@pytest.mark.parametrize("pair", [(0.6, 0.0), (0.0, 0.6), (0.6, 0.02)])
@pytest.mark.parametrize(
    "expected, se", [(3, 0.8), (300, 0.02), (300, 0.2), (3000, 0.2)]
)
def test_the_count_mixed_over_the_fits_uncertainty(model, pair, expected, se):
    # against the sum over a fine grid of log v and of the log of the scale
    other = _with_variances(model, *pair)
    none = np.zeros(1)
    variance = expected + expected**2 * other.theta
    _, low, high, pmf = forecasting._nested_count(
        other,
        (none, none, none.astype(int)),
        np.array([float(expected)]),
        float(expected),
        variance,
        (0.025, 0.975),
        se,
    )
    z = np.linspace(-8, 8, 401)
    q = stats.norm.pdf(z)
    w = np.linspace(-40, 5, 4001) if pair[0] else np.zeros(1)
    p = np.exp(_gamma_log_density(w, pair[0])) if pair[0] else np.ones(1)
    p = np.outer(p / p.sum(), q / q.sum()).reshape(-1)
    mean = expected * np.exp(np.add.outer(w, se * z).reshape(-1))
    mean, p = mean[p > 1e-13], p[p > 1e-13]

    def cdf(n):
        if pair[1] == 0:
            return p @ stats.poisson.cdf(n, mean)
        k = 1 / pair[1]
        return p @ stats.nbinom.cdf(n, k, k / (k + mean))

    ours = np.cumsum(pmf)
    for n in (0, expected // 2, expected, 2 * expected):
        assert ours[n] == pytest.approx(cdf(n), abs=1e-6)
    for end, level in ((low, 0.025), (high, 0.975)):
        assert cdf(end) >= level - 1e-6
        assert end == 0 or cdf(end - 1) < level + 1e-6


def test_the_forecast_carries_the_fits_uncertainty(model):
    # A new item: Poisson with the mean mu W v w, log W normal with the
    # delta method's standard error of log mu
    got = model.forecast(30.0, age=[50.0])
    assert got.uncertainty == "fit"
    alpha, beta = model.params[:2]

    def log_mu(a, b):
        return np.log((80.0 / a) ** b - (50.0 / a) ** b)

    slope = [
        (log_mu(alpha + d, beta) - log_mu(alpha - d, beta)) / (2 * d)
        for d in (1e-5 * alpha,)
    ] + [
        (log_mu(alpha, beta + d) - log_mu(alpha, beta - d)) / (2 * d)
        for d in (1e-5 * beta,)
    ]
    s2 = np.array(slope) @ model.covariance()[:2, :2] @ slope
    m = np.exp(log_mu(alpha, beta))
    assert got.expected[0] == pytest.approx(m)
    first, second = m * np.exp(s2 / 2), m**2 * np.exp(2 * s2)
    assert got.variance[0] == pytest.approx(
        first + (1 + model.theta) * second - first**2, rel=1e-6
    )
    counts = np.arange(got.pmf.size)
    assert got.pmf.sum() == pytest.approx(1.0, abs=1e-9)
    assert got.pmf @ counts == pytest.approx(first, rel=1e-6)
    assert got.pmf @ counts**2 - first**2 == pytest.approx(
        got.variance[0], rel=1e-5
    )
    rng, size = np.random.default_rng([SEED, 7]), 400_000
    a, b = model.theta_cluster, model.theta_item
    drawn = rng.poisson(
        m
        * np.exp(np.sqrt(s2) * rng.standard_normal(size))
        * rng.gamma(1 / a, a, size)
        * rng.gamma(1 / b, b, size)
    )
    share = np.bincount(drawn, minlength=counts.size)[: counts.size] / size
    se = np.sqrt(got.pmf * (1 - got.pmf) / size)
    assert np.all(np.abs(share - got.pmf) <= 5 * se + 5 / size)
    # the fitted fleet's too: its clusters' histories are read at the
    # parameters drawn, so its range is wider, and one warning, no more,
    # says where it cannot be had
    fleet = model.forecast([10.0, 40.0])
    known = model.forecast([10.0, 40.0], uncertainty=None)
    np.testing.assert_array_equal(fleet.expected, known.expected)
    assert np.all(fleet.variance > known.variance)
    assert fleet.upper[1] > known.upper[1] and fleet.lower[1] < known.lower[1]
    restored = surpyval.from_dict(model.to_dict())
    with pytest.warns(UserWarning, match="restored without its data") as seen:
        old = restored.forecast(30.0, age=[50.0])
    assert len(seen) == 1 and seen[0].filename == __file__
    assert old.uncertainty is None and old.upper[0] <= got.upper[0]


# -- the tests and the bounds ---------------------------------------------
def test_the_tests_and_their_weights(fleet, model):
    rows, _, site = fleet
    table = model.frailty_test()
    by_item = CrowAMSAA.fit(**rows, frailty="gamma")
    by_site = CrowAMSAA.fit(**rows, frailty="gamma", cluster=site)
    plain = CrowAMSAA.fit(**rows)
    for name, other in (
        ("theta_cluster = 0", by_item),
        ("theta_item = 0", by_site),
        ("both = 0", plain),
    ):
        statistic = 2 * (model.log_likelihood - other.log_likelihood)
        assert table["statistic"][name] == pytest.approx(statistic, abs=1e-6)
    s = table["statistic"]["theta_cluster = 0"]
    assert table["p"]["theta_cluster = 0"] == pytest.approx(
        0.5 * stats.chi2.sf(s, 1)
    )
    # The weight of two parameters: the angle between the scores, from
    # Poisson counts drawn at the plain fit
    rng = np.random.default_rng([SEED, 5])
    A = model._null_exposure
    group = model._of_cluster
    n = rng.poisson(A, (200_000, A.size))
    items = ((n - A) ** 2 - n).sum(axis=1)
    N = np.stack([n[:, group == g].sum(axis=1) for g in range(12)], axis=1)
    B = np.bincount(group, A)
    sites = ((N - B) ** 2 - N).sum(axis=1)
    r = np.corrcoef(items, sites)[0, 1]
    assert model._weight_of_two() == pytest.approx(
        np.arccos(r) / (2 * np.pi), abs=0.002
    )


def test_likelihood_ratio_ends(model):
    crit = stats.chi2.ppf(0.95, 1)
    for j, name in ((2, "theta_cluster"), (3, "theta_item")):
        others = [k for k in range(4) if k != j]
        for end in model.param_cb(name, method="lr"):
            if end == 0:
                continue

            def profile(q, j=j, end=end, others=others):
                at = np.empty(4)
                at[others], at[j] = np.exp(q), end
                return model._neg_ll(at)

            res = optimize.minimize(
                profile,
                np.log(model.params[others]),
                method="Nelder-Mead",
                options={"xatol": 1e-9, "fatol": 1e-11, "maxiter": 4000},
            )
            deviance = 2 * (res.fun + model.log_likelihood)
            assert deviance == pytest.approx(crit, abs=2e-3)


@pytest.mark.parametrize("windows", [False, True])
def test_the_bootstrap_draws_whole_clusters(windows):
    rows, site = _counts([2, 5, 1, 9, 14, 6, 3, 0, 4, 7, 2, 3]), None
    site = {j: j // 2 for j in range(12)}
    kw = {"frailty": "gamma", "cluster": site, "nested": True}
    if windows:
        seen = (rows["c"] == 0) & ((rows["x"] < 25) | (rows["x"] > 30))
        got = CrowAMSAA.fit(
            rows["x"][seen],
            rows["i"][seen],
            windows={j: [(0.0, 25.0), (30.0, 60.0)] for j in range(12)},
            **kw,
        )
        assert got.item_ids == list(range(12))
    else:
        got = CrowAMSAA.fit(**rows, **kw)
    draws = got._resampling()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ends = got.cif_cb(40.0, method="bootstrap", n_boot=20, random_state=1)
        again = draws.refit(
            Resample(counts=np.ones(1), drawn=np.array([0, 0, 1, 2, 3, 5]))
        )
    assert ends[0] < got.cif(40.0) < ends[1]
    # one cluster twice: two clusters, each with its two items
    n = np.asarray(got.item_events)
    want = [n[2 * g + j] for g in (0, 0, 1, 2, 3, 5) for j in (0, 1)]
    assert sorted(again.item_events) == sorted(want)
    assert np.bincount(again._of_cluster).tolist() == [2] * 6


# -- entry points, saving, refusals -------------------------------------------
def test_entry_points_agree(fleet, model):
    rows, _, site = fleet
    data = handle_xicn(rows["x"], rows["i"], rows["c"])
    kw = {"frailty": "gamma", "nested": True}
    per_row = [site[u] for u in rows["i"]]
    for other in (
        CrowAMSAA.fit(data, cluster=site, **kw),
        CrowAMSAA.fit(**rows, cluster=per_row, **kw),
        CrowAMSAA.fit_from_df(
            pd.DataFrame(rows), "x", "i", "c", cluster=site, **kw
        ),
        CrowAMSAA.fit(**rows, cluster=site, init=[10, 1, 1, 1], **kw),
    ):
        np.testing.assert_allclose(other.params, model.params, rtol=1e-5)


def test_the_units_of_time_do_not_matter(fleet, model):
    rows, _, site = fleet
    for scale in (1e-5, 1e5):
        other = _nested({**rows, "x": rows["x"] * scale}, site)
        np.testing.assert_allclose(
            other.params, model.params * [scale, 1, 1, 1], rtol=1e-4
        )


def test_round_trips(model):
    for again in (
        NestedFrailtyModel.from_dict(model.to_dict()),
        surpyval.from_json(model.to_json()),
        pickle.loads(pickle.dumps(model)),
    ):
        assert isinstance(again, NestedFrailtyModel)
        np.testing.assert_array_equal(again.params, model.params)
        assert repr(again) == repr(model)
        np.testing.assert_allclose(
            again.cif_cb([10.0, 50.0]), model.cif_cb([10.0, 50.0]), rtol=1e-9
        )
        for name in ("theta_cluster", "theta_item"):
            np.testing.assert_allclose(
                again.param_cb(name), model.param_cb(name), rtol=1e-9
            )
        for level in ("item", "cluster"):
            pd.testing.assert_frame_equal(
                again.frailties(of=level), model.frailties(of=level)
            )
        kw = {"age": [50.0, 5.0], "cluster": ["site 3", "elsewhere"]}
        kw["uncertainty"] = None
        np.testing.assert_array_equal(
            again.forecast(10.0, **kw).upper, model.forecast(10.0, **kw).upper
        )
    restored = NestedFrailtyModel.from_dict(model.to_dict())
    with pytest.raises(ValueError, match="Use method='wald'"):
        restored.param_cb("theta_item", method="lr")
    with pytest.raises(ValueError, match="age is required"):
        restored.forecast(10.0)


def test_refusals_say_what_to_do(fleet):
    rows, Z, site = fleet
    kw = {"frailty": "gamma", "nested": True}
    with pytest.raises(ValueError, match="needs frailty='gamma'"):
        CrowAMSAA.fit(**rows, cluster=site, nested=True)
    with pytest.raises(ValueError, match="needs frailty='gamma'"):
        ProportionalIntensityNHPP.fit(
            rows["x"], Z, rows["i"], rows["c"], nested=True
        )
    with pytest.raises(ValueError, match="it needs 'cluster'"):
        CrowAMSAA.fit(**rows, **kw)
    with pytest.raises(ValueError, match="takes frailty='gamma' at both"):
        CrowAMSAA.fit(**rows, cluster=site, frailty="lognormal", nested=True)
    with pytest.raises(ValueError, match="a cluster with at least 2 items"):
        CrowAMSAA.fit(**rows, cluster={u: u for u in site}, **kw)
    with pytest.raises(ValueError, match="at least 2 clusters"):
        CrowAMSAA.fit(**rows, cluster={u: 1 for u in site}, **kw)
    with pytest.raises(ValueError, match="'init' must have 4 values"):
        CrowAMSAA.fit(**rows, cluster=site, init=[1.0, 1.0, 1.0], **kw)
    with pytest.raises(ValueError, match="'init' must be finite"):
        CrowAMSAA.fit(**rows, cluster=site, init=[1.0, 1.0, 0.0, 1.0], **kw)
    with pytest.raises(ValueError, match="how='MSE' has no"):
        CrowAMSAA.fit(**rows, cluster=site, how="MSE", **kw)
    for fitter in (ChangePoint(CrowAMSAA, tau=30.0), InflectionS):
        with pytest.raises((ValueError, TypeError), match="frailty|nested"):
            fitter.fit(**rows, cluster=site, nested=True)


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("missing", [None, np.nan])
def test_a_missing_cluster_is_refused_by_name(fleet, nested, missing):
    rows, _, site = fleet
    without = {**site, 7: missing}
    for cluster in (without, [without[u] for u in rows["i"]]):
        with pytest.raises(ValueError, match="missing .* for item 7: name"):
            CrowAMSAA.fit(
                **rows, frailty="gamma", cluster=cluster, nested=nested
            )
