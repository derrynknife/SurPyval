"""The calculated ``mcf``, ``count`` and forecasts of the imperfect-repair
models with covariates: against closed forms, and against histories drawn
here from the models' definitions. Seeds, sizes and tolerances were set
before the results were seen.
"""

import warnings

import numpy as np
import pytest
from scipy.stats import poisson

import surpyval
from surpyval import Exponential, LogNormal
from surpyval.recurrent import (
    HPP,
    GeneralizedOneRenewal,
    ProportionalIntensityARA,
    ProportionalIntensityARI,
    ProportionalIntensityG1Renewal,
    ProportionalIntensityRenewal,
)
from surpyval.recurrent.renewal._ahead_counts import expected_ahead

KIJIMA = ProportionalIntensityRenewal
ARA, ARI = ProportionalIntensityARA, ProportionalIntensityARI
G1 = ProportionalIntensityG1Renewal
BETA, ROW = [0.7, -0.3], [1.0, 0.5]
RATIO = np.exp(0.7 - 0.15)
TIMES = np.array([4.0, 10.0, 25.0])


@pytest.mark.parametrize(
    "model",
    [
        KIJIMA.from_params([10.0, 1.8], BETA, 1.0),
        KIJIMA.from_params([10.0, 1.8], BETA, 1.0, kijima="ii"),
        ARA.from_params([10.0, 1.8], BETA, 0.0),
        ARI.from_params([10.0, 1.8], BETA, 0.0),
        ARI.from_params([10.0, 1.8], BETA, 0.0, m=np.inf),
    ],
    ids=["i", "ii", "ara", "ari", "ari_inf"],
)
def test_minimal_repair_is_a_poisson_process(model):
    mean = RATIO * (TIMES / 10.0) ** 1.8
    np.testing.assert_allclose(model.mcf(TIMES, ROW), mean, rtol=1e-6)
    counts = model.count(10.0, ROW)
    k = np.arange(6)
    np.testing.assert_allclose(counts.pmf(k), poisson.pmf(k, mean[1]), 1e-5)
    # ... and so are the failures ahead of units part-way through
    units = model.states(
        failures=[[3.0, 7.0], []], now=[8.0, 5.0], Z=[ROW, [0.0, 0.0]]
    )
    found = expected_ahead(model, units, np.array([[4.0, 9.0], [4.0, 9.0]]))
    now, ahead = np.array([[8.0], [5.0]]), np.array([4.0, 9.0])
    expected = ((now + ahead) / 10.0) ** 1.8 - (now / 10.0) ** 1.8
    np.testing.assert_allclose(found, [[RATIO], [1.0]] * expected, rtol=1e-6)


def test_an_exponential_life_is_a_poisson_process_whatever_the_repair():
    for q in (0.0, 0.4):
        model = KIJIMA.from_params([0.2], BETA, q, dist=Exponential)
        np.testing.assert_allclose(
            model.mcf(TIMES, ROW), RATIO * 0.2 * TIMES, rtol=1e-6
        )
    # ARI does reduce a constant rate: after each failure it is half
    # ((1 - rho) of it), until then all of it
    model = ARI.from_params([0.2], BETA, 0.5, baseline=HPP)
    rate = RATIO * 0.2
    first = -np.expm1(-rate * TIMES)
    np.testing.assert_allclose(
        model.mcf(TIMES, ROW),
        first + 0.5 * (rate * TIMES - first),
        rtol=1e-6,
    )


def drawn(model, ratio, start, until, size, rng):
    """The numbers of failures by ``until`` of ``size`` units that go on
    from ``start = (failures so far, now)``, one gap at a time from the
    definition: a log-normal life's cumulative hazard at the virtual age,
    inverted here by bisection."""
    from scipy.stats import norm

    mu, sigma = model.model.params
    past, now = start

    def grown(a, b):
        with np.errstate(divide="ignore"):
            log_a, log_b = np.log(a), np.log(b)
        return norm.logsf((log_a - mu) / sigma) - norm.logsf(
            (log_b - mu) / sigma
        )

    q, two = model.restoration, model.kijima_type == "ii"
    age, last = 0.0, 0.0
    for t in past:
        age = q * (age + t - last) if two else q * t
        last = t
    age = np.full(size, age + now - last)
    time = np.full(size, now)
    count = np.zeros(size)
    alive = np.arange(size)
    while alive.size:
        energy = rng.exponential(size=alive.size) / ratio
        low, high = np.zeros(alive.size), np.full(alive.size, until + 1.0)
        for _ in range(50):
            mid = 0.5 * (low + high)
            short = grown(age[alive], age[alive] + mid) < energy
            low, high = np.where(short, mid, low), np.where(short, high, mid)
        time[alive] += high
        # (Kijima I: q times the unit's own age at the failure)
        age[alive] = q * (age[alive] + high if two else time[alive])
        inside = time[alive] <= until
        count[alive[inside]] += 1
        alive = alive[inside]
    return count


@pytest.mark.parametrize("kijima, seed", [("i", 41), ("ii", 42)])
def test_counts_against_histories_drawn_here(kijima, seed):
    rng = np.random.default_rng(seed)
    model = KIJIMA.from_params(
        [2.0, 0.6], BETA, 0.5, kijima=kijima, dist=LogNormal
    )
    size = 40_000
    got = drawn(model, RATIO, ([], 0.0), 20.0, size, rng)
    error = got.std() / np.sqrt(size)
    assert abs(model.mcf(20.0, ROW) - got.mean()) < 4 * error
    if kijima == "i":
        share = np.mean(got == 3)
        found = model.count(20.0, ROW).pmf(3)
        assert abs(found - share) < 4 * np.sqrt(share * (1 - share) / size)
    # A unit with two failures behind it
    got = drawn(model, RATIO, ([4.0, 9.0], 11.0), 21.0, size, rng)
    error = got.std() / np.sqrt(size)
    unit = model.states(failures=[[4.0, 9.0]], now=[11.0], Z=[ROW])
    found = expected_ahead(model, unit, np.array([[10.0]]))
    assert abs(found[0, 0] - got.mean()) < 4 * error


def test_the_ways_to_find_the_mcf():
    model = KIJIMA.from_params([10.0, 2.0], BETA, 0.5)
    exact = model.mcf(TIMES, ROW)
    np.testing.assert_array_equal(model.mcf(TIMES, ROW, method="exact"), exact)
    for method in ("simulation", "corrected"):
        near = model.mcf(TIMES, ROW, items=4000, random_state=5, method=method)
        np.testing.assert_allclose(near, exact, rtol=0.05)
        assert np.any(near != exact)
    with pytest.raises(ValueError, match="takes no items"):
        model.mcf(TIMES, ROW, items=100, method="exact")
    # Any memory is calculated; an infinite expected number is said to be
    for fitter in (ARA, ARI):
        two = fitter.from_params([10.0, 2.0], BETA, 0.5, m=2)
        found = two.mcf(TIMES, ROW, method="exact")
        near = two.mcf(TIMES, ROW, items=4000, random_state=5)
        np.testing.assert_allclose(near, found, rtol=0.05)
        chances = two.count(TIMES[1], ROW).pmf(np.arange(30))
        assert chances @ np.arange(30) == pytest.approx(found[1], rel=1e-4)
    worse = G1.from_params([10.0, 2.0], BETA, -0.2)
    with pytest.warns(UserWarning, match="infinite"):
        assert np.isinf(worse.mcf(TIMES, ROW, method="exact")).all()
    # A row for each time, a missing value among them
    rows = np.array([ROW, [0.0, 0.0], [np.nan, 0.0]])
    got = model.mcf(TIMES, rows)
    assert got[0] == exact[0] and np.isnan(got[2])
    np.testing.assert_allclose(got[1], model.mcf(TIMES, [0.0, 0.0])[1])


def _fleet():
    """Twenty items, half of them with a covariate, watched to 40."""
    rng = np.random.default_rng(3)
    x, z, i, c = [], [], [], []
    for k in range(20):
        times = np.cumsum(9.0 * rng.weibull(1.6, 12) * np.exp(-0.3 * (k % 2)))
        times = times[times < 40.0]
        x += [*times, 40.0]
        c += [0] * times.size + [1]
        z += [float(k % 2)] * (times.size + 1)
        i += [k] * (times.size + 1)
    return KIJIMA.fit(x, z, i, c)


def test_forecast_is_calculated_for_each_units_covariates():
    model = _fleet()
    ahead = surpyval.forecast(model, horizon=[5.0, 15.0], random_state=1)
    assert not ahead.expected_simulated
    again = surpyval.forecast(model, horizon=[5.0, 15.0], random_state=2)
    np.testing.assert_array_equal(ahead.expected, again.expected)
    drawn_futures = surpyval.forecast(
        model, horizon=[5.0, 15.0], items=4000, random_state=3
    )
    error = np.sqrt(drawn_futures.variance / 4000)
    middle = 0.5 * (drawn_futures.lower + drawn_futures.upper)
    assert np.all(np.abs(middle - ahead.expected) < 1.5 + 5 * error)
    # G1 deteriorating has an infinite expected count, and an interval still
    worse = G1.from_params([10.0, 2.0], [0.5], -0.2)
    with pytest.warns(UserWarning, match="failures is infinite"):
        found = surpyval.forecast(
            worse, age=[2.0], horizon=5.0, Z=[[1.0]], uncertainty=None
        )
    assert not found.expected_simulated and np.isinf(found.expected[0])
    assert np.isfinite(found.upper[0])


def test_a_forecasts_spread_is_that_of_each_units_covariates():
    """With minimal repair a unit's failures ahead are Poisson, with its own
    ratio times the baseline's cumulative intensity, and so is their sum."""
    model = ARA.from_params([10.0, 1.8], BETA, 0.0)
    now, ahead = np.array([8.0, 5.0, 12.0]), np.array([4.0, 9.0])
    Z = np.array([ROW, [0.0, 0.0], [-1.0, 0.5]])
    found = surpyval.forecast(
        model, age=now, horizon=ahead, Z=Z, uncertainty=None
    )
    assert not found.expected_simulated and found.simulations is None
    H = ((now[:, None] + ahead) / 10) ** 1.8 - (now[:, None] / 10) ** 1.8
    mean = np.exp(Z @ BETA) @ H
    np.testing.assert_allclose(found.expected, mean, rtol=1e-6)
    np.testing.assert_allclose(found.variance, mean, rtol=1e-6)
    np.testing.assert_array_equal(found.lower, poisson.ppf(0.025, mean))
    np.testing.assert_array_equal(found.upper, poisson.ppf(0.975, mean))


@pytest.mark.parametrize(
    "model",
    [
        KIJIMA.from_params([10.0, 1.8], BETA, 0.4),
        KIJIMA.from_params([10.0, 1.8], BETA, 0.4, kijima="ii"),
        ARA.from_params([10.0, 1.8], BETA, 0.6),
        ARI.from_params([10.0, 1.8], BETA, 0.6),
        G1.from_params([10.0, 1.8], BETA, 0.3),
    ],
    ids=["i", "ii", "ara", "ari", "g1"],
)
def test_a_forecasts_spread_is_that_of_simulated_futures(model):
    units = {
        "age": np.array([8.0, 5.0, 12.0]),
        "Z": np.array([ROW, [0.0, 0.0], [-1.0, 0.5]]),
        "horizon": [6.0, 20.0],
        "uncertainty": None,
    }
    found = surpyval.forecast(model, **units)
    assert not found.expected_simulated and found.simulations is None
    drawn = surpyval.forecast(model, items=20_000, random_state=1, **units)
    assert drawn.simulations == 20_000
    # (a variance of counts near normal: 5 standard errors of it)
    np.testing.assert_allclose(
        found.variance, drawn.variance, rtol=5 * np.sqrt(2 / 20_000)
    )
    assert np.all(np.abs(found.lower - drawn.lower) <= 1)
    assert np.all(np.abs(found.upper - drawn.upper) <= 1)


def test_a_forecast_with_the_fits_uncertainty_takes_the_covariates():
    """The variance over futures at parameters drawn from the fit is the
    variance at known ones and, to first order, that of the expected number:
    ``g'Cg`` with ``g`` its slopes in the parameters, by differences here,
    each unit's ratio among them."""
    model = _fleet()
    # (many units: the fit's part grows as their number squared)
    units = {"age": [2.0, 30.0, 12.0] * 30, "Z": [[0.0], [1.0], [1.0]] * 30}
    with pytest.warns(UserWarning, match="on the edge of their range"):
        found = surpyval.forecast(
            model, horizon=15.0, items=20_000, random_state=4, **units
        )
    assert found.uncertainty == "fit"
    known = surpyval.forecast(model, horizon=15.0, uncertainty=None, **units)
    np.testing.assert_allclose(found.expected, known.expected)

    names = list(model.covariance_names)
    assert names == ["q", "alpha", "beta", "coef_0"]
    at, cov = model._estimates(), model.covariance()
    assert at[0] < 1e-6  # (q has no standard error there, and stays)

    def expected(params):
        one = model.with_params(params)
        span = np.full((90, 1), 15.0)
        return expected_ahead(one, one._states(**units), span).sum()

    slopes = []
    for j in (1, 2, 3):
        step = 1e-3 * np.eye(4)[j]
        slopes.append((expected(at + step) - expected(at - step)) / 2e-3)
    slopes, cov = np.array(slopes), cov[1:, 1:]
    of_the_fit = slopes @ cov @ slopes
    assert of_the_fit > known.variance[0]
    # (1000 draws of the parameters: 5 standard errors of a variance)
    assert found.variance[0] == pytest.approx(
        known.variance[0] + of_the_fit, rel=5 * np.sqrt(2 / 1000)
    )


def test_the_infinite_count_test_is_for_one_item():
    x = [12, 25, 41, 60, 18, 33, 47, 60]
    x += [8, 15, 21, 30, 38, 49, 60, 5, 14, 24, 31, 43, 52, 60]
    i = [1] * 4 + [2] * 4 + [3] * 7 + [4] * 7
    c = [0, 0, 0, 1] * 2 + [0, 0, 0, 0, 0, 0, 1] * 2
    z = [0] * 8 + [1] * 14
    model = G1.fit(x, z, i, c)
    tests = [
        model.infinite_count_test([v], horizon=60, random_state=1)
        for v in (0, 1)
    ]
    assert tests[0].p_growing == tests[1].p_growing
    # The likelihood-ratio test of q = 0, a regression of the gaps
    perfect = model.repair_test().perfect
    assert tests[0].p_growing == pytest.approx(perfect.p_value / 2)
    with pytest.raises(ValueError, match="only available for"):
        KIJIMA.fit(x, z, i, c).infinite_count_test([1])
    # At q = -0.2 the gaps of an item with a hazard ratio r add up to
    # r ** (-1 / shape) times those of the baseline item
    worse = G1.from_params([10.0, 2.0], [0.5], -0.2)
    assert worse.count(100.0, [1.0]).infinite == pytest.approx(
        worse.count(100.0 * np.exp(0.25), [0.0]).infinite, rel=1e-4
    )


def test_failures_that_pile_up_are_those_of_each_units_own_law():
    # G1 with gaps that shrink: a covariate that multiplies the hazard by
    # e^0.7 divides a Weibull's scale by e^0.35
    model = ProportionalIntensityG1Renewal.from_params(
        [10.0, 2.0], [0.7], -0.2
    )
    plain = GeneralizedOneRenewal.from_params(
        [10.0 * np.exp(-0.35), 2.0], -0.2
    )
    p = np.array([0.05, 0.5, 0.95])
    np.testing.assert_allclose(model.asymptote([1.0], p), plain.asymptote(p))
    assert model.asymptote([1.0]) == model.asymptote([1.0], 0.5)
    assert model.asymptote([1.0]) < model.asymptote([0.0])
    ask = {"age": [0.0], "horizon": [20.0, 35.0], "uncertainty": None}
    with pytest.warns(UserWarning, match="expected number of failures is inf"):
        got = surpyval.forecast(model, Z=[[1.0]], **ask)
        ref = surpyval.forecast(plain, **ask)
    assert np.isinf(got.expected).all()
    np.testing.assert_allclose(got.infinite, ref.infinite, atol=1e-6)
    assert 0.5 < got.infinite[1] < 0.95
    np.testing.assert_allclose(
        got.finite_expected, ref.finite_expected, rtol=1e-6
    )
    np.testing.assert_array_equal(got.upper, ref.upper)
    np.testing.assert_array_equal(got.lower, ref.lower)
