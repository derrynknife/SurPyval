"""``forecast(..., uncertainty="fit")`` for a Poisson process: intervals
that carry the fitted parameters' uncertainty as well as the count's.

The references are worked out here: an HPP's exact prediction interval
(given the failures seen and to come in all, those to come are
binomial), the mixture's distribution by scipy's adaptive quadrature,
and refits of the model to data simulated from the fit with Poisson
draws at each refit."""

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.stats import binom, norm, poisson

import surpyval as surv
from surpyval.forecasting import _mixed_poisson_summary
from surpyval.recurrent import HPP, CrowAMSAA, GoelOkumoto

CROW_X = [40, 110, 210, 340, 500, 690, 920, 1180, 1480, 1800, 2000]
CROW_C = [0] * 10 + [1]


def _hpp_seen(N, T):
    """An HPP fitted to ``N`` failures spread over a test ended at ``T``
    (a time fixed in advance)."""
    x = np.append(T * (np.arange(1, N + 1) - 0.5) / N, T)
    return HPP.fit(x, c=np.append(np.zeros(N), 1))


def _exact(N, T, tau, alpha):
    """The exact prediction interval of the count in an exposure ``tau``
    after ``N`` in ``T``: the counts ``y`` that neither one-sided
    conditional test rejects at ``alpha / 2``, ``y`` given ``N + y``
    being Binomial(``N + y``, ``tau / (T + tau)``) whatever the rate
    (Nelson 1970)."""
    p = tau / (T + tau)
    ys = np.arange(0, int(60 * (N + 5) * max(1.0, tau / T)) + 200)
    ok = (binom.cdf(ys, N + ys, p) > alpha / 2) & (
        binom.sf(ys - 1, N + ys, p) > alpha / 2
    )
    return int(ys[ok].min()), int(ys[ok].max())


@pytest.mark.parametrize("N", [3, 10, 50])
@pytest.mark.parametrize("ratio", [0.25, 1.0, 4.0])
def test_an_hpp_s_interval_is_near_the_exact_one(N, ratio):
    """The ends found at these nine designs (the mixture's against the
    exact): equal, or the mixture's lower end above the exact one by 1
    or 2, or its upper end below it by 1. The exact interval is
    conservative (it covers at least 90%); the mixture's covers about
    as often (see the module of the calibration study)."""
    T, alpha = 100.0, 0.1
    tau = ratio * T
    model = _hpp_seen(N, T)
    got = surv.forecast(
        model, age=[T], horizon=tau, alpha_ci=alpha, uncertainty="fit"
    )
    lo, hi = _exact(N, T, tau, alpha)
    assert 0 <= got.lower[0] - lo <= 2, (got.lower[0], lo)
    assert 0 <= hi - got.upper[0] <= 1, (got.upper[0], hi)
    # wider than the interval of the model as known
    known = surv.forecast(model, age=[T], horizon=tau, alpha_ci=alpha)
    assert got.lower[0] <= known.lower[0] and got.upper[0] >= known.upper[0]


def _mixture_cdf(j, log_mu, se):
    """P(N <= j) of the Poisson count whose mean has a normal log, by
    scipy's adaptive quadrature, with a breakpoint where the Poisson's
    distribution function falls (log mu = log(j + 1))."""
    edge = (np.log(j + 1.0) - log_mu) / se
    points = [p for p in (edge - 1, edge, edge + 1) if -12 < p < 12]
    value, _ = quad(
        lambda z: poisson.cdf(j, np.exp(log_mu + se * z)) * norm.pdf(z),
        -12,
        12,
        points=points,
        limit=400,
        epsabs=1e-14,
        epsrel=1e-12,
    )
    return value


@pytest.mark.parametrize(
    "log_mu, se",
    [
        (np.log(2.0), 0.05),
        (np.log(40.0), 0.3),
        (np.log(500.0), 0.6),
        (np.log(5000.0), 0.02),
        (np.log(5000.0), 0.4),
    ],
)
def test_the_mixture_is_the_integral_over_the_mean(log_mu, se):
    """The grid's distribution function at its interval's ends, and its
    pmf, against scipy's adaptive quadrature of the mixture."""
    level = (0.05, 0.95)
    variance, lower, upper, pmf = _mixed_poisson_summary(
        log_mu, se, level, pmf=True
    )
    for end, q in ((lower, level[0]), (upper, level[1])):
        j = int(end)
        # the least count whose distribution function reaches the level
        assert _mixture_cdf(j, log_mu, se) >= q - 1e-9
        assert j == 0 or _mixture_cdf(j - 1, log_mu, se) < q + 1e-9
    cdf = np.cumsum(pmf)
    for j in (int(lower), int(upper), int(np.exp(log_mu))):
        assert cdf[j] == pytest.approx(_mixture_cdf(j, log_mu, se), abs=1e-9)
    assert pmf.sum() == pytest.approx(1.0, abs=1e-11)
    # the lognormal mean's moments: E[mu] + Var[mu]
    mean = np.exp(log_mu + se**2 / 2)
    assert variance == pytest.approx(
        mean + mean**2 * np.expm1(se**2), rel=1e-9
    )


@pytest.fixture(scope="module")
def fleet():
    truth = CrowAMSAA.from_params([8.0, 1.4])
    d = truth.time_terminated_simulation_data(
        100.0, items=3, random_state=20261225
    )
    return CrowAMSAA.fit(d.x, d.i, d.c)


def test_the_ranges_are_those_of_refits_and_poisson_draws(fleet):
    """Brute force: 1500 refits of the model to data simulated from the
    fit (the parametric bootstrap, seeded), each period's count drawn
    Poisson at the refit's expected count (independent given the
    parameters) and the cumulative counts their running sums. The
    forecast's 90% intervals, each period's and each horizon's, hold
    about 90% of those draws: within 3 standard errors of the draws'
    proportion (0.023), and each end within 2 failures of the draws' own
    quantile."""
    h = np.array([20.0, 40.0, 60.0, 80.0])
    alpha = 0.1
    got = surv.forecast(fleet, horizon=h, alpha_ci=alpha, uncertainty="fit")
    ages = np.full(3, 100.0)
    rng = np.random.default_rng(1225)
    means = []
    for _ in range(1500):
        sim = fleet.time_terminated_simulation_data(
            100.0, items=3, random_state=rng
        )
        refit = CrowAMSAA.fit(sim.x, sim.i, sim.c)
        means.append(
            [np.sum(refit.cif(ages + t) - refit.cif(ages)) for t in h]
        )
    means = np.array(means)
    period = rng.poisson(np.diff(means, axis=1, prepend=0.0))
    cumulative = np.cumsum(period, axis=1)
    for draws, lower, upper in (
        (cumulative, got.lower, got.upper),
        (period, got.period_lower, got.period_upper),
    ):
        inside = np.mean((draws >= lower) & (draws <= upper), axis=0)
        assert np.all(np.abs(inside - 0.9) < 3 * np.sqrt(0.09 / 1500)), inside
        for k in range(h.size):
            ends = np.quantile(
                draws[:, k], [alpha / 2, 1 - alpha / 2], method="inverted_cdf"
            )
            assert (
                abs(ends[0] - lower[k]) <= 2 and abs(ends[1] - upper[k]) <= 2
            )


def test_the_expected_counts_stay_the_fitted_ones(fleet):
    h = [20.0, 40.0, 60.0]
    known = surv.forecast(fleet, horizon=h)
    fit = surv.forecast(fleet, horizon=h, uncertainty="fit")
    np.testing.assert_array_equal(fit.expected, known.expected)
    np.testing.assert_array_equal(fit.period_expected, known.period_expected)
    np.testing.assert_array_equal(fit.per_unit, known.per_unit)
    assert np.all(fit.variance > known.variance)
    assert np.all(fit.lower <= known.lower) and np.all(
        fit.upper >= known.upper
    )
    # one horizon: its period is the whole of it
    one = surv.forecast(fleet, horizon=30.0, uncertainty="fit")
    assert one.lower == one.period_lower and one.upper == one.period_upper
    # the pmf is that of the last horizon's count
    cdf = np.cumsum(fit.pmf)
    assert np.searchsorted(cdf, 0.025) == fit.lower[-1]
    assert np.searchsorted(cdf, 0.975) == fit.upper[-1]


def test_without_uncertainty_the_forecast_is_as_before(fleet):
    known = surv.forecast(fleet, horizon=[20.0, 40.0])
    same = surv.forecast(fleet, horizon=[20.0, 40.0], uncertainty=None)
    assert known.to_dict() == same.to_dict()
    assert (
        "pmf" not in known.to_dict() and "uncertainty" not in known.to_dict()
    )
    assert known.pmf is None and known.uncertainty is None
    fit = surv.forecast(fleet, horizon=[20.0, 40.0], uncertainty="fit")
    d = fit.to_dict()
    assert d["uncertainty"] == "fit" and isinstance(d["pmf"], list)
    assert "with the fit's uncertainty" in repr(fit)


def test_a_limit_and_cohorts(fleet):
    """Units past their limit add nothing; a cohort of n units at one age
    is n times one unit's expected count, with one parameter uncertainty
    shared by all."""
    a = surv.forecast(
        fleet,
        age=[100.0, 100.0],
        n=[3, 1],
        limit=[200.0, 110.0],
        horizon=[5.0, 20.0],
        uncertainty="fit",
    )
    b = surv.forecast(
        fleet, age=[100.0], n=[3], horizon=[5.0, 20.0], uncertainty="fit"
    )
    c = surv.forecast(fleet, age=[100.0], n=[1], limit=110.0, horizon=[20.0])
    assert a.expected[1] == pytest.approx(b.expected[1] + c.expected[0])
    assert a.lower[1] >= b.lower[1] and a.upper[1] >= b.upper[1]
    # no exposure ahead at all: no failure
    none = surv.forecast(
        fleet, age=[100.0], limit=100.0, horizon=5.0, uncertainty="fit"
    )
    assert none.lower[0] == none.upper[0] == 0 and list(none.pmf) == [1.0]


def test_a_finite_count_model_is_forecast_too():
    weeks = np.arange(8.0)
    x = np.column_stack([weeks, weeks + 1])
    model = GoelOkumoto.fit(x, c=[2] * 8, n=[12, 9, 8, 5, 4, 4, 2, 1])
    got = surv.forecast(
        model, age=[8.0], horizon=[2.0, 50.0], uncertainty="fit"
    )
    known = surv.forecast(model, age=[8.0], horizon=[2.0, 50.0])
    assert np.all(got.upper >= known.upper)
    # (no more than the faults the data allow are left to find)
    assert np.isfinite(got.upper).all()


def test_what_is_refused():
    model = CrowAMSAA.fit(CROW_X, c=CROW_C)
    with pytest.raises(ValueError, match="uncertainty must be None"):
        surv.forecast(model, horizon=10.0, uncertainty="parameters")
    with pytest.raises(ValueError, match="Use uncertainty=None"):
        surv.forecast(
            surv.Weibull.from_params([10.0, 2.0]),
            age=[1.0],
            horizon=1.0,
            uncertainty="fit",
        )
    # a model built from its parameters has no covariance
    with pytest.raises(ValueError):
        surv.forecast(
            CrowAMSAA.from_params([10.0, 1.2]),
            age=[5.0],
            horizon=1.0,
            uncertainty="fit",
        )
