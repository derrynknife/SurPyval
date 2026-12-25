"""``forecast(..., uncertainty="fit")``, the default for a repairable
fleet: intervals that carry the fitted parameters' uncertainty as well
as the count's.

The references are worked out here: an HPP's exact prediction interval
(given the failures seen and to come in all, those to come are
binomial), the mixture's distribution by scipy's adaptive quadrature,
and refits of the model to data simulated from the fit with Poisson
draws at each refit."""

import warnings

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


#: The HPP's 90% ranges after N failures in a time T, for a time ahead
#: of tau: (N, tau / T, the exact interval, the forecast's with the fit).
#: The exact ends are worked out here (``_exact``); the forecast's are
#: the reference numbers of the first run.
HPP_TABLE = [
    (3, 0.25, (0, 3), (0, 3)),
    (3, 1.0, (0, 9), (0, 9)),
    (3, 4.0, (2, 33), (3, 32)),
    (10, 0.25, (0, 6), (0, 6)),
    (10, 1.0, (4, 19), (4, 19)),
    (10, 4.0, (20, 71), (21, 70)),
    (50, 0.25, (6, 20), (7, 20)),
    (50, 1.0, (34, 68), (35, 68)),
    (50, 4.0, (151, 259), (153, 258)),
]


@pytest.mark.parametrize("N, ratio, exact, mixed", HPP_TABLE)
def test_an_hpp_s_interval_is_near_the_exact_one(N, ratio, exact, mixed):
    """The forecast's range against the exact one (given the failures
    seen and to come in all, those to come are binomial): its lower end
    0 to 2 above, its upper 0 to 1 below. The exact interval covers at
    least 90%; summed over the counts seen and to come, the forecast's
    covers 90.4% to 98.1% at these designs, and the range of the model
    taken as known 54.7% to 95.1%."""
    T, alpha = 100.0, 0.1
    tau = ratio * T
    model = _hpp_seen(N, T)
    got = surv.forecast(
        model, age=[T], horizon=tau, alpha_ci=alpha, uncertainty="fit"
    )
    assert _exact(N, T, tau, alpha) == exact
    assert (got.lower[0], got.upper[0]) == mixed
    # wider than the interval of the model as known
    known = surv.forecast(
        model, age=[T], horizon=tau, alpha_ci=alpha, uncertainty=None
    )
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
    known = surv.forecast(fleet, horizon=h, uncertainty=None)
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


def test_the_default_carries_the_fit_and_none_is_as_before(fleet):
    known = surv.forecast(fleet, horizon=[20.0, 40.0], uncertainty=None)
    same = surv.forecast(fleet, horizon=[20.0, 40.0], uncertainty="none")
    assert known.to_dict() == same.to_dict()
    assert (
        "pmf" not in known.to_dict() and "uncertainty" not in known.to_dict()
    )
    assert known.pmf is None and known.uncertainty is None
    # the Poisson interval of the fitted mean, as before the default
    mean = known.expected
    np.testing.assert_array_equal(known.variance, mean)
    np.testing.assert_array_equal(known.upper, poisson.ppf(0.975, mean))
    fit = surv.forecast(fleet, horizon=[20.0, 40.0], uncertainty="fit")
    d = fit.to_dict()
    assert d["uncertainty"] == "fit" and isinstance(d["pmf"], list)
    assert "with the fit's uncertainty" in repr(fit)
    default = surv.forecast(fleet, horizon=[20.0, 40.0])
    assert default.to_dict() == d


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
    known = surv.forecast(
        model, age=[8.0], horizon=[2.0, 50.0], uncertainty=None
    )
    assert np.all(got.upper >= known.upper)
    # (no more than the faults the data allow are left to find)
    assert np.isfinite(got.upper).all()


def test_what_is_refused():
    model = CrowAMSAA.fit(CROW_X, c=CROW_C)
    with pytest.raises(ValueError, match="uncertainty must be 'fit'"):
        surv.forecast(model, horizon=10.0, uncertainty="parameters")
    weibull = surv.Weibull.from_params([10.0, 2.0])
    with pytest.raises(ValueError, match="Use uncertainty=None"):
        surv.forecast(weibull, age=[1.0], horizon=1.0, uncertainty="fit")
    # ... whose forecast takes the model as known by default, silently
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got = surv.forecast(weibull, age=[1.0], horizon=1.0)
    assert got.uncertainty is None


@pytest.mark.parametrize("asked", [{}, {"uncertainty": "fit"}])
def test_a_model_with_no_covariance_gives_the_known_range_saying_so(asked):
    """A model built from its parameters has no covariance: the range is
    that of the model taken as known, with one warning that says so and
    what to use, whether "fit" is the default or given by name."""
    nhpp = CrowAMSAA.from_params([10.0, 1.2])
    ask = dict(age=[5.0], horizon=[1.0, 3.0])
    with pytest.warns(UserWarning) as record:
        got = surv.forecast(nhpp, **ask, **asked)
    assert len(record) == 1
    message = str(record[0].message)
    assert "takes the parameters as known" in message
    assert "no covariance" in message and "uncertainty=None" in message
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        known = surv.forecast(nhpp, **ask, uncertainty=None)
    assert got.to_dict() == known.to_dict() and got.uncertainty is None


# -- covariates and causes ---------------------------------------------------

#: Two systems, the second with a covariate of 1, and the types of their
#: events (the two-cause example of ``CauseSpecificNHPP.forecast``)
TWO_X = [3, 9, 20, 35, 56, 60, 4, 11, 25, 44, 70]
TWO_I = [1] * 6 + [2] * 5
TWO_C = [0] * 5 + [1] + [0] * 4 + [1]
TWO_Z = np.array([0] * 6 + [1] * 5).reshape(-1, 1)
TWO_E = ["a", "b", "a", "b", "a", None, "b", "a", "b", "a", None]


def test_a_proportional_intensity_range_carries_the_coefficients():
    """An HPP with a covariate: the fleet's expected count is
    :math:`h \\lambda \\sum_k e^{\\beta z_k}`, whose log has the
    gradient :math:`(1 / \\lambda, \\sum_k z_k e^{\\beta z_k} / \\sum_k
    e^{\\beta z_k})` in the rate and the coefficient: the range is the
    mixture's at the delta method's standard error, worked out here."""
    from surpyval.recurrent import ProportionalIntensityHPP

    model = ProportionalIntensityHPP.fit(TWO_X, TWO_Z, i=TWO_I, c=TWO_C)
    cov = model.covariance()
    rate, beta = float(model.params[0]), float(model.coeffs[0])
    for z, ask in (
        (np.array([0.0, 1.0]), {}),
        (np.array([1.0, 1.0, 1.0]), {"age": [60.0, 70.0, 10.0], "Z": [[1]]}),
    ):
        h = np.array([10.0, 40.0])
        got = surv.forecast(model, horizon=h, alpha_ci=0.1, **ask)
        weight = np.exp(beta * z)
        grad = np.array([1 / rate, np.sum(z * weight) / np.sum(weight)])
        se = float(np.sqrt(grad @ cov @ grad))
        for j in range(h.size):
            log_mu = np.log(h[j] * rate * np.sum(weight))
            assert got.expected[j] == pytest.approx(np.exp(log_mu))
            variance, lower, upper, _ = _mixed_poisson_summary(
                log_mu, se, (0.05, 0.95)
            )
            assert (got.lower[j], got.upper[j]) == (lower, upper)
            assert got.variance[j] == pytest.approx(variance, rel=1e-9)
        assert got.uncertainty == "fit"


def test_a_cause_specific_range_adds_the_causes_variances():
    """Causes fitted apart: each cause's expected count (Crow-AMSAA,
    :math:`(t / \\alpha)^\\beta`) has its own delta-method standard
    error on the log scale, by central differences here, and the
    fleet's, of every type, :math:`s^2 = \\sum_c \\mu_c^2 s_c^2 /
    \\mu^2`."""
    from surpyval.recurrent import CauseSpecificNHPP

    x = list(TWO_X[:-1]) + [60]
    model = CauseSpecificNHPP.fit(x, i=TWO_I, c=TWO_C, e=TWO_E)
    h, ends = 20.0, np.array([60.0, 60.0])

    def mean(params):
        a, b = params
        return np.sum(((ends + h) / a) ** b - (ends / a) ** b)

    mu, spread = 0.0, 0.0
    for cause in model.event_types:
        fit = model.models[cause]
        at = np.asarray(fit.params, dtype=float)
        assert mean(at) == pytest.approx(
            float(np.sum(fit.cif(ends + h) - fit.cif(ends)))
        )
        step = 1e-6 * np.abs(at)
        grad = np.array(
            [
                (np.log(mean(at + d)) - np.log(mean(at - d))) / (2 * d[k])
                for k, d in enumerate(np.diag(step))
            ]
        )
        s_c = float(np.sqrt(grad @ fit.covariance() @ grad))
        mu += mean(at)
        spread += (mean(at) * s_c) ** 2
    se = np.sqrt(spread) / mu
    got = model.forecast(horizon=h)
    assert got.expected[0] == pytest.approx(mu)
    variance, lower, upper, _ = _mixed_poisson_summary(
        np.log(mu), se, (0.025, 0.975)
    )
    assert (got.lower[0], got.upper[0]) == (lower, upper)
    assert got.variance[0] == pytest.approx(variance, rel=1e-6)
    assert got.to_dict() == surv.forecast(model, horizon=h).to_dict()
    # one cause alone is that cause's own process
    one = model.forecast(horizon=h, event="a")
    own = surv.forecast(model.models["a"], horizon=h)
    assert one.to_dict() == own.to_dict()


# -- a shared gamma frailty ------------------------------------------------


def _frailty_data(rng, alpha, beta, theta, ends):
    """Systems with gamma frailties of variance ``theta`` under the power
    law, each watched to its end: from the definition."""
    x, i, c = [], [], []
    u = rng.gamma(1 / theta, theta, ends.size)
    for k, end in enumerate(ends):
        top = (end / alpha) ** beta
        n = rng.poisson(u[k] * top)
        times = alpha * np.sort(rng.uniform(0, top, n)) ** (1 / beta)
        x += [*times, end]
        i += [k] * (n + 1)
        c += [0] * n + [1]
    return np.array(x), np.array(i), np.array(c)


@pytest.fixture(scope="module")
def frail():
    rng = np.random.default_rng(1093)
    ends = rng.uniform(60, 120, 40)
    x, i, c = _frailty_data(rng, 20.0, 1.3, 0.5, ends)
    return CrowAMSAA.fit(x, i, c, frailty="gamma"), ends


def test_one_cluster_s_count_is_its_negative_binomial():
    """A cluster with n events over an exposure a, whose frailty is gamma
    of variance theta: its count over an exposure m ahead is negative
    binomial, with r = 1/theta + n and p = (a + 1/theta) / (a + 1/theta
    + m); at se 0 the mixture is that alone (scipy's nbinom)."""
    from scipy.stats import nbinom

    from surpyval.forecasting import _mixed_negative_binomial_summary

    n, a, m, theta = 4.0, 3.0, 2.5, 0.7
    r, p = n + 1 / theta, (a + 1 / theta) / (a + 1 / theta + m)
    variance, lower, upper, pmf = _mixed_negative_binomial_summary(
        np.array([m]),
        np.array([n]),
        np.array([a]),
        theta,
        0.0,
        (0.05, 0.95),
        True,
    )
    k = np.arange(pmf.size)
    np.testing.assert_allclose(pmf, nbinom.pmf(k, r, p), atol=1e-13)
    assert (lower, upper) == (nbinom.ppf(0.05, r, p), nbinom.ppf(0.95, r, p))
    assert variance == pytest.approx(nbinom.var(r, p), rel=1e-9)


def test_a_frailty_forecast_at_known_parameters_is_today_s(frail):
    """With se 0 the mixture is the sum of the clusters' negative
    binomials, as the forecast without the fit's uncertainty has it."""
    from surpyval.forecasting import _mixed_negative_binomial_summary

    model, ends = frail
    known = model.forecast([10.0, 30.0], alpha_ci=0.1, uncertainty=None)
    ages = np.asarray([ends[int(g)] for g in model.cluster_ids])
    for j, h in enumerate((10.0, 30.0)):
        m = model.cif(ages + h, frailty=1.0) - model.cif(ages, frailty=1.0)
        _, lower, upper, _ = _mixed_negative_binomial_summary(
            m,
            np.asarray(model.cluster_events, float),
            np.asarray(model.cluster_exposure, float),
            model.theta,
            0.0,
            (0.05, 0.95),
        )
        assert (lower, upper) == (known.lower[j], known.upper[j])


def test_a_frailty_forecast_s_range_is_that_of_refits(frail):
    """Brute force: 400 refits to data simulated from the fit (each
    system its own new frailty, as fitted), then each fitted system's
    frailty drawn from its posterior given its history under the refit,
    and its count ahead Poisson. The 90% range of the fleet's count over
    the next 30 holds about 90% of those draws (within 3 standard errors
    of the proportion, 0.045), and its ends are within 3 failures of the
    draws' quantiles; the range at known parameters holds fewer."""
    model, ends = frail
    got = model.forecast(30.0, alpha_ci=0.1, uncertainty="fit")
    known = model.forecast(30.0, alpha_ci=0.1, uncertainty=None)
    rng = np.random.default_rng(25)
    n_g = np.asarray(model.cluster_events, float)
    ages = np.asarray([ends[int(g)] for g in model.cluster_ids])
    alpha, beta, theta = model.params
    draws = []
    for _ in range(400):
        x, i, c = _frailty_data(rng, alpha, beta, theta, ends)
        refit = CrowAMSAA.fit(x, i, c, frailty="gamma")
        a2, b2, t2 = refit.params
        a_g = model._lik.exposure(refit.params)
        m_g = ((ages + 30.0) / a2) ** b2 - (ages / a2) ** b2
        t2 = max(t2, 1e-9)
        u = rng.gamma(n_g + 1 / t2, 1 / (a_g + 1 / t2))
        draws.append(rng.poisson(u * m_g).sum())
    draws = np.array(draws)
    inside = np.mean((draws >= got.lower[0]) & (draws <= got.upper[0]))
    assert abs(inside - 0.9) < 3 * np.sqrt(0.09 / 400), inside
    ends_bf = np.quantile(draws, [0.05, 0.95], method="inverted_cdf")
    assert abs(ends_bf[0] - got.lower[0]) <= 3
    assert abs(ends_bf[1] - got.upper[0]) <= 3
    held = np.mean((draws >= known.lower[0]) & (draws <= known.upper[0]))
    assert held < inside


def test_a_frailty_forecast_keeps_its_expected_counts(frail):
    model, _ = frail
    known = model.forecast([10.0, 20.0], alpha_ci=0.1, uncertainty=None)
    fit = model.forecast([10.0, 20.0], alpha_ci=0.1, uncertainty="fit")
    # the default
    assert model.forecast([10.0, 20.0], alpha_ci=0.1).to_dict() == (
        fit.to_dict()
    )
    np.testing.assert_array_equal(fit.expected, known.expected)
    np.testing.assert_array_equal(fit.per_unit, known.per_unit)
    assert np.all(fit.lower <= known.lower) and np.all(
        fit.upper >= known.upper
    )
    assert fit.pmf.sum() == pytest.approx(1.0, abs=1e-11)
    assert "uncertainty" not in known.to_dict()
    # a new unit's frailty is the frailty distribution itself
    new = model.forecast(50.0, age=[0.0], uncertainty="fit")
    assert (
        new.upper[0]
        >= model.forecast(50.0, age=[0.0], uncertainty=None).upper[0]
    )


def test_other_frailties_give_the_known_range_saying_so(frail):
    model, ends = frail
    rng = np.random.default_rng(3)
    x, i, c = _frailty_data(rng, 20.0, 1.3, 0.5, ends[:20])
    lognormal = CrowAMSAA.fit(x, i, c, frailty="lognormal")
    known = lognormal.forecast(10.0, uncertainty=None)
    for asked in ({}, {"uncertainty": "fit"}):
        with pytest.warns(UserWarning, match="refit with frailty='gamma'"):
            got = lognormal.forecast(10.0, **asked)
        assert got.to_dict() == known.to_dict()
    from surpyval.recurrent.shared_frailty import SharedFrailtyModel

    restored = SharedFrailtyModel.from_dict(model.to_dict())
    known = restored.forecast(10.0, age=[1.0], uncertainty=None)
    with pytest.warns(UserWarning, match="restored without its data"):
        got = restored.forecast(10.0, age=[1.0])
    assert got.to_dict() == known.to_dict()


def test_theta_at_its_edge_gives_the_poisson_process_s_range():
    """Data with no frailty: theta is estimated at 0, where the delta
    method does not hold for it. The range is then that of the fit
    without frailty, with a warning naming it."""
    rng = np.random.default_rng(1093000)
    ends = rng.uniform(60, 120, 30)
    x, i, c = _frailty_data(rng, 20.0, 1.3, 1e-9, ends)
    with pytest.warns(UserWarning):
        model = CrowAMSAA.fit(x, i, c, frailty="gamma")
    assert model.theta == 0
    with pytest.warns(UserWarning, match="estimated at 0, its edge"):
        got = model.forecast([10.0, 30.0], alpha_ci=0.1, uncertainty="fit")
    plain = surv.forecast(
        CrowAMSAA.fit(x, i, c),
        horizon=[10.0, 30.0],
        alpha_ci=0.1,
        uncertainty="fit",
    )
    np.testing.assert_array_equal(got.lower, plain.lower)
    np.testing.assert_array_equal(got.upper, plain.upper)
    np.testing.assert_array_equal(got.period_upper, plain.period_upper)


def test_theta_with_no_standard_error_is_taken_as_known(frail, monkeypatch):
    model, _ = frail
    cov = model.covariance()
    gone = cov.copy()
    gone[2, :] = gone[:, 2] = np.nan
    known_theta = cov.copy()
    known_theta[2, :] = known_theta[:, 2] = 0.0
    monkeypatch.setattr(model, "covariance", lambda: known_theta)
    expected = model.forecast(30.0, alpha_ci=0.1, uncertainty="fit")
    monkeypatch.setattr(model, "covariance", lambda: gone)
    with pytest.warns(UserWarning, match="takes theta as known"):
        got = model.forecast(30.0, alpha_ci=0.1, uncertainty="fit")
    assert (got.lower, got.upper) == (expected.lower, expected.upper)
    # with a baseline parameter with none, the range is the known one
    gone[0, :] = gone[:, 0] = np.nan
    with pytest.warns(UserWarning) as record:
        got = model.forecast(30.0, alpha_ci=0.1)
    said = " ".join(str(w.message) for w in record)
    assert "takes theta as known" in said
    assert "gives no standard error" in said
    known = model.forecast(30.0, alpha_ci=0.1, uncertainty=None)
    assert got.to_dict() == known.to_dict()


def test_a_cluster_seen_with_no_event_has_its_posterior(frail):
    """A fitted cluster with no event was watched, and nothing happened:
    its frailty is gamma with shape 1/theta and rate 1/theta + a, below
    the frailty distribution's mean of 1, so it expects fewer failures
    ahead than a new unit at the same age, and its range is narrower."""
    model, ends = frail
    events = np.asarray(model.cluster_events)
    g = int(np.flatnonzero(events == 0)[0])
    label = model.cluster_ids[g]
    age = [ends[int(label)]]
    seen = model.forecast(30.0, age=age, cluster=[label], uncertainty="fit")
    new = model.forecast(30.0, age=age, uncertainty="fit")
    a = model.cluster_exposure[g]
    theta = model.theta
    assert seen.expected[0] == pytest.approx(
        new.expected[0] * (1 / theta) / (a + 1 / theta)
    )
    assert seen.upper[0] <= new.upper[0]


def test_a_frailty_mixture_too_large_gives_the_known_range(frail, monkeypatch):
    import surpyval.forecasting as forecasting

    model, _ = frail
    monkeypatch.setattr(forecasting, "_MIXTURE_WORK", 1.0)
    with pytest.warns(UserWarning, match="Forecast a shorter horizon"):
        got = model.forecast(30.0)
    known = model.forecast(30.0, uncertainty=None)
    assert got.to_dict() == known.to_dict()


# -- renewal models ----------------------------------------------------------


def _renewal_fit(name):
    from surpyval.recurrent import (
        ARA,
        GeneralizedOneRenewal,
        GeneralizedRenewal,
    )

    fitter, kw = {
        "GRP": (GeneralizedRenewal, {"kijima": "i"}),
        "ARA": (ARA, {"m": 1}),
        "G1": (GeneralizedOneRenewal, {}),
    }[name]
    truth = fitter.from_params([10.0, 2.0], 0.4, **kw)
    d = truth.time_terminated_simulation_data(60.0, items=5, random_state=3)
    return fitter.fit(d.x, d.i, d.c, **kw)


#: The seeded ranges at known parameters (items=2000, random_state=7, 90%,
#: horizons 10 and 20), from the code before uncertainty="fit": unchanged
#: by it, with uncertainty=None.
RENEWAL_TODAY = {
    "GRP": ([24.0, 60.0], [43.0, 88.0]),
    "ARA": ([39.0, 92.0], [61.0, 126.0]),
    "G1": ([0.0, 2.0], [4.0, 5.0]),
}


@pytest.mark.parametrize("name", sorted(RENEWAL_TODAY))
def test_a_renewal_forecast_without_uncertainty_is_today_s(name):
    model = _renewal_fit(name)
    got = surv.forecast(
        model,
        horizon=[10.0, 20.0],
        alpha_ci=0.1,
        random_state=7,
        items=2000,
        uncertainty=None,
    )
    assert (got.lower.tolist(), got.upper.tolist()) == RENEWAL_TODAY[name]
    assert got.uncertainty is None and "pmf" not in got.to_dict()


def test_a_renewal_forecast_with_the_fit_is_seeded_and_wider():
    model = _renewal_fit("GRP")
    kw = dict(horizon=[10.0, 20.0], alpha_ci=0.1, items=600)
    a = surv.forecast(model, random_state=7, uncertainty="fit", **kw)
    b = surv.forecast(model, random_state=7, uncertainty="fit", **kw)
    assert a.to_dict() == b.to_dict()
    # the default
    assert surv.forecast(model, random_state=7, **kw).to_dict() == a.to_dict()
    known = surv.forecast(model, random_state=7, uncertainty=None, **kw)
    np.testing.assert_array_equal(a.expected, known.expected)
    assert np.all(a.lower <= known.lower) and np.all(a.upper >= known.upper)
    assert a.uncertainty == "fit" and a.simulations == 600
    # (600 draws by default here: the default 1000 or items if fewer)
    each = surv.forecast(
        model, random_state=7, uncertainty="fit", draws=60, **kw
    )
    assert np.all(each.upper >= known.upper)


def test_the_draws_are_normal_on_the_scale_the_ranges_allow():
    """ARA: rho in [0, 1] drawn on the logit scale, alpha and beta on the
    log; the draws' covariance there is the delta method's, J cov J with
    J the derivative of the scale, worked out here."""
    from surpyval.forecasting import _renewal_parameter_draws

    model = _renewal_fit("ARA")
    theta = model._estimates()
    cov = model.covariance()
    draws = _renewal_parameter_draws(model, 40000, np.random.default_rng(2))
    assert np.all((draws[:, 0] > 0) & (draws[:, 0] < 1))
    assert np.all(draws[:, 1:] > 0)
    rho, alpha, beta = draws.T
    eta = np.column_stack(
        [np.log(rho / (1 - rho)), np.log(alpha), np.log(beta)]
    )
    J = np.diag([1 / (theta[0] * (1 - theta[0])), 1 / theta[1], 1 / theta[2]])
    target = J @ cov @ J
    centre = [np.log(theta[0] / (1 - theta[0])), *np.log(theta[1:])]
    se = np.sqrt(np.diag(target))
    # (means within 4 Monte Carlo standard errors; covariances within 5%)
    assert np.all(np.abs(eta.mean(axis=0) - centre) < 4 * se / 200)
    np.testing.assert_allclose(np.cov(eta.T), target, rtol=0.05, atol=1e-4)


def test_a_restoration_parameter_on_its_edge_stays_there(monkeypatch):
    model = _renewal_fit("GRP")
    cov = model.covariance()
    cov[0, :] = cov[:, 0] = np.nan
    monkeypatch.setattr(model, "covariance", lambda: cov)
    from surpyval.forecasting import _renewal_parameter_draws

    with pytest.warns(UserWarning, match="no standard error"):
        draws = _renewal_parameter_draws(model, 50, np.random.default_rng(1))
    assert np.all(draws[:, 0] == model._estimates()[0])
    assert np.unique(draws[:, 1]).size == 50


def test_futures_that_run_away_count_as_infinite(monkeypatch):
    """A drawn q of -0.99 for a G1 process shrinks each gap a hundredfold:
    its failures pile up towards a finite time within the horizon. Those
    futures count as infinite, in a warning with their number, and the
    upper end is inf where their share passes the tail."""
    import surpyval.forecasting as forecasting

    model = _renewal_fit("G1")
    theta = model._estimates()

    def drawn(model, draws, rng):
        out = np.tile(theta, (draws, 1))
        out[: draws // 2, 0] = -0.99
        return out

    monkeypatch.setattr(forecasting, "_renewal_parameter_draws", drawn)
    with pytest.warns(UserWarning, match="piled up within the horizon"):
        got = surv.forecast(
            model,
            horizon=[200.0],
            alpha_ci=0.1,
            items=200,
            random_state=3,
            uncertainty="fit",
            draws=20,
        )
    assert np.isinf(got.upper[0])


def test_a_period_after_futures_ran_away_is_infinite_in_them(monkeypatch):
    """A future that ran away before a period has infinitely many failures
    in it too: its ends are numbers or inf, never nan."""
    import surpyval.forecasting as forecasting

    model = _renewal_fit("G1")
    theta = model._estimates()

    def drawn(model, draws, rng):
        out = np.tile(theta, (draws, 1))
        out[: draws // 2, 0] = -0.99
        return out

    monkeypatch.setattr(forecasting, "_renewal_parameter_draws", drawn)
    with pytest.warns(UserWarning, match="piled up within the horizon"):
        got = surv.forecast(
            model,
            horizon=[100.0, 200.0],
            alpha_ci=0.1,
            items=200,
            random_state=3,
            draws=20,
        )
    for end in ("lower", "upper", "period_lower", "period_upper"):
        assert not np.isnan(getattr(got, end)).any(), end
    assert np.isinf(got.upper).all() and np.isinf(got.period_upper[1])
    assert np.isfinite(got.period_lower[0])


def test_draws_is_for_a_renewal_model_s_fit_only():
    model = _renewal_fit("GRP")
    with pytest.raises(ValueError, match="draws must be a whole number"):
        surv.forecast(
            model, horizon=10.0, items=100, uncertainty="fit", draws=500
        )
    with pytest.raises(ValueError, match="none are drawn"):
        surv.forecast(
            model, horizon=10.0, items=100, uncertainty=None, draws=10
        )
    crow = CrowAMSAA.fit(CROW_X, c=CROW_C)
    with pytest.raises(ValueError, match="leave draws out"):
        surv.forecast(crow, horizon=10.0, uncertainty="fit", draws=10)


def test_a_renewal_range_is_that_of_refits():
    """Brute force: 200 refits to data simulated from the fit (five
    systems to 60, seeded), each refit's own states of the fitted
    systems' histories and one future each. The forecast's 90% range of
    the fleet's failures over the next 10 holds about 90% of those
    futures (within 3 standard errors of the proportion, 0.064), more
    than the range at known parameters does."""
    from surpyval.recurrent import GeneralizedRenewal
    from surpyval.utils.rng import as_generator

    model = _renewal_fit("GRP")
    got = surv.forecast(
        model,
        horizon=10.0,
        alpha_ci=0.1,
        items=2000,
        random_state=11,
        uncertainty="fit",
    )
    known = surv.forecast(
        model,
        horizon=10.0,
        alpha_ci=0.1,
        items=2000,
        random_state=11,
        uncertainty=None,
    )
    states = model._states()
    rng = as_generator(12)
    futures = []
    for _ in range(200):
        sim = model.time_terminated_simulation_data(
            60.0, items=5, random_state=rng
        )
        refit = GeneralizedRenewal.fit(sim.x, sim.i, sim.c, kijima="i")
        own = refit._state_of(states.units, states.failures, states.now)
        _, _, ahead = refit._simulate_from_states(own, 10.0, 1, rng)
        futures.append(ahead.size)
    futures = np.array(futures)
    inside = np.mean((futures >= got.lower[0]) & (futures <= got.upper[0]))
    held = np.mean((futures >= known.lower[0]) & (futures <= known.upper[0]))
    assert abs(inside - 0.9) < 3 * np.sqrt(0.09 / 200), inside
    assert held < inside


def test_a_renewal_range_agrees_with_a_calculated_quadrature():
    """The fleet's count with the fit's uncertainty by a 27-point
    Gauss-Hermite rule (3 a parameter on the scale of the draws, turned
    by the Cholesky factor of the mapped covariance), each point's
    distribution calculated (chances_ahead) and the units convolved
    there, then averaged: the simulated forecast's variance within 5% of
    it (the draws' sampling error is about 3%, the rule's own about
    0.1%), and its 90% range the same."""
    import itertools

    from surpyval.recurrent.renewal._ahead_counts import chances_ahead

    model = _renewal_fit("GRP")
    ages = np.array([5.0, 20.0])
    theta, cov = model._estimates(), model.covariance()
    # (q, alpha and beta: each bounded below by 0, so the log of each)
    J = np.diag(1.0 / theta)
    L = np.linalg.cholesky(J @ cov @ J)
    nodes = np.array([-np.sqrt(3.0), 0.0, np.sqrt(3.0)])
    weights = np.array([1 / 6, 2 / 3, 1 / 6])
    mix = np.zeros(1)
    for idx in itertools.product(range(3), repeat=3):
        drawn = model.with_params(theta * np.exp(L @ nodes[list(idx)]))
        totals, _ = chances_ahead(
            drawn, drawn._states(ages), np.full((2, 1), 10.0)
        )
        fleet = np.convolve(totals[0][0], totals[1][0])
        if fleet.size > mix.size:
            mix = np.r_[mix, np.zeros(fleet.size - mix.size)]
        mix[: fleet.size] += np.prod(weights[list(idx)]) * fleet
    n = np.arange(mix.size)
    variance = mix @ (n - mix @ n) ** 2
    cdf = np.cumsum(mix) / mix.sum()
    got = surv.forecast(
        model,
        age=ages,
        horizon=10.0,
        alpha_ci=0.1,
        items=10000,
        random_state=4,
        uncertainty="fit",
    )
    assert got.variance[0] == pytest.approx(variance, rel=0.05)
    assert (got.lower[0], got.upper[0]) == (
        np.searchsorted(cdf, 0.05),
        np.searchsorted(cdf, 0.95),
    )
