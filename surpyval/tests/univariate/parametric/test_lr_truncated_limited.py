"""Likelihood-ratio bounds of a limited-failure model on left-truncated data.

The likelihood is divided by the survival at the entry, 1 - p + p S(tl). Out
where S(tl) is tiny (a LogNormal's mu far down, its sigma large) the best share
of immune units is as small, and the profile levels off. The searches held the
share of those able to fail 1e-9 below 1, which is not small against S(tl)
there: the deviance rose, and an end was read from it, with no warning, where
there is none.
"""

import warnings

import numpy as np
import pytest
from scipy.optimize import minimize
from scipy.stats import gamma, norm

import surpyval as surv
from surpyval._likelihood_ratio.search import critical_value
from surpyval.tests._helpers import no_warnings, quietly

# The failures; the rest of the units were still running at the end

LOGNORMAL = (
    "10.267 8.2563 5.1701 7.146 5.7401 3.7329 4.5476 6.6955 6.2791 3.054 "
    "3.2113 8.833 9.2984 13.1299 18.7945 3.1972 9.1643 17.5194 5.2861 "
    "3.8645 5.3956 12.3083 9.8957 9.4239 8.5444 5.3952 14.1862 10.6457 "
    "15.3194 10.4263"
)
WEIBULL = (
    "4.3364 7.7226 8.4872 11.8183 13.7786 21.3299 12.1513 7.7078 11.9094 "
    "4.3612 13.0373 3.9163 11.576 10.8527 14.4591 12.3338 5.9501 19.4187 "
    "10.5189 21.0563 8.3663 19.4801 4.1643 14.2061 20.4789"
)
LOGNORMAL_IMMUNE = (
    "5.7735 4.7437 11.8317 6.5647 10.2166 4.3079 4.7631 4.928 3.917 "
    "6.3148 7.1243 8.6384 5.4705 10.5789 4.2474 6.2824 5.5885 8.1943 "
    "4.8077 12.3281 5.0987 6.0379 4.5237 7.6091 6.6911 9.8398 4.1803 "
    "7.6206 4.8921 4.1773 3.9962 5.0662"
)


def _data(failures, entry, end, running):
    x = np.r_[np.array(failures.split(), dtype=float), np.full(running, end)]
    return x, (x == end).astype(int), entry


def _log_parts(family, x, core):
    """The log density and log survival, exact however small they are."""
    if family == "LogNormal":
        z = (np.log(x) - core[0]) / core[1]
        return norm.logpdf(z) - np.log(core[1] * x), norm.logsf(z)
    if family == "Gamma":
        lives = gamma(core[0], scale=1.0 / core[1])
        return lives.logpdf(x), lives.logsf(x)
    if family == "LogLogistic":
        log_odds = core[1] * (np.log(x) - np.log(core[0]))
        log_sf = -np.logaddexp(0, log_odds)
        return np.log(core[1] / x) + log_odds + 2 * log_sf, log_sf
    # (a Weibull's alpha in its log: a double does not hold it out there)
    log_h = core[1] * (np.log(x) - core[0])
    return np.log(core[1] / x) + log_h - np.exp(log_h), -np.exp(log_h)


def _held_deviance(family, data, model, spread):
    """The least deviance with the second parameter at ``spread``, the immune
    share moved in the log of its odds, which no size of it is lost in."""
    x, c, entry = data

    def neg_ll(v):
        logged = family in ("LogNormal", "Weibull")
        core = (v[0] if logged else np.exp(v[0]), spread)
        log_p, log_immune = -np.logaddexp(0, v[1]), -np.logaddexp(0, -v[1])
        log_f, log_s = _log_parts(family, x, core)
        at_entry = np.logaddexp(
            log_immune, log_p + _log_parts(family, entry, core)[1]
        )
        alive = np.logaddexp(log_immune, log_p + log_s)
        return -np.sum(np.where(c == 0, log_p + log_f, alive) - at_entry)

    best = np.inf
    for z in (0.0, 4.0, 12.0):
        # (the entry z spreads into the tail)
        if family == "LogNormal":
            place = np.log(entry) - z * spread
        elif family in ("Gamma", "LogLogistic"):
            place = -z
        else:
            place = np.log(entry) - np.log(max(z, 0.1)) / spread
        for odds in (-1.0, -20.0, -100.0):
            found = minimize(
                neg_ll,
                [place, odds],
                method="Nelder-Mead",
                options={"xatol": 1e-9, "fatol": 1e-11, "maxiter": 1500},
            )
            best = min(best, found.fun)
    return 2.0 * (best - model.neg_ll())


@pytest.mark.parametrize(
    "family, data, spreads, alpha_ci, wanted",
    [
        (
            "LogNormal",
            _data(LOGNORMAL, 2.98, 19.3029, 34),
            (20.0, 200.0),
            0.2,
            {"mu": (0, -np.inf), "sigma": (1, np.inf)},
        ),
        (
            "LogNormal",
            _data(LOGNORMAL_IMMUNE, 3.76, 13.8796, 26),
            (8.0, 200.0),
            0.2,
            {"mu": (0, -np.inf), "sigma": (1, np.inf)},
        ),
        (
            "Weibull",
            _data(WEIBULL, 3.89, 25.191, 40),
            (0.05, 0.005),
            0.05,
            {"alpha": (0, 0.0), "beta": (0, 0.0)},
        ),
    ],
    ids=["lognormal", "lognormal-immune", "weibull"],
)
def test_no_end_where_the_profile_levels_off(
    family, data, spreads, alpha_ci, wanted
):
    x, c, entry = data
    dist = getattr(surv, family)
    model = quietly(dist.fit, x, c=c, tl=entry, lfp=True)
    crit = critical_value(alpha_ci, "two-sided")
    # (the first of them past the end that was read)
    for spread in spreads:
        assert _held_deviance(family, data, model, spread) < crit - 0.1
    for name, (side, edge) in wanted.items():
        # ("no end short of the edge", or "no end that could be shown short of
        # the edge" where a crossing at 1e-307 was not kept)
        open_side = "has no .* end .*short of the edge"
        with pytest.warns(RuntimeWarning, match=open_side):
            ends = model.param_cb(name, alpha_ci=alpha_ci, method="lr")
        assert ends[side] == edge
        assert np.isfinite(ends[1 - side])


def test_an_end_before_the_profile_levels_off():
    data = x, c, entry = _data(WEIBULL, 3.89, 25.191, 40)
    model = quietly(surv.Weibull.fit, x, c=c, tl=entry, lfp=True)
    beta = no_warnings(model.param_cb, "beta", alpha_ci=0.2, method="lr")[0]
    np.testing.assert_allclose(
        _held_deviance("Weibull", data, model, beta),
        critical_value(0.2, "two-sided"),
        atol=1e-4,
    )


def _gamma_lives(rng, size):
    k = rng.uniform(0.7, 5)
    return rng.gamma(k, 10 / k, size)


def _log_logistic_lives(rng, size):
    return 10 * (1 / rng.uniform(size=size) - 1) ** (1 / rng.uniform(1.3, 5))


@pytest.mark.parametrize(
    "family, lives, seed, alpha_ci",
    [
        ("Gamma", _gamma_lives, 37007, 0.05),
        ("LogLogistic", _log_logistic_lives, 37023, 0.05),
        ("LogLogistic", _log_logistic_lives, 37023, 0.01),
    ],
)
def test_an_end_out_where_the_survival_at_the_entry_is_lost(
    family, lives, seed, alpha_ci
):
    # The best alpha goes to 0 on the way to the end of beta, and the
    # survival at the entry with it: the end is there all the same, and is
    # not to be given up
    rng = np.random.default_rng(seed)
    n, share = int(rng.integers(30, 150)), rng.uniform(0.3, 0.95)
    x = lives(rng, n)
    end = np.quantile(lives(rng, 4000), rng.uniform(0.75, 0.995))
    x = np.where(rng.uniform(size=n) < share, x, 1e9)
    c = (x > end).astype(int)
    x = np.round(np.minimum(x, end), 4)
    entry = np.quantile(lives(rng, 4000), rng.uniform(0.05, 0.3))
    entry = round(float(entry), 2)
    data = x, c, entry = x[x > entry], c[x > entry], entry
    model = quietly(getattr(surv, family).fit, x, c=c, tl=entry, lfp=True)
    beta = no_warnings(model.param_cb, "beta", alpha_ci=alpha_ci, method="lr")[
        0
    ]
    np.testing.assert_allclose(
        _held_deviance(family, data, model, beta),
        critical_value(alpha_ci, "two-sided"),
        atol=2e-3,
    )


def test_a_band_over_that_region_warns():
    # Along the ridge the survival goes to 0 at every time: the cumulative
    # hazard has no upper end, and one of 20 was given in silence
    x, c, entry = _data(LOGNORMAL, 2.98, 19.3029, 34)
    model = quietly(surv.LogNormal.fit, x, c=c, tl=entry, lfp=True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        upper = model.cb([19.0], on="Hf", method="lr", bound="upper")
    assert any("not confirmed" in str(w.message) for w in caught)
    assert float(np.ravel(upper)[0]) > 30.0


def _drawn(seed, draw):
    """Units of a population some of which never fail, seen from one entry
    time to one end."""
    rng = np.random.default_rng(seed)
    n, share = int(rng.integers(20, 160)), rng.uniform(0.25, 1)
    population, x = draw(rng, 4000), draw(rng, n)
    end = np.quantile(population, rng.uniform(0.5, 0.98))
    x = np.where(rng.uniform(size=n) < share, x, 1e9)
    c = (x > end).astype(int)
    x = np.round(np.minimum(x, end), 4)
    entry = round(float(np.quantile(population, rng.uniform(0.1, 0.5))), 2)
    return x[x > entry], c[x > entry], entry


@pytest.mark.parametrize("seed", [39000, 39016])
def test_a_weibull_whose_share_is_estimated_next_to_1(seed):
    # The way out to beta = 0 was read from an alpha held at the smallest
    # double, and gave nan. On the second the first step is out there
    data = x, c, entry = _drawn(
        seed, lambda rng, n: 10 * rng.weibull(rng.uniform(0.7, 3.5), n)
    )
    model = quietly(surv.Weibull.fit, x, c=c, tl=entry, lfp=True)
    assert _held_deviance("Weibull", data, model, 0.003) < 1.0
    # (the second wording where the fit stops short of the maximum, as the
    # one of the second seed does on a processor without AVX-512)
    open_side = "has no .* end .*short of the|no value out to the edge is"
    with pytest.warns(RuntimeWarning, match=open_side):
        ends = model.param_cb("beta", alpha_ci=0.2, method="lr")
    assert ends[0] == 0.0 and np.isfinite(ends[1])


def test_an_end_that_a_long_step_goes_past():
    # The walk's step from beta = 0.25 goes past the end and into where a
    # double cannot follow the profile, which left the side open
    data = x, c, entry = _drawn(39007, _log_logistic_lives)
    model = quietly(surv.LogLogistic.fit, x, c=c, tl=entry, lfp=True)
    beta = no_warnings(model.param_cb, "beta", alpha_ci=0.01, method="lr")[0]
    np.testing.assert_allclose(
        _held_deviance("LogLogistic", data, model, beta),
        critical_value(0.01, "two-sided"),
        atol=2e-3,
    )


def test_a_fit_that_is_out_there_itself_keeps_its_ends():
    # mu = -382: the sides towards the ordinary models end all the same.
    # With the best immune share worked out, the points about the fit were
    # above it, and all four sides were open
    data = x, c, entry = _drawn(
        39041, lambda rng, n: np.exp(rng.normal(2, rng.uniform(0.3, 1.2), n))
    )
    model = quietly(surv.LogNormal.fit, x, c=c, tl=entry, lfp=True)
    assert model.params[0] < -100
    mu = quietly(model.param_cb, "mu", method="lr")
    sigma = quietly(model.param_cb, "sigma", method="lr")
    assert mu[0] == -np.inf and sigma[1] == np.inf
    assert 2.0 < mu[1] < 3.0
    np.testing.assert_allclose(
        _held_deviance("LogNormal", data, model, sigma[0]),
        critical_value(0.05, "two-sided"),
        atol=1e-4,
    )


def _pareto_tailed(seed):
    """Lives from 5 on with a Pareto tail, some of which never end: the best
    LogNormal of them lies far down in ``mu``."""
    rng = np.random.default_rng(seed)
    n = int(rng.integers(25, 120))
    x = 5.0 * (1 - rng.uniform(size=n)) ** (-1 / rng.uniform(0.6, 3))
    share, x = rng.uniform(0.4, 1), np.round(x, 4)
    x = np.where(rng.uniform(size=n) < share, x, 1e9)
    end = min(round(float(np.quantile(x, rng.uniform(0.3, 0.9))), 3), 60.0)
    c = (x > end).astype(int)
    x = np.minimum(x, end)
    return x[x > 5.0], c[x > 5.0], 5.0


def test_a_fit_part_of_the_way_out_has_no_end_beyond():
    # mu = -11.6, where the survival at the entry is 6e-8 already. Ends of
    # 3.6 to 5.0 were given on sigma
    data = x, c, entry = _pareto_tailed(41003)
    model = quietly(surv.LogNormal.fit, x, c=c, tl=entry, lfp=True)
    assert -20 < model.params[0] < -5
    assert _held_deviance("LogNormal", data, model, 8.0) < 0.1
    for name, side, edge in (("mu", 0, -np.inf), ("sigma", 1, np.inf)):
        with pytest.warns(RuntimeWarning, match="has no .* end .*short of"):
            ends = model.param_cb(name, alpha_ci=0.2, method="lr")
        assert ends[side] == edge and np.isfinite(ends[1 - side])


def _held_mu_deviance(data, model, mu):
    """``_held_deviance`` with a LogNormal's ``mu`` held instead."""
    x, c, entry = data

    def neg_ll(v):
        core = (mu, np.exp(v[0]))
        log_p, log_immune = -np.logaddexp(0, v[1]), -np.logaddexp(0, -v[1])
        log_f, log_s = _log_parts("LogNormal", x, core)
        at_entry = np.logaddexp(
            log_immune, log_p + _log_parts("LogNormal", entry, core)[1]
        )
        alive = np.logaddexp(log_immune, log_p + log_s)
        return -np.sum(np.where(c == 0, log_p + log_f, alive) - at_entry)

    best = min(
        minimize(
            neg_ll,
            [start, odds],
            method="Nelder-Mead",
            options={"xatol": 1e-9, "fatol": 1e-11, "maxiter": 1500},
        ).fun
        for start in (-1.0, 0.0, 1.0)
        for odds in (1.0, -3.0, -12.0)
    )
    return 2.0 * (best - model.neg_ll())


@pytest.mark.parametrize("seed", [41027, 41035])
def test_the_way_back_from_a_fit_far_out(seed):
    # From mu = -20 or so to the ordinary models the best share of immune
    # units grows by powers of ten. Searches from the fit's own share gave a
    # deviance of 31 to 53 for 0.03 on the way, and the side was open
    data = x, c, entry = _pareto_tailed(seed)
    model = quietly(surv.LogNormal.fit, x, c=c, tl=entry, lfp=True)
    # (where on the level ridge the fit stops depends on the processor)
    assert _log_parts("LogNormal", entry, model.params)[1] < np.log(1e-6)
    lower, upper = quietly(model.param_cb, "mu", alpha_ci=0.2, method="lr")
    assert lower == -np.inf and np.isfinite(upper)
    # (the package's own likelihood at such a fit is off by up to 0.004)
    np.testing.assert_allclose(
        _held_mu_deviance(data, model, upper),
        critical_value(0.2, "two-sided"),
        atol=6e-3,
    )


def test_the_way_back_of_a_scale_by_zero():
    # The fit has alpha = 3e-16, and the best alpha at beta = 1.48 is 1e15
    # times that. The upper end was 0.934, where the deviance is 1.71
    data = x, c, entry = _pareto_tailed(41047)
    model = quietly(surv.LogLogistic.fit, x, c=c, tl=entry, lfp=True)
    assert model.params[0] < 1e-12
    upper = quietly(model.param_cb, "beta", alpha_ci=0.01, method="lr")[1]
    np.testing.assert_allclose(
        _held_deviance("LogLogistic", data, model, upper),
        critical_value(0.01, "two-sided"),
        atol=6e-3,
    )


# (times past 5 of fits far out, those of the longest censored)
SLOPE = """7.618 80 7.4116 5.2629 5.2629 23.6313 23.6313 23.6313 80 80 60.3392
80 80 80 8.3083 8.3083 24.1086 80 80 80 80 9.6326 9.6326 80 80 11.8907 11.8907
11.8907 80 80 6.8154 21.091 21.091 21.091 80 49.1241 49.1241 8.598 8.598 80 80
80 80 80 18.6007 18.6007 28.5466 5.3283 5.3283 15.3909 80 80 80 80 80 24.9501
52.8732 52.8732 52.8732 80 80 80 80 80 80 80 80 80 48.7796 48.7796 48.7796 80
6.0726 6.0726 6.0726 80 80 80 80 29.2363 29.2363 29.2363 80 80 80 80 80 80 80
6.0317 6.0317"""
OPEN = """6.2586 80 42.4143 38.06 80 11.0495 80 5.8404 80 16.6407 80 29.4016 80
6.5428 71.8054 80 80 80 80 80 80 12.8294 80 80 80 8.4874 80 80 7.4842 80 80 80
80 80 21.3694 80 5.1785 80 15.1219 80 28.5916 80 31.5817 5.7128 80 80 7.9451"""
RISE = """13.0097 12.0378 52.4876 5.679 80 9.0815 80 5.8807 80 80 6.1545 80
5.2473 80 5.4941 80 80 80 80 80 80 80 80 5.1808 80 80 10.5599 7.9191 80 6.3124
5.2277 80 9.3279 80 8.5419 80 6.1057 11.1273 80 80 7.821 80 6.585 80 80
17.9919 80 80 80 80 7.0302 80 13.3362 80 8.5499 7.7984 5.2214 8.7826 5.0404 80
80 80 7.1548 5.7166 80 5.4667 80 8.9577 33.6544 80 5.3721 7.4235 10.8831
15.8093 5.1154 80 6.4154 6.6066 80 11.1835 80 28.0338 5.7843 5.4444 80"""


@pytest.mark.parametrize(
    "lives, alpha_ci", [(SLOPE, 0.2), (OPEN, 0.2), (RISE, 0.05)]
)
def test_the_way_back_of_a_location(lives, alpha_ci):
    # With sigma held the searches stayed by the fit's own mu, -96 and -76,
    # where the profile is nearly level: the lower end was 4.77, where the
    # deviance is 0.06, and open on the second. The way out keeps to the
    # fit's: with a start of its own the third had an upper end of 5.85
    x = np.array(lives.split(), dtype=float)
    data = x, c, entry = x, (x == x.max()).astype(int), 5.0
    model = quietly(surv.LogNormal.fit, x, c=c, tl=entry, lfp=True)
    lower, upper = quietly(
        model.param_cb, "sigma", alpha_ci=alpha_ci, method="lr"
    )
    assert lower > 0.0 and upper == np.inf
    # (from the fit, which stops elsewhere on its ridge by processor: the
    # third end is 0.838 or 0.834, and right from either)
    np.testing.assert_allclose(
        _held_deviance("LogNormal", data, model, lower),
        critical_value(alpha_ci, "two-sided"),
        atol=6e-3,
    )


def test_points_whose_digits_are_lost_are_not_as_good_as_the_fit():
    # At a large beta the survivals are e^-1e10 and less, and what was left
    # of the likelihood by rounding was taken for the fit's own: alpha's
    # upper end was open
    x, c, entry = _pareto_tailed(41120)
    model = quietly(surv.Weibull.fit, x, c=c, tl=entry, lfp=True)
    upper = quietly(model.param_cb, "alpha", alpha_ci=0.01, method="lr")[1]

    def neg_ll(v):
        core = (np.log(upper), np.exp(v[0]))
        log_p, log_immune = -np.logaddexp(0, v[1]), -np.logaddexp(0, -v[1])
        log_f, log_s = _log_parts("Weibull", x, core)
        at_entry = np.logaddexp(
            log_immune, log_p + _log_parts("Weibull", entry, core)[1]
        )
        alive = np.logaddexp(log_immune, log_p + log_s)
        return -np.sum(np.where(c == 0, log_p + log_f, alive) - at_entry)

    best = min(
        minimize(neg_ll, [start, odds], method="Nelder-Mead").fun
        for start in (-2.0, 0.0, 1.0)
        for odds in (1.0, -3.0)
    )
    np.testing.assert_allclose(
        2.0 * (best - model.neg_ll()),
        critical_value(0.01, "two-sided"),
        atol=2e-3,
    )


@pytest.mark.parametrize(
    "on_the_way, there, lost",
    [
        ((1e250, 1e240), 1e160, True),
        ((np.inf, np.inf), 1e160, False),
        ((100.0, 99.0), np.inf, False),
        ((100.0, 90.0), 80.0, True),
        ((100.0, 99.0), 99.0 - 1e-7, False),
    ],
)
def test_a_likelihood_past_the_doubles_stops_no_search(
    monkeypatch, on_the_way, there, lost
):
    # An InverseGaussian's search comes by points whose penalty is past
    # 1e154, and its square raised an OverflowError out of quantile_cb
    x, c, entry = _data(WEIBULL, 3.89, 25.191, 40)
    model = quietly(surv.Weibull.fit, x, c=c, tl=entry, lfp=True)
    searches = model._lr_extended()
    values = iter(on_the_way)
    problem = type(searches._lr_problem())
    monkeypatch.setattr(problem, "_neg_ll_at", lambda *_: next(values))
    core = np.array([1e-305, 0.5])
    assert searches._lr_off_the_doubles(core, 0.0, 0.9, 0.0, there) is lost


def test_no_walk_through_the_rounding_below_the_smallest_alpha(monkeypatch):
    # Below an alpha of 1e-300 the profile was rounding, and the walk went
    # through every crossing in it: 170,000 likelihoods for this one side
    x, c, entry = _pareto_tailed(41120)
    model = quietly(surv.Weibull.fit, x, c=c, tl=entry, lfp=True)
    calls = []
    log_likelihood = type(model.dist)._neg_ll_func

    def counted(self, *args, **kwargs):
        calls.append(1)
        return log_likelihood(self, *args, **kwargs)

    monkeypatch.setattr(type(model.dist), "_neg_ll_func", counted)
    with pytest.warns(RuntimeWarning, match="has no lower end"):
        lower = model.param_cb(
            "alpha", alpha_ci=0.1, bound="lower", method="lr"
        )
    assert lower == 0.0
    assert 0 < len(calls) < 20_000  # 4,354


def test_an_alpha_of_zero_that_is_the_end_is_not_warned_of():
    # (what a LogLogistic's likelihood gains on the way to 0 dies out)
    x, c, entry = _pareto_tailed(41111)
    model = quietly(surv.LogLogistic.fit, x, c=c, tl=entry, lfp=True)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        lower = model.param_cb(
            "alpha", alpha_ci=0.1, bound="lower", method="lr"
        )
    assert lower == 0.0
