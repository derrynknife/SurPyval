"""The bounds of an equivalence model on the mean life at a rate of usage,
against answers worked out here (#1602)."""

import warnings

import numpy as np
import pytest
from scipy.special import gamma
from scipy.stats import chi2, norm

import surpyval as sp
from surpyval.tests._ratio_reference import furthest
from surpyval.univariate.equivalence import EquivalenceFitter


def _data():
    """Lives in hours of units that start ``rate`` times an hour, each start
    worth 10 hours."""
    rng = np.random.default_rng([1602, 35])
    rate = rng.choice([0.02, 0.1, 0.5], 80)
    hours = 2000 * rng.weibull(2.0, 80) / (1 + 10 * rate)
    end = 1200.0
    return np.minimum(hours, end), rate, (hours > end).astype(int)


@pytest.fixture(scope="module")
def weibull():
    x, rate, c = _data()
    return sp.WeibullEquivalence.fit(x, rate * x, c=c)


def _mean(phi, rate=0.1):
    alpha, beta, k = phi
    return alpha * gamma(1 + 1 / beta) / (1 + k * rate)


def _neg_ll(phi):
    x, rate, c = _data()
    alpha, beta, k = phi
    z = x * (1 + k * rate) / alpha
    log_h = np.log(beta / alpha * (1 + k * rate)) + (beta - 1) * np.log(z)
    return np.sum(z**beta) - np.sum(log_h[c == 0])


def test_lr_bound_is_the_region_s_extreme(weibull):
    got = weibull.mean_cb_at_usage(0.1, alpha_ci=0.1, method="lr")
    for end, side in zip(got, (-1, 1)):
        want = furthest(
            _neg_ll,
            weibull.params,
            [(0, None)] * 3,
            lambda v: np.log(_mean(v)),
            chi2.ppf(0.9, 1),
            side,
        )
        assert end == pytest.approx(np.exp(want), rel=1e-4)


def test_wald_bound_is_the_delta_method(weibull):
    at = np.asarray(weibull.params)
    slope = []
    for j in range(3):
        step = np.zeros(3)
        step[j] = 1e-5 * at[j]
        up, down = np.log(_mean(at + step)), np.log(_mean(at - step))
        slope.append((up - down) / (2 * step[j]))
    se = np.sqrt(np.array(slope) @ weibull.covariance() @ np.array(slope))
    want = _mean(at) * np.exp(norm.ppf([0.05, 0.95]) * se)
    got = weibull.mean_cb_at_usage(0.1, alpha_ci=0.1)
    assert got == pytest.approx(want, rel=1e-4)


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize("with_covariates", [False, True])
@pytest.mark.parametrize("method", ["wald", "lr", "bootstrap"])
def test_an_exponential_life_s_mean_is_a_quantile(method, with_covariates):
    # The mean of an exponential life is its quantile at 1 - exp(-1). (With
    # 39 refits each end of a 90% interval is one of them, the second from
    # the end, and is not read between two, which depends on the scale.)
    x, rate, c = _data()
    how = {"alpha_ci": 0.1, "method": method}
    covariates = {}
    if with_covariates:
        covariates["Z"] = _covariates()
        how["Z"] = [[0.0, 0.0], [1.0, -0.5], [1.0, 2.0]]
    model = EquivalenceFitter(sp.Exponential).fit(
        x, rate * x, c=c, **covariates
    )
    if method == "bootstrap":
        how |= {"n_boot": 39, "random_state": 1}
    rates = [0.0, 0.1, 0.5]
    got = model.mean_cb_at_usage(rates, **how)
    want = model.quantile_cb_at_usage(-np.expm1(-1), rates, **how)
    assert got.shape == (3, 2)
    assert got == pytest.approx(want, rel=2e-4)


def test_a_life_with_no_upper_end_is_infinite():
    # With every start worth ever more hours the exponential life at no
    # starts grows without end, and tends to the exponential of the starts
    # alone, whose likelihood is closed. The search's end was 6e13 on one
    # processor and infinity on another.
    x, rate, c = _data()
    model = EquivalenceFitter(sp.Exponential).fit(x, rate * x, c=c)
    failed, starts = c == 0, rate * x
    alone = failed.sum() * (np.log(failed.sum() / starts.sum()) - 1)
    alone += np.log(rate[failed]).sum()
    deviance = 2 * (-model._neg_ll - alone)
    assert deviance == pytest.approx(2.2659, abs=1e-4)
    lives = (
        model.mean_cb_at_usage,
        lambda *a, **k: model.quantile_cb_at_usage(0.3, *a, **k),
    )
    reached = 2 * norm.sf(np.sqrt(deviance))
    for life in lives:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            both = life([0.0, 0.1], alpha_ci=0.1, method="lr")
            low = life([0.0, 0.1], alpha_ci=0.05, method="lr", bound="lower")
            up = life([0.0, 0.1], alpha_ci=0.05, method="lr", bound="upper")
        assert both[0, 1] == up[0] == np.inf and np.isfinite(both[1]).all()
        np.testing.assert_allclose(both, np.c_[low, up], rtol=1e-6)
        # just inside the limit's own level it has an end
        assert np.isinf(life(0.0, alpha_ci=0.99 * reached, method="lr")[1])
        assert np.isfinite(life(0.0, alpha_ci=1.2 * reached, method="lr")[1])


def test_a_failure_with_no_starts_bounds_the_life():
    # (it cannot be explained by the starts alone)
    x, rate, c = _data()
    x, starts, c = (
        np.append(x, 900.0),
        np.append(rate * x, 0.0),
        np.append(c, 0),
    )
    model = EquivalenceFitter(sp.Exponential).fit(x, starts, c=c)
    assert np.isfinite(
        model.mean_cb_at_usage(0.0, alpha_ci=0.01, method="lr")
    ).all()


def _covariates():
    rng = np.random.default_rng([1602, 36])
    return np.c_[np.arange(80) % 2, rng.normal(size=80)]


def test_with_covariates_the_mean_is_that_of_their_pace():
    # The delta method worked out here: exp(beta'z) times as fast an ageing
    x, rate, c = _data()
    Z = _covariates()
    model = sp.WeibullEquivalence.fit(x, rate * x, c=c, Z=Z)
    z, at = np.array([1.0, -0.5]), np.asarray(model.params)

    def log_mean(phi):
        return np.log(_mean(phi[:3])) - z @ phi[3:]

    steps = 1e-5 * np.diag(np.maximum(np.abs(at), 0.1))
    slope = np.array(
        [(log_mean(at + h) - log_mean(at - h)) / (2 * h.sum()) for h in steps]
    )
    se = np.sqrt(slope @ model.covariance() @ slope)
    want = np.exp(log_mean(at) + norm.ppf([0.05, 0.95]) * se)
    got = model.mean_cb_at_usage(0.1, alpha_ci=0.1, Z=z)
    assert got == pytest.approx(want, rel=1e-4)
    life = model.at_usage(0.1, Z=z)
    assert life.mean_cb(alpha_ci=0.1) == pytest.approx(got, rel=1e-12)
    assert model.mean_at_usage(0.1, Z=z) == pytest.approx(np.exp(log_mean(at)))
    with pytest.raises(ValueError, match="fitted with covariates"):
        model.mean_cb_at_usage(0.1)
    # A column that can't be estimated has no part in it
    with pytest.warns(UserWarning, match="aliased|estimated"):
        more = sp.WeibullEquivalence.fit(
            x, rate * x, c=c, Z=np.c_[Z[:, 0], 2 * Z[:, 0], Z[:, 1]]
        )
    same = more.mean_cb_at_usage(0.1, alpha_ci=0.1, Z=[1.0, 2.0, -0.5])
    assert same == pytest.approx(got, rel=1e-4)


def test_shapes_and_the_life_at_one_usage(weibull):
    lower = weibull.mean_cb_at_usage([0.1, 0.5], bound="lower")
    assert lower.shape == (2,)
    life = weibull.at_usage(0.5)
    assert life.mean_cb(bound="lower") == pytest.approx(lower[1], rel=1e-12)
    low, high = life.mean_cb(method="lr")
    assert low < life.mean() < high
    assert weibull.mean_cb_at_usage([]).shape == (0, 2)
    with pytest.raises(ValueError, match="mean_cb_at_usage"):
        weibull.mean_cb()
    with pytest.raises(ValueError, match="rate"):
        weibull.mean_cb_at_usage(-0.1)


def test_a_model_with_covariates_bounds_the_mean_of_the_units_asked_for():
    # The covariates' coefficients were read as the distribution's
    # parameters
    x, rate, c = _data()
    rng = np.random.default_rng([1602, 36])
    Z = np.column_stack([rng.normal(size=80), rng.integers(0, 2, 80)])
    x = x / np.exp(Z @ [0.4, -0.3])
    model = sp.WeibullEquivalence.fit(x, rate * x, c=c, Z=Z)
    unit = np.array([0.5, 1.0])

    def log_mean(phi):
        return np.log(_mean(phi[:3])) - unit @ phi[3:]

    def neg_ll(phi):
        alpha, beta, k = phi[:3]
        pace = (1 + k * rate) * np.exp(Z @ phi[3:])
        z = x * pace / alpha
        log_h = np.log(beta / alpha * pace) + (beta - 1) * np.log(z)
        return np.sum(z**beta) - np.sum(log_h[c == 0])

    at = np.asarray(model.params)
    slope = [
        (log_mean(at + step) - log_mean(at - step)) / (2 * step.sum())
        for step in np.diag(1e-6 * np.abs(at))
    ]
    se = np.sqrt(slope @ model.covariance() @ slope)
    want = np.exp(log_mean(at) + norm.ppf(0.95) * se * np.array([-1, 1]))
    got = model.mean_cb_at_usage(0.1, alpha_ci=0.1, Z=unit)
    np.testing.assert_allclose(got, want, rtol=1e-6)
    np.testing.assert_allclose(
        model.at_usage(0.1, Z=unit).mean_cb(alpha_ci=0.1), got, rtol=1e-12
    )
    got = model.mean_cb_at_usage(0.1, alpha_ci=0.1, method="lr", Z=unit)
    bounds = [(0, None)] * 3 + [(None, None)] * 2
    for end, side in zip(got, (-1, 1)):
        far = furthest(neg_ll, at, bounds, log_mean, chi2.ppf(0.9, 1), side)
        assert end == pytest.approx(np.exp(far), rel=1e-4)
    with pytest.raises(ValueError, match="give Z"):
        model.mean_cb_at_usage(0.1)
