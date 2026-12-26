"""The bounds on the quantiles and the mean of the life that a degradation
model gives, and on a destructive model's parameters, against answers
worked out here (#1602)."""

import pickle

import numpy as np
import pytest
from scipy.optimize import brentq
from scipy.special import gammaincc, gammaln, log_ndtr
from scipy.stats import chi2, norm

from surpyval import Logistic, LogNormal, Normal, Weibull
from surpyval._bootstrap import Resampling
from surpyval.degradation import (
    DestructiveDegradation,
    GammaProcess,
    WienerProcess,
)
from surpyval.degradation._destructive_bounds import quantiles
from surpyval.tests._ratio_reference import furthest

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")

LEVELS = (0.2, 0.05)


def _paths(process, seed=1, units=5, readings=8):
    rng = np.random.default_rng([1602, seed])
    t = np.tile(np.arange(readings + 1) * 10.0, units)
    i = np.repeat(np.arange(units), readings + 1)
    shape = (units, readings)
    steps = (
        rng.normal(5.0, np.sqrt(10.0), shape)
        if process == "wiener"
        else rng.gamma(4.0, 1.0, shape)
    )
    zero = np.zeros((units, 1))
    y = np.cumsum(np.hstack([zero, steps]), axis=1).ravel()
    return t, y, i, steps.ravel()


# -- the processes, in closed form ------------------------------------------


def _wiener_neg_ll(steps, dt=10.0):
    def value(theta):
        mu, sigma = theta
        z = (steps - mu * dt) / (sigma * np.sqrt(dt))
        return np.sum(z**2 / 2 + np.log(sigma * np.sqrt(2 * np.pi * dt)))

    return value


def _wiener_ff(t, theta, distance):
    mu, sigma = theta
    root = sigma * np.sqrt(t)
    second = 2 * mu * distance / sigma**2
    return np.exp(log_ndtr((mu * t - distance) / root)) + np.exp(
        second + log_ndtr(-(mu * t + distance) / root)
    )


def _gamma_neg_ll(steps, dt=10.0):
    def value(theta):
        a, b = theta[0] * dt, theta[1]
        return -np.sum(
            (a - 1) * np.log(steps) - steps / b - gammaln(a) - a * np.log(b)
        )

    return value


def _gamma_ff(t, theta, distance):
    return gammaincc(theta[0] * t, distance / theta[1])


def _inverse(ff, theta, distance, p):
    lo, hi = 1e-6, 1.0
    while ff(hi, theta, distance) < p:
        hi *= 2
        if hi > 1e12:
            return np.inf
    return brentq(lambda t: ff(t, theta, distance) - p, lo, hi, rtol=1e-12)


@pytest.fixture(scope="module", params=["wiener", "gamma"])
def process(request):
    t, y, i, steps = _paths(request.param)
    if request.param == "wiener":
        model = WienerProcess.fit(t, y, i, threshold=100)
        return model, _wiener_neg_ll(steps), _wiener_ff, 100.0
    model = GammaProcess.fit(t, y, i, threshold=60)
    return model, _gamma_neg_ll(steps), _gamma_ff, 60.0


def _native(model):
    """The process's parameters as the likelihoods above take them."""
    a, b = model._estimates()
    rate = model.covariance_names[1] == "beta"
    trial = _gamma_ff(model.qf(0.5), (a, b), model.threshold)
    # (a gamma process's scale, or its rate)
    return np.array([a, b if not rate or abs(trial - 0.5) < 1e-6 else 1 / b])


def test_process_lr_bounds_are_the_region_s_extremes(process):
    model, neg_ll, ff, distance = process
    at = _native(model)
    ranges = [(None, None) if ff is _wiener_ff else (0, None), (0, None)]
    for p in (0.1, 0.5):

        def quantile(theta, p=p):
            return _inverse(ff, theta, distance, p)

        assert quantile(at) == pytest.approx(float(model.qf(p)), rel=1e-6)
        for alpha in LEVELS:
            crit = chi2.ppf(1 - alpha, 1)
            got = model.quantile_cb(p, alpha_ci=alpha, method="lr")
            for end, side in zip(got, (-1, 1)):
                want = furthest(neg_ll, at, ranges, quantile, crit, side)
                assert end == pytest.approx(want, rel=3e-4)


def test_wiener_mean_is_bounded_by_the_drift_s_own_interval():
    # The mean is distance / mu, and the profile of mu is a normal sample's:
    # n log(1 + (m - mu)^2 / s^2) = crit
    t, y, i, steps = _paths("wiener")
    model = WienerProcess.fit(t, y, i, threshold=100)
    m, s, n = steps.mean() / 10, steps.std() / 10, steps.size
    for alpha in LEVELS:
        half = s * np.sqrt(np.expm1(chi2.ppf(1 - alpha, 1) / n))
        want = [100 / (m + half), 100 / (m - half)]
        assert model.mean_cb(alpha_ci=alpha, method="lr") == pytest.approx(
            want, rel=1e-6
        )
        se = s / np.sqrt(n)
        want = 100 / m * np.exp(norm.ppf([alpha / 2, 1 - alpha / 2]) * se / m)
        assert model.mean_cb(alpha_ci=alpha) == pytest.approx(want, rel=1e-5)


def test_a_drift_that_may_be_0_leaves_the_life_open_above():
    t, y, i, steps = _paths("wiener", seed=3, units=1, readings=4)
    y = y - 0.47 * t
    steps = steps - 4.7
    model = WienerProcess.fit(t, y, i, threshold=30)
    m, s = steps.mean() / 10, steps.std() / 10
    half = s * np.sqrt(np.expm1(chi2.ppf(0.95, 1) / 4))
    assert 0 < m < half
    got = model.mean_cb(method="lr")
    assert got[0] == pytest.approx(30 / (m + half), rel=1e-6)
    assert got[1] == np.inf
    lower, upper = model.quantile_cb(0.5, method="lr")
    assert 0 < lower < model.qf(0.5) and upper == np.inf
    # (the chance of ever crossing is over a tenth at every drift allowed)
    neg_ll = _wiener_neg_ll(steps)
    want = furthest(
        neg_ll,
        model._estimates(),
        [(None, None), (0, None)],
        lambda v: 1 / _inverse(_wiener_ff, v, 30.0, 0.5),
        chi2.ppf(0.95, 1),
        1,
    )
    assert lower == pytest.approx(1 / want, rel=1e-3)


def test_process_wald_bounds_are_the_delta_method(process):
    model, _, ff, distance = process
    at = np.asarray(model._estimates())

    def log_life(theta, function):
        return np.log(function(model._with_estimates(theta)))

    for function, bound in (
        (lambda m: float(m.qf(0.1)), lambda **k: model.quantile_cb(0.1, **k)),
        (lambda m: float(m.mean()), model.mean_cb),
    ):
        slope = []
        for j in range(2):
            step = np.zeros(2)
            step[j] = 1e-4 * at[j]
            up, down = (log_life(at + w * step, function) for w in (1, -1))
            slope.append((up - down) / (2 * step[j]))
        se = np.sqrt(np.array(slope) @ model.covariance() @ np.array(slope))
        want = function(model) * np.exp(norm.ppf([0.05, 0.95]) * se)
        assert bound(alpha_ci=0.1) == pytest.approx(want, rel=1e-5)
        assert float(bound(alpha_ci=0.05, bound="lower")) == pytest.approx(
            want[0], rel=1e-5
        )


def test_process_bootstrap_bounds_are_the_refits_percentiles(process):
    model, _, ff, distance = process
    kind, fitter = (
        ("wiener", WienerProcess)
        if ff is _wiener_ff
        else ("gamma", GammaProcess)
    )
    t, y, i, _ = _paths(kind)
    rng = np.random.default_rng(4)
    draws = Resampling(np.ones(i.size), lambda r: r, units=i)
    lives = []
    for _ in range(39):
        drawn = draws.draw(rng).drawn
        rows = np.concatenate([np.flatnonzero(i == k) for k in drawn])
        labels = np.repeat(np.arange(drawn.size), np.sum(i == 0))
        fit = fitter.fit(t[rows], y[rows], labels, threshold=distance)
        lives.append([float(fit.qf(0.1)), fit.mean()])
    want = np.sort(lives, axis=0)[[1, 37]].T
    kwargs = {"alpha_ci": 0.1, "method": "bootstrap"}
    kwargs |= {"n_boot": 39, "random_state": 4}
    assert model.quantile_cb(0.1, **kwargs) == pytest.approx(want[0], rel=1e-6)
    assert model.mean_cb(**kwargs) == pytest.approx(want[1], rel=1e-6)


def test_process_bounds_under_stress_scale_with_it():
    t, y, i, _ = _paths("wiener", seed=2, units=6)
    Z = np.where(i % 2 == 0, 0.0, 1.0)
    y = y * np.where(Z == 1, 1.8, 1.0)
    model = WienerProcess.fit(t, y, i, threshold=100, Z=Z)
    for method in ("wald", "lr"):
        q = [model.quantile_cb(0.1, z, method=method) for z in (0.0, 1.0)]
        for z, ends in zip((0.0, 1.0), q):
            assert ends[0] < float(model.qf(0.1, z)) < ends[1]
        assert q[1][1] < q[0][1]
    restored = type(model).from_dict(model.to_dict())
    np.testing.assert_allclose(
        restored.quantile_cb(0.1, 0.0), model.quantile_cb(0.1, 0.0)
    )
    with pytest.raises(ValueError, match="method='wald'"):
        restored.quantile_cb(0.1, 0.0, method="lr")


# -- destructive tests -------------------------------------------------------


def _strengths(seed=1):
    rng = np.random.default_rng([1602, seed])
    x = np.repeat([10.0, 20.0, 30.0, 40.0], 6)
    return x, np.exp(4.0 - 0.02 * x + rng.normal(0, 0.1, 24))


@pytest.fixture(scope="module")
def strength():
    x, y = _strengths()
    return DestructiveDegradation.fit(x, y, threshold=20)


def _line_neg_ll(x, y):
    """The likelihood of log-normal strengths about a line in age."""

    def value(theta):
        b0, b1, sigma = theta
        z = (np.log(y) - b0 - b1 * x) / sigma
        return np.sum(z**2 / 2 + np.log(sigma * y * np.sqrt(2 * np.pi)))

    return value


def test_destructive_lr_bounds_are_the_region_s_extremes(strength):
    x, y = _strengths()
    neg_ll, at = _line_neg_ll(x, y), strength.params
    assert neg_ll(at) == pytest.approx(strength._neg_ll, abs=1e-6)
    ranges = [(None, None), (None, None), (0, None)]

    def quantile(theta):
        b0, b1, sigma = theta
        return (np.log(20) - sigma * norm.ppf(0.1) - b0) / b1

    def mean(theta):  # (the life is normal, far above 0)
        return (np.log(20) - theta[0]) / theta[1]

    ask = {
        "quantile": (lambda **k: strength.quantile_cb(0.1, **k), quantile),
        "mean": (strength.mean_cb, mean),
        "beta0": (lambda **k: strength.param_cb("beta0", **k), lambda v: v[0]),
        "beta1": (lambda **k: strength.param_cb("beta1", **k), lambda v: v[1]),
        "sigma": (lambda **k: strength.param_cb("sigma", **k), lambda v: v[2]),
    }
    for name, (bound, function) in ask.items():
        got = bound(alpha_ci=0.1, method="lr")
        for end, side in zip(got, (-1, 1)):
            want = furthest(
                neg_ll, at, ranges, function, chi2.ppf(0.9, 1), side
            )
            assert end == pytest.approx(want, rel=3e-4), name


def test_destructive_quantile_bounds_invert_the_curve_s(strength):
    # The times at which the likelihood-ratio bounds of ff hold p
    ends = strength.quantile_cb(0.2, method="lr")
    upper = strength.cb(ends[0], on="ff", method="lr")[1]
    lower = strength.cb(ends[1], on="ff", method="lr")[0]
    assert [upper, lower] == pytest.approx([0.2, 0.2], rel=1e-4)


@pytest.mark.parametrize("dist", [Normal, LogNormal, Logistic])
@pytest.mark.parametrize("transform", ["linear", "log", "sqrt", "reciprocal"])
def test_the_searches_quantiles_are_the_model_s(dist, transform):
    x, y = _strengths(2)
    rising = transform == "reciprocal"
    for direction, response in (
        ("increasing" if rising else "decreasing", y),
        ("decreasing" if rising else "increasing", 80 - y),
    ):
        if rising:
            response = 100 - response
        model = DestructiveDegradation.fit(
            x,
            response,
            threshold=45.0,
            distribution=dist,
            transform=transform,
            direction=(
                "decreasing"
                if np.polyfit(x, response, 1)[0] < 0
                else "increasing"
            ),
        )
        p = np.array([0.01, 0.3, 0.9])
        np.testing.assert_allclose(quantiles(model, p), model.qf(p), rtol=1e-8)


def test_a_slope_that_may_be_0_leaves_the_life_open_above():
    rng = np.random.default_rng([1602, 5])
    x = np.repeat([10.0, 20.0, 30.0, 40.0], 6)
    y = 30 - 0.05 * x + rng.normal(0, 3, 24)
    model = DestructiveDegradation.fit(
        x, y, threshold=22, distribution=Normal, direction="decreasing"
    )
    assert model.param_cb("beta1", method="lr")[1] > 0
    lower, upper = model.quantile_cb(0.5, method="lr")
    assert upper == np.inf
    at = model.cb(lower, on="ff", method="lr")[1]
    assert at == pytest.approx(0.5, rel=1e-4)
    assert model.mean_cb(method="lr")[1] == np.inf


def test_destructive_wald_and_resampled_bounds(strength):
    x, y = _strengths()
    # (the least-squares line, whose errors are known)
    A = np.column_stack([np.ones(24), x])
    se = strength.sigma * np.sqrt(np.diag(np.linalg.inv(A.T @ A)))
    z = norm.ppf([0.05, 0.95])
    for k, name in enumerate(("beta0", "beta1")):
        assert strength.param_cb(name, 0.1, method="wald") == pytest.approx(
            strength.beta[k] + z * se[k], rel=1e-4
        )
    assert strength.param_cb("sigma", 0.1, method="wald") == pytest.approx(
        strength.sigma * np.exp(z / np.sqrt(48)), rel=1e-4
    )
    rng = np.random.default_rng(3)
    draws = Resampling(np.ones(24), lambda r: r)
    fits = []
    for _ in range(39):
        k = draws.draw(rng).drawn
        fit = DestructiveDegradation.fit(x[k], y[k], threshold=20)
        fits.append([float(fit.qf(0.1)), fit.mean(), fit.beta[1]])
    want = np.sort(fits, axis=0)[[1, 37]].T
    kwargs = {"alpha_ci": 0.1, "n_boot": 39, "random_state": 3}
    assert strength.quantile_cb(0.1, **kwargs) == pytest.approx(want[0])
    assert strength.mean_cb(**kwargs) == pytest.approx(want[1])
    slope = strength.param_cb("beta1", method="bootstrap", **kwargs)
    assert slope == pytest.approx(want[2])
    bca = strength.quantile_cb(0.1, method="bca", **kwargs)
    assert bca[0] < strength.qf(0.1) < bca[1]


@pytest.mark.parametrize("method", ["bootstrap", "bca"])
def test_no_resampled_bound_on_a_spread(strength, method):
    # (they hold sigma 69% of the time at 90% with 20 specimens)
    with pytest.raises(ValueError, match="method='wald' or method='lr'"):
        strength.param_cb("sigma", method=method)
    x, y = _strengths()
    other = DestructiveDegradation.fit(
        x, y, threshold=20, distribution=Weibull
    )
    for how in (method, "wald", "lr"):
        with pytest.raises(ValueError, match=r"the bounds on the life \(cb"):
            other.param_cb("sigma", method=how)
    with pytest.raises(ValueError, match="Use method='bootstrap'"):
        other.param_cb("beta0", method="wald")


def test_destructive_refusals(strength):
    with pytest.raises(ValueError, match="'beta0', 'beta1' or 'sigma'"):
        strength.param_cb("mu")
    built = pickle.loads(pickle.dumps(strength))
    np.testing.assert_allclose(
        built.mean_cb(method="lr"), strength.mean_cb(method="lr")
    )
    built.data = None
    for method in ("wald", "lr", "bootstrap"):
        with pytest.raises(ValueError, match="fit data"):
            built.quantile_cb(0.1, method=method)
    with pytest.warns(UserWarning, match=r"\(0, 1\)"):
        assert np.isnan(strength.quantile_cb(10, method="wald")).all()
