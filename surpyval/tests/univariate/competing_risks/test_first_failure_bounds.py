"""The bounds of the parametric competing-risks models on the time to the
first failure of any cause and on the rate of a cause's incidence, against
answers worked out here (#1602)."""

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.stats import chi2, norm

import surpyval as sp
from surpyval import ParametricCompetingRisksRegression
from surpyval.tests._ratio_reference import furthest
from surpyval.univariate.competing_risks import ParametricCompetingRisks

CRIT = chi2.ppf(0.9, 1)
NINETY = norm.ppf(0.95)


def _data(n=60, seed=1):
    """Two causes, the first twice as likely in the second half's units,
    watched for 14."""
    rng = np.random.default_rng([1602, 21, seed])
    Z = (np.arange(n) % 2).astype(float)[:, None]
    a = 10 * np.sqrt(rng.exponential(size=n) * 0.5 ** Z[:, 0])
    b = rng.exponential(20.0, n)
    x, first = np.minimum(np.minimum(a, b), 14.0), np.where(a < b, "a", "b")
    c = (np.minimum(a, b) > 14).astype(int)
    return x, Z, np.where(c == 1, None, first), c


def _H(params, t):
    alpha, beta, eta, shape = params
    return (t / alpha) ** beta + (t / eta) ** shape


def _quantile(params, p=0.1):
    return brentq(lambda t: _H(params, t) + np.log1p(-p), 1e-9, 1e7)


def _mean(params):
    end = min(params[0] * 40 ** (1 / params[1]), params[2] * 1e3)
    f = quad(lambda t: np.exp(-_H(params, t)), 0, end, epsrel=1e-10, limit=300)
    return f[0]


def _rate(params, t=5.0):
    alpha, beta = params[:2]
    hazard = beta / alpha * (t / alpha) ** (beta - 1)
    return hazard * np.exp(-_H(params, t))


@pytest.fixture(scope="module")
def weibulls():
    x, _, e, c = _data()
    return ParametricCompetingRisks.fit(x, e, c=c, dist=sp.Weibull)


BOUNDS = {
    "quantile": (_quantile, lambda m, **k: m.quantile_cb(0.1, **k)),
    "mean": (_mean, lambda m, **k: m.mean_cb(**k)),
    "rate": (_rate, lambda m, **k: m.iif_cb(5.0, "a", **k)),
}


def _neg_ll(params):
    x, _, e, _ = _data()
    alpha, beta, eta, shape = params
    hazard = np.where(
        e == "a",
        beta / alpha * (x / alpha) ** (beta - 1),
        np.where(e == "b", shape / eta * (x / eta) ** (shape - 1), 1.0),
    )
    return np.sum(_H(params, x)) - np.sum(np.log(hazard))


@pytest.mark.parametrize("name", BOUNDS)
def test_lr_bound_is_the_region_s_extreme(weibulls, name):
    function, bound = BOUNDS[name]
    at = np.concatenate([weibulls.models[k].params for k in ("a", "b")])
    got = bound(weibulls, alpha_ci=0.1, method="lr")
    for end, side in zip(got, (-1, 1)):
        want = furthest(
            _neg_ll,
            at,
            [(0, None)] * 4,
            lambda v: np.log(function(v)),
            CRIT,
            side,
        )
        assert end == pytest.approx(np.exp(want), rel=1e-4)
        one = bound(
            weibulls,
            alpha_ci=0.05,
            method="lr",
            bound="lower" if side < 0 else "upper",
        )
        assert one == pytest.approx(end, rel=1e-6)


@pytest.mark.parametrize("name", BOUNDS)
def test_wald_bound_is_the_delta_method(weibulls, name):
    function, bound = BOUNDS[name]
    at = np.concatenate([weibulls.models[k].params for k in ("a", "b")])
    slope = []
    for j in range(4):
        step = np.zeros(4)
        step[j] = 1e-5 * at[j]
        up, down = np.log(function(at + step)), np.log(function(at - step))
        slope.append((up - down) / (2 * step[j]))
    cov = np.zeros((4, 4))
    cov[:2, :2] = weibulls.models["a"].covariance()
    cov[2:, 2:] = weibulls.models["b"].covariance()
    se = np.sqrt(np.array(slope) @ cov @ np.array(slope))
    want = function(at) * np.exp(np.array([-1, 1]) * NINETY * se)
    assert bound(weibulls, alpha_ci=0.1) == pytest.approx(want, rel=1e-4)


def _exposed(x, rows, log_rate):
    """The profile interval of ``rows`` exponential lives' rate: ``r``
    failures in a total time ``T``, with log-likelihood ``r log(s) - s T``."""
    r, T = rows, np.sum(x)

    def drop(s):
        return 2 * (r * np.log(r / T / s) - r + s * T) - log_rate

    hat = r / T
    return brentq(drop, hat / 1e3, hat), brentq(drop, hat, hat * 1e3)


def test_exponential_causes_have_the_bounds_of_their_total():
    # Profiled over the split between the causes, the likelihood of the
    # total rate is that of one exponential with the failures of both.
    x, _, e, c = _data()
    model = ParametricCompetingRisks.fit(x, e, c=c, dist=sp.Exponential)
    low, high = _exposed(x, np.sum(c == 0), CRIT)
    how = {"alpha_ci": 0.1, "method": "lr"}
    energy = -np.log1p(-np.array([0.1, 0.5]))
    want = energy[:, None] / np.array([high, low])
    assert model.quantile_cb([0.1, 0.5], **how) == pytest.approx(want, 1e-5)
    assert model.mean_cb(**how) == pytest.approx([1 / high, 1 / low], 1e-5)
    # and by the delta method: the log of a rate from r failures has a
    # standard error of 1 / sqrt(r)
    wide = np.exp(NINETY / np.sqrt(np.sum(c == 0)) * np.array([-1, 1]))
    mean = np.sum(x) / np.sum(c == 0)
    assert model.mean_cb(alpha_ci=0.1) == pytest.approx(mean * wide, 1e-6)


@pytest.fixture(scope="module")
def regression():
    x, Z, e, c = _data()
    return ParametricCompetingRisksRegression.fit(x, Z, e, c=c)


def test_a_regression_s_ratio_bounds_invert_its_survival_s(regression):
    # A time is below the lower bound of the p quantile where no parameter
    # that the data allow puts the chance of failing by then as high as p.
    how = {"alpha_ci": 0.1, "method": "lr"}
    got = regression.quantile_cb(0.1, [1.0], **how)
    for end, column in zip(got, (1, 0)):
        ff = regression.cb(end, [1.0], on="ff", **how)
        assert ff[column] == pytest.approx(0.1, rel=1e-4)


def test_a_regression_s_wald_bounds(regression):
    # The rate and the quantile of a covariate row, by the delta method on
    # the model rebuilt at other parameters.
    values = regression._estimates()
    cov = regression.covariance()
    for value, got in (
        (
            lambda m: m.iif(5.0, [1.0], "a"),
            regression.iif_cb(5.0, [1.0], "a", alpha_ci=0.1),
        ),
        (
            lambda m: m.mean([1.0]),
            regression.mean_cb([1.0], alpha_ci=0.1),
        ),
    ):
        slope = []
        for j in range(values.size):
            step = np.zeros(values.size)
            step[j] = 1e-4 * np.sqrt(cov[j, j])
            ends = [
                np.log(float(value(regression.with_params(values + s))))
                for s in (step, -step)
            ]
            slope.append((ends[0] - ends[1]) / (2 * step[j]))
        se = np.sqrt(np.array(slope) @ cov @ np.array(slope))
        want = float(value(regression)) * np.exp(
            np.array([-1, 1]) * NINETY * se
        )
        assert got == pytest.approx(want, rel=1e-3)


def test_rows_and_points_pair_as_the_functions_do(regression):
    rows = [[0.0], [1.0], [0.0]]
    quantiles = regression.quantile_cb([0.1, 0.5, 0.9], rows)
    assert quantiles.shape == (3, 2)
    alone = regression.quantile_cb(0.5, [1.0])
    assert quantiles[1] == pytest.approx(alone, rel=1e-9)
    means = regression.mean_cb(rows, bound="lower")
    assert means.shape == (3,) and means[0] == means[2]
    assert np.shape(regression.mean_cb([1.0], bound="lower")) == ()
    assert regression.iif_cb(5.0, rows, "a").shape == (3, 2)


def test_additive_hazards_take_the_exact_search():
    # Constant hazards that add up: the bounds are those of the rate, which
    # cb finds exactly, and the rate of an incidence is refused.
    x, Z, e, c = _data()
    model = ParametricCompetingRisksRegression.fit(
        x, Z, e, c=c, model=sp.ExponentialAH
    )
    how = {"alpha_ci": 0.1, "method": "lr"}
    rate = model.cb(1.0, [1.0], on="Hf", **how)
    want = 1 / rate[::-1]
    assert model.mean_cb([1.0], **how) == pytest.approx(want, rel=1e-9)
    got = model.quantile_cb(0.1, [1.0], **how)
    assert got == pytest.approx(-np.log(0.9) * want, rel=1e-9)
    lower = model.mean_cb([1.0], bound="lower", alpha_ci=0.05, method="lr")
    assert lower == pytest.approx(want[0], rel=1e-9)
    with pytest.raises(ValueError, match="method='bootstrap'"):
        model.iif_cb(5.0, [1.0], "a", method="lr")
    assert np.isfinite(model.iif_cb(5.0, [1.0], "a")).all()


@pytest.mark.filterwarnings("ignore:.*bootstrap refits:UserWarning")
def test_bootstrap_bounds_are_the_refits_own(weibulls):
    # With 19 refits a two-sided 90% interval runs from the least to the
    # greatest of them.
    from surpyval.univariate.competing_risks.parametric._bounds import refits

    how = {"method": "bootstrap", "n_boot": 19, "random_state": 3}
    fits = [f.model for f in refits(weibulls, 19, 3).fits]
    for value, bound in (
        (lambda m: m.qf(0.1), lambda **k: weibulls.quantile_cb(0.1, **k)),
        (lambda m: m.mean(), lambda **k: weibulls.mean_cb(**k)),
        (lambda m: m.iif(5.0, "a"), lambda **k: weibulls.iif_cb(5, "a", **k)),
    ):
        each = [float(value(m)) for m in fits]
        got = bound(alpha_ci=0.1, **how)
        assert got == pytest.approx([min(each), max(each)], rel=1e-9)


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_a_resample_without_a_cause_has_none_of_it():
    # Cause b has one failure of eight, which a third of the resamples
    # leave out: its rate is 0 there.
    x = np.array([2.0, 3, 5, 6, 7, 9, 11, 12])
    e = np.array(["a"] * 4 + ["b"] + ["a"] * 3)
    model = ParametricCompetingRisks.fit(x, e, dist=sp.Exponential)
    how = {"method": "bootstrap", "n_boot": 99, "random_state": 1}
    lower, upper = model.iif_cb(5.0, "b", alpha_ci=0.1, **how)
    assert lower == 0 and upper > model.iif(5.0, "b")
    assert np.isfinite(model.mean_cb(**how)).all()


def test_a_net_quantile_is_its_cause_s_own(weibulls):
    for method in ("wald", "lr"):
        got = weibulls.quantile_cb([0.1, 0.5], "a", method=method)
        own = weibulls.models["a"].quantile_cb([0.1, 0.5], method=method)
        assert got == pytest.approx(own, rel=1e-12)


def test_causes_fitted_together():
    # With failures known only to a window the causes share one likelihood:
    # its bounds, and a net quantile's, are over all of it.
    x, _, e, _ = _data(n=80, seed=2)
    seen = np.array([k is not None for k in e])
    windows = np.column_stack([x, x])
    windows[seen] = np.column_stack(
        [np.floor(x[seen] / 2) * 2, np.floor(x[seen] / 2) * 2 + 2]
    )
    c = np.where(seen, 2, 1)
    model = ParametricCompetingRisks.fit(windows, e, c=c, dist=sp.Weibull)
    assert model._joint is not None
    how = {"alpha_ci": 0.1, "method": "lr"}
    for event in (None, "a"):
        got = model.quantile_cb(0.1, event, **how)
        for end, column in zip(got, (1, 0)):
            ff = model.cb(end, event, on="ff", **how)
            assert ff[column] == pytest.approx(0.1, rel=1e-4)
        # The time moves against the hazard: the log of the quantile has
        # the standard error of log H there over the slope of log H in the
        # log of the time.
        t = float(model.qf(0.1, event))
        slope = t * model.hf(t, event) / model.Hf(t, event)
        reach = np.log(model.cb(t, event, on="Hf", alpha_ci=0.1))
        reach = (reach - np.log(model.Hf(t, event))) / slope
        wald = model.quantile_cb(0.1, event, alpha_ci=0.1)
        assert wald == pytest.approx(t * np.exp(reach), rel=1e-4)


def _some_never_fail():
    rng = np.random.default_rng([1602, 22])
    fails = rng.random((2, 60)) < 0.25
    lives = np.array([[5.0], [8.0]]) * rng.weibull(1.8, (2, 60))
    lives = np.where(fails, lives, np.inf)
    x = np.minimum(lives.min(axis=0), 30.0)
    models = {
        k: sp.Weibull.fit(x, c=(lives[j] > x).astype(int), lfp=True)
        for j, k in enumerate("ab")
    }
    return ParametricCompetingRisks.from_fitted(models)


def test_an_infinite_quantile_has_a_lower_bound():
    model = _some_never_fail()
    p = float(model.ff(np.inf)) + 0.05
    assert model.qf(p) == np.inf
    with pytest.warns(UserWarning, match="infinite"):
        assert np.isnan(model.quantile_cb(p)).all()
    how = {"alpha_ci": 0.1, "method": "lr"}
    lower, upper = model.quantile_cb(p, **how)
    assert np.isfinite(lower) and upper == np.inf
    ff = model.cb(lower, on="ff", **how)
    assert ff[1] == pytest.approx(p, rel=1e-4)
    # some units never fail, so the mean is infinite
    assert np.isinf(model.mean_cb()).all()


def test_a_cause_on_the_whole_line():
    # (bounded on the time itself, which can be negative)
    rng = np.random.default_rng([1602, 23])
    a, b = rng.normal(2, 3, 50), rng.normal(4, 5, 50)
    x, e = np.minimum(a, b), np.where(a < b, "a", "b")
    model = ParametricCompetingRisks.fit(x, e, dist=sp.Normal)
    low, high = model.quantile_cb(0.1)
    assert low < model.qf(0.1) < high < 0
    middle, half = (low + high) / 2, (high - low) / 2
    assert middle == pytest.approx(float(model.qf(0.1)), rel=1e-9)
    assert half > 0
    low, high = model.mean_cb()
    assert (low + high) / 2 == pytest.approx(model.mean(), rel=1e-9)


def test_the_ends_and_what_is_refused(weibulls, regression):
    with pytest.warns(UserWarning, match="outside"):
        got = weibulls.quantile_cb([0.0, 10.0, np.nan])
    assert np.isnan(got).all()
    assert weibulls.iif_cb(0.0, "a").tolist() == [0.0, 0.0]
    with pytest.raises(ValueError, match="cause"):
        weibulls.iif_cb(5.0, "nothing")
    for model, args in ((weibulls, ()), (regression, ([1.0],))):
        again = type(model).from_dict(model.to_dict())
        with pytest.raises(ValueError, match="method='wald'"):
            again.mean_cb(*args, method="bootstrap")
        with pytest.raises(ValueError, match="fit"):
            again.mean_cb(*args, method="lr")
        assert np.isfinite(again.mean_cb(*args)).all()
