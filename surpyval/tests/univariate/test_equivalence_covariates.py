"""Covariates in the two-clock fits (``Equivalence(...).fit(..., Z=)``):
the likelihood against one written out with scipy's distributions, the fit
against a separate search and against ``AFT`` at the same exchange rate,
the predictions and bounds against their definitions, what is refused, and
a known truth recovered (seeds and limits set before any run)."""

import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import optimize, stats

import surpyval as sp
from surpyval.univariate.equivalence import _Data, _log_lik
from surpyval.utils.no_maximum import NoFiniteMaximumError

SCIPY = {
    "Weibull": lambda a, b: stats.weibull_min(b, scale=a),
    "LogNormal": lambda m, s: stats.lognorm(s, scale=np.exp(m)),
    "LogLogistic": lambda a, b: stats.fisk(b, scale=a),
    "Gamma": lambda a, b: stats.gamma(a, scale=1 / b),
    "Exponential": lambda r: stats.expon(scale=1 / r),
}
THETA = {
    "Weibull": [100.0, 2.0],
    "LogNormal": [4.4, 0.5],
    "LogLogistic": [90.0, 3.0],
    "Gamma": [3.0, 0.035],
    "Exponential": [0.011],
}
FIT = sp.WeibullEquivalence.fit


def fleet(n=200, seed=1, k=10.0, beta=(0.6, -0.3)):
    """Units at three rates of use, half of them hot, of different
    sizes."""
    rng = np.random.default_rng(seed)
    rate = rng.choice([0.02, 0.1, 0.5], n)
    Z = np.column_stack([rng.integers(0, 2, n), rng.normal(size=n).round(2)])
    x = 100 * rng.weibull(2.0, n) / (1 + k * rate) / np.exp(Z @ beta)
    end = rng.uniform(10, 150, n)
    c = (x > end).astype(int)
    x = np.minimum(x, end)
    return x, rate * x, c, Z


# -- the likelihood --
@pytest.mark.parametrize("name", list(SCIPY))
def test_the_likelihood_is_the_one_written_out(name):
    x = np.array([[20, 20], [35, 35], [50, 50], [40, 60], [0, 30], [15, 15]])
    x2 = np.array([[2, 2], [9, 9], [1, 1], [4, 8], [0, 5], [6, 6]])
    c, n = np.array([0, 1, -1, 2, 2, 0]), np.array([1, 2, 1, 3, 1, 2])
    tl, tl2 = np.array([5.0, 0, 0, 10, 0, 3]), np.array([1.0, 0, 0, 1, 0, 0])
    Z = np.array([[1, 0.5], [0, -1], [1, 2], [0, 0.3], [1, 1], [0, 0]])
    k, beta = 4.0, np.array([0.4, -0.2])
    d = _Data(x, sp.SecondaryClock(x2, tl=tl2), c, n, tl, Z=Z)
    life, total = SCIPY[name](*THETA[name]), 0.0
    for j in range(6):
        pace = np.exp(Z[j] @ beta)
        low, high = (x[j] + k * x2[j]) * pace
        if c[j] == 0:
            # the density on the first clock: the slope of F in x along
            # the unit's rate of use
            term = life.logpdf(high)
            term += np.log((1 + k * x2[j, 1] / x[j, 1]) * pace)
        elif c[j] == 1:
            term = life.logsf(high)
        elif c[j] == -1:
            term = life.logcdf(high)
        else:
            term = np.log(life.cdf(high) - life.cdf(low))
        term -= life.logsf((tl[j] + k * tl2[j]) * pace)
        total += n[j] * term
    ours = _log_lik(getattr(sp, name), d, THETA[name], k, beta)
    assert ours == pytest.approx(total, abs=1e-9)


@pytest.mark.parametrize("name", list(SCIPY))
def test_at_its_k_the_fit_is_the_accelerated_failure_time_one(name):
    x, x2, c, Z = fleet()
    model = getattr(sp, name + "Equivalence").fit(x, x2, c, Z=Z)
    aft = sp.AFT(getattr(sp, name)).fit(x + model.k * x2, Z, c)
    at = len(THETA[name])
    ours = np.concatenate([model.dist_params, model.coefficients])
    np.testing.assert_allclose(ours, aft.params, rtol=1e-4, atol=1e-5)
    factor = np.sum(np.log1p(model.k * x2 / x)[c == 0])
    assert model.log_likelihood == pytest.approx(
        aft.log_likelihood + factor, abs=1e-6
    )
    assert model.parameter_names[at:] == ["k", "coef_0", "coef_1"]
    assert model.aic() == pytest.approx(
        2 * (at + 3) - 2 * model.log_likelihood
    )


def log_lik(params, x, x2, c, Z):
    alpha, shape, k, *beta = params
    pace = np.exp(Z @ np.array(beta))
    life = stats.weibull_min(shape, scale=alpha)
    T = (x + k * x2) * pace
    own = life.logpdf(T) + np.log((1 + k * x2 / x) * pace)
    return np.sum(np.where(c == 0, own, life.logsf(T)))


def test_the_fit_is_the_best_of_a_separate_search():
    data = fleet()
    model = FIT(*data[:3], Z=data[3])

    def cost(u):
        return -log_lik([*np.exp(u[:3]), *u[3:]], *data)

    res = optimize.minimize(
        cost,
        [np.log(60), 0.0, np.log(3), 0.0, 0.0],
        method="Nelder-Mead",
        options=dict(xatol=1e-9, fatol=1e-11, maxiter=20000, maxfev=20000),
    )
    assert model.log_likelihood == pytest.approx(-res.fun, abs=1e-6)
    np.testing.assert_allclose(
        model.params, [*np.exp(res.x[:3]), *res.x[3:]], rtol=1e-4
    )
    assert model.maximum == "not proven"


def test_a_group_on_other_clocks_moves_its_coefficient_alone():
    """Both clocks of the hot units read 3 times as much: they are the same
    lives, at a pace a third of what it was."""
    x, x2, c, Z = fleet()
    model = FIT(x, x2, c, Z=Z)
    scale = np.where(Z[:, 0] == 1, 3.0, 1.0)
    other = FIT(x * scale, x2 * scale, c, Z=Z)
    moved = model.params - [0, 0, 0, np.log(3), 0]
    np.testing.assert_allclose(other.params, moved, rtol=1e-5)
    failed = int(np.sum((c == 0) & (Z[:, 0] == 1)))
    assert other.log_likelihood == pytest.approx(
        model.log_likelihood - failed * np.log(3), abs=1e-6
    )


def test_a_known_truth_is_recovered():
    """Twenty fleets of 200: the estimates are off by no more than chance on
    average (3.5 standard errors of the average), and the 95% intervals of
    each parameter hold the truth in at least 15 (a right one misses that 3
    times in 10,000)."""
    truth = np.array([100, 2, 10, 0.6, -0.3])
    off, held = [], []
    for seed in range(20):
        x, x2, c, Z = fleet(seed=[20261226, seed])
        model = FIT(x, x2, c, Z=Z)
        off.append((model.params - truth) / model.standard_errors())
        cb = np.array([model.param_cb(q) for q in model.parameter_names])
        held.append((cb[:, 0] < truth) & (truth < cb[:, 1]))
    assert np.abs(np.mean(off, axis=0) * np.sqrt(20)).max() < 3.5
    assert (np.sum(held, axis=0) >= 15).all()


# -- predictions --
@pytest.fixture(scope="module")
def model():
    return sp.WeibullEquivalence.from_params(
        [100, 2, 10, 0.6, -0.3], feature_names=["hot", "size"]
    )


def test_a_covariate_speeds_both_clocks(model):
    plain = sp.WeibullEquivalence.from_params([100, 2, 10])
    z, t = [1, 0.5], np.array([5.0, 20.0, 60.0])
    pace = np.exp(0.6 - 0.15)
    np.testing.assert_allclose(model.sf(t, Z=z), plain.sf(t * pace))
    np.testing.assert_allclose(model.ff(t, Z=z), plain.ff(t * pace))
    np.testing.assert_allclose(model.Hf(t, Z=z), plain.Hf(t * pace))
    np.testing.assert_allclose(model.df(t, Z=z), plain.df(t * pace) * pace)
    np.testing.assert_allclose(model.hf(t, Z=z), plain.hf(t * pace) * pace)
    np.testing.assert_allclose(model.qf(0.3, Z=z), plain.qf(0.3) / pace)
    assert model.mean(Z=z) == pytest.approx(plain.mean() / pace)
    np.testing.assert_allclose(
        model.mean_at_usage(0.1, Z=[[0, 0], z]),
        plain.mean_at_usage(0.1) / np.array([1, pace]),
    )
    np.testing.assert_allclose(
        model.sf_at_usage(t, 0.2, Z=z), plain.sf_at_usage(t * pace, 0.2)
    )
    np.testing.assert_allclose(
        model.hf_at_usage(t, 0.2, Z=z),
        plain.hf_at_usage(t * pace, 0.2) * pace,
    )
    # a row for each point, and none at the baseline
    rows = np.array([[0, 0], z, [0, 0]])
    np.testing.assert_allclose(
        model.sf(t, Z=rows), plain.sf(t * np.array([1, pace, 1]))
    )


def test_the_life_at_one_usage_carries_the_covariates(model):
    z = [1, 0.5]
    life = model.at_usage(0.2, Z=z)
    t = np.array([3.0, 9.0])
    np.testing.assert_allclose(life.sf(t), model.sf_at_usage(t, 0.2, Z=z))
    np.testing.assert_allclose(life.ff(life.qf([0.1, 0.8])), [0.1, 0.8])
    np.testing.assert_allclose(life.df(t), life.hf(t) * life.sf(t))
    np.testing.assert_allclose(life.Hf(t), -np.log(life.sf(t)))
    area = np.trapezoid(life.sf(np.linspace(0, 9, 20001)), dx=9 / 20000)
    assert life.mean(tau=9) == pytest.approx(area, rel=1e-7)
    assert life.mean() == pytest.approx(model.mean_at_usage(0.2, Z=z))
    x, x2 = model.random(5, 0.2, random_state=4, Z=z)
    np.testing.assert_allclose(life.random(5, random_state=4), x)
    np.testing.assert_allclose(x2, 0.2 * x)
    assert "Z=[1.0, 0.5]" in repr(life)


def test_what_a_prediction_needs_is_said(model):
    with pytest.raises(ValueError, match="with covariates, .'hot', 'size'"):
        model.sf(3)
    with pytest.raises(ValueError, match="2 covariates"):
        model.sf(3, Z=[1])
    with pytest.raises(ValueError, match="2 rows for 3 points"):
        model.sf([1, 2, 3], Z=[[1, 0], [0, 1]])
    plain = sp.WeibullEquivalence.from_params([100, 2, 10])
    with pytest.raises(ValueError, match="fitted with no covariates"):
        plain.sf(3, Z=[1])
    with pytest.raises(ValueError, match="feature_names"):
        sp.WeibullEquivalence.from_params([100, 2, 10, 0.5])


def test_a_dataframe_and_a_formula():
    x, x2, c, Z = fleet()
    df = pd.DataFrame(
        {
            "h": x,
            "s": x2,
            "c": c,
            "size": Z[:, 1],
            "duty": np.where(Z[:, 0] == 1, "hot", "cool"),
        }
    )
    model = sp.WeibullEquivalence.fit_from_df(
        df, "h", "c", x2_col="s", formula="duty + size"
    )
    np.testing.assert_allclose(model.params, FIT(x, x2, c, Z=Z).params)
    assert model.parameter_names[3:] == ["duty[T.hot]", "size"]
    new = pd.DataFrame({"duty": ["hot", "cool"], "size": [0.5, 0.0]})
    expected = model.sf([20, 20], Z=[[1, 0.5], [0, 0]])
    np.testing.assert_allclose(model.sf([20, 20], Z=new), expected)
    back = sp.from_json(model.to_json())
    np.testing.assert_allclose(back.sf([20, 20], Z=new), expected)
    np.testing.assert_allclose(
        back.cb_at_usage(20, 0.1, Z=new[:1]),
        model.cb_at_usage(20, 0.1, Z=[1, 0.5]),
    )
    columns = sp.WeibullEquivalence.fit_from_df(
        df.assign(hot=Z[:, 0]), "h", "c", x2_col="s", Z_cols=["hot", "size"]
    )
    np.testing.assert_allclose(columns.params, model.params)


# -- bounds --
QUANTITIES = {
    "sf": (
        lambda m, **kw: m.cb(60, Z=[1, 0.5], on="Hf", **kw),
        lambda q: q.Hf(60, Z=[1, 0.5]),
    ),
    "sf at usage": (
        lambda m, **kw: m.cb_at_usage(25, 0.1, Z=[1, 0.5], on="Hf", **kw),
        lambda q: q.at_usage(0.1, Z=[1, 0.5]).Hf(25),
    ),
    "life": (
        lambda m, **kw: m.quantile_cb_at_usage(0.2, 0.1, Z=[1, 0.5], **kw),
        lambda q: q.qf_at_usage(0.2, 0.1, Z=[1, 0.5]),
    ),
    "coef_0": (
        lambda m, **kw: np.exp(m.param_cb("coef_0", **kw)),
        lambda q: np.exp(q.params[3]),
    ),
    "k": (lambda m, **kw: m.param_cb("k", **kw), lambda q: q.k),
}


@pytest.fixture(scope="module")
def fitted():
    data = fleet()
    return data, FIT(*data[:3], Z=data[3])


def at(params):
    return sp.WeibullEquivalence.from_params(
        params, feature_names=["coef_0", "coef_1"]
    )


@pytest.mark.parametrize("name", list(QUANTITIES))
def test_wald_bounds_are_the_delta_method(fitted, name):
    _, model = fitted
    cb, value = QUANTITIES[name]
    g = []
    for j, size in enumerate(np.maximum(np.abs(model.params), 0.1)):
        step = np.zeros(5)
        step[j] = 1e-5 * size
        up, down = value(at(model.params + step)), value(
            at(model.params - step)
        )
        g.append((np.log(up) - np.log(down)) / (2 * step[j]))
    se = np.sqrt(np.array(g) @ model.covariance() @ np.array(g))
    expected = value(model) * np.exp(stats.norm.ppf([0.05, 0.95]) * se)
    np.testing.assert_allclose(cb(model, alpha_ci=0.1), expected, rtol=1e-4)


@pytest.mark.parametrize("name", list(QUANTITIES))
def test_likelihood_ratio_bounds_are_where_the_deviance_is_critical(
    fitted, name
):
    data, model = fitted
    cb, value = QUANTITIES[name]
    spread = model.standard_errors()
    best = log_lik(model.params, *data)
    for bound in cb(model, method="lr", alpha_ci=0.1):

        def off(w, bound=bound):
            return np.log(value(at(model.params + spread * w)) / bound)

        res = optimize.minimize(
            lambda w: -log_lik(model.params + spread * w, *data),
            np.full(5, 0.05),
            method="SLSQP",
            constraints=dict(type="eq", fun=off),
            bounds=[(-4, 4)] * 5,
            options=dict(ftol=1e-13, maxiter=500),
        )
        assert abs(off(res.x)) < 1e-6
        assert 2 * (best + res.fun) == pytest.approx(
            stats.chi2.ppf(0.9, 1), rel=2e-3
        )


def test_bootstrap_bounds_are_of_the_refits(fitted):
    from surpyval.univariate._equivalence_bounds import refit_bounds

    (x, x2, c, Z), model = fitted
    kw = dict(method="bootstrap", n_boot=30, random_state=2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lower, upper = model.param_cb("coef_0", **kw)
        band = model.cb_at_usage(25, 0.1, Z=[1, 0.5], **kw)
        fits = refit_bounds(model).refits(30, 2).fits
    for fit in fits[:4]:
        d = fit._data
        again = FIT(d.h, d.s, d.c, d.n, Z=d.Z)
        np.testing.assert_allclose(fit.params, again.params, rtol=1e-4)
    draws = [f.params[3] for f in fits]
    assert min(draws) <= lower < model.params[3] < upper <= max(draws)
    assert band[0] < model.sf_at_usage(25, 0.1, Z=[1, 0.5]) < band[1]


# -- what is refused or said --
def test_covariates_that_stand_for_the_rate_of_use_are_refused():
    """With a column for each duty, and one rate a duty, k and the columns
    say the same: the likelihood is flat in k."""
    x, x2, c, Z = fleet()
    rate = np.round(x2 / x, 6)
    duty = np.column_stack([rate == 0.1, rate == 0.5]).astype(float)
    with pytest.raises(ValueError, match="each of the 3 rates"):
        FIT(x, x2, c, Z=duty)
    with pytest.raises(ValueError, match="each of the 3 rates"):
        FIT(x, x2, c, Z=np.column_stack([duty, Z]))
    # (the proof: another k, with coefficients to match)
    d = _Data(x, x2, c, Z=Z[:, [0, 0, 0]])
    d.Z = np.column_stack([duty, Z[:, 0]])
    values = []
    for k in (3.0, 10.0, 40.0):
        own = -np.log1p(k * np.array([0.02, 0.1, 0.5]))
        beta = [own[1] - own[0], own[2] - own[0], 0.6]
        alpha = 90 * np.exp(-own[0])
        values.append(_log_lik(sp.Weibull, d, [alpha, 2.0], k, np.array(beta)))
    np.testing.assert_allclose(values, values[0], rtol=1e-12)
    # One duty's column leaves two rates to compare.
    assert FIT(x, x2, c, Z=duty[:, :1]).maximum == "not proven"


def test_covariates_that_separate_the_failures_are_refused():
    x, x2, c, Z = fleet()
    nothing_failed = np.where((c == 1) & (np.arange(c.size) % 3 == 0), 1.0, 0)
    with pytest.raises(NoFiniteMaximumError, match="separates the failures"):
        FIT(x, x2, c, Z=nothing_failed)


def test_a_covariate_that_says_nothing_new_is_aliased():
    x, x2, c, Z = fleet()
    model = FIT(x, x2, c, Z=Z)
    wide = np.column_stack([Z[:, 0], np.full(len(x), 7.0), Z[:, 1]])
    with pytest.warns(UserWarning, match="cannot be estimated") as told:
        again = FIT(x, x2, c, Z=wide)
    assert len(told) == 1
    np.testing.assert_allclose(again.params[[0, 1, 2, 3, 5]], model.params)
    assert np.isnan(again.params[4]) and np.isnan(again.standard_errors()[4])
    assert again.aic() == pytest.approx(model.aic())
    np.testing.assert_allclose(
        again.cb(60, Z=[1, 7, 0.5]), model.cb(60, Z=[1, 0.5])
    )
    np.testing.assert_allclose(
        again.param_cb("coef_2", method="lr"),
        model.param_cb("coef_1", method="lr"),
        rtol=1e-3,
    )
    with pytest.warns(UserWarning):
        assert np.isnan(again.param_cb("coef_1")).all()


def test_bad_covariates_are_said():
    x, x2, c, Z = fleet()
    with pytest.raises(ValueError, match="a row of covariates per row of x"):
        FIT(x, x2, c, Z=Z[:-1])
    bad = Z.copy()
    bad[[2, 5], 1] = np.nan
    with pytest.raises(ValueError, match=r"2 row.s., at rows \[2, 5\]"):
        FIT(x, x2, c, Z=bad)
    with pytest.raises(ValueError, match="init holds 5 values"):
        FIT(x, x2, c, Z=Z, init=[100, 2, 10])
