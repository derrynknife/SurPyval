"""Mixture-cure regression (``MixtureCure``): covariates on the fraction
that ever fails and on the life of those that do.

The comparison with R's ``flexsurvcure`` is in
``tests/reference/test_mixture_cure.py``.
"""

import copy
import warnings
from fractions import Fraction

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose
from scipy import stats
from scipy.integrate import trapezoid
from scipy.optimize import minimize
from scipy.special import expit

import surpyval as sp
from surpyval.univariate.regression import MixtureCureFitter
from surpyval.utils.no_maximum import NoFiniteMaximumError, fit_anyway


def _simulate(seed, n, plateau=(300.0, 500.0)):
    """Units with a binary ``z`` and a continuous ``a``: susceptible with
    probability ``expit(-0.5 + z + 0.5 a)``; a susceptible unit's life is
    Weibull, shape 2, scale ``100 exp(-0.4 z)``; followed to a uniform
    time in ``plateau``, far past the lives."""
    rng = np.random.default_rng(seed)
    z = rng.binomial(1, 0.5, n)
    a = rng.normal(size=n)
    fails = rng.random(n) < expit(-0.5 + 1.0 * z + 0.5 * a)
    life = 100.0 * np.exp(-0.4 * z) * rng.weibull(2.0, n)
    end = rng.uniform(*plateau, n)
    seen = fails & (life < end)
    x = np.where(seen, life, end)
    return x, np.where(seen, 0, 1), np.column_stack([z, a])


@pytest.fixture(scope="module")
def fitted():
    x, c, Z = _simulate(138, 2000)
    return sp.WeibullMixtureCure.fit(x, Z, c=c), x, c, Z


# -- a hand-checked case ------------------------------------------------------


def _plateau_fit():
    # Every unit still running was followed 1,000 mean lives past the
    # failures, where a susceptible unit's survival is exp(-1000) = 0:
    # the units that failed are known to be the susceptible ones. The
    # likelihood then separates: the susceptible probability of each
    # group is its failures over its units, and the exponential rate is
    # failures over the failed units' time.
    x = np.array([1.0, 2.0, 4.0, 3000.0, 3000.0, 1.0, 3.0, 3000.0])
    c = np.array([0, 0, 0, 1, 1, 0, 0, 1])
    z = np.array([0, 0, 0, 0, 0, 1, 1, 1])
    return sp.ExponentialMixtureCure.fit(x, z, c=c, covariates={"lfp_p": [0]})


@pytest.mark.xfail(
    strict=True,
    reason="The search stops 1.2e-6 (relative) from the closed-form rate "
    "5/11, outside the 1e-6 first asked of it; the maximum is verified "
    "and the log-likelihood agrees to 1e-9 "
    "(test_closed_form_with_a_long_plateau, at 1e-5).",
)
def test_closed_form_rate_to_1e_6():
    model = _plateau_fit()
    assert_allclose(model.params[0], 5 / 11, rtol=1e-6)


def test_closed_form_with_a_long_plateau():
    model = _plateau_fit()
    assert model.parameter_names == ["failure_rate", "lfp_p", "lfp_p_coef_0"]
    assert model.maximum == "verified"
    rate = Fraction(5, 11)
    pi0, pi1 = Fraction(3, 5), Fraction(2, 3)
    assert_allclose(model.params[0], float(rate), rtol=1e-5)
    assert_allclose(
        model.susceptible_probability([[0], [1]]),
        [float(pi0), float(pi1)],
        rtol=1e-5,
    )
    # the coefficient is the log odds ratio of failing
    odds = (pi1 / (1 - pi1)) / (pi0 / (1 - pi0))
    assert_allclose(model.params[2], np.log(float(odds)), rtol=1e-5)
    ll = (
        5 * np.log(float(rate))
        - 11 * float(rate)
        + 3 * np.log(0.6)
        + 2 * np.log(0.4)
        + 2 * np.log(2 / 3)
        + np.log(1 / 3)
    )
    assert_allclose(-model.neg_ll(), ll, rtol=1e-9)


def _hand_neg_ll(model, x, c, Z, tl=None):
    """The mixture likelihood written out with scipy, for a Weibull
    latency with a logit incidence."""
    p = dict(zip(model.parameter_names, model.params))
    eta = np.log(p["lfp_p"] / (1 - p["lfp_p"]))
    scale = np.full(len(Z), p["alpha"])
    for j in range(Z.shape[1]):
        eta = eta + p.get(f"lfp_p_coef_{j}", 0.0) * Z[:, j]
        scale = scale * np.exp(-p.get(f"alpha_coef_{j}", 0.0) * Z[:, j])
    pi = expit(eta)
    dist = stats.weibull_min(p["beta"], scale=scale)

    def S(t):
        return 1 - pi + pi * dist.sf(t)

    x = np.asarray(x, dtype=float)
    lo = x if x.ndim == 1 else x[:, 0]
    hi = x if x.ndim == 1 else x[:, 1]
    ll = np.zeros(len(Z))
    # np.where evaluates every branch: rows of another type may log 0
    with np.errstate(divide="ignore"):
        ll = np.where(c == 0, np.log(pi * dist.pdf(lo)), ll)
        ll = np.where(c == 1, np.log(S(lo)), ll)
        ll = np.where(c == -1, np.log(pi * dist.cdf(lo)), ll)
        ll = np.where(c == 2, np.log(pi * (dist.cdf(hi) - dist.cdf(lo))), ll)
    if tl is not None:
        ll = ll - np.log(S(tl))
    return -ll.sum()


def test_likelihood_of_every_censoring_type_by_hand():
    x, c, Z = _simulate(21, 400)
    # inspections: a failure is only known to lie in a 20-wide window,
    # or (some) before its first inspection
    xx = np.column_stack([x, x])
    cc = c.copy()
    failed = np.flatnonzero(c == 0)
    windows = failed[::3]
    xx[windows, 0] = np.floor(x[windows] / 20) * 20
    xx[windows, 1] = xx[windows, 0] + 20
    cc[windows] = 2
    left = failed[1::7]
    xx[left, 0] = xx[left, 1] = np.ceil(x[left] / 20) * 20
    cc[left] = -1
    first = xx[:, 0] == 0
    cc[(cc == 2) & first] = -1
    xx[cc == -1, 0] = xx[cc == -1, 1]
    model = sp.WeibullMixtureCure.fit(xx, Z, c=cc)
    assert set(np.unique(cc)) == {-1, 0, 1, 2}
    assert model.maximum == "not proven"
    assert_allclose(model.neg_ll(), _hand_neg_ll(model, xx, cc, Z), rtol=1e-10)

    # late entry: only units still running at their entry age are seen
    rng = np.random.default_rng(22)
    tl = rng.uniform(0, 60, len(x))
    keep = x > tl
    late = sp.WeibullMixtureCure.fit(x[keep], Z[keep], c=c[keep], tl=tl[keep])
    assert late.maximum == "not proven"
    assert_allclose(
        late.neg_ll(),
        _hand_neg_ll(late, x[keep], c[keep], Z[keep], tl=tl[keep]),
        rtol=1e-10,
    )


# -- reductions ---------------------------------------------------------------


def test_no_covariates_is_the_limited_failure_fit():
    x, c, Z = _simulate(23, 500)
    univariate = sp.Weibull.fit(x, c=c, lfp=True)
    model = sp.WeibullMixtureCure.fit(x, Z, c=c, covariates={})
    assert model.parameter_names == ["alpha", "beta", "lfp_p"]
    assert_allclose(model.neg_ll(), univariate.neg_ll(), rtol=1e-9)
    assert_allclose(model.params[:2], univariate.params, rtol=1e-4)
    assert_allclose(model.params[2], univariate.lfp_p, rtol=1e-4)
    t = [20.0, 80.0, 400.0]
    assert_allclose(model.sf(t, [0, 0]), univariate.sf(t), rtol=1e-4)
    at = model.distribution_at([0, 0])
    assert_allclose(at.sf(t), model.sf(t, [0, 0]), rtol=1e-12)


def test_everyone_susceptible_is_the_latency_regression():
    # No plateau: every unit fails. Holding lfp_p just short of 1 gives
    # the distributional (AFT) regression of the latency alone.
    rng = np.random.default_rng(24)
    z = rng.binomial(1, 0.5, 300)
    x = 50.0 * np.exp(-0.5 * z) * rng.weibull(1.5, 300)
    plain = sp.WeibullDistributional.fit(x, z, covariates={"alpha": [0]})
    held = sp.WeibullMixtureCure.fit(
        x, z, covariates={"alpha": [0]}, fixed={"lfp_p": 1 - 1e-12}
    )
    assert_allclose(held.neg_ll(), plain.neg_ll(), rtol=1e-9)
    assert_allclose(held.params[[0, 1, 3]], plain.params, rtol=1e-5)


# -- recovery -----------------------------------------------------------------


_TRUTH = {
    "alpha": 100.0,
    "beta": 2.0,
    "lfp_p": expit(-0.5),
    "alpha_coef_0": 0.4,
    "alpha_coef_1": 0.0,
    "lfp_p_coef_0": 1.0,
    "lfp_p_coef_1": 0.5,
}


def test_recovers_both_parts(fitted):
    model, x, c, Z = fitted
    assert model.maximum == "not proven"
    assert model.parameter_names == list(_TRUTH)
    for name, value in _TRUTH.items():
        if name == "lfp_p_coef_0":
            continue  # test_recovers_the_incidence_coefficient
        lower, upper = model.param_cb(name)
        assert lower < value < upper, (name, lower, value, upper)
    row = [1.0, 0.3]
    pi = expit(-0.5 + 1.0 + 0.15)
    assert_allclose(model.susceptible_probability(row), pi, atol=0.04)
    t = np.array([30.0, 60.0, 250.0])
    truth_sf = 1 - pi + pi * np.exp(-((t / (100 * np.exp(-0.4))) ** 2))
    cb = model.cb(t, row)
    assert np.all((cb[:, 0] < truth_sf) & (truth_sf < cb[:, 1]))


@pytest.mark.xfail(
    strict=True,
    reason="At this seed (138, fixed before the run) the 95% Wald interval "
    "of lfp_p_coef_0 is 0.613 to 0.982 and misses the true 1.0 (z = -2.1); "
    "the other six parameters' intervals hold their truths "
    "(test_recovers_both_parts). One miss in seven 95% intervals; the "
    "coverage over replicates is studied in "
    "calibration/test_coverage_mixture_cure.py.",
)
def test_recovers_the_incidence_coefficient(fitted):
    model, *_ = fitted
    lower, upper = model.param_cb("lfp_p_coef_0")
    assert lower < _TRUTH["lfp_p_coef_0"] < upper, (lower, upper)


# -- the model's functions ----------------------------------------------------


def test_population_and_latency_functions(fitted):
    model, *_ = fitted
    row = [1.0, 0.3]
    pi = model.susceptible_probability(row)
    assert_allclose(model.cure_probability(row), 1 - pi)
    t = np.array([10.0, 50.0, 120.0])
    Su = model.sf(t, row, susceptible=True)
    assert_allclose(model.sf(t, row), 1 - pi + pi * Su, rtol=1e-12)
    assert_allclose(model.ff(t, row), pi * (1 - Su), rtol=1e-12)
    assert_allclose(model.ff(t, row, susceptible=True), 1 - Su, rtol=1e-12)
    fu = model.df(t, row, susceptible=True)
    assert_allclose(model.df(t, row), pi * fu, rtol=1e-12)
    assert_allclose(model.hf(t, row, susceptible=True), fu / Su, rtol=1e-12)
    assert_allclose(
        model.Hf(t, row, susceptible=True), -np.log(Su), rtol=1e-12
    )
    # the latency is the Weibull at the row's parameters
    alpha, beta, _ = model.parameters_at([row])[0]
    assert_allclose(Su, np.exp(-((t / alpha) ** beta)), rtol=1e-12)
    # the population levels off at the cure probability
    assert_allclose(model.sf(1e6, row), 1 - pi, rtol=1e-12)
    # still running: the chance of being cured rises from 1 - pi to 1
    assert_allclose(
        model.cure_given_survival(t, row), (1 - pi) / model.sf(t, row)
    )
    assert_allclose(model.cure_given_survival(0.0, row), 1 - pi)
    assert_allclose(model.cure_given_survival(1e6, row), 1.0)
    # one row per time
    rows = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 2.0]])
    paired = model.sf(t, rows, susceptible=True)
    for k in range(3):
        assert_allclose(
            paired[k], model.sf(t[k], rows[k], susceptible=True), rtol=1e-12
        )
    assert_allclose(
        model.cure_given_survival(50.0, rows),
        [model.cure_given_survival(50.0, z) for z in rows],
        rtol=1e-12,
    )
    # (it has no grid, and the refusal does not name one: #2002)
    with pytest.raises(ValueError, match="3 covariate rows for 2") as e:
        model.cure_given_survival(t[:2], rows)
    assert "grid" not in str(e.value)


def test_quantiles_means_and_draws(fitted):
    model, *_ = fitted
    row = [1.0, 0.3]
    pi = model.susceptible_probability(row)
    q = model.qf([0.1, 0.99 * pi, pi, 0.99], row)
    assert np.all(np.isfinite(q[:2])) and np.all(np.isinf(q[2:]))
    assert_allclose(model.ff(q[:2], row), [0.1, 0.99 * pi], rtol=1e-9)
    qu = model.qf([0.1, 0.5, 0.99], row, susceptible=True)
    assert_allclose(
        model.ff(qu, row, susceptible=True), [0.1, 0.5, 0.99], rtol=1e-9
    )
    grid = model.qf(
        [0.1, 0.5], [[0.0, 0.0], [1.0, 0.3]], susceptible=True, grid=True
    )
    assert grid.shape == (2, 2)
    assert_allclose(grid[1], qu[:2], rtol=1e-12)
    assert model.mean(row) == np.inf
    alpha, beta, _ = model.parameters_at([row])[0]
    from scipy.special import gamma

    assert_allclose(
        model.mean(row, susceptible=True), alpha * gamma(1 + 1 / beta)
    )
    draws, at = model.random(4000, [row], random_state=3)
    assert at.shape == (4000, 2)
    never = np.isinf(draws)
    # the share drawn as never failing is the cure probability
    assert abs(never.mean() - (1 - pi)) < 3 * np.sqrt(pi * (1 - pi) / 4000)
    assert_allclose(np.median(draws[~never]), qu[1], rtol=0.05)
    again, _ = model.random(4000, [row], random_state=3)
    assert np.array_equal(draws, again)


def test_lr_quantile_bound_is_infinite_past_the_cure_fraction():
    # Where the likelihood region holds a susceptible probability at or
    # below p, a fraction p of such units may never fail: the quantile's
    # upper bound is inf (it was the finite extreme of the rest of the
    # region, which shrank as the level grew).
    x, c, Z = _simulate(7, 300)
    model = sp.WeibullMixtureCure.fit(
        x, Z[:, 0], c=c, covariates={"lfp_p": [0]}
    )
    row = [0.0]
    pi_hat = float(model.susceptible_probability(row))
    pi_lo = float(model.param_cb("lfp_p", Z=row, method="lr")[0, 0])
    assert 0 < pi_lo < pi_hat
    between, below = 0.5 * (pi_lo + pi_hat), 0.5 * pi_lo
    cb = model.quantile_cb([between, below], row, method="lr")
    assert np.isinf(cb[0, 1]) and np.isfinite(cb[0, 0])
    assert np.all(np.isfinite(cb[1]))
    assert cb[1, 0] < model.qf(below, row) < cb[1, 1]
    upper = model.quantile_cb(between, row, method="lr", bound="upper")
    assert np.isinf(upper).all()
    # the Wald bound is unchanged by this
    wald = model.quantile_cb(below, row)
    assert np.all(np.isfinite(wald))


def test_bounds_and_serialisation(fitted):
    model, x, c, Z = fitted
    row = [1.0, 0.3]
    wald = model.cb([50.0, 400.0], row)
    assert np.all(wald[:, 0] < model.sf([50.0, 400.0], row))
    assert np.all(model.sf([50.0, 400.0], row) < wald[:, 1])
    lower, upper = model.param_cb("lfp_p_coef_0", method="lr")
    w_lower, w_upper = model.param_cb("lfp_p_coef_0")
    assert lower < model.params[5] < upper
    assert_allclose([lower, upper], [w_lower, w_upper], rtol=0.05)
    cb = model.param_cb("lfp_p", Z=[row])
    assert cb[0, 0] < model.susceptible_probability(row) < cb[0, 1]
    assert 0 < cb[0, 0] and cb[0, 1] < 1

    restored = sp.from_dict(model.to_dict())
    assert type(restored).__name__ == "MixtureCureModel"
    assert restored.latency.name == "Weibull"
    t = [20.0, 90.0, 300.0]
    assert_allclose(restored.sf(t, row), model.sf(t, row), rtol=1e-12)
    assert_allclose(
        restored.sf(t, row, susceptible=True),
        model.sf(t, row, susceptible=True),
        rtol=1e-12,
    )
    assert_allclose(restored.cb(t, row), model.cb(t, row), rtol=1e-8)
    assert restored.susceptible_probability(row) == pytest.approx(
        model.susceptible_probability(row)
    )
    import pickle

    again = pickle.loads(pickle.dumps(model))
    assert_allclose(again.sf(t, row), model.sf(t, row), rtol=1e-12)
    text = repr(model)
    assert "Mixture-Cure Regression SurPyval Model" in text
    assert "logit(lfp_p) ~ 1 + Z0 + Z1" in text


def test_links_formulas_and_named_columns():
    x, c, Z = _simulate(25, 800)
    df = pd.DataFrame({"x": x, "c": c, "lot": Z[:, 0], "load": Z[:, 1]})
    by_formula = sp.WeibullMixtureCure.fit_from_df(
        df,
        x_col="x",
        c_col="c",
        formulas={"lfp_p": "lot + load", "alpha": "lot"},
    )
    assert by_formula.parameter_names == [
        "alpha",
        "beta",
        "lfp_p",
        "alpha_lot",
        "lfp_p_lot",
        "lfp_p_load",
    ]
    by_columns = sp.WeibullMixtureCure.fit(
        x, Z, c=c, covariates={"lfp_p": [0, 1], "alpha": [0]}
    )
    assert_allclose(by_formula.neg_ll(), by_columns.neg_ll(), rtol=1e-9)
    assert_allclose(by_formula.params, by_columns.params, rtol=1e-4)
    row = pd.DataFrame({"lot": [1.0], "load": [0.3]})
    assert_allclose(
        by_formula.susceptible_probability(row),
        by_columns.susceptible_probability([1.0, 0.3]),
        rtol=1e-4,
    )
    named = sp.WeibullMixtureCure.fit_from_df(
        df, x_col="x", c_col="c", Z_cols=["lot", "load"]
    )
    assert named.parameter_names[3:] == [
        "alpha_lot",
        "alpha_load",
        "lfp_p_lot",
        "lfp_p_load",
    ]

    for link in ("probit", "cloglog"):
        model = sp.MixtureCure(sp.Weibull, incidence=link).fit(x, Z, c=c)
        assert model.incidence_link == link
        assert model.maximum == "not proven"
        # another link, nearly the same fitted probabilities
        assert_allclose(
            model.susceptible_probability([[0, 0], [1, 0]]),
            by_columns.susceptible_probability([[0, 0], [1, 0]]),
            atol=0.03,
        )
    for latency in (sp.LogNormal, sp.LogLogistic, sp.Gamma, sp.Exponential):
        model = sp.MixtureCure(latency).fit(x, Z, c=c)
        assert model.latency is latency
        assert 0 < model.susceptible_probability([0, 0]) < 1


def test_follow_up_check():
    from surpyval.univariate.regression.distributional.mixture_cure import (
        _follow_up,
    )
    from surpyval.utils.surpyval_data import SurpyvalData

    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 12.0, 12.0])
    c = np.array([0, 0, 0, 0, 0, 0, 0, 0, 1, 1])
    res = _follow_up(SurpyvalData(x, c))
    # last failure 8, last time 12: the failures in (4, 8] are 5, 6, 7, 8
    assert res["last_failure"] == 8.0 and res["last_time"] == 12.0
    assert res["plateau"] == 4.0 and res["n_plateau"] == 2.0
    assert res["n_failures_in_window"] == 4.0 and res["n"] == 10.0
    assert_allclose(res["p_value"], 0.6**10)
    assert res["sufficient"] is True

    x, c, Z = _simulate(27, 300)
    model = sp.WeibullMixtureCure.fit(x, Z, c=c)
    res = model.follow_up()
    t_f, t_max = x[c == 0].max(), x.max()
    N = np.sum((c == 0) & (x > 2 * t_f - t_max))
    assert res["n_failures_in_window"] == N
    assert_allclose(res["p_value"], (1 - N / 300) ** 300)
    restored = sp.from_dict(model.to_dict())
    with pytest.raises(ValueError, match="needs the data"):
        restored.follow_up()
    xx = np.column_stack([x, np.where(c == 0, x + 1.0, x)])
    interval = sp.WeibullMixtureCure.fit(xx, Z, c=np.where(c == 0, 2, 1))
    with pytest.raises(ValueError, match="exact and right-censored"):
        interval.follow_up()


def test_no_cured_fraction_in_the_data_says_so():
    # Every unit fails: the susceptible probability is 1, or runs to it where
    # the covariate is on it too.
    rng = np.random.default_rng(28)
    z = rng.binomial(1, 0.5, 200)
    x = 50.0 * np.exp(-0.5 * z) * rng.weibull(1.5, 200)
    with pytest.raises(NoFiniteMaximumError, match="every unit failed"):
        sp.WeibullMixtureCure.fit(x, z)
    with (
        fit_anyway(),
        pytest.warns(UserWarning, match="no sign of units that never fail"),
    ):
        model = sp.WeibullMixtureCure.fit(x, z)
    assert model.maximum == "no finite maximum"
    assert model.params[2] > 0.999
    with pytest.warns(UserWarning, match="show no units that never fail"):
        model = sp.WeibullMixtureCure.fit(x, z, covariates={"alpha": [0]})
    assert model.maximum == "verified"
    assert model.params[2] == 1.0


def test_refusals():
    with pytest.raises(ValueError, match="not available with a Normal"):
        sp.MixtureCure(sp.Normal)
    with pytest.raises(ValueError, match="takes the latency's distribution"):
        sp.MixtureCure("Weibull")
    with pytest.raises(ValueError, match="not a link of a probability"):
        sp.MixtureCure(sp.Weibull, incidence="logistic")
    with pytest.raises(ValueError, match="give incidence only"):
        sp.MixtureCure(sp.Weibull, links={"lfp_p": "probit"})
    with pytest.raises(ValueError, match="built by MixtureCure"):
        MixtureCureFitter(sp.Weibull)
    with pytest.raises(ValueError, match="links\\['alpha'\\] = 'logit'"):
        sp.MixtureCure(sp.Weibull, links={"alpha": "logit"})
    x, c, Z = _simulate(26, 200)
    with pytest.raises(ValueError, match="Unknown parameter"):
        sp.WeibullMixtureCure.fit(x, Z, c=c, covariates={"pi": [0]})
    assert repr(sp.WeibullMixtureCure) == (
        "WeibullMixtureCure: mixture-cure regression fitter "
        "(Weibull latency)"
    )


def test_tests_bootstrap_and_the_rest_of_the_family():
    x, c, Z = _simulate(29, 600)
    model = sp.WeibullMixtureCure.fit(x, Z, c=c)
    # the global test's null is the limited-failure fit without covariates
    res = model.likelihood_ratio_test()
    null = sp.Weibull.fit(x, c=c, lfp=True)
    assert res["df"] == 4
    assert_allclose(res["log_likelihood_null"], -null.neg_ll(), rtol=1e-9)
    # one part's coefficients
    part = model.likelihood_ratio_test("lfp_p")
    held = sp.WeibullMixtureCure.fit(x, Z, c=c, covariates={"alpha": [0, 1]})
    assert part["df"] == 2
    assert_allclose(part["log_likelihood_null"], -held.neg_ll(), rtol=1e-8)
    # the case bootstrap resamples the censored (possibly cured) units
    row = [1.0, 0.0]
    wald = model.cb([50.0, 400.0], row)
    boot = model.cb(
        [50.0, 400.0], row, method="bootstrap", n_boot=40, random_state=1
    )
    assert np.all(np.isfinite(boot))
    assert_allclose(boot, wald, atol=0.03)
    # weights, a penalty and the restricted mean come with the family
    weighted = sp.WeibullMixtureCure.fit(x, Z, c=c, w=np.full(600, 2.0))
    assert_allclose(weighted.params, model.params, rtol=1e-4)
    penalised = sp.WeibullMixtureCure.fit(x, Z, c=c, penalizer=0.05)
    assert np.all(
        np.abs(penalised.params[3:]) <= np.abs(model.params[3:]) + 1e-6
    )
    area = model.rmst(200.0, row)
    t = np.linspace(0.0, 200.0, 4001)
    assert_allclose(area["rmst"], trapezoid(model.sf(t, row), t), rtol=1e-6)


# -- the share that can ever fail at its limit (Rossi) ----------------------


def _rossi():
    from surpyval.datasets import load_rossi_static

    df = load_rossi_static()[["week", "arrest", "fin", "age", "prio"]].copy()
    df["c"] = 1 - df["arrest"]
    return df


@pytest.mark.parametrize(
    "family", ["Weibull", "Exponential", "LogLogistic", "LogNormal"]
)
def test_rossi_cure_at_its_limit_warns_and_refuses_wald_bounds(family):
    # Rossi's follow-up stops at 52 weeks with the survival still falling,
    # so no share that never fails can be told: every family's lfp_p at
    # Z = 0 runs to 1. The fit warns so; its covariance is not positive
    # definite (smallest eigenvalue 0 to rounding for the Weibull, -216 for
    # the Exponential) and says so; the Wald bounds, which came out nan (the
    # Weibull and log-logistic) or out of order (a log-normal B10 lower
    # bound of 21 above a B50 one of 0.3), are refused, naming the
    # likelihood-ratio and bootstrap bounds, which still answer.
    fitter = getattr(sp, family + "MixtureCure")
    with pytest.warns(UserWarning, match="No finite maximum"):
        model = fitter.fit_from_df(
            _rossi(), x_col="week", c_col="c", Z_cols=["fin", "age", "prio"]
        )
    assert model.maximum == "no finite maximum"
    names = list(model.parameter_names)
    assert model.params[names.index("lfp_p")] > 1 - 1e-6
    row = np.array([1.0, 30.0, 2.0])
    words = "No Wald bounds.*lfp_p.*at its limit.*method='lr'"
    with pytest.raises(ValueError, match=words):
        model.cb([20.0, 52.0], row)
    with pytest.raises(ValueError, match=words):
        model.quantile_cb([0.1, 0.5], row)
    with pytest.raises(ValueError, match=words):
        model.param_cb("lfp_p")
    with pytest.raises(ValueError, match=words):
        model.cb([20.0], row, robust=True)
    if family in ("Weibull", "Exponential"):
        with pytest.warns(UserWarning, match="not positive definite"):
            cov = model.covariance()
        # (to rounding: the Weibull's smallest is 6e-19 beside 4e3)
        values = np.linalg.eigvalsh(cov)
        assert values.min() <= 1e-12 * values.max()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lr = model.cb([20.0, 52.0], row, method="lr")
    # The likelihood-ratio bounds are not refused: they answer, a side
    # they cannot find at the limit being nan with their own warning
    # (which sides they find there varies by platform), and a pair found
    # is in order.
    assert lr.shape == (2, 2)
    both = np.all(np.isfinite(lr), axis=-1)
    assert np.all(np.diff(lr[both], axis=-1) > 0)


def _stopped_at(monkeypatch, x=None):
    """Have the search of a fit stop, unproven, at ``x`` (or where it does)."""
    from surpyval.univariate.regression.distributional import fitter

    def stops(fun, verdict, starts, judge):
        res = copy.copy(verdict.res)
        res.x = res.x if x is None else np.array(x)
        res.fun = float(fun(res.x))
        return (
            verdict._replace(
                res=res, maximum="unverified", runaway=[], baseline=()
            ),
            None,
        )

    monkeypatch.setattr(fitter, "_prove", lambda b, f, verdict, *_: verdict)
    monkeypatch.setattr(fitter, "_other_peaks", stops)


def test_a_search_that_stops_below_a_split_has_no_maximum(monkeypatch):
    # Where the log-logistic's search stops on some processors, on a slope,
    # 0.31 above where it does on others: "unverified" said only that. The
    # units split by that share, into those that can fail and those that
    # never do, are 1.4 likelier, and no finite coefficients reach that.
    at = [4.64786, 0.42323, 19.52905, -0.22539, -0.03428, 0.0908]
    _stopped_at(monkeypatch, [*at, -16.41947, -0.8073, -1.21026])
    with pytest.warns(UserWarning, match="No finite maximum.*lfp_p_prio"):
        model = sp.LogLogisticMixtureCure.fit_from_df(
            _rossi(), x_col="week", c_col="c", Z_cols=["fin", "age", "prio"]
        )
    assert model.maximum == "no finite maximum"
    assert model.neg_ll() == pytest.approx(679.828, abs=1e-3)


def test_a_search_that_stops_above_every_split_is_unverified(monkeypatch):
    rng = np.random.default_rng(20261226)
    z = rng.normal(size=300)
    fails = rng.random(300) < 1 / (1 + np.exp(-0.5 - z))
    life = np.where(fails, 10 * rng.weibull(2.0, 300), np.inf)
    x, c = np.minimum(life, 40.0), (life > 40.0).astype(int)
    peak = sp.WeibullMixtureCure.fit(x=x, c=c, Z=z)
    assert peak.maximum in ("verified", "not proven")
    _stopped_at(monkeypatch)
    with pytest.warns(UserWarning, match="did not reach a verified maximum"):
        model = sp.WeibullMixtureCure.fit(x=x, c=c, Z=z)
    assert model.maximum == "unverified"
    assert model.neg_ll() == pytest.approx(peak.neg_ll(), abs=1e-6)


def test_a_well_posed_cure_fit_keeps_its_wald_bounds():
    # The class example: a plateau inside the follow-up, a verified
    # maximum, a positive-definite covariance and Wald bounds as before.
    rng = np.random.default_rng(5)
    lot = rng.binomial(1, 0.5, 600)
    fails = rng.random(600) < np.where(lot == 1, 0.5, 0.2)
    life = 100 * rng.weibull(2.0, 600)
    x = np.where(fails & (life < 400), life, 400.0)
    c = np.where(fails & (life < 400), 0, 1)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = sp.WeibullMixtureCure.fit(x, lot, c=c)
        cov = model.covariance()
        band = model.cb([50.0], [1])
        share = model.param_cb("lfp_p")
    assert model.maximum == "verified"
    assert np.linalg.eigvalsh(cov).min() > 0
    assert band[0, 0] < float(model.sf(50.0, [1])) < band[0, 1]
    assert share[0] < model.params[2] < share[1]


@pytest.fixture(scope="module")
def half_cured():
    """120 units watched to 25, half of which never fail, and the fit,
    which puts the share that does at ``Z = 0`` at 0.568."""
    rng = np.random.default_rng(0)
    Z = rng.normal(size=(120, 1))
    cured = rng.random(120) < 0.5
    life = 10 * rng.weibull(2, 120) * np.exp(-0.3 * Z[:, 0])
    c = (cured | (life > 25)).astype(int)
    x = np.where(c == 1, 25.0, life)
    return x, Z, c, sp.WeibullMixtureCure.fit(x, Z, c=c)


def test_2043_lr_quantile_past_the_share_that_fails(half_cured):
    """It was ``[nan, inf]``. The lower end is the time at which the
    likelihood, maximised with ``ff(t) = p`` held, is below its maximum by
    half the chi-squared critical value: by a likelihood written here."""
    x, Z, c, model = half_cured
    z = Z[:, 0]
    lower, upper = model.quantile_cb(0.6, [[0.0]], method="lr")
    assert upper == np.inf

    def neg_ll(log_a, log_b, g, eta, h):
        alpha, b = np.exp(log_a - g * z), np.exp(log_b)
        H = (x / alpha) ** b
        share = expit(eta + h * z)
        event = np.log(share) + np.log(b / x) + np.log(H) - H
        return -np.sum(np.where(c == 0, event, np.log1p(share * np.expm1(-H))))

    def held(q):
        # (the share at Z = 0 that makes ff(lower) = 0.6)
        share = 0.6 / -np.expm1(-((lower / np.exp(q[0])) ** np.exp(q[1])))
        if not share < 1:
            return 1e10
        return neg_ll(q[0], q[1], q[2], np.log(share / (1 - share)), q[3])

    a, b, share, g, h = model.params
    best = neg_ll(np.log(a), np.log(b), g, np.log(share / (1 - share)), h)
    assert_allclose(best, model.neg_ll(), rtol=1e-10)
    start = [np.log(a), np.log(b), g, h]
    tight = {"xatol": 1e-9, "fatol": 1e-11, "maxiter": 4000}
    res = minimize(held, start, method="Nelder-Mead", options=tight)
    assert_allclose(2 * (res.fun - best), stats.chi2.ppf(0.95, 1), rtol=1e-6)
    # each side alone, and a p that no fit of the region reaches
    one = model.quantile_cb(
        0.6, [[0.0]], method="lr", bound="lower", alpha_ci=0.025
    )
    assert_allclose(one, lower, rtol=1e-8)
    assert np.all(np.isposinf(model.quantile_cb(0.9, [[0.0]], method="lr")))


def test_2043_wald_quantile_past_the_share_that_fails(half_cured):
    """It was ``[nan, nan]`` with no warning; a limited failure
    population's is infinite, with one."""
    *_, model = half_cured
    with pytest.warns(UserWarning, match="the share of units that can ever"):
        cb = model.quantile_cb([0.3, 0.6], [[0.0]] * 2)
    assert np.all(np.isfinite(cb[0])) and np.all(np.isposinf(cb[1]))
    for bound in ("lower", "upper"):
        assert np.isposinf(model.quantile_cb(0.9, [[0.0]], bound=bound))


@pytest.mark.parametrize("fault", [None, "jump", "unsettled"])
def test_2043_a_quantile_read_from_a_band_that_jumps_is_not_confirmed(fault):
    # A search that stops short leaves the band on ff with a jump, which the
    # root search takes for its crossing: a bound was 1,080,197 where the
    # region reaches 1,034,000, with no warning. So is a band that is not
    # confirmed at a point the root search asked for, whatever its last one.
    from types import SimpleNamespace

    from surpyval.univariate.regression import _likelihood_ratio as lr

    asked = []

    def band(t, row, on, crit, want):
        asked.append(float(t[0]))
        top = -np.expm1(-t / 50.0)
        if fault == "jump":
            top = np.where(t < 100.0, 0.9 * top, top)
        # (one point of the bracket, not the last)
        unsure = [0] if fault == "unsettled" and len(asked) == 2 else []
        return np.zeros(1), top, [], unsure

    search = SimpleNamespace(
        band=band,
        dist=sp.Weibull,
        fitted=SimpleNamespace(data=SimpleNamespace(x=np.array([60.0]))),
    )
    p = 0.85 if fault == "jump" else 0.8
    bound, failed, unsettled, beyond = lr._quantile_from_band(
        search, p, np.zeros((1, 1)), 3.84, False
    )
    assert not failed and unsettled == (fault is not None)
    assert (beyond is not None) == (fault == "jump")
    exact = 100.0 if fault == "jump" else -50 * np.log(0.2)
    assert bound == pytest.approx(exact, rel=1e-3 if fault == "jump" else 1e-7)


@pytest.mark.parametrize("found", ["short", "infinite"])
def test_2043_a_quantile_bound_short_of_its_region_is_moved_out(
    half_cured, monkeypatch, found
):
    # A refit with the quantile held at the bound read from the band on ff
    # shows that it is short, and follows the region out to its edge.
    from surpyval.univariate.regression import _likelihood_ratio as lr

    model = half_cured[-1]
    row, p = [[0.0]], np.ravel(model.ff(1e9, [[0.0]]))[0] + 0.05
    right = model.quantile_cb(p, row, bound="lower", method="lr")
    assert np.isfinite(right)
    wrong = np.inf if found == "infinite" else 1.3 * np.ravel(right)[0]
    monkeypatch.setattr(
        lr, "_quantile_from_band", lambda *a: (wrong, False, False, None)
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        moved = model.quantile_cb(p, row, bound="lower", method="lr")
    assert_allclose(moved, right, rtol=1e-4)


def _simulated_cure(seed):
    """A fit of 20 to 150 units, some of them cured, by its seed."""
    rng = np.random.default_rng(seed)
    n = int(rng.integers(20, 150))
    z, share = rng.normal(size=n), rng.uniform(0.2, 0.8)
    b = rng.uniform(0.7, 3.5)
    life = rng.choice([1e-3, 10, 1e5]) * np.exp(-0.3 * z) * rng.weibull(b, n)
    end = np.quantile(life, rng.uniform(0.8, 1.0)) * 1.02
    c = ((rng.random(n) > share) | (life > end)).astype(int)
    return sp.WeibullMixtureCure.fit(
        np.where(c == 1, end, life), z[:, None], c=c
    )


def test_2043_a_quantile_bound_where_the_band_jumps():
    # The band on ff jumps from 0.846 to 0.857 near 1,080,197, which was
    # returned as the bound with no warning.
    model = _simulated_cure([201, 8, 0])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        bound = model.quantile_cb(
            0.85, [[0.44]], alpha_ci=0.1, bound="lower", method="lr"
        )
    # Parameters in the region (a drop of 1.579 for 1.6424) reach 0.85 at
    # 1,047,791, so the bound is below that.
    assert_allclose(bound, 1_032_104, rtol=1e-4)


def test_2043_a_quantile_bound_with_another_part_of_the_region_is_warned():
    # Parameters in the region reach 0.985 at 4,329,639, on a part of it
    # that some of the band's searches meet. The refits follow the other
    # part (to 17,319,739 or 26,569,691, by the build and its threads).
    model = _simulated_cure([101, 0, 0])
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        bound = model.quantile_cb(
            0.985, [[-0.25]], alpha_ci=0.05, bound="lower", method="lr"
        )
    said = any("not confirmed" in str(r.message) for r in rec)
    assert said or np.ravel(bound)[0] <= 4_329_639


@pytest.mark.parametrize("beyond", ["agrees", "other part"])
def test_2043_a_refit_clears_a_jump_only_where_it_reaches_the_bands_point(
    half_cured, monkeypatch, beyond
):
    # A refit that agrees with the bound cleared the warning of a jump, where
    # the band had met another part of the region: 26,569,691 with no word,
    # where the region reaches below 4,400,000.
    from types import SimpleNamespace

    from surpyval.univariate.parametric import _function_check
    from surpyval.univariate.regression import _likelihood_ratio as lr

    model = half_cured[-1]
    p, best = 0.8, float(model.neg_ll())
    held = {"at": 20.0, "crit": stats.chi2.ppf(0.9, 1)}

    def problem(model, on, level, row):
        """Refits whose region ends at 20 for ``p``; at another level the
        time asked for is in it (or not)."""

        class Refits:
            def hold(self, value):
                drop = held["crit"] + 5 * np.log(held["at"] / value)
                if level != p:
                    drop = held["crit"] * (1 if beyond == "agrees" else 2)
                return SimpleNamespace(neg_ll=best + drop / 2)

        return Refits()

    monkeypatch.setattr(_function_check, "regression_problem", problem)

    def ask(found):
        monkeypatch.setattr(
            lr,
            "_quantile_from_band",
            lambda *a: (found, False, True, (found, 0.9)),
        )
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            got = model.quantile_cb(p, [[0.0]], bound="lower", method="lr")
        return np.ravel(got)[0], any(
            "confirmed" in str(r.message) for r in rec
        )

    # left where it was: it warns, whatever the refit says of it
    assert ask(20.0) == (20.0, True)
    # moved: it warns unless the band's own point is in the region too
    bound, warned = ask(24.0)
    assert bound == pytest.approx(20.0, rel=1e-6)
    assert warned == (beyond == "other part")
