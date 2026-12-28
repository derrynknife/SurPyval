"""Likelihood-ratio bounds of the parametric regression models (#583).

``cb(method="lr")`` and ``param_cb(method="lr")`` of a
``ParametricRegressionModel`` are the univariate models' likelihood-ratio
bounds over all the regression model's parameters: a bound is the extreme
of the function at the covariates asked for over the region
``{theta : 2[nll(theta) - nll_hat] <= chi2_1}``, which is where the
function's profile deviance reaches the critical value. The tests check
that against a profile computed here, independently of the searches, on
the accelerated life test of #583; the coverage at its use condition is
in ``calibration/test_coverage_regression.py``.
"""

import warnings

import numpy as np
import pytest
from scipy.optimize import minimize
from scipy.stats import chi2

import surpyval as sp
from surpyval import (
    AcceleratedLife,
    Weibull,
    WeibullAFT,
    WeibullPH,
    life_models,
)
from surpyval.tests._helpers import lift_weibull_ah_lr_gap

# The #583 design: Arrhenius in temperature, a power law in voltage, a
# Weibull shape of 2.2; 85/105/125 C by 450/500 V, 12 units a cell, 3000 h.
K_BOLTZMANN = 8.617e-5
A_TRUE = 0.7 / K_BOLTZMANN
USE = np.array([[45.0 + 273.15, 400.0]])
FIVE_YEARS = 5 * 8760.0


def _alt_data(seed=583):
    rng = np.random.default_rng(seed)
    T, V = np.meshgrid(
        np.array([85.0, 105.0, 125.0]) + 273.15, [450.0, 500.0], indexing="ij"
    )
    Z = np.repeat(np.column_stack([T.ravel(), V.ravel()]), 12, axis=0)
    life = 118.0 * np.exp(A_TRUE / Z[:, 0]) * Z[:, 1] ** -3.0
    t = life * rng.weibull(2.2, len(Z))
    return np.minimum(t, 3000.0), (t > 3000.0).astype(int), Z


@pytest.fixture(scope="module")
def alt():
    x, c, Z = _alt_data()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = AcceleratedLife(Weibull, life_models.PowerExponential).fit(
            x, Z=Z, c=c
        )
    return model


def _sf_profile_deviance(model, x, z, s):
    """The profile deviance of ``sf(x, z) = s``: the least negative
    log-likelihood of the Weibull power-exponential model with that
    survival, over (beta, a, n), with ``c`` the value that gives it."""
    T, V = z
    w = -np.log(s)

    def nll(v):
        beta, a, n = np.exp(v[0]), v[1], v[2]
        # sf = exp(-(x / L)^beta): L = x / w^(1 / beta), L = c e^(a/T) V^n
        log_c = np.log(x) - np.log(w) / beta - a / T - n * np.log(V)
        theta = [1.0, beta, np.exp(log_c), a, n]
        return float(model.model.neg_ll(model.data, *theta))

    p = np.asarray(model.params, dtype=float)
    v = np.array([np.log(p[1]), p[3], p[4]])
    # Nelder-Mead from the estimate, restarted until it stops moving
    best = np.inf
    for _ in range(5):
        res = minimize(nll, v, method="Nelder-Mead", options=_NM)
        if not res.fun < best - 1e-10:
            break
        best, v = res.fun, res.x
    return 2.0 * (best - model._neg_ll)


_NM = {"xatol": 1e-9, "fatol": 1e-11, "maxiter": 20000, "maxfev": 20000}


def test_583_cb_lr_bound_is_where_the_profile_deviance_is_chi2(alt):
    lo, hi = alt.cb(FIVE_YEARS, USE, alpha_ci=0.1, method="lr")
    crit = chi2.ppf(0.9, 1)
    assert lo < alt.sf(FIVE_YEARS, USE) < hi
    for bound in (lo, hi):
        dev = _sf_profile_deviance(alt, FIVE_YEARS, USE[0], bound)
        assert dev == pytest.approx(crit, abs=2e-4)


def test_583_param_cb_lr_bound_is_where_the_profile_deviance_is_chi2(alt):
    lo, hi = alt.param_cb("n", alpha_ci=0.1, method="lr")
    crit = chi2.ppf(0.9, 1)
    x, c, Z = _alt_data()
    fitter = AcceleratedLife(Weibull, life_models.PowerExponential)
    for bound in (lo, hi):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            profile = fitter.fit(x, Z=Z, c=c, fixed={"n": bound})
        dev = 2.0 * (profile._neg_ll - alt._neg_ll)
        assert dev == pytest.approx(crit, abs=1e-4)
    assert lo < alt.params[4] < hi


def test_583_the_aft_form_of_the_model_gives_the_same_lr_bounds(alt):
    # WeibullAFT on [1/T, log V] is the same model (the issue found the
    # same estimate and Wald bands): the likelihood region, and so its
    # bounds, do not depend on the parameterisation. (The calibration
    # study fits it in this form, twenty times as fast.)
    x, c, Z = _alt_data()

    def terms(Z):
        return np.column_stack([1.0 / Z[:, 0], np.log(Z[:, 1])])

    aft = WeibullAFT.fit(x, Z=terms(Z), c=c)
    np.testing.assert_allclose(
        aft.cb(FIVE_YEARS, terms(USE), alpha_ci=0.1, method="lr"),
        alt.cb(FIVE_YEARS, USE, alpha_ci=0.1, method="lr"),
        rtol=1e-6,
    )
    # n = -coef_1
    np.testing.assert_allclose(
        -aft.param_cb("coef_1", alpha_ci=0.1, method="lr")[::-1],
        alt.param_cb("n", alpha_ci=0.1, method="lr"),
        rtol=1e-5,
    )


def test_583_lr_is_an_option_and_wald_stays_the_default(alt):
    wald = alt.cb(FIVE_YEARS, USE, alpha_ci=0.1)
    assert np.array_equal(
        wald, alt.cb(FIVE_YEARS, USE, alpha_ci=0.1, method="wald")
    )
    lr = alt.cb(FIVE_YEARS, USE, alpha_ci=0.1, method="LR")
    assert not np.allclose(wald, lr)
    # The aliases of the univariate method
    for name in ("likelihood", "likelihood-ratio", "profile"):
        assert np.array_equal(
            lr, alt.cb(FIVE_YEARS, USE, alpha_ci=0.1, method=name)
        )
    with pytest.raises(ValueError, match="method"):
        alt.cb(FIVE_YEARS, USE, method="boot")
    with pytest.raises(ValueError, match="method"):
        alt.param_cb("n", method="boot")


def test_583_the_sf_ff_and_Hf_bounds_are_one_bound(alt):
    sf = alt.cb(FIVE_YEARS, USE, alpha_ci=0.1, method="lr")
    ff = alt.cb(FIVE_YEARS, USE, alpha_ci=0.1, on="ff", method="lr")
    Hf = alt.cb(FIVE_YEARS, USE, alpha_ci=0.1, on="Hf", method="lr")
    np.testing.assert_allclose(ff, 1.0 - sf[::-1], rtol=1e-12)
    np.testing.assert_allclose(Hf, -np.log(sf[::-1]), rtol=1e-10)


def test_583_one_sided_bounds_are_the_two_sided_ends_at_twice_alpha(alt):
    two = alt.cb(FIVE_YEARS, USE, alpha_ci=0.2, method="lr")
    lower = alt.cb(FIVE_YEARS, USE, alpha_ci=0.1, bound="lower", method="lr")
    upper = alt.cb(FIVE_YEARS, USE, alpha_ci=0.1, bound="upper", method="lr")
    assert lower == two[0] and upper == two[1]
    two_n = alt.param_cb("n", alpha_ci=0.2, method="lr")
    lower_n = alt.param_cb("n", alpha_ci=0.1, bound="lower", method="lr")
    assert lower_n.shape == (1,) and lower_n[0] == two_n[0]


def test_583_shapes_rows_and_below_the_support(alt):
    x = np.array([-1.0, 1000.0, FIVE_YEARS])
    rows = np.array([[358.15, 450.0], [378.15, 475.0], USE[0]])
    band = alt.cb(x, rows, alpha_ci=0.1, method="lr")
    assert band.shape == (3, 2)
    # Below the support nothing has happened yet: the bound is sf = 1.
    assert np.array_equal(band[0], [1.0, 1.0])
    # Each row's bound is the bound at that row alone.
    alone = alt.cb(x[2], rows[2], alpha_ci=0.1, method="lr")
    np.testing.assert_allclose(band[2], alone, rtol=1e-12)
    est = alt.sf(x[1:], rows[1:])
    assert np.all((band[1:, 0] < est) & (est < band[1:, 1]))
    # One row for every time
    assert alt.cb(x[1:], USE, method="lr", bound="lower").shape == (2,)


def test_583_param_cb_lr_respects_the_parameter_space(alt):
    # The life model's constant c is positive: the profile interval stays
    # positive, and so (on the log scale, #655) does the Wald one, which
    # went below zero with a standard error ten times the estimate.
    lo, hi = alt.param_cb("c", alpha_ci=0.1, method="lr")
    assert 0.0 < lo < alt.params[2] < hi
    wald = alt.param_cb("c", alpha_ci=0.1)
    assert 0.0 < wald[0] < alt.params[2] < wald[1]


@pytest.mark.parametrize("fitter", [WeibullPH, WeibullAFT])
def test_583_lr_bounds_of_the_log_linear_families(fitter):
    # A centred fit (#463): the bounds are searched in the centred
    # parameters, the parameters' intervals in the reported ones.
    rng = np.random.default_rng(1)
    Z = rng.uniform(5.0, 7.0, size=(60, 1))
    x = 10.0 * np.exp(-0.5 * (Z[:, 0] - 6.0)) * rng.weibull(1.5, 60)
    model = fitter.fit(x, Z=Z)
    assert model._fit_centring is not None
    crit = chi2.ppf(0.95, 1)
    lo, hi = model.param_cb("coef_0", method="lr")
    for bound in (lo, hi):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            profile = fitter.fit(x, Z=Z, fixed={"coef_0": bound})
        dev = 2.0 * (profile._neg_ll - model._neg_ll)
        assert dev == pytest.approx(crit, abs=1e-4)
    band = model.cb([5.0, 10.0], [[6.0], [9.0]], method="lr")
    est = model.sf([5.0, 10.0], [[6.0], [9.0]])
    assert np.all((band[:, 0] < est) & (est < band[:, 1]))
    rates = model.cb([5.0, 10.0], [6.0], on="hf", method="lr")
    assert np.all(rates > 0) and np.all(rates[:, 0] < rates[:, 1])


def test_583_lr_bounds_of_a_fixed_parameter_and_a_restored_model(alt):
    x, c, Z = _alt_data()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = WeibullPH.fit(x, Z=Z / 100.0, c=c, fixed={"beta": 2.0})
    assert np.array_equal(
        model.param_cb("beta", method="lr"), np.array([2.0, 2.0])
    )
    lo, hi = model.param_cb("coef_0", method="lr")
    assert lo < model.params[2] < hi
    restored = type(model).from_dict(model.to_dict())
    with pytest.raises(ValueError, match="data"):
        restored.cb(100.0, Z[0] / 100.0, method="lr")
    with pytest.raises(ValueError, match="data"):
        restored.param_cb("coef_0", method="lr")
    # The Wald bounds still come from the stored covariance.
    assert np.all(np.isfinite(restored.cb(100.0, Z[0] / 100.0)))


def test_583_a_bound_on_the_additive_hazards_model():
    # (On an Exponential baseline: the others refuse method='lr', a
    # documented gap, test_additive_lr_gap.py.)
    rng = np.random.default_rng(3)
    Z = rng.uniform(0, 1, size=(80, 1))
    x = rng.weibull(1.5, 80) * 10.0 / (1.0 + Z[:, 0])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sp.ExponentialAH.fit(x, Z=Z)
    band = model.cb([2.0, 8.0], [0.5], method="lr")
    est = model.sf([2.0, 8.0], [0.5])
    assert np.all((band[:, 0] < est) & (est < band[:, 1]))


# -- quantile_cb -------------------------------------------------------------
def test_583_quantile_cb_wald_is_the_delta_method_on_the_log_quantile(alt):
    # log t_p = log c + a / T + n log V + log(-log(1 - p)) / beta
    T, V = USE[0]

    def log_tp(theta):
        beta, c, a, n = theta[1], theta[2], theta[3], theta[4]
        life = np.log(c) + a / T + n * np.log(V)
        return life + np.log(-np.log(0.9)) / beta

    theta = np.asarray(alt.params, dtype=float)
    cov = alt.covariance()
    grad = np.empty(len(theta))
    for j in range(len(theta)):
        h = 1e-6 * max(1.0, abs(theta[j]))
        up, down = theta.copy(), theta.copy()
        up[j] += h
        down[j] -= h
        grad[j] = (log_tp(up) - log_tp(down)) / (2 * h)
    se = np.sqrt(grad @ cov @ grad)
    z = 1.6448536269514722
    expected = np.exp(log_tp(theta) + np.array([-z, z]) * se)
    got = alt.quantile_cb(0.1, USE, alpha_ci=0.1)
    np.testing.assert_allclose(got, expected, rtol=1e-5)
    assert got[0] < alt.qf(0.1, USE) < got[1]


def test_583_quantile_cb_lr_is_the_sf_band_inverted(alt):
    # t_p <= T exactly when F(T) >= p: the likelihood-ratio bounds on the
    # B10 life are the times at which the likelihood-ratio band on sf is
    # 0.9, and they come from the same region.
    lo, hi = alt.quantile_cb(0.1, USE, alpha_ci=0.1, method="lr")
    assert lo < alt.qf(0.1, USE) < hi
    assert alt.cb(lo, USE, alpha_ci=0.1, method="lr")[0] == pytest.approx(
        0.9, abs=1e-6
    )
    assert alt.cb(hi, USE, alpha_ci=0.1, method="lr")[1] == pytest.approx(
        0.9, abs=1e-6
    )


def test_583_quantile_cb_shapes_options_and_sides(alt):
    rows = np.array([[358.15, 450.0], USE[0]])
    assert alt.quantile_cb([0.1, 0.5], rows).shape == (2, 2)
    assert alt.quantile_cb([0.1, 0.5], USE, bound="lower").shape == (2,)
    assert np.ndim(alt.quantile_cb(0.1, USE, bound="upper")) == 0
    two = alt.quantile_cb(0.5, USE, alpha_ci=0.2, method="lr")
    upper = alt.quantile_cb(0.5, USE, alpha_ci=0.1, bound="upper", method="lr")
    assert upper == two[1]
    with pytest.raises(ValueError, match="method"):
        alt.quantile_cb(0.1, USE, method="boot")


@pytest.mark.parametrize("method", ["wald", "lr"])
def test_710_quantile_cb_outside_unit_interval_is_nan(alt, method):
    # As the univariate models (#626): NaN with one warning naming
    # quantile_cb for p outside (0, 1), NaN in silence for a missing p,
    # and the other p bounded as on their own; it raised.
    p = [0.1, 1.5, np.nan, 0.0, 1.0]
    with pytest.warns(UserWarning, match="quantile_cb: 3 of the 5") as rec:
        got = alt.quantile_cb(p, USE, alpha_ci=0.1, method=method)
    assert len(rec) == 1
    assert got.shape == (5, 2)
    assert np.isnan(got[1:]).all()
    np.testing.assert_array_equal(
        got[0], alt.quantile_cb(0.1, USE, alpha_ci=0.1, method=method)
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert np.isnan(alt.quantile_cb(np.nan, USE, bound="lower"))
    with pytest.warns(UserWarning, match="1 of the 1"):
        one = alt.quantile_cb(1.0, np.vstack([USE, USE]), bound="upper")
    assert one.shape == (2,) and np.isnan(one).all()


@pytest.mark.parametrize("fitter", [WeibullPH, sp.LogNormalAFT])
def test_583_quantile_cb_of_a_centred_fit(fitter):
    rng = np.random.default_rng(1)
    Z = rng.uniform(5.0, 7.0, size=(60, 1))
    x = 10.0 * np.exp(-0.5 * (Z[:, 0] - 6.0)) * rng.weibull(1.5, 60)
    model = fitter.fit(x, Z=Z)
    q = model.qf([0.1, 0.5], [[6.0], [9.0]])
    for method in ("wald", "lr"):
        b = model.quantile_cb([0.1, 0.5], [[6.0], [9.0]], method=method)
        assert np.all((b[:, 0] < q) & (q < b[:, 1]))


def test_583_a_model_with_searches_kept_pickles(alt):
    # The searches are kept on the model (#573: fitted models pickle).
    import pickle

    alt.cb(FIVE_YEARS, USE, alpha_ci=0.1, method="lr")
    restored = pickle.loads(pickle.dumps(alt))
    np.testing.assert_array_equal(
        restored.cb(FIVE_YEARS, USE, alpha_ci=0.1, method="lr"),
        alt.cb(FIVE_YEARS, USE, alpha_ci=0.1, method="lr"),
    )


# -- cb_tvc (#617) -----------------------------------------------------------
@pytest.fixture(scope="module")
def ph():
    rng = np.random.default_rng(0)
    Z = rng.uniform(0, 1, (200, 1))
    x = 100 * rng.weibull(2, 200) * np.exp(-0.5 * Z[:, 0])
    return WeibullPH.fit(x, Z)


def _schedule_profile_deviance(model, t, s):
    """The profile deviance of the survival ``s`` at ``t`` along the step
    schedule Z = 0 on [0, 30), 1 after, for a Weibull PH model: its
    cumulative hazard there is ``alpha^-beta [30^beta + e^b0 (t^beta -
    30^beta)]``, so ``alpha`` is the value that gives ``-log s`` for each
    ``(beta, b0)``, over which the likelihood is maximised."""
    w = -np.log(s)

    def nll(v):
        beta, b0 = np.exp(v[0]), v[1]
        total = 30.0**beta + np.exp(b0) * (t**beta - 30.0**beta)
        alpha = (total / w) ** (1.0 / beta)
        return float(model.model.neg_ll(model.data, alpha, beta, b0))

    p = np.asarray(model.params, dtype=float)
    v = np.array([np.log(p[1]), p[2]])
    best = np.inf
    for _ in range(5):
        res = minimize(nll, v, method="Nelder-Mead", options=_NM)
        if not res.fun < best - 1e-10:
            break
        best, v = res.fun, res.x
    return 2.0 * (best - model._neg_ll)


def test_617_cb_tvc_lr_bound_is_where_the_profile_deviance_is_chi2(ph):
    schedule = np.array([[0.0], [1.0]])
    lo, hi = ph.cb_tvc(60.0, schedule, xl=[0.0, 30.0], method="lr")
    crit = chi2.ppf(0.95, 1)
    assert lo < ph.sf_tvc(60.0, schedule, xl=[0.0, 30.0]) < hi
    for bound in (lo, hi):
        dev = _schedule_profile_deviance(ph, 60.0, bound)
        assert dev == pytest.approx(crit, abs=2e-4)


def test_617_cb_tvc_lr_along_a_constant_path_is_cb_lr(ph):
    flat = sp.CovariatePath.from_points([0], [0.5])
    t = np.array([40.0, 80.0])
    np.testing.assert_allclose(
        ph.cb_tvc(t, flat, method="lr"),
        ph.cb(t, [0.5], method="lr"),
        rtol=1e-10,
    )
    np.testing.assert_allclose(
        ph.cb_tvc(t, flat, on="Hf", bound="upper", method="lr"),
        ph.cb(t, [0.5], on="Hf", bound="upper", method="lr"),
        rtol=1e-10,
    )


def test_617_cb_tvc_lr_is_an_option_with_the_shapes_of_wald(ph):
    ramp = sp.CovariatePath.from_points([0, 50], [0.0, 1.0])
    t = np.array([0.0, 40.0, 80.0])
    wald = ph.cb_tvc(t, ramp)
    assert np.array_equal(wald, ph.cb_tvc(t, ramp, method="wald"))
    lr = ph.cb_tvc(t, ramp, method="likelihood")
    assert lr.shape == wald.shape == (3, 2)
    # Nothing has happened at 0: the bound is the estimate, as Wald's.
    assert np.array_equal(lr[0], [1.0, 1.0])
    est = ph.sf_tvc(t[1:], ramp)
    assert np.all((lr[1:, 0] < est) & (est < lr[1:, 1]))
    # Close to Wald's on this well-determined fit, and not the same.
    np.testing.assert_allclose(lr, wald, rtol=0.02)
    assert not np.allclose(lr, wald, rtol=1e-6)
    # The sf, ff and Hf bounds are one bound.
    ff = ph.cb_tvc(t[1:], ramp, on="ff", method="lr")
    np.testing.assert_allclose(ff, 1.0 - lr[1:, ::-1], rtol=1e-12)
    # Conditional on survival to 30: certain to there.
    given = ph.cb_tvc([20.0, 60.0], ramp, given=30.0, method="lr")
    assert np.array_equal(given[0], [1.0, 1.0])
    est = ph.sf_tvc(60.0, ramp, given=30.0)
    assert given[1, 0] < est < given[1, 1]
    assert ph.cb_tvc(80.0, ramp, bound="lower", method="lr").shape == ()
    with pytest.raises(ValueError, match="method"):
        ph.cb_tvc(t, ramp, method="boot")


# -- ray tracing on a curved region (#617) -----------------------------------
def _one_failure_reference_group(seed=2):
    """A Weibull PH fit with a binary covariate whose reference group (25
    units) has a single failure, and the other (15 units) several: the
    coefficient rests on one failure, and its likelihood region is far
    from an ellipsoid."""
    rng = np.random.default_rng(seed)
    Z = np.r_[np.zeros(25), np.ones(15)][:, None]
    while True:
        t = 10 * rng.weibull(1.5, 40) * np.exp(-Z[:, 0])
        c = (t > 4.0).astype(int)
        events = c == 0
        if events[:25].sum() == 1 and events[25:].sum() >= 4:
            break
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return WeibullPH.fit(np.minimum(t, 4.0), Z=Z, c=c)


def _ph_profile_deviance(model, x, z, s, starts):
    """The profile deviance of ``sf(x, z) = s`` of a Weibull PH model:
    ``alpha`` solved from ``(x / alpha)^beta e^(b z) = -log s``, the
    likelihood maximised over ``(log beta, b)`` by Nelder-Mead from each
    of ``starts``."""
    w = -np.log(s)

    def nll(v):
        beta, b = np.exp(v[0]), v[1]
        alpha = x * (np.exp(b * z) / w) ** (1.0 / beta)
        value = float(model.model.neg_ll(model.data, alpha, beta, b))
        return value if np.isfinite(value) else 1e300

    best = np.inf
    with np.errstate(all="ignore"):
        for v in starts:
            for _ in range(2):
                v = minimize(nll, v, method="Nelder-Mead", options=_NM).x
            best = min(best, nll(v))
    return 2.0 * (best - model._neg_ll)


def test_617_ray_traced_bounds_on_a_curved_region_are_its_extremes():
    # The issue's open question: the regression bounds are found from the
    # region traced along rays in the Wald metric, checked as the
    # univariate searches' are. On a region far from an ellipsoid (the
    # Wald band [4.8e-5, 0.938] against [1.3e-4, 0.966] here) each bound
    # is where the profile deviance, found here independently from a
    # spread of starts, reaches the critical value, and no value further
    # out is in the region. (A sweep of such fits, and of #583's design
    # with 6 to 22 failures, found none beyond, to 1e-10.)
    model = _one_failure_reference_group()
    crit = chi2.ppf(0.95, 1)
    x, z = 8.0, 0.0
    lo, hi = model.cb(x, [z], method="lr")
    wald = model.cb(x, [z])
    assert lo > 2 * wald[0] and hi - wald[1] > 0.02
    p = np.asarray(model.params, dtype=float)
    rng = np.random.default_rng(0)
    base = np.array([np.log(p[1]), p[2]])
    starts = [base] + [base + rng.normal(0, [0.4, 2.0]) for _ in range(4)]
    for bound, side in ((lo, -1.0), (hi, 1.0)):
        logit = np.log(bound / (1.0 - bound))
        assert _ph_profile_deviance(
            model, x, z, bound, starts
        ) == pytest.approx(crit, abs=1e-6)
        for beyond in (1e-3, 0.1, 1.0, 5.0):
            s = 1.0 / (1.0 + np.exp(-(logit + side * beyond)))
            assert _ph_profile_deviance(model, x, z, s, starts) > crit


def test_617_wald_bound_of_a_constant_smaller_than_the_difference_step():
    # #583's design with the test stopped at 1000 h (22 failures): the
    # life model's constant c is 6.3e-9, below the delta method's
    # difference step of 6e-8, which stepped it negative and gave a
    # silent [nan, nan] Wald bound.
    rng = np.random.default_rng(1)
    T, V = np.meshgrid(
        np.array([85.0, 105.0, 125.0]) + 273.15, [450.0, 500.0], indexing="ij"
    )
    Z = np.repeat(np.column_stack([T.ravel(), V.ravel()]), 12, axis=0)
    life = 118.0 * np.exp(A_TRUE / Z[:, 0]) * Z[:, 1] ** -3.0
    t = life * rng.weibull(2.2, len(Z))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = AcceleratedLife(Weibull, life_models.PowerExponential).fit(
            np.minimum(t, 1000.0), Z=Z, c=(t > 1000.0).astype(int)
        )
    assert model.params[2] < 1e-8
    est = model.sf(FIVE_YEARS, USE)
    for on, value in (("sf", est), ("Hf", -np.log(est))):
        lo, hi = model.cb(FIVE_YEARS, USE, alpha_ci=0.1, on=on)
        assert lo < value < hi
    lo, hi = model.quantile_cb(0.1, USE, alpha_ci=0.1)
    assert lo < model.qf(0.1, USE) < hi


def test_837_additive_hazards_bound_reaches_the_edge_of_the_support(
    monkeypatch,
):
    # The likelihood-ratio region of an additive hazards model is cut off
    # where its support limit binds (H >= 0 at the observations, #828).
    # The searches stepped into the undefined likelihood beyond it, and
    # the line back to the estimate crossed it, so coef_1's 99% lower
    # bound (-0.0188) came out inside its 95% one. Held to the support,
    # both are where the deviance reaches crit with that limit active:
    # -0.02651 and -0.04187 by a brute-force constrained search. (A test
    # of the search engine: WeibullAH refuses method='lr' to users.)
    from surpyval.tests.conformance.registry import CASE_BY_NAME

    lift_weibull_ah_lr_gap(monkeypatch)
    case = CASE_BY_NAME["WeibullAH"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = case.fit(case.data())
        b95 = model.param_cb("coef_1", alpha_ci=0.05, method="lr")
        b99 = model.param_cb("coef_1", alpha_ci=0.01, method="lr")
    np.testing.assert_allclose(
        [b95[0], b99[0]], [-0.02651, -0.04187], atol=2e-5
    )
    assert b99[0] < b95[0] and b99[1] > b95[1]


def _frailty_at_its_boundary():
    # A frailty variance estimated at its boundary of 0 (no frailty in the
    # data), given a covariance with a variance for it, as a model may
    # carry: its search coordinate's slope there is 0.
    from surpyval import Frailty
    from surpyval.tests.univariate.regression.test_frailty_laplace_families import (  # noqa: E501
        grouped,
    )

    x, Z, c, g = grouped(3, "inverse_gaussian", 0.0, G=50)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = Frailty(Weibull, family="inverse_gaussian").fit(
            x, Z=Z, c=c, groups=g
        )
        ph = WeibullPH.fit(x, Z=Z, c=c)
    assert model.theta == 0.0
    region = model._lr_region()
    k = len(region.params)
    cov = np.zeros((k, k))
    cov[:-1, :-1] = ph.covariance()
    cov[-1, -1] = 0.01
    region.hess_inv = cov
    return model, region


def test_a_parameter_on_the_edge_of_its_space_has_no_wald_scale():
    # Its Wald standard error in the log coordinate divided by that slope
    # of 0 (ZeroDivisionError, #1574). It has the edge coordinate
    # (``_LRCoord``), in which its Wald variance is no scale: 1 a unit,
    # the likelihood's own scale there.
    model, region = _frailty_at_its_boundary()
    idx = len(region.params) - 1
    coords, _ = region._lr_coords()
    assert coords[idx].held and coords[idx].from_u(coords[idx].ends[0]) == 0
    assert region._lr_wald_sd_u(coords, [idx], region.params)[0] == 1.0


def test_a_parameter_on_the_edge_of_its_space_crosses_where_its_profile_does():
    # #1575: the interval was [0, inf], the side search not leaving the
    # edge (the log coordinate's slope there is the estimate, 0).
    # The profile deviance at theta = 0.1 is 7.356, above the 95% critical
    # value (3.841, checked against scripts/refactor/lr_reference.py), so
    # the upper end is below 0.1.
    model, region = _frailty_at_its_boundary()
    idx = len(region.params) - 1
    nll_hat = region._lr_neg_ll(np.asarray(region.params, dtype=float))
    dev = 2.0 * (region._profile_neg_ll(idx, 0.1) - nll_hat)
    assert dev == pytest.approx(7.356089, abs=1e-5)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lo, hi = model.param_cb("theta", alpha_ci=0.05, method="lr")
    # The first crossing (scripts/refactor/lr_reference.py): 0.0501820117
    assert lo == 0.0 and hi == pytest.approx(0.05018201171560214, rel=1e-6)


# Frailty variances estimated on the edge of their space (0): each
# interval is the first crossing of the profile deviance, which
# scripts/refactor/lr_reference.py puts within 1.3e-10 of the critical
# value at each end (dev's ends were short: the profile there was 0.007
# to 1.03 below it).
@pytest.mark.parametrize(
    "name, alpha, param, lo, hi",
    [
        # dev (-1.54328, -0.18466)
        ("WeibullFrailty", 0.05, "coef_1", -1.5439321112681, -0.1736383755029),
        # dev (-1.76941, 0.02544)
        ("WeibullFrailty", 0.01, "coef_1", -1.8307330365158, 0.1488365836903),
        # dev lower 8.55212
        ("WeibullFrailty", 0.01, "alpha", 8.5395560636249, 16.728509899364),
        # dev (-1.70903, 0.06330)
        ("GammaFrailty", 0.01, "coef_1", -1.7339045407316, 0.1525504538093),
        # dev (-1.21091, 0.46883)
        ("ExponentialFrailty", 0.01, "coef_1", -1.2146337953107, 0.4919806047),
        # dev lower 1.89775 (#1578)
        ("LogNormalFrailty", 0.05, "mu", 1.8970750197994, 2.5868382752817),
        # dev (-1.39709, -0.07435) (#1578)
        ("LogNormalFrailty", 0.05, "coef_1", -1.4067250846664, -0.0739819965),
    ],
)
def test_a_frailty_variance_on_its_edge_leaves_the_intervals_whole(
    name, alpha, param, lo, hi
):
    # The other parameters' intervals: the searches hold the variance on
    # its edge or move it off as the likelihood does (the edge
    # coordinate), where the log coordinate's slope of 0 held it there.
    from surpyval.tests.conformance.registry import CASE_BY_NAME

    case = CASE_BY_NAME[name]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = case.fit(case.data())
        got = model.param_cb(param, alpha_ci=alpha, method="lr")
    np.testing.assert_allclose(got, [lo, hi], rtol=1e-6)


def test_a_variance_off_its_edge_keeps_the_log_coordinate():
    # A frailty variance estimated inside its space (0.26) has no edge
    # coordinate: every parameter keeps its plain coordinate (the
    # variance its log), and its intervals are those of the log
    # coordinate (to rounding: BLAS's threads move the last digits).
    from surpyval.tests.conformance.registry import CASE_BY_NAME

    case = CASE_BY_NAME["CrowAMSAA[frailty=gamma]"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = case.fit(case.data())
        got = model.param_cb("alpha", alpha_ci=0.05, method="lr")
        region = model._lr_region
        region = region() if callable(region) else region
        coords, _ = region._lr_coords()
    assert not any(c.held for c in coords)
    assert all(c.edges == (None, None) for c in coords)
    assert coords[region.names.index("theta")].kind == "log"
    # (the upper end from the one side search, the walk, #1629: the
    # reference profile, scripts/refactor/lr_reference.py, is 1.2e-8
    # above the critical value there and -3.9e-13 at the region search's
    # 25.063507169352395, both within the walk's _LR_NOISE of 1e-6)
    np.testing.assert_allclose(
        got, [9.40112738311353, 25.063507184082287], rtol=1e-12
    )


@pytest.mark.parametrize(
    "lo, hi, edges, theta",
    [
        (0.0, None, (0.05, None), 0.3),  # log, at its lower edge
        (None, 0.0, (None, 0.05), -0.3),  # neglog, at its upper edge
        (0.0, 1.0, (0.05, None), 0.3),  # logit, at its lower edge
        (0.0, 1.0, (None, 0.05), 0.7),  # logit, at its upper edge
        (0.0, 1.0, (0.05, 0.02), 0.4),  # logit, at both
    ],
)
def test_an_edge_coordinate_reaches_its_edge_and_keeps_to_its_space(
    lo, hi, edges, theta
):
    from surpyval._likelihood_ratio.search import _LRCoord

    coord = _LRCoord(lo, hi, edges)
    assert coord.held
    # Inside, the coordinate and the parameter go to and fro
    u = coord.to_u(theta)
    assert coord.from_u(u) == pytest.approx(theta, rel=1e-14)
    for k, (edge, s) in enumerate(zip((lo, hi), edges)):
        if s is None:
            continue
        end = coord.ends[k]
        # The edge is at a finite end of the coordinate, exactly
        assert np.isfinite(end) and coord.from_u(end) == edge
        # where the parameter moves by about s a unit, not by 0
        assert coord.slope(edge) == pytest.approx(s, rel=0.1)
        # and beyond it the parameter is held at the edge
        beyond = end + (5.0 if k == 1 else -5.0)
        assert coord.from_u(beyond) == edge


def test_a_parameter_side_short_of_a_point_inside_the_region_is_walked_on():
    # The CrowAMSAA model with a gamma frailty, its parameters' intervals
    # asked in the order the refactor snapshot asks them: at 1e-10 a probe
    # of the lower side of alpha found a point inside the region (alpha
    # 0.0319, recorded as the side's farthest point inside), and the
    # searches then stopped at 1.393, where the profile deviance is 24.18
    # against 41.82. An answer short of a point a probe or walk found
    # inside the region, with the profile just beyond it still below crit,
    # is walked on from there: to the first crossing, 0.0279000834693
    # (scripts/refactor/lr_reference.py: deviance 41.8214562029 against
    # crit 41.8214562030).
    from surpyval.tests.conformance.registry import CASE_BY_NAME

    case = CASE_BY_NAME["CrowAMSAA[frailty=gamma]"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = case.fit(case.data())
        levels = [
            (a, side)
            for a in (0.01, 0.05, 0.2)
            for side in ("two-sided", "lower", "upper")
        ]
        levels += [
            (a, side) for a in (0.8, 0.95) for side in ("lower", "upper")
        ]
        for a, side in levels:
            for name in ("alpha", "beta", "theta"):
                model.param_cb(name, alpha_ci=a, bound=side, method="lr")
        lo, hi = model.param_cb("alpha", alpha_ci=1e-10, method="lr")
    assert lo == pytest.approx(0.0279000834693, rel=1e-6)


@pytest.mark.parametrize(
    "name, call",
    [
        # An offset Exponential's 95% band on ff: its upper bound at the
        # third time was 0.3050, where a point of the region the searches
        # evaluated has 0.3179.
        (
            "Exponential[offset]",
            lambda m, case: m.cb(case.x, alpha_ci=0.05, on="ff", method="lr"),
        ),
        # A WeibullAH's 80% quantile at its fourth row, at 1e-10, where
        # the searches' paths (and the points they pass) move with the
        # platform's arithmetic and BLAS's threads.
        (
            "WeibullAH",
            lambda m, case: m.quantile_cb(
                [0.8], case.Z[3:4], alpha_ci=1e-10, method="lr"
            ),
        ),
    ],
    ids=["offset-exponential-ff", "weibull-ah-quantile"],
)
def test_a_band_is_never_short_of_a_point_its_searches_found_inside(
    monkeypatch, name, call
):
    # No point the searches evaluated in the region (deviance at most
    # crit), on the support, in the box of the parameters' intervals and
    # joined to the estimate by a straight line in the region lies beyond
    # either side's bound by more than the checks' hair. (The searches'
    # points: those settling then evaluates on its way are not taken.)
    from surpyval._likelihood_ratio import search as sm
    from surpyval._likelihood_ratio.search import _lr_hair
    from surpyval.tests.conformance.registry import CASE_BY_NAME

    # (WeibullAH refuses method='lr' to users; this is of the engine)
    lift_weibull_ah_lr_gap(monkeypatch)
    sides = []
    solve_side = sm._PsiBoundSearch.solve_side
    searched = sm._PsiBoundSearch._solve_side

    def recorded(self, direction):
        keys = []

        def searches(direction):
            answer = searched(self, direction)
            keys.extend(self.nll_seen)
            return answer

        self._solve_side = searches
        bound = solve_side(self, direction)
        del self._solve_side
        beyond = []
        for key in keys:
            u, nll = self.nll_seen[key]
            psi = self.psi_kept.get(key)
            if psi is None or not np.isfinite(psi):
                continue
            if not 2.0 * (nll - self.nll_hat) <= self.crit:
                continue
            if not direction * (psi - bound) > _lr_hair(bound):
                continue
            if not np.array_equal(self.model._lr_start(u, self.box), u):
                continue
            if self.support is not None and not np.all(
                np.asarray(self.support(self.theta_of(u)), float) >= 0
            ):
                continue
            if self.joined(u, self.crit):
                beyond.append(psi)
        sides.append((direction, bound, beyond))
        return bound

    monkeypatch.setattr(sm._PsiBoundSearch, "solve_side", recorded)
    case = CASE_BY_NAME[name]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        call(case.fit(case.data()), case)
    assert sides
    assert [beyond for _, b, beyond in sides if np.isfinite(b)] == [
        [] for _, b, _ in sides if np.isfinite(b)
    ]


@pytest.mark.parametrize("p", [0.5, 0.05, 0.01, 1e-3, 1e-4, 1e-6])
@pytest.mark.parametrize("start", [0.3, 1.0, 3.0, 10.0, 100.0])
def test_a_quantile_is_found_past_where_no_hazard_has_accumulated(p, start):
    # An additive hazards model's cumulative hazard is negative early
    # where a coefficient is (here below sqrt(10)). The quantile's Newton
    # steps started at the estimate's quantile and gave nan where the
    # hazard had not accumulated there; stepping out by a factor of e and
    # back by Newton's step then cycled for small p. The crossing is now
    # bracketed and Newton's steps kept inside the bracket: the root
    # brentq finds in the bracket past the zero of H.
    from scipy.optimize import brentq

    from surpyval.univariate.regression._likelihood_ratio import _invert_H

    def H(t):
        return (t / 10.0) ** 3 - 0.01 * t

    def h(t):
        return 3.0 * t**2 / 1000.0 - 0.01

    target = -np.log1p(-p)
    want = brentq(
        lambda t: H(t) - target, np.sqrt(10.0), 1e3, xtol=1e-15, rtol=1e-15
    )
    assert _invert_H(H, h, target, start, 0.0) == pytest.approx(
        want, rel=1e-12
    )


@pytest.mark.parametrize("p", [0.5, 0.01, 1e-6])
@pytest.mark.parametrize("start", [-5.0, 0.5, 3.0])
def test_a_quantile_on_the_whole_line_is_bracketed_too(p, start):
    # A baseline on the whole line (NormalAH, GumbelAH, LogisticAH) has
    # H = H_0(t) + t beta'Z, negative where t beta'Z outweighs H_0: the
    # crossing is bracketed in t, the first step |start|.
    from scipy.optimize import brentq

    from surpyval.univariate.regression._likelihood_ratio import _invert_H

    def H(t):
        return np.exp(t / 2.0) + 0.3 * t

    def h(t):
        return 0.5 * np.exp(t / 2.0) + 0.3

    target = -np.log1p(-p)
    want = brentq(lambda t: H(t) - target, -50.0, 50.0, xtol=1e-15)
    got = _invert_H(H, h, target, start, -np.inf)
    assert got == pytest.approx(want, rel=1e-12, abs=1e-12)


@pytest.mark.parametrize("target", [0.01, 1.0, 2.4])
@pytest.mark.parametrize("start", [1e-3, 1.0, 50.0, 240.0, 400.0, 795.0])
def test_a_quantile_is_where_the_hazard_rises_through_it(target, start):
    # A falling baseline hazard and a negative coefficient: H rises to a
    # top at t = 250 (H = 2.5), then falls back through every positive
    # target. The quantile is where H rises through the target (h > 0),
    # from starts below it, between the crossings and past where it falls
    # back; doubling steps that pass over the top find it by h's sign.
    from scipy.optimize import brentq

    from surpyval.univariate.regression._likelihood_ratio import _invert_H

    def H(t):
        return np.sqrt(t / 10.0) - 0.01 * t

    def h(t):
        return 0.5 / np.sqrt(10.0 * t) - 0.01

    want = brentq(lambda t: H(t) - target, 1e-12, 250.0, xtol=1e-15)
    with np.errstate(all="ignore"):
        got = _invert_H(H, h, target, start, 0.0)
        assert got == pytest.approx(want, rel=1e-12)
        # Above the top there is no quantile
        assert np.isnan(_invert_H(H, h, 2.6, start, 0.0))


@pytest.mark.parametrize("start", [-20.0, -1.0, 0.5, 4.0])
def test_a_quantile_on_the_whole_line_is_where_the_hazard_rises(start):
    # H = exp(t / 2) - 0.3 t falls from +inf to a bottom at t = 2 ln 0.6
    # and then rises: the quantile is the crossing where it rises, never
    # the one far below, where h is negative.
    from scipy.optimize import brentq

    from surpyval.univariate.regression._likelihood_ratio import _invert_H

    def H(t):
        return np.exp(t / 2.0) - 0.3 * t

    def h(t):
        return 0.5 * np.exp(t / 2.0) - 0.3

    bottom = 2.0 * np.log(0.6)
    target = 1.5
    want = brentq(lambda t: H(t) - target, bottom, 50.0, xtol=1e-15)
    got = _invert_H(H, h, target, start, -np.inf)
    assert got == pytest.approx(want, rel=1e-12)


@pytest.mark.parametrize("shape", [0.004, 0.5, 3.0, 80.0])
@pytest.mark.parametrize("start", [1e-3, 5.0, 1e4])
def test_a_quantile_far_from_the_estimates_takes_few_evaluations(shape, start):
    # A hazard that only rises: log H of a Weibull is straight in log t,
    # so Newton's step from anywhere is right at once. Clipped to a factor
    # of e, it took as many steps as there were factors on the way, on
    # each of the thousands of quantiles that a bound with no end asks for
    # (99 s for one WeibullPH bound on 11 truncated units, #2043).
    from surpyval.univariate.regression._likelihood_ratio import _invert_H

    asked = []

    def H(t):
        asked.append(t)
        return (t / 7.0) ** shape

    def h(t):
        return shape / t * (t / 7.0) ** shape

    want = 7.0 * np.log(2.0) ** (1.0 / shape)
    got = _invert_H(H, h, np.log(2.0), start, 0.0, rising=True)
    # (a shape of 0.004 has an error in log H 250 times that in log t)
    assert got == pytest.approx(want, rel=1e-11)
    assert len(asked) <= 5


def test_a_quantile_already_found_is_not_searched_again():
    # A start at the crossing is an end of the bracket: the step of 0 from
    # it was not inside, and the bracket was bisected back to it.
    from surpyval.univariate.regression._likelihood_ratio import _invert_H

    for rising, most in ((True, 1), (False, 2)):
        asked = []

        def H(t):
            asked.append(t)
            return t

        got = _invert_H(H, lambda t: np.ones(1), 2.0, 2.0, 0.0, rising=rising)
        assert got == pytest.approx(2.0, rel=1e-15)
        assert len(asked) <= most


@pytest.mark.parametrize("target", [1e-6, 0.05, 1.4, 30.0])
@pytest.mark.parametrize("start", [1e-8, 0.3, 2.0, 1e5])
def test_a_rising_hazard_with_steps_in_it_is_inverted(target, start):
    # Nearly level stretches between steps throw Newton far off: the
    # bracket holds it.
    from scipy.optimize import brentq

    from surpyval.univariate.regression._likelihood_ratio import _invert_H

    def H(t):
        s = np.log(t)
        return np.exp(s + 0.999 * np.sin(s))

    def h(t):
        return H(t) * (1.0 + 0.999 * np.cos(np.log(t))) / t

    want = np.exp(brentq(lambda s: np.log(H(np.exp(s)) / target), -40, 40))
    got = _invert_H(H, h, target, start, 0.0, rising=True)
    assert got == pytest.approx(want, rel=1e-8)


def test_a_hazard_that_falls_after_all_is_searched_as_before():
    # A spline baseline can have a negative hazard somewhere
    from surpyval.univariate.regression._likelihood_ratio import _invert_H

    def H(t):
        return np.sqrt(t / 10.0) - 0.01 * t

    def h(t):
        return 0.5 / np.sqrt(10.0 * t) - 0.01

    with np.errstate(all="ignore"):
        for start in (1.0, 400.0):
            assert _invert_H(H, h, 1.0, start, 0.0, rising=True) == _invert_H(
                H, h, 1.0, start, 0.0
            )


@pytest.mark.usefixtures("searched_for")
@pytest.mark.parametrize(
    "fitter",
    [
        sp.WeibullPH,
        sp.LogNormalAFT,
        sp.WeibullPO,
        sp.AcceleratedLife(sp.Gamma, sp.life_models.Linear),
        sp.LogNormalDistributional,
    ],
    ids=str,
)
def test_a_quantile_bound_uses_the_closed_form(fitter, monkeypatch):
    # The quantile of these is solved for, not searched, at each point the
    # bound tries, to the same bound.
    from surpyval.univariate.regression import _likelihood_ratio

    asked = []
    at = _likelihood_ratio._HCrossing.at

    def counted(self, s):
        asked.append(s)
        return at(self, s)

    monkeypatch.setattr(_likelihood_ratio._HCrossing, "at", counted)
    rng = np.random.default_rng(0)
    Z = np.repeat([1.0, 1.5, 2.0, 2.5], 10)[:, None]
    x = (5 * rng.weibull(2, 40) * np.exp(-0.3 * Z[:, 0])).round(4)

    def bound():
        model = fitter.fit(x, Z)
        return np.ravel(model.quantile_cb(0.3, [1.4], method="lr"))

    solved = bound()
    assert not asked
    monkeypatch.setattr(_likelihood_ratio, "_closed_quantile", lambda m: None)
    np.testing.assert_allclose(solved, bound(), rtol=1e-9)
    assert asked


#: 11 truncated units: the region of the median at Z = 0 has no upper end.
_NO_END = {
    "x": [
        2.5035,
        1.2943,
        3.1189,
        5.0593,
        2.3981,
        4.7465,
        5.7151,
        5.0516,
        0.9005,
        1.9951,
        5.0126,
    ],
    "z": [
        0.346,
        0.905,
        0.581,
        0.028,
        -0.163,
        0.04,
        1.294,
        -1.889,
        0.647,
        -1.648,
        0.036,
    ],
    "tr": [
        9.692,
        8.966,
        4.165,
        5.978,
        6.721,
        5.221,
        9.77,
        5.661,
        7.172,
        7.848,
        8.918,
    ],
}
#: 15 truncated units. The 0.1 quantile at Z = 0 has no lower end at 99%:
#: the deviance never passes 5.47, and 6.63 is allowed.
_NO_LOWER_END = {
    "x": [
        8.9416,
        3.7813,
        3.4485,
        5.2705,
        5.6056,
        4.5928,
        1.6103,
        6.485,
        1.5709,
        4.9433,
        2.9879,
        5.0051,
        4.7087,
        3.0392,
        5.5554,
    ],
    "z": [
        0.1161,
        2.037,
        -0.8585,
        0.5135,
        0.5827,
        -1.5135,
        -0.5819,
        1.2557,
        0.3722,
        0.4818,
        0.9147,
        0.5024,
        -0.5204,
        0.373,
        0.5069,
    ],
    "tr": [
        16.187,
        5.454,
        13.515,
        6.422,
        15.055,
        15.304,
        5.506,
        11.56,
        4.183,
        13.484,
        5.293,
        7.25,
        13.922,
        10.511,
        9.898,
    ],
    "tl": [
        4.928,
        1.969,
        1.267,
        3.094,
        3.602,
        2.447,
        1.191,
        0.856,
        0.175,
        3.526,
        1.384,
        3.54,
        2.821,
        1.476,
        0.307,
    ],
}
#: 28 truncated units. The 0.99 quantile at Z = 1 has no lower end: the
#: deviance is at most 3.30 (60 digits), and 3.84 is allowed.
_ACROSS_A_VALLEY = {
    "x": [
        4.86,
        5.31,
        7.19,
        7.39,
        8.23,
        9.95,
        1.51,
        4.28,
        8.21,
        2.34,
        6.88,
        12.14,
        0.58,
        7.84,
        5.98,
        3.04,
        10.18,
        4.61,
        3.24,
        9.15,
        3.59,
        5.75,
        14.28,
        5.66,
        4.71,
        5.3,
        8.88,
        7.81,
    ],
    "z": [
        1.0,
        1.0,
        0.0,
        0.0,
        0.0,
        1.0,
        0.0,
        1.0,
        1.0,
        0.0,
        1.0,
        1.0,
        1.0,
        0.0,
        0.0,
        0.0,
        1.0,
        0.0,
        1.0,
        0.0,
        0.0,
        0.0,
        0.0,
        1.0,
        0.0,
        1.0,
        0.0,
        1.0,
    ],
    "tl": [
        3.2,
        1.91,
        4.04,
        0.04,
        1.21,
        3.68,
        0.69,
        4.01,
        2.2,
        1.27,
        1.34,
        5.93,
        0.21,
        3.56,
        5.85,
        1.27,
        2.77,
        2.57,
        0.65,
        0.31,
        0.38,
        3.76,
        1.15,
        4.47,
        3.62,
        3.83,
        2.37,
        0.65,
    ],
    "tr": [
        7.52,
        7.0,
        9.93,
        12.55,
        13.82,
        11.45,
        9.04,
        9.25,
        11.65,
        11.15,
        15.23,
        14.91,
        10.37,
        13.79,
        12.36,
        14.11,
        11.95,
        11.95,
        13.89,
        14.79,
        7.72,
        7.89,
        14.61,
        11.83,
        6.61,
        13.93,
        11.08,
        13.91,
    ],
}
#: 11 left-truncated units.
_ELEVEN = {
    "x": [
        1.5614,
        6.1513,
        1.5185,
        3.2538,
        1.9937,
        3.0508,
        5.6348,
        11.8105,
        6.8763,
        3.0644,
        8.9285,
    ],
    "z": [
        1.053,
        -0.138,
        0.654,
        -0.847,
        1.272,
        -0.026,
        -0.816,
        -1.599,
        -0.862,
        0.307,
        -0.153,
    ],
    "tl": [
        1.476,
        1.32,
        0.207,
        0.192,
        1.73,
        0.745,
        2.159,
        0.559,
        1.277,
        1.817,
        1.104,
    ],
}


@pytest.fixture
def without_its_own_look(monkeypatch):
    """The quantiles as for a model whose region is not looked at in
    coordinates of its own (``_linear_region.py``: a Gamma baseline's)."""
    from surpyval.univariate.regression import _likelihood_ratio

    monkeypatch.setattr(
        _likelihood_ratio.RegressionLikelihoodRatio,
        "_straight_region",
        lambda self, crit: None,
    )


def _with(fitter, units):
    given = dict(units)
    return fitter.fit(given.pop("x"), np.c_[given.pop("z")], **given)


@pytest.mark.parametrize(
    "fitter, units, ask, stop",
    [
        (sp.WeibullPH, _NO_END, (0.5, 0.0, 0.05, "upper"), 7.8e180),
        (sp.WeibullPO, _NO_LOWER_END, (0.1, 0.0, 0.005, "lower"), 2.4e-29),
        (sp.WeibullPO, _NO_LOWER_END, (0.1, 0.0, 0.005, "lower"), 1e-60),
        (sp.WeibullPO, _ACROSS_A_VALLEY, (0.99, 1.0, 0.025, "lower"), 1.6e-83),
        (sp.WeibullPO, _ACROSS_A_VALLEY, (0.99, 1.0, 0.025, "lower"), 1e-20),
    ],
)
def test_a_quantile_with_no_end_there_says_so(
    fitter, units, ask, stop, monkeypatch, without_its_own_look
):
    # Where the search comes to rest far out, the region is looked at there
    # (``_far_end.py``). The stop stays: an end put nearer, where the
    # refits came out above the critical value, was wrong (15.47 on the
    # last sample, whose other valley has a coefficient of -40).
    from surpyval.univariate.regression import _likelihood_ratio

    def ran_away(*args):
        return np.array([stop]), np.array([stop]), [], []

    monkeypatch.setattr(
        _likelihood_ratio.RegressionLikelihoodRatio, "_lr_band_rows", ran_away
    )
    model = _with(fitter, units)
    p, z, alpha, side = ask
    with pytest.warns(RuntimeWarning, match="on qf at p"):
        bound = model.quantile_cb(
            p, [z], alpha_ci=alpha, bound=side, method="lr"
        )
    assert np.ravel(bound)[0] == stop


def test_a_far_end_that_is_one_is_confirmed(monkeypatch, without_its_own_look):
    # The quantile at 1e-60 is e^47 below the estimate at its lower end,
    # and the region closes there
    from surpyval.univariate.regression import _far_end

    seen = []
    confirms = _far_end.FarEnd.confirms

    def noted(self, stop):
        seen.append(confirms(self, stop))
        return seen[-1]

    monkeypatch.setattr(_far_end.FarEnd, "confirms", noted)
    model = _with(sp.WeibullPH, _ELEVEN)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        lower = np.ravel(
            model.quantile_cb(1e-60, [0.0], alpha_ci=0.1, method="lr")
        )[0]
    assert seen == [True]
    assert np.log(lower) == pytest.approx(-110.1789, rel=1e-6)
    # (not so past its budget)
    monkeypatch.setattr(_far_end, "_BUDGET", 50)
    with pytest.warns(RuntimeWarning, match="on qf at p"):
        _with(sp.WeibullPH, _ELEVEN).quantile_cb(
            1e-60, [0.0], alpha_ci=0.1, method="lr"
        )


def test_an_additive_hazards_quantile_band_reaches_its_extreme(monkeypatch):
    # The 95% upper bound of the WeibullAH case's 5% quantile at its first
    # row: 4.840 and 4.866 were each the extreme of the part of the region
    # where the quantile could be worked out from the estimate's; over
    # the whole region it is about 4.8758, on the additive hazards
    # model's support (#837). Where the searches end near there moves
    # with the platform and BLAS's threads (4.87532 to 4.87584), so the
    # bound is checked to be past the part dev reached and at a point of
    # the region: the deviance at the point it was found at is at most
    # the critical value and the engine's noise, so it is not past the
    # region's extreme.
    from surpyval._likelihood_ratio import search as sm
    from surpyval.tests.conformance.registry import CASE_BY_NAME, Q_PROBS

    found = []
    solve_side = sm._PsiBoundSearch.solve_side

    def recorded(self, direction):
        bound = solve_side(self, direction)
        at = [
            2.0 * (nll - self.nll_hat) - self.crit
            for key, (_, nll) in self.nll_seen.items()
            if self.psi_kept.get(key) == bound
        ]
        found.append(min(at) if at else None)
        return bound

    monkeypatch.setattr(sm._PsiBoundSearch, "solve_side", recorded)
    # (WeibullAH refuses method='lr' to users; this is of the engine)
    lift_weibull_ah_lr_gap(monkeypatch)
    case = CASE_BY_NAME["WeibullAH"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = case.fit(case.data())
        bounds = model.quantile_cb(
            Q_PROBS, case.Z[:5], alpha_ci=0.05, method="lr"
        )
    assert bounds[0, 1] > 4.87
    # the first search's upper side is the 5% quantile's at the first row
    assert found[1] is not None
    assert all(d <= sm._LR_NOISE for d in found if d is not None)


@pytest.fixture(scope="module")
def worn_out():
    """A ``WeibullPH`` fit, its negative log-likelihood in ``(log(alpha),
    log(beta), coef)``, and a function giving the time at which its ``Hf`` at a
    covariate of 0.5 is what is asked."""
    rng = np.random.default_rng(1)
    z = rng.normal(size=40)
    x = 10 * rng.weibull(2, 40) * np.exp(-0.4 * z)
    model = WeibullPH.fit(x, z[:, None])

    def neg_ll(at):
        log_H = np.exp(at[1]) * (np.log(x) - at[0]) + at[2] * z
        return -np.sum(at[1] - np.log(x) + log_H - np.exp(log_H))

    alpha, beta, coef = model.params

    def when(H):
        return alpha * (H * np.exp(-0.5 * coef)) ** (1 / beta)

    return model, neg_ll, when


@pytest.mark.parametrize("H", [600.0, 714.0, 760.0, 3000.0])
def test_Hf_past_where_the_survival_is_a_double(worn_out, H):
    # From Hf = 708.4 on the survival is below the smallest normal double:
    # the upper end came back as 708.4 with no warning where only it is past
    # there, and nan where the estimate is
    model, neg_ll, when = worn_out
    t = when(H)
    start = np.array(model.params)
    start[:2] = np.log(start[:2])
    most = neg_ll(start) + chi2.ppf(0.95, 1) / 2

    def log_H(at):
        return np.exp(at[1]) * (np.log(t) - at[0]) + 0.5 * at[2]

    want = [
        np.exp(
            sign
            * minimize(
                lambda at: sign * log_H(at),
                start,
                method="SLSQP",
                constraints={
                    "type": "ineq",
                    "fun": lambda at: most - neg_ll(at),
                },
                options={"ftol": 1e-13, "maxiter": 300},
            ).fun
        )
        for sign in (1, -1)
    ]
    assert want[1] > 2000
    asked = {"on": "Hf", "method": "lr"}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        both = model.cb(t, [0.5], **asked)
        upper = model.cb(t, [0.5], alpha_ci=0.025, bound="upper", **asked)
        lower = model.cb(t, [0.5], alpha_ci=0.025, bound="lower", **asked)
        path = sp.CovariatePath.from_points([0.0], [[0.5]])
        along = model.cb_tvc([t], path, **asked)
    np.testing.assert_allclose(np.ravel(both), want, rtol=1e-6)
    np.testing.assert_allclose(np.ravel([lower, upper]), want, rtol=1e-6)
    np.testing.assert_allclose(np.ravel(along), want, rtol=1e-6)
