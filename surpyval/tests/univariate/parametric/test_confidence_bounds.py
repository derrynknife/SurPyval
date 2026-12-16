"""
Tests for the confidence bounds of univariate parametric models.
"""

import numpy as np
import pytest
from autograd import hessian, jacobian
from scipy.special import ndtri as z

import surpyval as surv
from surpyval.tests._helpers import fresh_conformance_fit, no_warnings


@pytest.fixture(scope="module")
def gumbel_model():
    # Gumbel has no distribution-specific R_cb, so it exercises the
    # general confidence bound solution in Parametric.cb.
    np.random.seed(1)
    x = surv.Gumbel.random(100, 10, 2)
    return surv.Gumbel.fit(x)


@pytest.fixture(scope="module")
def weibull_model():
    # Weibull has its own R_cb and so exercises the specialised path.
    np.random.seed(2)
    x = surv.Weibull.random(100, 10, 2)
    return surv.Weibull.fit(x)


def delta_method_var(model, func):
    jac = np.atleast_2d(jacobian(func)(np.array(model.params)))
    return np.einsum("ij,jk,ik->i", jac, model.hess_inv, jac)


def test_sf_cb_uses_full_quadratic_form(gumbel_model):
    # The delta method variance must be J @ Sigma @ J.T, which counts
    # the off-diagonal covariance terms twice.
    model = gumbel_model
    t = np.array([7.0, 10.0, 13.0])

    def sf_func(params):
        return model.dist.sf(t - model.gamma, *params)

    var_R = delta_method_var(model, sf_func)
    R_hat = model.sf(t)
    # on log H, the Gumbel's straight-line scale (#477)
    H_hat = -np.log(R_hat)
    diff = -z(0.05 / 2) * np.sqrt(var_R) / (R_hat * H_hat)
    lower = np.exp(-H_hat * np.exp(diff))
    upper = np.exp(-H_hat * np.exp(-diff))

    cb = model.cb(t, on="sf", bound="two-sided", alpha_ci=0.05)
    assert np.allclose(cb[:, 0], lower)
    assert np.allclose(cb[:, 1], upper)


@pytest.mark.parametrize("on", ["sf", "ff", "Hf", "hf", "df"])
@pytest.mark.parametrize("fixture", ["gumbel_model", "weibull_model"])
def test_two_sided_bounds_bracket_point_estimate(on, fixture, request):
    model = request.getfixturevalue(fixture)
    t = np.linspace(6, 14, 9)
    cb = model.cb(t, on=on, bound="two-sided", alpha_ci=0.05)
    point = getattr(model, on)(t)
    assert np.all(cb[:, 0] < point)
    assert np.all(point < cb[:, 1])


@pytest.mark.parametrize("on", ["sf", "ff", "Hf", "hf", "df"])
@pytest.mark.parametrize("fixture", ["gumbel_model", "weibull_model"])
def test_one_sided_bounds_match_two_sided(on, fixture, request):
    # A one-sided bound at alpha is the corresponding side of the
    # two-sided bound at 2 * alpha.
    model = request.getfixturevalue(fixture)
    t = np.linspace(6, 14, 9)
    two_sided = model.cb(t, on=on, bound="two-sided", alpha_ci=0.1)
    lower = model.cb(t, on=on, bound="lower", alpha_ci=0.05)
    upper = model.cb(t, on=on, bound="upper", alpha_ci=0.05)
    assert np.allclose(two_sided[:, 0], lower)
    assert np.allclose(two_sided[:, 1], upper)


def test_hf_df_cb_match_delta_method(gumbel_model):
    # hf and df bounds come from the delta method applied directly to
    # each function, with a log transform to keep them positive.
    model = gumbel_model
    t = np.array([7.0, 10.0, 13.0])

    def df_func(params):
        return model.dist.df(t - model.gamma, *params)

    def hf_func(params):
        return model.dist.df(t - model.gamma, *params) / model.dist.sf(
            t - model.gamma, *params
        )

    for on, func in [("df", df_func), ("hf", hf_func)]:
        g_hat = func(np.array(model.params))
        var_g = delta_method_var(model, func)
        diff = -z(0.05 / 2) * np.sqrt(var_g) / g_hat
        expected = np.vstack([g_hat * np.exp(-diff), g_hat * np.exp(diff)]).T
        cb = model.cb(t, on=on, bound="two-sided", alpha_ci=0.05)
        assert np.allclose(cb, expected)


@pytest.fixture(scope="module")
def lfp_model():
    np.random.seed(3)
    n = 500
    x = surv.Weibull.random(n, 10, 2)
    c = np.zeros(n)
    # Half the population never fails: censor it beyond all failures
    never = np.random.uniform(size=n) > 0.5
    x[never] = x.max() + 1
    c[never] = 1
    return surv.Weibull.fit(x, c=c, lfp=True)


def test_lfp_cb_centred_on_full_sf(lfp_model):
    # For an LFP model the bounds must be centred on the full survival
    # function, 1 - p + p * R(t).
    model = lfp_model
    assert model.lfp_p < 1

    t = np.linspace(5, 50, 20)
    cb = model.cb(t, on="sf", bound="two-sided", alpha_ci=0.05)
    sf = model.sf(t)
    assert np.all(cb[:, 0] < sf)
    assert np.all(sf < cb[:, 1])
    assert np.all(cb > 0)
    assert np.all(cb < 1)
    # p is estimated, not known, so at large t the lower bound falls
    # below the fitted 1 - p asymptote
    assert cb[-1, 0] < 1 - model.lfp_p


def test_covariance_extends_hess_inv(lfp_model):
    # The full covariance covers (alpha, beta, p); its parameter block
    # is exactly hess_inv, and the estimated p has variance.
    model = lfp_model
    assert model.covariance().shape == (3, 3)
    assert np.allclose(model.covariance()[:2, :2], model.hess_inv)
    assert model.covariance()[2, 2] > 0


def test_lfp_sf_cb_includes_p_variance(lfp_model):
    # The sf bounds must come from the delta method over the extended
    # vector (alpha, beta, p) applied to the full survival function.
    model = lfp_model
    t = np.array([5.0, 15.0, 40.0])

    def sf_func(phi):
        *params, p = phi
        return 1 - p + p * model.dist.sf(t - model.gamma, *params)

    phi_hat = np.array([*model.params, model.lfp_p])
    jac = np.atleast_2d(jacobian(sf_func)(phi_hat))
    var_R = np.einsum("ij,jk,ik->i", jac, model.covariance(), jac)
    R_hat = model.sf(t)
    # on log H, the Weibull's straight-line scale (#477)
    H_hat = -np.log(R_hat)
    diff = -z(0.05 / 2) * np.sqrt(var_R) / (R_hat * H_hat)
    lower = np.exp(-H_hat * np.exp(diff))
    upper = np.exp(-H_hat * np.exp(-diff))

    cb = model.cb(t, on="sf", bound="two-sided", alpha_ci=0.05)
    assert np.allclose(cb[:, 0], lower)
    assert np.allclose(cb[:, 1], upper)

    # Treating p as fixed must give strictly narrower bounds
    var_fixed = np.einsum(
        "ij,jk,ik->i", jac[:, :2], model.hess_inv, jac[:, :2]
    )
    assert np.all(var_R > var_fixed)


def test_param_cb_p(lfp_model):
    model = lfp_model
    lower, upper = model.param_cb("lfp_p", alpha_ci=0.05)
    assert 0 < lower < model.lfp_p < upper < 1
    assert np.allclose(
        model.param_cb("lfp_p", alpha_ci=0.025, bound="lower"), lower
    )
    assert np.allclose(
        model.param_cb("lfp_p", alpha_ci=0.025, bound="upper"), upper
    )


def test_zi_lfp_cb():
    # Bounds for a model with both zero-inflation and a limited failure
    # population are computed over (alpha, beta, p, f0) and stay valid.
    np.random.seed(4)
    n = 1000
    x = surv.Weibull.random(n, 10, 2)
    c = np.concatenate((np.zeros(n), np.zeros(100), np.ones(100)))
    x = np.concatenate((x, np.zeros(100), x.max() * np.ones(100) + 1))

    model = surv.Weibull.fit(x, c=c, zi=True, lfp=True)
    assert model.covariance().shape == (4, 4)
    assert model.covariance()[2, 2] > 0
    assert model.covariance()[3, 3] > 0

    t = np.linspace(1, 40, 10)
    sf = model.sf(t)
    for on in ["sf", "ff", "Hf", "hf", "df"]:
        cb = model.cb(t, on=on, bound="two-sided", alpha_ci=0.05)
        point = getattr(model, on)(t)
        assert np.all(cb[:, 0] < point)
        assert np.all(point < cb[:, 1])

    cb = model.cb(t, on="sf", bound="two-sided", alpha_ci=0.05)
    assert np.all(cb > 0)
    assert np.all(cb < 1)
    assert np.all(cb[:, 0] < sf) and np.all(sf < cb[:, 1])

    f0_lower, f0_upper = model.param_cb("f0", alpha_ci=0.05)
    assert 0 < f0_lower < model.f0 < f0_upper < 1


def test_fixed_param_has_no_variance():
    np.random.seed(5)
    x = surv.Weibull.random(500, 10, 2)
    model = surv.Weibull.fit(x, fixed={"beta": 2.0})

    # A fixed parameter is known, not estimated: zero variance and a
    # degenerate confidence interval
    assert np.all(model.hess_inv[1, :] == 0)
    assert np.all(model.hess_inv[:, 1] == 0)
    assert np.allclose(model.param_cb("beta"), [2.0, 2.0])

    # The free parameter's variance is conditional on the fixed value:
    # it matches a Hessian computed over alpha alone
    def nll(a):
        return model.dist._neg_ll_func(model.surv_data, a[0], 2.0, 0, 0, 1)

    h = hessian(nll)(np.array([model.params[0]]))
    assert np.allclose(model.hess_inv[0, 0], 1 / h[0, 0])

    t = np.linspace(6, 14, 9)
    cb = model.cb(t, on="sf", bound="two-sided", alpha_ci=0.05)
    sf = model.sf(t)
    assert np.all(cb[:, 0] < sf) and np.all(sf < cb[:, 1])


def test_fixed_p_lfp():
    np.random.seed(6)
    n = 500
    x = surv.Weibull.random(n, 10, 2)
    c = np.zeros(n)
    never = np.random.uniform(size=n) > 0.5
    x[never] = x.max() + 1
    c[never] = 1

    model = surv.Weibull.fit(x, c=c, lfp=True, fixed={"lfp_p": 0.5})
    assert np.isclose(model.lfp_p, 0.5)
    assert np.all(model.covariance()[2, :] == 0)
    assert np.all(model.covariance()[:, 2] == 0)
    assert np.allclose(model.param_cb("lfp_p"), [model.lfp_p, model.lfp_p])

    t = np.linspace(5, 50, 10)
    cb = model.cb(t, on="sf", bound="two-sided", alpha_ci=0.05)
    sf = model.sf(t)
    assert np.all(cb[:, 0] < sf) and np.all(sf < cb[:, 1])


def test_fixed_f0_zi():
    np.random.seed(7)
    x = surv.Weibull.random(500, 10, 2)
    x = np.concatenate([x, np.zeros(50)])

    model = surv.Weibull.fit(x, zi=True, fixed={"f0": 0.1})
    assert np.isclose(model.f0, 0.1)
    assert np.all(model.covariance()[2, :] == 0)
    assert np.all(model.covariance()[:, 2] == 0)
    assert np.allclose(model.param_cb("f0"), [model.f0, model.f0])


@pytest.mark.parametrize("dist_name", ["Weibull", "Gamma"])
def test_offset_model_cb(dist_name):
    # Weibull exercises the closed-form R_cb with an offset; Gamma the
    # generic delta-method path. gamma carries no variance.
    np.random.seed(8)
    dist = getattr(surv, dist_name)
    params = {"Weibull": (10, 2), "Gamma": (3, 2)}[dist_name]
    x = dist.random(500, *params) + 10
    model = dist.fit(x, offset=True)
    assert model.gamma > 5

    t = np.linspace(np.quantile(x, 0.1), np.quantile(x, 0.9), 8)
    for on in ["sf", "ff", "Hf", "hf", "df"]:
        cb = model.cb(t, on=on, bound="two-sided", alpha_ci=0.05)
        point = getattr(model, on)(t)
        assert np.all(cb[:, 0] < point)
        assert np.all(point < cb[:, 1])


def test_cb_round_trips_through_serialization(lfp_model):
    model = lfp_model
    t = np.linspace(5, 50, 10)
    expected = model.cb(t, on="sf", bound="two-sided", alpha_ci=0.05)
    restored = surv.Parametric.from_dict(model.to_dict())
    assert np.allclose(
        restored.cb(t, on="sf", bound="two-sided", alpha_ci=0.05), expected
    )


# ---------------------------------------------------------------------------
# Likelihood-ratio (profile) parameter bounds: param_cb(..., method="lr")
# ---------------------------------------------------------------------------


def _deviance_at(model, name, value):
    """2 * (profile neg-ll at ``value`` - neg-ll at the MLE)."""
    idx = model.dist.param_map[name]
    nll_hat = float(
        model.dist._neg_ll_func(
            model.surv_data, *model.params, model.gamma, model.f0, model.lfp_p
        )
    )
    return 2.0 * (model._lr_searches()._profile_neg_ll(idx, value) - nll_hat)


@pytest.mark.parametrize("name", ["alpha", "beta"])
def test_lr_bound_deviance_hits_chi2_critical(weibull_model, name):
    # The defining property: at each LR bound the profile deviance equals the
    # chi-squared(1) critical value for the level.
    lo, hi = weibull_model.param_cb(name, method="lr", alpha_ci=0.05)
    crit = z(0.975) ** 2
    assert _deviance_at(weibull_model, name, lo) == pytest.approx(
        crit, abs=1e-4
    )
    assert _deviance_at(weibull_model, name, hi) == pytest.approx(
        crit, abs=1e-4
    )


@pytest.mark.parametrize("name", ["alpha", "beta"])
def test_lr_brackets_point_estimate(weibull_model, name):
    lo, hi = weibull_model.param_cb(name, method="lr")
    hat = weibull_model.params[weibull_model.dist.param_map[name]]
    assert lo < hat < hi


def test_lr_agrees_with_wald_in_large_samples():
    # With plenty of data the profile likelihood is close to quadratic, so the
    # LR interval and the Wald interval nearly coincide.
    np.random.seed(11)
    x = surv.Weibull.random(3000, 10.0, 2.0)
    m = surv.Weibull.fit(x)
    for name in ("alpha", "beta"):
        wald = m.param_cb(name, method="wald")
        lr = m.param_cb(name, method="lr")
        assert np.allclose(wald, lr, rtol=2e-2)


def test_lr_one_sided_inside_two_sided(weibull_model):
    lo2, hi2 = weibull_model.param_cb("beta", method="lr", bound="two-sided")
    upper = weibull_model.param_cb("beta", method="lr", bound="upper")[0]
    lower = weibull_model.param_cb("beta", method="lr", bound="lower")[0]
    # One-sided bounds use the smaller critical value, so they sit strictly
    # inside the corresponding two-sided bound.
    assert upper < hi2
    assert lower > lo2


def test_lr_single_parameter_distribution():
    np.random.seed(7)
    x = surv.Exponential.random(80, 0.1)
    m = surv.Exponential.fit(x)
    lo, hi = m.param_cb("failure_rate", method="lr")
    hat = m.params[0]
    assert lo < hat < hi
    crit = z(0.975) ** 2
    assert _deviance_at(m, "failure_rate", hi) == pytest.approx(crit, abs=1e-4)


def test_lr_handles_right_censoring():
    np.random.seed(9)
    x = surv.Weibull.random(120, 20.0, 1.5)
    c = (x > 25).astype(int)
    x = np.minimum(x, 25.0)
    m = surv.Weibull.fit(x=x, c=c)
    lo, hi = m.param_cb("beta", method="lr")
    assert lo < m.params[1] < hi


def test_lr_rejects_deserialised_model(weibull_model):
    # LR bounds need the data; a rehydrated model does not carry it.
    restored = surv.Parametric.from_dict(weibull_model.to_dict())
    with pytest.raises(ValueError, match="computed from the data"):
        restored.param_cb("beta", method="lr")
    # Wald still works from the stored covariance.
    restored.param_cb("beta", method="wald")


def test_lr_bounds_an_offset_model():
    # It raised NotImplementedError; the offset is profiled (and bounded)
    # too: test_likelihood_ratio_extra_parameters.py
    np.random.seed(13)
    x = surv.Weibull.random(200, 10.0, 2.0) + 5.0
    m = surv.Weibull.fit(x, offset=True)
    lower, upper = m.param_cb("alpha", method="lr")
    assert lower < m.params[0] < upper


def test_param_cb_rejects_unknown_method(weibull_model):
    with pytest.raises(ValueError, match="'method' must be one of"):
        weibull_model.param_cb("beta", method="jackknife")


# ---------------------------------------------------------------------------
# Likelihood-ratio (profile) function bounds: cb(..., method="lr")
# ---------------------------------------------------------------------------


def test_lr_cb_band_brackets_point(weibull_model):
    t = np.linspace(3, 16, 12)
    for on in ("sf", "ff", "Hf", "hf", "df"):
        band = weibull_model.cb(t, on=on, method="lr")
        point = getattr(weibull_model, on)(t)
        assert np.all(band[:, 0] <= point + 1e-9)
        assert np.all(point - 1e-9 <= band[:, 1])


def test_lr_cb_matches_reparametrisation_for_weibull_sf():
    # Gold standard: the LR band on reliability equals the range of R over the
    # deviance region, which for a Weibull can be computed independently by
    # profiling with alpha expressed through R = exp(-(t/alpha)**beta).
    from scipy.optimize import brentq, minimize

    np.random.seed(4)
    x = surv.Weibull.random(25, 10.0, 2.0)
    m = surv.Weibull.fit(x)
    nll_hat = float(
        m.dist._neg_ll_func(m.surv_data, *m.params, m.gamma, m.f0, m.lfp_p)
    )
    crit = z(0.975) ** 2

    def reparam_band(t):
        def dev_R(R):
            def obj(beta):
                b = beta[0]
                alpha = t / ((-np.log(R)) ** (1.0 / b))
                return float(
                    m.dist._neg_ll_func(m.surv_data, alpha, b, 0, 0, 1)
                )

            r = minimize(obj, [m.params[1]], method="Nelder-Mead")
            return 2.0 * (r.fun - nll_hat)

        r_hat = m.sf(t)
        lo = brentq(lambda R: dev_R(R) - crit, 1e-6, r_hat - 1e-9)
        hi = brentq(lambda R: dev_R(R) - crit, r_hat + 1e-9, 1 - 1e-6)
        return lo, hi

    for t in (5.0, 10.0, 14.0):
        band = m.cb(np.array([t]), on="sf", method="lr")
        lo_ref, hi_ref = reparam_band(t)
        assert band[0, 0] == pytest.approx(lo_ref, abs=1e-3)
        assert band[0, 1] == pytest.approx(hi_ref, abs=1e-3)


def test_lr_cb_agrees_with_wald_large_sample():
    np.random.seed(1)
    x = surv.Weibull.random(3000, 10.0, 2.0)
    m = surv.Weibull.fit(x)
    t = np.linspace(5, 15, 6)
    wald = m.cb(t, on="sf", method="wald")
    lr = m.cb(t, on="sf", method="lr")
    assert np.allclose(wald, lr, atol=2e-3)


def test_lr_cb_one_sided_inside_two_sided(weibull_model):
    t = np.linspace(4, 15, 8)
    band = weibull_model.cb(t, on="sf", method="lr")
    upper = weibull_model.cb(t, on="sf", method="lr", bound="upper")
    lower = weibull_model.cb(t, on="sf", method="lr", bound="lower")
    assert np.all(upper <= band[:, 1] + 1e-9)
    assert np.all(lower >= band[:, 0] - 1e-9)


def test_lr_cb_ff_is_sf_reflected(weibull_model):
    t = np.linspace(4, 15, 8)
    sf_band = weibull_model.cb(t, on="sf", method="lr")
    ff_band = weibull_model.cb(t, on="ff", method="lr")
    assert np.allclose(ff_band[:, 0], 1.0 - sf_band[:, 1], atol=1e-4)
    assert np.allclose(ff_band[:, 1], 1.0 - sf_band[:, 0], atol=1e-4)


def test_lr_cb_rejects_deserialised(weibull_model):
    restored = surv.Parametric.from_dict(weibull_model.to_dict())
    with pytest.raises(ValueError, match="computed from the data"):
        restored.cb(np.array([10.0]), on="sf", method="lr")


def test_lr_cb_bounds_an_offset_model():
    np.random.seed(13)
    x = surv.Weibull.random(200, 10.0, 2.0) + 5.0
    m = surv.Weibull.fit(x, offset=True)
    lower, upper = m.cb(np.array([12.0]), on="sf", method="lr")[0]
    assert lower < m.sf(12.0) < upper


def test_cb_rejects_unknown_method(weibull_model):
    with pytest.raises(ValueError, match="'method' must be one of"):
        weibull_model.cb(np.array([10.0]), on="sf", method="jackknife")


def test_lr_bounds_respect_user_fixed_parameters():
    # A parameter fixed at fit time must stay fixed during profiling (#255):
    # re-freeing it made the profile drop below the fitted nll and inflated
    # the interval several-fold.
    np.random.seed(1)
    x = surv.Weibull.random(100, 10, 3)
    m = surv.Weibull.fit(x, fixed={"beta": 5.0})

    lr = m.param_cb("alpha", method="lr")
    wald = m.param_cb("alpha")
    # The conditional LR interval is comparable to the Wald interval (both
    # condition on beta = 5), not several times wider.
    assert lr[0] == pytest.approx(wald[0], rel=0.05)
    assert lr[1] == pytest.approx(wald[1], rel=0.05)

    # The fixed parameter itself is known: the same degenerate interval as
    # the Wald method gives (it used to raise for 'lr' only).
    assert np.array_equal(m.param_cb("beta", method="lr"), [5.0, 5.0])
    assert np.array_equal(m.param_cb("beta"), [5.0, 5.0])

    # The LR function band must bracket the point estimate with the fixed
    # parameter pinned.
    t = np.array([5.0, 10.0, 15.0])
    band = m.cb(t, on="sf", method="lr")
    point = m.sf(t)
    assert np.all(band[:, 0] <= point + 1e-9)
    assert np.all(point <= band[:, 1] + 1e-9)


# The unit a measurement happens to be recorded in must not decide
# whether a fit has confidence bounds at all.
#
# Every parameter bounded on (0, inf) is mapped to the unbounded space
# the optimiser searches by ``adj_relu``, which chose between ``x + 1``
# and ``exp(x)`` with ``np.where``. Autograd evaluates both branches, so
# ``exp(x)`` was taped even where ``x + 1`` was selected, and above
# x = 709.78 it overflowed to inf -- poisoning the derivative of the
# branch that *was* chosen. The transform's jacobian came back nan, and
# ``covariance()`` is that jacobian either side of the inverse hessian.
#
# The threshold is a property of the fitted parameter, not the sample
# size, so a Weibull with alpha = 10 lost its bounds once the data was
# scaled past about 70x while a Gumbel, whose location is unbounded and
# therefore untransformed, survived to 350x on the same sample.
SCALE_SENSITIVE = [
    ("Weibull", (10.0, 2.0)),
    ("LogLogistic", (10.0, 3.0)),
    ("ExpoWeibull", (10.0, 2.0, 1.5)),
    ("Logistic", (10.0, 2.0)),
    ("Gumbel", (10.0, 2.0)),
    ("GumbelLEV", (10.0, 2.0)),
    ("Rayleigh", (5.0,)),
    ("Gamma", (3.0, 2.0)),
]


@pytest.mark.parametrize("name,params", SCALE_SENSITIVE)
@pytest.mark.parametrize("scale", [1e-3, 1.0, 1e2, 1e4, 1e6])
def test_standard_errors_survive_the_units_of_the_data(name, params, scale):
    dist = getattr(surv, name)
    np.random.seed(5)
    x = np.asarray(dist.random(200, *params), dtype=float) * scale

    model = dist.fit(x)
    cov = model.covariance()

    assert cov is not None, f"{name} at scale {scale:g} reported no covariance"
    se = np.sqrt(np.diag(np.atleast_2d(np.asarray(cov, dtype=float))))
    assert np.isfinite(se).all(), f"{name} at scale {scale:g} gave se {se}"
    assert (se > 0).all(), f"{name} at scale {scale:g} gave se {se}"


@pytest.mark.parametrize("name,params", SCALE_SENSITIVE)
def test_standard_errors_are_scale_equivariant(name, params):
    # A parameter that rescaling carries by a factor f has its standard
    # error carried by the same f, whatever f happens to be: the data's
    # units for a scale parameter, their reciprocal for a rate like the
    # Gamma's, and 1 for a shape. That the restored numbers obey this is
    # what distinguishes a real covariance from a merely finite one.
    dist = getattr(surv, name)
    scale = 1e4

    np.random.seed(5)
    sample = np.asarray(dist.random(200, *params), dtype=float)

    base = dist.fit(sample)
    scaled = dist.fit(sample * scale)

    def se_of(model):
        cov = np.atleast_2d(np.asarray(model.covariance(), dtype=float))
        return np.sqrt(np.diag(cov))

    se_base, se_scaled = se_of(base), se_of(scaled)
    p_base = np.asarray(base.params, dtype=float)
    p_scaled = np.asarray(scaled.params, dtype=float)

    factor = np.abs(p_scaled / p_base)

    # Whatever each parameter did under rescaling, it can only have been
    # carried by the scale, by its reciprocal, or not at all.
    allowed = np.array([scale, 1.0 / scale, 1.0])
    assert (
        np.isclose(factor[:, None], allowed, rtol=1e-3).any(axis=1).all()
    ), f"{name} parameters moved by {factor}, which is none of {allowed}"

    assert se_scaled == pytest.approx(se_base * factor, rel=1e-3)


# ---------------------------------------------------------------------------
# #413: rate bounds where the rate is 0; #414: the discrete
# hazard's bound is about the model's hazard; #411: a Wald bound
# that does not exist warns and is nan.
# ---------------------------------------------------------------------------


# -- #413: rate bounds where the rate is 0 ----------------------------------
def test_rate_bounds_are_zero_below_an_offset():
    # hf and df are 0 below gamma; their log-scale bounds were log(0),
    # [nan, nan]. Both bounds are now 0.
    np.random.seed(3)
    x = surv.Weibull.random(40, 10, 2) + 5
    model = surv.Weibull.fit(x, offset=True)
    assert model.gamma > 4.0
    # (an offset model's Wald bounds warn that gamma is held, #645; no
    # other warning)
    model._warn_offset_wald = lambda what: None
    for on in ("hf", "df"):
        cb = no_warnings(model.cb, [1.0, 4.0], on=on)
        np.testing.assert_array_equal(cb, np.zeros((2, 2)))
        for side in ("lower", "upper"):
            np.testing.assert_array_equal(
                no_warnings(model.cb, [1.0, 4.0], on=on, bound=side),
                [0.0, 0.0],
            )
    # And inside the support they are still a proper interval.
    t = model.gamma + 5.0
    lo, hi = model.cb(t, on="hf")
    assert 0 < lo < model.hf(t) < hi


def test_discrete_hazard_bounds_are_zero_where_there_is_no_mass():
    # The Geometric has no mass at k = 0, so hf(0) = 0; the bounds were
    # [nan, nan].
    np.random.seed(4)
    model = surv.Geometric.fit(surv.Geometric.random(60, 0.3))
    assert model.hf(0) == 0.0
    np.testing.assert_array_equal(
        no_warnings(model.cb, 0, on="hf"), [0.0, 0.0]
    )


# -- #414: the discrete hazard's bound is about the model's hazard ----------
@pytest.mark.parametrize(
    "dist, params",
    [
        (surv.Poisson, (4.0,)),
        (surv.Geometric, (0.25,)),
        (surv.DiscreteWeibull, (0.9, 1.5)),
    ],
)
def test_discrete_hazard_bounds_contain_the_hazard(dist, params):
    # hf(k) = df(k) / sf(k - 1); the bound was built on df(k) / sf(k):
    # Poisson(4) at k = 6: hf 0.371 but the bound was about 0.588.
    np.random.seed(5)
    model = dist.fit(dist.random(200, *params))
    k = np.array([2.0, 4.0, 6.0])
    hf = model.hf(k)
    np.testing.assert_allclose(hf, model.df(k) / model.sf(k - 1), rtol=1e-12)
    cb = model.cb(k, on="hf")
    assert np.all(cb[:, 0] <= hf) and np.all(hf <= cb[:, 1])
    # A discrete hazard is a probability: the bounds stay in [0, 1].
    assert np.all((cb >= 0) & (cb <= 1))
    # The interval closes onto the hazard as alpha_ci -> 1.
    np.testing.assert_allclose(
        model.cb(k, on="hf", alpha_ci=1 - 1e-6), np.c_[hf, hf], rtol=1e-5
    )


def test_discrete_lfp_hazard_is_conditioned_on_the_step_before():
    # Parametric.hf of a limited-failure (or zero-inflated) discrete model
    # was df(k) / sf(k), not the discrete hazard df(k) / sf(k - 1) that
    # the distributions and the other models use.
    model = surv.Poisson.from_params([3.0], lfp_p=0.8)
    k = np.array([0.0, 2.0, 5.0])
    np.testing.assert_allclose(
        model.hf(k), model.df(k) / model.sf(k - 1), rtol=1e-12
    )


def test_param_cb_at_the_edge_of_an_interval_support():
    # ARI's fixture fit puts rho at exactly 1.0, the upper end of (0, 1):
    # param_cb('rho') raised ZeroDivisionError (the logit of 1), then gave
    # nan with a warning. Since #461 its interval runs from its one-sided
    # profile-likelihood bound to the boundary: method='lr'. The Wald
    # bound there is nan with one warning naming method='lr' (#1634: on
    # the edge the information gives no variance, Self and Liang 1987).
    model = fresh_conformance_fit("ARI")
    two_sided = no_warnings(model.param_cb, "rho", method="lr")
    lower = no_warnings(model.param_cb, "rho", bound="lower", method="lr")
    assert two_sided[1] == 1 and 0 < two_sided[0] < 1
    assert lower.shape == (1,) and two_sided[0] < lower[0] < 1
    with pytest.warns(RuntimeWarning, match="'rho' is undefined.*'lr'") as rec:
        wald = model.param_cb("rho")
    assert np.all(np.isnan(wald)) and len(rec) == 1


def test_parametric_param_cb_with_a_negative_variance_warns():
    np.random.seed(8)
    model = surv.Weibull.fit(surv.Weibull.random(30, 10, 3))
    # param_cb reads covariance(), not hess_inv (which is only the
    # inverse Hessian): break the covariance by hand
    model._covariance = np.array([[-1.0, 0.0], [0.0, 0.1]])
    with pytest.warns(RuntimeWarning, match="'alpha' is undefined") as rec:
        cb = model.param_cb("alpha")
    assert np.all(np.isnan(cb)) and len(rec) == 1
    assert rec[0].filename == __file__
    # The other parameter's bound is unaffected, and silent.
    assert np.all(np.isfinite(no_warnings(model.param_cb, "beta")))


def test_function_cb_with_a_negative_variance_warns():
    # A covariance that is not positive definite makes the delta-method
    # variance negative: the bounds were a silent [nan, nan]. (The censored
    # Uniform fit that showed it is refused since #460, so the covariance
    # is broken by hand here.)
    model = fresh_conformance_fit("Weibull")
    model._covariance = -np.abs(np.asarray(model.hess_inv))
    with pytest.warns(RuntimeWarning, match=r"df at x = \[1.0, 5.0\]") as rec:
        cb = model.cb([1.0, 5.0], on="df")
    assert len(rec) == 1 and rec[0].filename == __file__
    assert np.all(np.isnan(cb))


def _far_tail_weibull():
    rng = np.random.default_rng(9)
    t = 500 * rng.weibull(1.8, 25)
    cen = rng.uniform(200, 900, 25)
    return surv.Weibull.fit(np.minimum(t, cen), (t > cen).astype(int))


def test_652_each_x_has_its_own_wald_bound_far_in_the_tail():
    # One x far in the tail made every x's hf bound nan, with a warning
    # blaming the covariance; each x's bound is now its own, and the hazard
    # is taken from the log density and log survival, finite there.
    model = _far_tail_weibull()
    alone = no_warnings(model.cb, [300.0], on="hf")
    both = no_warnings(model.cb, [300.0, 1e6], on="hf")
    np.testing.assert_allclose(both[0], alone[0], rtol=1e-12)
    hf = model.hf(1e6)
    assert both[1, 0] < hf < both[1, 1]
    for on in ("sf", "ff", "df"):
        band = no_warnings(model.cb, [300.0, 1e6], on=on)
        np.testing.assert_allclose(band[0], model.cb([300.0], on=on)[0])
    # Hf on the log scale: it contains the estimate (it was [inf, inf]),
    # and agrees with -log of the sf band where that is finite.
    H = no_warnings(model.cb, [300.0, 1e6], on="Hf")
    assert H[1, 0] < model.Hf(1e6) < H[1, 1] < np.inf
    sf = model.cb([300.0], on="sf")
    np.testing.assert_allclose(H[0], -np.log(sf[0, ::-1]), rtol=1e-12)
    upper = model.cb([300.0, 1e6], on="Hf", bound="upper")
    assert model.Hf(1e6) < upper[1] < H[1, 1]


def test_652_an_overflowing_gradient_is_named_not_the_covariance():
    # Where a gradient overflows at one x (a Gumbel's hazard, e^(x/sigma),
    # far in its tail), that x alone is nan, and the warning says so (the
    # covariance is fine).
    np.random.seed(1)
    model = surv.Gumbel.fit(surv.Gumbel.random(50, 10, 2))
    with pytest.warns(RuntimeWarning, match=r"hf at x = \[10000.0\]") as rec:
        band = model.cb([8.0, 1e4], on="hf")
    assert len(rec) == 1 and rec[0].filename == __file__
    assert "overflow" in str(rec[0].message)
    assert "positive definite" not in str(rec[0].message)
    assert np.all(np.isfinite(band[0])) and np.all(np.isnan(band[1]))


# ---------------------------------------------------------------------------
# ``param_cb`` on the offset.
# ---------------------------------------------------------------------------


def test_param_cb_gamma_gives_a_clear_error():
    np.random.seed(0)
    x = surv.Weibull.random(50, 10, 2) + 5
    with pytest.raises(ValueError, match="only estimated for offset"):
        surv.Weibull.fit(x).param_cb("gamma")
    with pytest.raises(ValueError, match="Smith 1985"):
        surv.Weibull.fit(x, offset=True, fixed={"beta": 1.5}).param_cb("gamma")
    with pytest.raises(ValueError, match="Unknown parameter 'shape'"):
        surv.Weibull.fit(x).param_cb("shape")


# ---------------------------------------------------------------------------
# ``param_cb`` on a fixed parameter; an unknown ``bound``.
# ---------------------------------------------------------------------------


W, E, G = surv.Weibull, surv.Exponential, surv.Geometric


def test_param_cb_on_a_fixed_parameter_agrees_between_methods():
    model = W.fit([1.0, 2, 3, 4, 5, 6], fixed={"beta": 2.0})
    assert np.array_equal(model.param_cb("beta"), [2.0, 2.0])
    assert np.array_equal(model.param_cb("beta", method="lr"), [2.0, 2.0])
    assert np.array_equal(
        model.param_cb("beta", bound="lower", method="lr"), [2.0]
    )


def test_cb_rejects_an_unknown_bound():
    model = W.fit([1.0, 2, 3, 4, 5])
    with pytest.raises(ValueError, match="'bound' must be one of"):
        model.cb([2.0], bound="both")


def test_605_covariance_is_a_method_and_cov_matrix_gone():
    np.random.seed(1)
    model = surv.Weibull.fit(surv.Weibull.random(50, 10, 3))
    cov = model.covariance()
    assert cov.shape == (2, 2) and np.allclose(cov, model.hess_inv)
    # Deprecated in v0.23, removed in v0.24
    assert not hasattr(model, "cov_matrix")
    # Saved under one key, and a dict written before v0.23 still loads
    d = model.to_dict()
    assert "covariance" in d and "cov_matrix" not in d
    d["cov_matrix"] = d.pop("covariance")
    np.testing.assert_array_equal(surv.from_dict(d).covariance(), cov)
    # A model without one says why
    built = surv.Weibull.from_params([10, 3])
    with pytest.raises(ValueError, match="no parameter covariance"):
        built.covariance()


@pytest.mark.parametrize("zi", [False, True])
def test_728_Hf_bound_below_the_support_is_plus_zero(zi):
    # -log of the survival band's 1 there was -0.0 (#728).
    np.random.seed(0)
    x = surv.Weibull.random(40, 10, 2)
    model = surv.Weibull.fit(np.r_[np.zeros(10), x] if zi else x, zi=zi)
    for bound in ("two-sided", "lower", "upper"):
        cb = model.cb([-1.0, 0.0], on="Hf", bound=bound)
        at_zero = cb[:1] if zi else cb
        assert np.all(at_zero == 0) and not np.any(np.signbit(at_zero))


# ---------------------------------------------------------------------------
# The delta method's Jacobian in forward mode: one pass per parameter
# rather than one per point, exact, and the same as the reverse-mode one.
# ---------------------------------------------------------------------------
FORWARD_FAMILIES = {
    "Weibull": (10.0, 2.0),
    "Exponential": (0.1,),
    "Rayleigh": (8.0,),
    "LogNormal": (2.0, 0.5),
    "LogLogistic": (10.0, 3.0),
    "Normal": (10.0, 3.0),
    "Gumbel": (10.0, 2.0),
    "GumbelLEV": (10.0, 2.0),
    "Logistic": (10.0, 2.0),
    "Gamma": (3.0, 0.3),
}


def _jacobian_cases():
    for name in FORWARD_FAMILIES:
        yield name, {}
        if name not in ("Normal", "Gumbel", "GumbelLEV", "Logistic"):
            yield name, {"lfp": True, "zi": True}


@pytest.mark.parametrize("name,kw", list(_jacobian_cases()))
def test_forward_jacobian_is_the_reverse_one(name, kw):
    from surpyval.univariate.parametric.parametric import (
        _parameter_jacobian,
    )

    dist = getattr(surv, name)
    rng = np.random.default_rng(3)
    x = dist.random(300, *FORWARD_FAMILIES[name], random_state=rng)
    if kw:
        x = np.r_[x, np.zeros(10)]
    model = dist.fit(x, **kw)
    ctx = model._cb_context()
    t = np.quantile(x[x > 0], [0.02, 0.3, 0.6, 0.98])
    for full in (model._cb_full_sf, model._cb_full_ff, model._cb_full_Hf):

        def f(phi):
            return full(t, phi, ctx)

        reverse = np.atleast_2d(jacobian(f)(ctx.phi_hat))
        forward = _parameter_jacobian(f, ctx.phi_hat)
        np.testing.assert_allclose(forward, reverse, rtol=1e-13, atol=0)


def test_a_family_without_forward_rules_uses_reverse_once():
    from surpyval.univariate.parametric import parametric

    rng = np.random.default_rng(4)
    model = surv.Beta.fit(surv.Beta.random(200, 2, 5, random_state=rng))
    t = np.linspace(0.05, 0.9, 7)
    first = model.cb(t)
    keys = {k for k in parametric._REVERSE_ONLY if k[0] is type(model.dist)}
    assert keys  # betainc has no forward rule: remembered
    np.testing.assert_array_equal(model.cb(t), first)


@pytest.mark.parametrize(
    "fn,derivative",
    [
        ("expit", lambda x: np.exp(-x) / (1 + np.exp(-x)) ** 2),
        ("ndtr", lambda x: np.exp(-0.5 * x * x) / np.sqrt(2 * np.pi)),
    ],
)
def test_forward_rules_are_the_derivatives(fn, derivative):
    from autograd.differential_operators import make_jvp

    if fn == "expit":
        from autograd.scipy.special import expit as f
    else:
        from surpyval.utils.normal import ndtr as f
    x = np.linspace(-6.0, 6.0, 25)
    tangent = make_jvp(f)(x)(np.ones_like(x))[1]
    np.testing.assert_allclose(tangent, derivative(x), rtol=1e-12)


def test_log_ndtr_forward_rule_far_in_the_left_tail():
    from autograd import elementwise_grad
    from autograd.differential_operators import make_jvp

    from surpyval.utils.normal import log_ndtr

    x = np.array([-40.0, -10.0, -1.0, 0.0, 3.0])
    tangent = make_jvp(log_ndtr)(x)(np.ones_like(x))[1]
    np.testing.assert_allclose(
        tangent, elementwise_grad(log_ndtr)(x), rtol=1e-13
    )
