"""The hazard ratio ``hr`` against closed forms, far into both tails.

The identities every distribution keeps (``R ** (1 - b) * R ** b = R``,
``isf(sf(t)) == t``, ``hr = 1`` unchanged, saving) are swept over the
registry in ``tests/conformance/test_hazard_ratio.py``. Here the values:
the Weibull and exponential, whose hazard-scaled forms are their own
families, with exact references (``fractions``); the lognormal and gamma
against their survival functions raised to ``hr``; the moments worked out
numerically against closed forms (a gamma of shape 1 is an exponential,
and the minimum of two normals has a known mean and variance); and the
refusals.
"""

import math
import pickle
import warnings
from fractions import Fraction

import numpy as np
import pytest
from scipy.special import gammaincc, log_ndtr

import surpyval as sp
from surpyval import serialisation

EPS = np.finfo(float).eps


def _close(got, want, rtol):
    """``got`` within ``rtol`` (relative tolerances, one per entry) of
    ``want``: ``assert_allclose`` takes one ``rtol``."""
    got = np.asarray(got, dtype=float)
    want = np.asarray(want, dtype=float)
    zero = want == 0
    assert np.all(got[zero] == 0), (got, want)
    with np.errstate(invalid="ignore"):
        err = np.where(zero, 0.0, np.abs(got - want) / np.abs(want))
    assert np.all(err <= rtol), (got, want, err / rtol)


def _sensitive(hr_times_H):
    """The relative error ``exp(-hr H)`` may carry from rounding its
    argument: a few ulps of ``1 + hr H``."""
    return 8 * EPS * (1 + np.asarray(hr_times_H, dtype=float))


# x, and the Weibull(10, 2) cumulative hazard there, exactly
X = [
    Fraction(1, 10**7),
    Fraction(1, 1000),
    Fraction(1, 2),
    Fraction(5),
    Fraction(10),
    Fraction(40),
    Fraction(120),
    Fraction(260),
]
H_WEIBULL = [(x / 10) ** 2 for x in X]


@pytest.mark.parametrize("hr", [Fraction(1, 4), Fraction(3)])
def test_weibull_functions_are_exact(hr):
    model = sp.Weibull.from_params([10, 2], hr=float(hr))
    x = np.array([float(v) for v in X])
    hH = [hr * H for H in H_WEIBULL]
    want_H = np.array([float(v) for v in hH])
    np.testing.assert_allclose(model.Hf(x), want_H, rtol=2 * EPS, atol=0)
    want_sf = np.array([math.exp(-float(v)) for v in hH])
    _close(model.sf(x), want_sf, _sensitive(want_H))
    # ff in the lower tail: -expm1(-u) = u - u^2/2 + u^3/6 - ...
    small = [v for v in hH if v < Fraction(1, 100)]
    want_ff = [
        float(sum(-((-u) ** k) / math.factorial(k) for k in range(1, 12)))
        for u in small
    ]
    np.testing.assert_allclose(
        model.ff(x[: len(small)]), want_ff, rtol=4 * EPS, atol=0
    )
    # the hazard: hr * 2 x / 100, and the density hr h0 R
    want_h = np.array([float(hr * 2 * Fraction(v) / 100) for v in X])
    np.testing.assert_allclose(model.hf(x), want_h, rtol=2 * EPS, atol=0)
    _close(model.df(x), want_h * want_sf, _sensitive(want_H))
    # isf back in the upper tail (below 1/2: above, sf near 1 holds too
    # few digits of t to give it back, as for qf)
    up = (want_sf > 0) & (want_sf < 0.5)
    np.testing.assert_allclose(model.isf(want_sf[up]), x[up], rtol=1e-13)


def test_weibull_is_its_family_at_a_shorter_scale():
    hr = 3.0
    model = sp.Weibull.from_params([10, 2], hr=hr, gamma=2.0, f0=0.1)
    same = sp.Weibull.from_params(
        [10 * hr ** (-1 / 2), 2],
        gamma=2.0,
        f0=float(1 - Fraction(9, 10) ** 3),
    )
    x = np.array([0.0, 1.0, 2.5, 5.0, 12.0, 30.0])
    for fname in ("sf", "ff", "Hf", "hf", "df"):
        np.testing.assert_allclose(
            getattr(model, fname)(x),
            getattr(same, fname)(x),
            rtol=1e-13,
            err_msg=fname,
        )
    p = np.array([0.0, 0.05, 0.2, 0.5, 0.9, 1 - 1e-12])
    # 1 - p = ((1 - f0) R0(t - gamma)) ** hr: t = gamma + alpha sqrt(-log
    # R0), log R0 = log(1 - p) / hr - log(1 - f0) (the family's own qf
    # loses digits near 1 in its (p - f0') / (1 - f0'))
    log_r0 = np.log1p(-p) / hr - np.log1p(-0.1)
    want = np.where(
        p <= 1 - 0.9**hr, 0.0, 2.0 + 10 * np.sqrt(np.maximum(-log_r0, 0))
    )
    np.testing.assert_allclose(model.qf(p), want, rtol=1e-13)
    np.testing.assert_allclose(model.qf(p[:-1]), same.qf(p[:-1]), rtol=1e-13)
    # the moments are the family's closed forms
    assert model.mean() == same.mean()
    assert model.var() == same.var()
    assert model.moment(3) == same.moment(3)
    np.testing.assert_array_equal(model.mrl(x), same.mrl(x))
    assert model.mean(tau=7.0) == same.mean(tau=7.0)
    plain = sp.Weibull.from_params([10, 2], hr=hr)
    assert (
        plain.entropy()
        == sp.Weibull.from_params([10 * hr ** (-1 / 2), 2]).entropy()
    )


def test_exponential_rate_is_scaled():
    model = sp.Exponential.from_params([0.5], hr=4.0)
    assert model.mean() == 0.5
    assert model.var() == 0.25
    # sf = exp(-2 t): isf(1e-300) = 150 log(10)
    np.testing.assert_allclose(
        model.isf(1e-300), 150 * math.log(10), rtol=2 * EPS
    )
    np.testing.assert_allclose(model.Hf(300.0), 600.0, rtol=EPS)
    np.testing.assert_allclose(model.ff(1e-20), 2e-20, rtol=EPS)
    np.testing.assert_allclose(model.qf(1e-20), 5e-21, rtol=2 * EPS)


def test_lognormal_is_its_survival_raised_to_hr():
    mu, sigma, hr = 2.0, 0.5, 0.3
    model = sp.LogNormal.from_params([mu, sigma], hr=hr)
    x = np.array([1e-3, 0.5, 7.4, 30.0, 300.0, 3000.0])
    z = (np.log(x) - mu) / sigma
    want_H = -hr * log_ndtr(-z)
    np.testing.assert_allclose(model.Hf(x), want_H, rtol=1e-13)
    _close(model.sf(x), np.exp(-want_H), 1e-13 * (1 + want_H))
    np.testing.assert_allclose(
        model.ff(x[:2]), -np.expm1(-want_H[:2]), rtol=1e-13
    )


def test_gamma_is_its_survival_raised_to_hr():
    shape, rate, hr = 2.5, 0.5, 0.5
    model = sp.Gamma.from_params([shape, rate], hr=hr)
    x = np.array([0.1, 3.0, 20.0, 200.0, 1000.0])
    sf0 = gammaincc(shape, rate * x)
    np.testing.assert_allclose(model.sf(x), sf0**hr, rtol=1e-12)
    s = np.asarray(model.sf(x))
    np.testing.assert_allclose(model.isf(s), x, rtol=1e-12)


def test_zero_inflation_mass_is_scaled():
    model = sp.Weibull.from_params([10, 2], f0=0.2, hr=2.0)
    mass = 1 - 0.8**2
    for value in (model.df(0.0), model.hf(0.0), model.ff(0.0)):
        np.testing.assert_allclose(value, mass, rtol=4 * EPS)
    assert model.df(0.0, continuous=True) == 0.0
    assert model.sf(-1.0) == 1.0
    assert model.qf(mass * 0.99) == 0.0


def test_numerical_moments_against_closed_forms():
    # A gamma of shape 1 is an exponential, so not its own family here:
    # rate 0.5 at hr 3 is an exponential of rate 1.5
    model = sp.Gamma.from_params([1.0, 0.5], hr=3.0)
    np.testing.assert_allclose(model.mean(), 1 / 1.5, rtol=1e-10)
    np.testing.assert_allclose(model.var(), 1 / 1.5**2, rtol=1e-9)
    np.testing.assert_allclose(model.moment(3), 6 / 1.5**3, rtol=1e-9)
    np.testing.assert_allclose(model.mrl([0.0, 4.0]), 1 / 1.5, rtol=1e-9)
    np.testing.assert_allclose(
        model.mean(tau=2.0), -math.expm1(-3.0) / 1.5, rtol=1e-10
    )
    # The minimum of two normals: mu - sigma / sqrt(pi), variance
    # sigma^2 (1 - 1 / pi)
    normal = sp.Normal.from_params([10.0, 2.0], hr=2.0)
    np.testing.assert_allclose(
        normal.mean(), 10 - 2 / math.sqrt(math.pi), rtol=1e-10
    )
    np.testing.assert_allclose(normal.var(), 4 * (1 - 1 / math.pi), rtol=1e-8)


def test_a_zero_inflated_model_with_an_offset():
    # Those dead on arrival are at 0, not at the offset: 7.94 for 6.84
    alive = 0.7**0.7
    plain = sp.LogNormal.from_params([1.0, 0.5], hr=0.7)
    model = sp.LogNormal.from_params([1.0, 0.5], gamma=5.0, f0=0.3, hr=0.7)
    m1, m2 = plain.mean(), plain.moment(2)
    assert model.mean() == pytest.approx(alive * (5 + m1), rel=1e-9)
    second = alive * (25 + 10 * m1 + m2)
    assert model.moment(2) == pytest.approx(second, rel=1e-9)


# The parameters of a life in units of ``s``
UNITS = {
    "LogNormal": lambda s: [np.log(10 * s), 0.8],
    "Gamma": lambda s: [2.3, 0.2 / s],
    "Normal": lambda s: [-3 * s, 4 * s],
    "Logistic": lambda s: [10 * s, 4 * s],
    "Gumbel": lambda s: [2 * s, 4 * s],
}


@pytest.mark.parametrize("name", sorted(UNITS))
def test_the_unit_of_time_does_not_matter(name):
    # Lives of ten million cycles had a mean, a second moment and a mean
    # residual life of about -1, and ones of 1e-5 a mean of 0
    def summaries(s):
        model = getattr(sp, name).from_params(UNITS[name](s), hr=0.6)
        return np.r_[
            model.mean() / s,
            model.moment(2) / s**2,
            model.mrl(np.array([0.0, 5.0, 20.0]) * s) / s,
            model.entropy() - np.log(s),
        ]

    want = summaries(1.0)
    for s in (1e-6, 1e-3, 1e3, 1e7):
        np.testing.assert_allclose(summaries(s), want, rtol=1e-8)


def test_the_bounds_on_a_mean_in_a_large_unit():
    x = np.random.default_rng(4).lognormal(np.log(12.0), 0.7, 40)
    small = sp.LogNormal.fit(x, hr=0.6)
    large = sp.LogNormal.fit(1e6 * x, hr=0.6)
    for method in ("wald", "lr"):
        got = large.mean_cb(method=method) / 1e6
        assert got == pytest.approx(small.mean_cb(method=method), rel=1e-5)
        got = large.mrl_cb([5e6], method=method) / 1e6
        want = small.mrl_cb([5.0], method=method)
        assert got == pytest.approx(want, rel=1e-5)


def test_the_residual_life_of_a_heavy_tail_is_infinite():
    # (the survival falls as t ** -0.63: -46 before)
    model = sp.LogLogistic.from_params([10.0, 0.9], hr=0.7)
    assert model.mean() == np.inf and model.moment(2) == np.inf
    assert (model.mrl([0.0, 5.0, 1e4]) == np.inf).all()
    # and falling as t ** -1.8, the mean alone is finite
    model = sp.LogLogistic.from_params([10.0, 3.0], hr=0.6)
    mean = 10 * math.gamma(4 / 3) * math.gamma(0.6 - 1 / 3) / math.gamma(0.6)
    assert model.mean() == pytest.approx(mean, rel=1e-9)
    assert model.mrl([0.0])[0] == pytest.approx(mean, rel=1e-9)
    assert model.moment(2) == np.inf


def test_limited_failure_population_never_fails():
    model = sp.Gamma.from_params([2.0, 1.0], lfp_p=0.8, hr=2.0)
    assert model.mean() == np.inf and model.var() == np.inf
    np.testing.assert_allclose(model.sf(1e6), 0.2**2, rtol=4 * EPS)
    assert model.qf(1 - 0.2**2 + 1e-9) == np.inf
    with pytest.raises(ValueError, match="mean.*tau"):
        model.mean(defective=True)


def test_refusals_say_what_to_do():
    for bad in (0, -1.0, np.inf, np.nan, True, "2"):
        with pytest.raises(ValueError, match="hr, the hazard ratio"):
            sp.Weibull.from_params([10, 2], hr=bad)
    with pytest.raises(ValueError, match="1 - \\(1 - q\\) \\*\\* hr"):
        sp.Bernoulli.from_params([0.3], hr=2.0)
    with pytest.raises(ValueError, match="sum -p \\* log\\(p\\)"):
        sp.Poisson.from_params([3.0], hr=2.0).entropy()
    with pytest.raises(ValueError, match="sum the survival beyond"):
        sp.Poisson.from_params([3.0], hr=2.0).mrl(2)
    # a power-law tail: P(T > k) ~ k ** (-0.5 * 1.5), no finite mean
    with pytest.raises(ValueError, match="has not settled"):
        sp.BetaGeometric.from_params([0.5, 1.0], hr=1.5).mean()


def test_with_params_extras_and_repr():
    model = sp.Weibull.from_params([10, 2], gamma=1.0)
    scaled = model.with_params([10, 2], hr=0.5)
    assert scaled.extras == {"gamma": 1.0, "hr": 0.5}
    assert scaled.with_params([12, 2]).hr == 0.5
    assert "Hazard ratio (hr)   : 0.5" in repr(scaled)
    assert "Hazard ratio" not in repr(model)
    with pytest.raises(ValueError, match="hr, the hazard ratio"):
        model.with_params([10, 2], hr=-2)


def test_saving_needs_schema_5(monkeypatch):
    model = sp.Weibull.from_params([10, 2], hr=0.5)
    d = model.to_dict()
    assert d["hr"] == 0.5 and d["schema"] == 5
    plain = sp.Weibull.from_params([10, 2], hr=1)
    assert "hr" not in plain.to_dict()
    assert plain.to_dict()["schema"] == 1
    assert pickle.loads(pickle.dumps(model)).hr == 0.5
    # A reader of schema 4 (SurPyval 0.28) refuses it
    monkeypatch.setattr(serialisation, "SCHEMA_VERSION", 4)
    with pytest.raises(ValueError, match="Upgrade surpyval"):
        sp.from_dict(d)


def test_draws_go_through_isf():
    model = sp.Weibull.from_params([10, 2], hr=4.0)
    same = sp.Weibull.from_params([5.0, 2])
    np.random.seed(7)
    drawn = model.random(200)
    np.random.seed(7)
    np.testing.assert_allclose(drawn, same.random(200), rtol=1e-13)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert np.isnan(model.qf(1.5)) and np.isnan(model.isf(-0.1))


# -- fitting with a known hazard ratio, and its bounds --------------------

FIT_RTOL = 1e-6  # two searches of the same likelihood, each to its tolerance


def _censored_sample():
    x = sp.Weibull.random(60, 10, 2.5, random_state=1)
    c = (x > 14).astype(int)
    return np.minimum(x, 14), c


def _data_of_every_kind():
    return sp.SurpyvalData(
        x=[0.5, 2.0, 3.0, 4.0, [5.0, 6.0], [1.0, 7.0], 8.0, 9.0, 12.0],
        c=[0, 0, 1, -1, 2, 2, 0, 1, 0],
        n=[1, 2, 1, 1, 1, 1, 3, 2, 1],
        t=[[0.1, np.inf]] * 4 + [[-np.inf, 20.0]] * 5,
    )


@pytest.mark.parametrize("hr", [0.3, 2.0])
def test_likelihood_of_a_weibull_is_its_familys(hr):
    data = _data_of_every_kind()
    a, b = 10.0, 1.7
    got = sp.Weibull._neg_ll_func(data, a, b, 0.0, 0.0, 1.0, hr=hr)
    want = sp.Weibull._neg_ll_func(data, a * hr ** (-1 / b), b, 0.0, 0.0, 1.0)
    np.testing.assert_allclose(got, want, rtol=1e-12)


@pytest.mark.parametrize("hr", [0.3, 2.0])
def test_likelihood_is_the_models_own(hr):
    # every kind of observation, against the hazard-scaled model's own
    # functions: the density, R, F and the windows of R
    gamma, f0, p = 0.0, 0.1, 0.8
    model = sp.Gamma.from_params([2.0, 0.4], f0=f0, lfp_p=p, hr=hr)
    data = _data_of_every_kind()
    got = sp.Gamma._log_likelihood(data, 2.0, 0.4, gamma, f0, p, hr=hr)
    # the likelihood's terms as SurpyvalData sorts the rows (a censored
    # row with a finite truncation is the interval it implies)
    sf = model.sf
    want = np.sum(data.n_o * np.log(model.df(data.x_o)))
    want += np.sum(data.n_r * np.log(sf(data.x_r)))
    want += np.sum(data.n_l * np.log(model.ff(data.x_l)))
    want += np.sum(data.n_i * np.log(sf(data.x_il) - sf(data.x_ir)))
    # a window open above holds the units that never fail too
    tr = data.tr_unique
    beyond = np.where(np.isfinite(tr), sf(np.where(np.isfinite(tr), tr, 1)), 0)
    want -= np.sum(data.n_t_unique * np.log(sf(data.tl_unique) - beyond))
    np.testing.assert_allclose(got, want, rtol=1e-12)


def test_a_fit_with_hr_is_the_familys_fit():
    x, c = _censored_sample()
    plain = sp.Weibull.fit(x, c)
    scaled = sp.Weibull.fit(x, c, hr=2.0)
    assert scaled.hr == 2.0 and scaled.maximum == "not proven"
    alpha, beta = plain.params
    np.testing.assert_allclose(
        scaled.params, [alpha * 2 ** (1 / beta), beta], rtol=FIT_RTOL
    )
    np.testing.assert_allclose(scaled.neg_ll(), plain.neg_ll(), rtol=1e-10)
    t = np.array([3.0, 8.0, 13.0])
    for on in ("sf", "ff", "Hf", "hf", "df"):
        np.testing.assert_allclose(
            scaled.cb(t, on=on), plain.cb(t, on=on), rtol=FIT_RTOL
        )
    np.testing.assert_allclose(
        scaled.quantile_cb([0.1, 0.5]),
        plain.quantile_cb([0.1, 0.5]),
        rtol=FIT_RTOL,
    )
    # the shape's profile likelihood is the same
    np.testing.assert_allclose(
        scaled.param_cb("beta", method="lr"),
        plain.param_cb("beta", method="lr"),
        rtol=FIT_RTOL,
    )
    # the refits carry hr
    boot = scaled.bootstrap(20, random_state=1)
    assert all(m.hr == 2.0 for m in boot.models)
    # saved with it, and bounded the same once restored
    back = sp.from_dict(scaled.to_dict())
    np.testing.assert_array_equal(back.cb(t), scaled.cb(t))


def test_a_fit_with_hr_one_is_the_fit():
    x, c = _censored_sample()
    one = sp.Weibull.fit(x, c, hr=1)
    plain = sp.Weibull.fit(x, c)
    np.testing.assert_array_equal(one.params, plain.params)
    np.testing.assert_array_equal(one.covariance(), plain.covariance())
    assert one.to_dict() == plain.to_dict()


def test_fits_with_hr_refuse_what_they_cannot_carry():
    x, c = _censored_sample()
    with pytest.raises(ValueError, match="how='MLE'"):
        sp.Weibull.fit(x, c, how="MPP", hr=2.0)


def test_lr_bounds_on_functions_are_the_familys():
    # A Weibull with a known hr is the Weibull at alpha * hr ** (-1 /
    # beta): one-to-one, so its likelihood region is the family's, and so
    # is the extreme of every function over it.
    x, c = _censored_sample()
    plain = sp.Weibull.fit(x, c)
    scaled = sp.Weibull.fit(x, c, hr=2.0)
    t = np.array([3.0, 8.0, 13.0])
    for on in ("sf", "ff", "Hf", "hf", "df"):
        for bound in ("two-sided", "lower", "upper"):
            np.testing.assert_allclose(
                scaled.cb(t, on=on, method="lr", bound=bound),
                plain.cb(t, on=on, method="lr", bound=bound),
                rtol=FIT_RTOL,
            )
    np.testing.assert_allclose(
        scaled.quantile_cb([0.1, 0.5, 0.9], method="lr"),
        plain.quantile_cb([0.1, 0.5, 0.9], method="lr"),
        rtol=FIT_RTOL,
    )


def test_lr_bounds_of_an_exponential_are_its_rates():
    # One parameter: the band on sf(t) = exp(-hr * rate * t) is that
    # function of the rate's own likelihood-ratio interval.
    x, c = _censored_sample()
    model = sp.Exponential.fit(x, c, hr=0.5)
    lo, hi = model.param_cb("failure_rate", method="lr")
    t = np.array([2.0, 5.0, 20.0])
    want = np.column_stack([np.exp(-0.5 * hi * t), np.exp(-0.5 * lo * t)])
    np.testing.assert_allclose(model.cb(t, method="lr"), want, rtol=1e-8)
    # qf(p) = -log(1 - p) / (hr * rate)
    p = np.array([0.1, 0.5])
    want_q = np.column_stack(
        [-np.log1p(-p) / (0.5 * hi), -np.log1p(-p) / (0.5 * lo)]
    )
    np.testing.assert_allclose(
        model.quantile_cb(p, method="lr"), want_q, rtol=1e-8
    )


def test_lr_bound_is_on_the_deviance_contour():
    # A lognormal with hr is no lognormal: check the bound directly, as
    # the least deviance with sf(5) held at it, which is the critical
    # value at each end.
    from scipy.optimize import minimize
    from scipy.stats import chi2

    x, c = _censored_sample()
    model = sp.LogNormal.fit(x, c, hr=0.5)
    nll_hat = model.neg_ll()

    def nll(theta):
        return sp.LogNormal._neg_ll_func(
            model.surv_data, *theta, 0.0, 0.0, 1.0, hr=0.5
        )

    lower, upper = model.cb([5.0], method="lr")[0]
    assert lower < model.sf(5.0) < upper
    for end in (lower, upper):
        held = {
            "type": "eq",
            "fun": lambda th, end=end: float(
                sp.LogNormal.from_params(th, hr=0.5).sf(5.0)
            )
            - end,
        }
        found = minimize(
            nll,
            model.params,
            constraints=[held],
            method="SLSQP",
            options={"ftol": 1e-14, "maxiter": 500},
        )
        np.testing.assert_allclose(
            2 * (found.fun - nll_hat), chi2.ppf(0.95, 1), rtol=1e-8
        )


def test_lr_bounds_with_hr_and_the_other_options():
    x, c = _censored_sample()
    t = np.array([5.0, 10.0])
    for model in (
        sp.Weibull.fit(x, c, hr=2.0, offset=True),
        sp.Weibull.fit(x, c, hr=2.0, lfp=True),
        sp.Poisson.fit(np.round(x).astype(int), hr=2.0),
    ):
        for on in ("sf", "Hf", "hf", "df"):
            band = model.cb(t, on=on, method="lr")
            point = getattr(model, on)(t)
            assert np.all(band[:, 0] <= point) and np.all(point <= band[:, 1])
        q = model.quantile_cb(0.5, method="lr")
        assert q[0] <= model.qf(0.5) <= q[1]


@pytest.mark.parametrize("method", ["wald", "lr"])
def test_summary_bounds_are_the_familys(method):
    # The mean, mean residual life and restricted mean of a Weibull with
    # hr are the plain fit's (one model, reparameterised); the delta
    # method is invariant to that too, at the maximum.
    x, c = _censored_sample()
    plain = sp.Weibull.fit(x, c)
    scaled = sp.Weibull.fit(x, c, hr=2.0)
    np.testing.assert_allclose(
        scaled.mean_cb(method=method),
        plain.mean_cb(method=method),
        rtol=FIT_RTOL,
    )
    t = np.array([2.0, 8.0])
    np.testing.assert_allclose(
        scaled.mrl_cb(t, method=method),
        plain.mrl_cb(t, method=method),
        rtol=FIT_RTOL,
    )
    taus = np.array([5.0, 10.0])
    np.testing.assert_allclose(
        scaled.rmst_cb(taus, method=method),
        plain.rmst_cb(taus, method=method),
        rtol=FIT_RTOL,
    )
    if method == "wald":
        got, want = scaled.rmst(10.0), plain.rmst(10.0)
        for key in ("rmst", "se", "lower", "upper"):
            np.testing.assert_allclose(got[key], want[key], rtol=FIT_RTOL)


def test_wald_mean_of_an_exponential_with_hr():
    # mean = 1 / (hr * rate); the delta method on log(mean) has the
    # standard error se(rate) / rate.
    from scipy.stats import norm

    x, c = _censored_sample()
    model = sp.Exponential.fit(x, c, hr=0.5)
    rate = model.params[0]
    se = np.sqrt(model.covariance()[0, 0]) / rate
    z = norm.ppf(0.975)
    mean = 1 / (0.5 * rate)
    np.testing.assert_allclose(
        model.mean_cb(), mean * np.exp([-z * se, z * se]), rtol=1e-6
    )
    # memoryless: the mean residual life is the mean at every age
    np.testing.assert_allclose(
        model.mrl_cb([3.0])[0], model.mean_cb(), rtol=1e-6
    )


def test_lr_mean_of_a_lognormal_with_hr_is_on_the_contour():
    from scipy.optimize import minimize
    from scipy.stats import chi2

    x, c = _censored_sample()
    model = sp.LogNormal.fit(x, c, hr=0.5)
    nll_hat = model.neg_ll()

    def nll(theta):
        return sp.LogNormal._neg_ll_func(
            model.surv_data, *theta, 0.0, 0.0, 1.0, hr=0.5
        )

    lower, upper = model.mean_cb(method="lr")
    assert lower < model.mean() < upper
    for end in (lower, upper):
        held = {
            "type": "eq",
            "fun": lambda th, end=end: sp.LogNormal.from_params(
                th, hr=0.5
            ).mean()
            / end
            - 1,
        }
        found = minimize(
            nll,
            model.params,
            constraints=[held],
            method="SLSQP",
            options={"ftol": 1e-14, "maxiter": 500},
        )
        np.testing.assert_allclose(
            2 * (found.fun - nll_hat), chi2.ppf(0.95, 1), rtol=1e-6
        )


def test_summary_bounds_with_hr_contain_the_estimate():
    x, c = _censored_sample()
    model = sp.Gamma.fit(x, c, hr=0.5)
    for method in ("wald", "bootstrap"):
        kw = {} if method == "wald" else {"n_boot": 30, "random_state": 1}
        lo, hi = model.mrl_cb([5.0], method=method, **kw)[0]
        assert lo < model.mrl(5.0) < hi
        lo, hi = model.rmst_cb(10.0, method=method, **kw)
        assert lo < model.mean(tau=10.0) < hi
    res = model.rmst(10.0)
    assert res["lower"] < res["rmst"] < res["upper"] and res["se"] > 0
    np.testing.assert_allclose(res["rmst"], model.mean(tau=10.0), rtol=1e-9)


def test_entropy_by_quadrature_against_closed_forms():
    hr = 2.5
    cases = [
        # a Gumbel's hazard exp((t - mu) / sigma) times hr moves mu by
        # -sigma log hr; the entropy does not depend on the location
        (
            sp.Gumbel.from_params([10.0, 2.0], hr=hr),
            1 + np.euler_gamma + math.log(2.0),
        ),
        # a Rayleigh is a Weibull of shape 2: sigma / sqrt(hr)
        (
            sp.Rayleigh.from_params([3.0], hr=hr),
            1
            + math.log(3.0 / math.sqrt(hr) / math.sqrt(2))
            + np.euler_gamma / 2,
        ),
        # Beta(1, b) has survival (1 - t) ** b, so with hr it is
        # Beta(1, b hr) on a finite support: entropy 1 - 1 / b - log b
        (
            sp.Beta.from_params([1.0, 3.0], hr=hr),
            -math.log(3.0 * hr) + 1 - 1 / (3.0 * hr),
        ),
        # a gamma of shape 1 is the exponential of rate hr * 0.5
        (sp.Gamma.from_params([1.0, 0.5], hr=hr), 1 - math.log(0.5 * hr)),
        # an ExpoWeibull with mu = 1 is the Weibull at alpha hr ** (-1 / 2)
        (
            sp.ExpoWeibull.from_params([10.0, 2.0, 1.0], hr=hr),
            sp.Weibull.from_params([10 * hr**-0.5, 2.0]).entropy(),
        ),
    ]
    for model, want in cases:
        np.testing.assert_allclose(model.entropy(), want, rtol=1e-10)
    # the family's own entropy, through the same quadrature
    np.testing.assert_allclose(
        sp.Beta.from_params([1.0, 3.0], hr=hr).entropy(),
        sp.Beta.from_params([1.0, 3.0 * hr]).entropy(),
        rtol=1e-10,
    )


def test_discrete_moments_by_summing_the_survival():
    hr = 2.5
    # a geometric's constant hazard p becomes 1 - (1 - p) ** hr
    p = 1 - 0.7**hr
    model = sp.Geometric.from_params([0.3], hr=hr)
    np.testing.assert_allclose(model.mean(), 1 / p, rtol=1e-12)
    np.testing.assert_allclose(model.var(), (1 - p) / p**2, rtol=1e-11)
    # E[T^3] of a geometric on 1, 2, ...: (p^2 - 6p + 6) / p^3
    np.testing.assert_allclose(
        model.moment(3), (p**2 - 6 * p + 6) / p**3, rtol=1e-11
    )
    # a discrete Weibull's q becomes q ** hr (its own moments are summed
    # to seven figures)
    dw = sp.DiscreteWeibull.from_params([0.8, 1.5], hr=hr)
    same = sp.DiscreteWeibull.from_params([0.8**hr, 1.5])
    np.testing.assert_allclose(dw.mean(), same.mean(), rtol=1e-8)
    np.testing.assert_allclose(dw.var(), same.var(), rtol=1e-7)
    # a Poisson, against the sum over its own mass function
    poisson = sp.Poisson.from_params([3.0], hr=hr)
    k = np.arange(0, 200, dtype=float)
    pk = poisson.df(k)
    np.testing.assert_allclose(poisson.mean(), np.sum(k * pk), rtol=1e-12)
    np.testing.assert_allclose(
        poisson.moment(2), np.sum(k**2 * pk), rtol=1e-12
    )


def test_mixtures_and_non_parametric_fits_refuse_hr():
    # They take hr= so that the refusal can say what to use; 1 is no
    # hazard ratio, and an invalid one is refused as for any model
    x, c = _censored_sample()
    calls = [
        lambda hr: sp.KaplanMeier.fit(x, c, hr=hr),
        lambda hr: sp.NelsonAalen.fit(x, c, hr=hr),
        lambda hr: sp.Turnbull.fit(x, c, hr=hr),
        lambda hr: sp.MixtureModel.fit(x, c, dist=sp.Weibull, hr=hr),
        lambda hr: sp.MixtureModel(sp.Weibull, 2).fit(x, c, hr=hr),
        lambda hr: sp.MixtureModel.from_params(
            sp.Weibull, [[10, 2], [50, 4]], [0.3, 0.7], hr=hr
        ),
    ]
    for call in calls:
        with pytest.raises(ValueError, match=r"model.sf\(t\) \*\* hr"):
            call(2.0)
        with pytest.raises(ValueError, match="hr, the hazard ratio"):
            call(0)
    np.testing.assert_array_equal(
        sp.KaplanMeier.fit(x, c, hr=1).R, sp.KaplanMeier.fit(x, c).R
    )
    mm = sp.MixtureModel.from_params(
        sp.Weibull, [[10, 2], [50, 4]], [0.3, 0.7], hr=1
    )
    np.testing.assert_allclose(mm.sf([5.0, 40.0]), [0.9336, 0.4647], atol=1e-4)


# -- the quantiles of a hazard ratio far from 1 (#1910) -------------------


def _exact_time(name, H):
    """The time at which the baseline cumulative hazard is ``H``, in
    closed form with 60 digits (``QUANTILE_PARAMS``)."""
    from mpmath import exp, expm1, log, log1p, mpf, sqrt

    return {
        "Weibull": lambda: 1000 * sqrt(H),
        "Exponential": lambda: H / mpf(0.01),
        "Rayleigh": lambda: 50 * sqrt(2 * H),
        "Gumbel": lambda: 100 + 10 * log(H),
        "GumbelLEV": lambda: 100 - 10 * log(-log1p(-exp(-H))),
        "Logistic": lambda: 100 + 10 * log(expm1(H)),
        "LogLogistic": lambda: 100 * exp(log(expm1(H)) / 8),
        "Gompertz": lambda: log1p(H * mpf(0.05) / mpf(0.01)) / mpf(0.05),
        "ExpoWeibull": lambda: 100
        * sqrt(-log(-expm1(log1p(-exp(-H)) / mpf(1.5)))),
    }[name]()


QUANTILE_PARAMS = {
    "Weibull": [1000, 2],
    "Exponential": [0.01],
    "Rayleigh": [50],
    "Gumbel": [100, 10],
    "GumbelLEV": [100, 10],
    "Logistic": [100, 10],
    "LogLogistic": [100, 8],
    "Gompertz": [0.05, 0.01],
    "ExpoWeibull": [100, 2, 1.5],
}
QUANTILE_RATIOS = (1e-3, 1e-2, 0.1, 1.0, 10.0, 1e3)
QUANTILE_P = (1e-12, 1e-6, 5e-4, 0.1, 0.5, 0.9, 1 - 1e-6, 1 - 1e-12)


@pytest.mark.parametrize("name", sorted(QUANTILE_PARAMS))
def test_issue_1910_quantiles_against_the_closed_form(name):
    from mpmath import log, log1p, mp, mpf

    biggest = np.finfo(float).max
    with mp.workdps(60):
        for hr in QUANTILE_RATIOS:
            model = getattr(sp, name).from_params(QUANTILE_PARAMS[name], hr=hr)
            for fname, log_s in (
                ("isf", log),
                ("qf", lambda p: log1p(-p)),
            ):
                exact = [
                    _exact_time(name, -log_s(mpf(p)) / mpf(hr))
                    for p in QUANTILE_P
                ]
                # (a LogLogistic's life can be past the largest float)
                want = [np.inf if t > biggest else float(t) for t in exact]
                np.testing.assert_allclose(
                    getattr(model, fname)(np.array(QUANTILE_P)),
                    want,
                    rtol=1e-12,
                    err_msg=f"{fname} at hr = {hr}",
                )


@pytest.mark.parametrize("hr", [1e-3, 1e-2])
@pytest.mark.parametrize(
    "name, params",
    [
        ("Gamma", [2, 0.01]),
        ("LogNormal", [5, 1]),
        ("Normal", [100, 10]),
        ("GeneralizedGamma", [4, 0.5, 1.2]),
        ("GeneralizedF", [3, 0.5, 0.8, 0.1]),
        ("BirnbaumSaunders", [0.5, 100]),
        ("InverseGaussian", [100, 200]),
        ("Hypoexponential", [0.01, 0.03]),
    ],
)
def test_issue_1910_quantiles_invert_the_models_own_hazard(name, params, hr):
    # Every one was inf where exp(log(s) / hr) underflows
    model = getattr(sp, name).from_params(params, hr=hr)
    s = np.array([1e-12, 5e-4, 0.1, 0.4])
    if name == "GeneralizedF" and hr == 1e-3:
        # (its power-law tail: that life is past the largest float)
        assert model.sf(np.finfo(float).max) > s[0]
        assert model.isf(s[0]) == np.inf
        s = s[1:]
    t = model.isf(s)
    assert np.all(np.diff(t) < 0) and np.all(np.isfinite(t))
    np.testing.assert_allclose(model.Hf(t), -np.log(s), rtol=1e-12)
    # (1 - s keeps four digits of s = 1e-12)
    p = 1 - s
    np.testing.assert_allclose(
        model.Hf(model.qf(p)), -np.log1p(-p), rtol=1e-12
    )


def test_issue_1910_the_examples():
    small = sp.Weibull.from_params([1000, 2], hr=0.01)
    want = 1000 * math.sqrt(-math.log(5e-4) / 0.01)
    assert small.isf(5e-4) == pytest.approx(want, rel=1e-14)
    assert want == pytest.approx(27569.73, abs=0.01)
    assert np.all(np.isfinite(small.random(5000, random_state=1)))
    # with an offset, zero inflation, and a limited failure population
    model = sp.Weibull.from_params([1000, 2], hr=0.01, gamma=50.0, f0=0.2)
    H = -math.log(5e-4) / 0.01 + math.log(0.8)
    assert model.isf(5e-4) == pytest.approx(50 + 1000 * H**0.5, rel=1e-13)
    cured = sp.Weibull.from_params([1000, 2], hr=0.01, lfp_p=0.9)
    assert cured.isf(5e-4) == np.inf


def test_issue_1910_a_bounded_support():
    # The last float before the end of a Uniform's support has a
    # cumulative hazard of 37: its end is the nearest float to the life
    model = sp.Uniform.from_params([1, 5], hr=1e-3)
    assert model.isf(0.1) == 5.0
    # A Beta(1, 1000)'s survival is (1 - t) ** 1000, so the life is short
    # of 1: 1 - exp(log(s) / (1000 hr))
    model = sp.Beta.from_params([1, 1000], hr=1e-3)
    s = np.array([0.1, 0.4])
    np.testing.assert_allclose(model.isf(s), 1 - s, rtol=1e-11)


def test_issue_1910_a_discrete_life():
    # A geometric's survival is q ** k: the first whole k with hr k
    # log(q) <= log(s)
    model = sp.Geometric.from_params([0.1], hr=1e-3)
    s = np.array([1e-12, 5e-4, 0.1, 0.4])
    k = model.isf(s)
    assert np.array_equal(k, np.ceil(np.log(s) / (1e-3 * math.log(0.9))))
    assert np.all(model.sf(k) <= s) and np.all(model.sf(k - 1) > s)


@pytest.mark.parametrize("hr", [0.5, 1.7])
@pytest.mark.parametrize(
    "name, params",
    [
        ("Gamma", [2.0, 0.3]),
        ("LogNormal", [2.0, 0.5]),
        ("Weibull", [10.0, 2.0]),
        ("Gompertz", [0.2, 0.02]),
    ],
)
def test_issue_2043_mrl_before_0_counts_the_dead_on_arrival(name, params, hr):
    # A unit before 0 can be dead on arrival, at 0: mrl(-1) of the Gamma
    # with hr = 1.7 took it as alive until the offset, 7.17 for 6.23
    dist = getattr(sp, name)
    model = dist.from_params(params, gamma=3.0, f0=0.2, hr=hr)
    x = np.array([-4.0, -1.0, -1e-9])
    np.testing.assert_allclose(model.mrl(x), model.mean() - x, rtol=1e-9)
    # past 0 the units alive wait for the offset, as without the mass
    plain = dist.from_params(params, gamma=3.0, hr=hr)
    ages = np.array([0.0, 1.0, 3.0, 5.0])
    np.testing.assert_allclose(model.mrl(ages), plain.mrl(ages), rtol=1e-9)
    # and the draws say so
    draws = model.random(100_000, random_state=1)
    error = draws.std() / np.sqrt(draws.size)
    assert abs(draws.mean() + 1.0 - model.mrl(-1.0)) < 4.0 * error
