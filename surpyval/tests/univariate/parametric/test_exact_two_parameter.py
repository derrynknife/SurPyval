"""``method="exact"`` on the Uniform, Normal and LogNormal, complete data
(#1639): order-statistic pivots for the Uniform; Student's t, the
chi-square and the noncentral t for the (Log)Normal.

References are closed forms from scipy's distributions (double precision
on every platform), the published one-sided normal tolerance factors, and
for the upper tail an mpmath computation at 40 digits.
"""

import numpy as np
import pytest
from scipy import stats

import surpyval as sp

X = np.array([1.2, 2.0, 3.1, 4.0, 5.0, 6.5])


# -- the Uniform -------------------------------------------------------------


def test_uniform_ends_are_the_beta_pivots():
    # (X(1) - a) / R and (b - X(n)) / R are V / (1 - V), V ~ Beta(1, n - 1)
    model = sp.Uniform.fit(X)
    R = X.max() - X.min()
    v = stats.beta.ppf([0.025, 0.975], 1, X.size - 1)
    w = v / (1 - v)
    np.testing.assert_allclose(
        model.param_cb("b", method="exact"), X.max() + R * w, rtol=1e-12
    )
    np.testing.assert_allclose(
        model.param_cb("a", method="exact"), X.min() - R * w[::-1], rtol=1e-12
    )


def test_uniform_mean_is_the_midrange_pivot():
    model = sp.Uniform.fit(X)
    np.testing.assert_allclose(
        model.mean_cb(method="exact"), model.quantile_cb(0.5, method="exact")
    )
    low, high = model.mean_cb(method="exact")
    assert low < model.mean() < high


@pytest.mark.parametrize("dist", [sp.Uniform, sp.Normal, sp.LogNormal])
def test_ff_bounds_invert_the_quantile_bounds(dist):
    model = dist.fit(X)
    t = np.array([2.5, 4.0])
    ff = model.cb(t, on="ff", alpha_ci=0.1, method="exact")
    for j, tj in enumerate(t):
        np.testing.assert_allclose(
            model.quantile_cb(
                ff[j, 0], alpha_ci=0.05, bound="upper", method="exact"
            ),
            tj,
            rtol=1e-9,
        )
        np.testing.assert_allclose(
            model.quantile_cb(
                ff[j, 1], alpha_ci=0.05, bound="lower", method="exact"
            ),
            tj,
            rtol=1e-9,
        )
    np.testing.assert_allclose(
        model.cb(t, on="sf", alpha_ci=0.1, method="exact"), 1 - ff[:, ::-1]
    )
    np.testing.assert_allclose(
        model.cb(t, on="Hf", alpha_ci=0.1, method="exact"), -np.log1p(-ff)
    )


def test_uniform_wald_refusal_says_why_and_what_to_use():
    with pytest.raises(ValueError) as error:
        sp.Uniform.fit(X).param_cb("a")
    message = str(error.value)
    assert "non-regular" in message and "Cox and" in message
    assert "method='lr'" in message and "method='exact'" in message


# -- the Normal and LogNormal ------------------------------------------------


def test_normal_mu_and_sigma_are_t_and_chi_square():
    model = sp.Normal.fit(X)
    m, s, n = X.mean(), X.std(ddof=1), X.size
    t = stats.t.ppf(0.975, n - 1)
    np.testing.assert_allclose(
        model.param_cb("mu", method="exact"),
        [m - t * s / np.sqrt(n), m + t * s / np.sqrt(n)],
        rtol=1e-12,
    )
    np.testing.assert_allclose(
        model.param_cb("sigma", method="exact"),
        s * np.sqrt((n - 1) / stats.chi2.ppf([0.975, 0.025], n - 1)),
        rtol=1e-12,
    )
    np.testing.assert_allclose(
        model.mean_cb(method="exact"), model.param_cb("mu", method="exact")
    )


@pytest.mark.parametrize("n, p, k", [(10, 0.1, 2.355), (20, 0.01, 3.295)])
def test_normal_lower_quantile_bound_is_the_tolerance_factor(n, p, k):
    # One-sided tolerance factors at 95% confidence (Natrella 1963,
    # Table A-7; Meeker, Hahn and Escobar 2017): x_p >= xbar - k s.
    x = stats.norm.ppf((np.arange(1, n + 1) - 0.5) / n)
    model = sp.Normal.fit(x)
    lower = model.quantile_cb(p, bound="lower", method="exact")
    factor = (x.mean() - lower) / x.std(ddof=1)
    assert round(float(factor), 3) == k


def test_lognormal_is_the_normal_of_the_logs():
    model, logs = sp.LogNormal.fit(X), sp.Normal.fit(np.log(X))
    for name in ("mu", "sigma"):
        np.testing.assert_allclose(
            model.param_cb(name, method="exact"),
            logs.param_cb(name, method="exact"),
            rtol=1e-12,
        )
    np.testing.assert_allclose(
        np.log(model.quantile_cb([0.1, 0.7], method="exact")),
        logs.quantile_cb([0.1, 0.7], method="exact"),
        rtol=1e-12,
    )
    np.testing.assert_allclose(
        model.cb([2.0, 5.0], method="exact"),
        logs.cb(np.log([2.0, 5.0]), method="exact"),
        rtol=1e-9,
    )


def test_lognormal_mean_refuses_citing_land():
    with pytest.raises(ValueError, match="no closed-form exact.*Land"):
        sp.LogNormal.fit(X).mean_cb(method="exact")


@pytest.mark.parametrize("dist", [sp.Uniform, sp.Normal])
def test_shapes_are_the_lr_bounds_shapes(dist):
    model = dist.fit(X)
    for bound in ("two-sided", "lower", "upper"):
        for call in (
            lambda m: model.param_cb(
                model.dist.parameter_names[0], bound=bound, method=m
            ),
            lambda m: model.cb([2.0, 3.0], bound=bound, method=m),
            lambda m: model.cb(3.0, bound=bound, method=m),
            lambda m: model.quantile_cb([[0.2, 0.6]], bound=bound, method=m),
            lambda m: model.mean_cb(bound=bound, method=m),
        ):
            assert np.shape(call("exact")) == np.shape(call("lr"))


def test_other_bounds_and_data_refuse():
    model = sp.Normal.fit(X)
    for call, match in (
        (lambda: model.mrl_cb(2.0, method="exact"), "both parameters"),
        (lambda: model.rmst_cb(4.0, method="exact"), "both parameters"),
        (lambda: model.cs_cb(1.0, 2.0, method="exact"), "both parameters"),
        (lambda: model.cb(2.0, on="hf", method="exact"), "hazard"),
        (lambda: model.cb(2.0, on="df", method="exact"), "not monotone"),
    ):
        with pytest.raises(ValueError, match=match + ".*method="):
            call()
    censored = sp.Normal.fit(X, c=[0, 0, 0, 0, 0, 1])
    with pytest.raises(ValueError, match="complete data.*method='lr'"):
        censored.param_cb("mu", method="exact")
    fixed = sp.Normal.fit(X, fixed={"sigma": 1.0})
    with pytest.raises(ValueError, match="built with one fixed"):
        fixed.param_cb("mu", method="exact")


def test_far_times_large_samples_and_missing_values():
    # scipy's nct.cdf is nan far from the root: the bracket starts near it
    x = stats.norm.ppf((np.arange(1, 501) - 0.5) / 500)
    for model, t in (
        (sp.Normal.fit(x), np.array([2.5, 3.0, 4.0])),
        (sp.LogNormal.fit(np.exp(x)), np.exp([2.5, 3.0, 4.0])),
    ):
        ff = model.cb(t, on="ff", method="exact")
        assert np.all(np.isfinite(ff)) and np.all(np.diff(ff, axis=0) > 0)
    for dist in (sp.Uniform, sp.Normal, sp.LogNormal):
        model = dist.fit(X)
        out = model.cb([np.nan, -np.inf, np.inf], on="ff", method="exact")
        assert np.isnan(out[0]).all()
        np.testing.assert_array_equal(out[1:], [[0, 0], [1, 1]])


# -- exactness ---------------------------------------------------------------


def test_uniform_end_and_normal_quantile_cover_at_their_level():
    # The design, fixed before its first run: 2000 complete samples each,
    # seed 1640. Uniform(2, 5), n = 8, the two-sided 90% interval on b;
    # Normal(10, 2), n = 10, the lower 95% bound on the 10% quantile. Each
    # must cover within three binomial standard errors of its level.
    rng = np.random.default_rng(1640)
    hits_b = hits_q = 0
    q10 = 10 + 2 * stats.norm.ppf(0.1)
    for _ in range(2000):
        u = sp.Uniform.fit(rng.uniform(2, 5, 8))
        low, high = u.param_cb("b", alpha_ci=0.1, method="exact")
        hits_b += low <= 5 <= high
        n = sp.Normal.fit(rng.normal(10, 2, 10))
        hits_q += n.quantile_cb(0.1, bound="lower", method="exact") <= q10
    assert abs(hits_b / 2000 - 0.9) <= 3 * np.sqrt(0.9 * 0.1 / 2000)
    assert abs(hits_q / 2000 - 0.95) <= 3 * np.sqrt(0.95 * 0.05 / 2000)


def _mp_sf_bound(x, t, prob):
    """The exact bound of sf(t) of a Normal fitted to ``x``, by mpmath
    at 40 digits: the noncentrality delta at which the noncentral t
    distribution function (its integral over the chi-square,
    P(T <= t0) = E[Phi(t0 sqrt(U / nu) - delta)]) at the observed
    t0 = sqrt(m) (xbar - t) / s is ``prob``, then sf = Phi(delta / sqrt(m))."""
    import mpmath as mp

    mp.mp.dps = 40
    xs = [mp.mpf(float(v)) for v in x]
    m = len(xs)
    mean = mp.fsum(xs) / m
    s = mp.sqrt(mp.fsum((v - mean) ** 2 for v in xs) / (m - 1))
    nu = m - 1
    t0 = mp.sqrt(m) * (mean - mp.mpf(t)) / s

    def cdf(delta):
        def f(u):
            chi2 = u ** (nu / 2 - 1) * mp.e ** (-u / 2)
            chi2 /= 2 ** (nu / 2) * mp.gamma(nu / 2)
            return mp.ncdf(t0 * mp.sqrt(u / nu) - delta) * chi2

        return mp.quad(f, [0, nu, 4 * nu, mp.inf])

    # (the normal approximation, only as findroot's starting point)
    delta0 = t0 - mp.mpf(stats.norm.ppf(float(prob))) * mp.sqrt(
        1 + t0**2 / (2 * nu)
    )
    delta = mp.findroot(lambda d: cdf(d) - prob, delta0, tol=mp.mpf(10) ** -30)
    return float(mp.ncdf(delta / mp.sqrt(m)))


def test_sf_far_in_the_upper_tail_keeps_its_digits():
    # 8 standard deviations above the mean, where ff rounds to 1 (#1671):
    # sf's bounds are positive, finite and the mpmath reference's to
    # 1e-10, and Hf's are finite.
    x = stats.norm.ppf((np.arange(1, 21) - 0.5) / 20)
    t = 8.0 * x.std(ddof=1)
    model = sp.Normal.fit(x)
    low, high = model.cb(t, on="sf", alpha_ci=0.1, method="exact")
    assert 0 < low < high < 1e-6
    # (sf's lower bound is at the noncentrality where the statistic's
    # distribution function is 1 - alpha, its upper bound at alpha)
    np.testing.assert_allclose(low, _mp_sf_bound(x, t, 0.95), rtol=1e-10)
    np.testing.assert_allclose(high, _mp_sf_bound(x, t, 0.05), rtol=1e-10)
    assert np.all(np.isfinite(model.cb(t, on="Hf", method="exact")))
    logn = sp.LogNormal.fit(np.exp(x))
    np.testing.assert_allclose(
        logn.cb(np.exp(t), on="sf", alpha_ci=0.1, method="exact"),
        [low, high],
        rtol=1e-10,
    )


def test_issue_1902_a_uniforms_refusals_name_exact_only_where_it_is():
    # cs_cb, mrl_cb and rmst_cb have no exact interval, and their refusal
    # of the parametric bootstrap named it.
    model = sp.Uniform.fit([1.0, 2.0, 3.0, 5.0])
    calls = {
        "param_cb": ("a",),
        "cb": (3.0,),
        "quantile_cb": (0.5,),
        "mean_cb": (),
        "rmst_cb": (3.0,),
        "mrl_cb": (2.0,),
        "cs_cb": (3.0, 1.0),
    }
    offered = []
    for name, args in calls.items():
        bound = getattr(model, name)
        with pytest.raises(ValueError) as refused:
            bound(*args, method="parametric_bootstrap")
        named = "or method='exact'" in str(refused.value)
        if named:
            assert np.isfinite(bound(*args, method="exact")).all()
            offered.append(name)
        else:
            with pytest.raises(ValueError, match="has no exact bound"):
                bound(*args, method="exact")
    assert offered == ["param_cb", "cb", "quantile_cb", "mean_cb"]


@pytest.mark.parametrize(
    "dist, built",
    [
        (sp.Uniform, {"cb", "mean_cb"}),
        (sp.Normal, {"cb", "mean_cb"}),
        (sp.LogNormal, {"cb"}),
        (sp.Weibull, {"cb"}),
        (sp.Gumbel, {"cb"}),
        (sp.Exponential, {"cb", "mean_cb", "rmst_cb", "cs_cb", "mrl_cb"}),
    ],
    ids=lambda v: getattr(v, "name", ""),
)
def test_issue_1902_the_methods_listed_are_the_ones_offered(dist, built):
    # The list a refusal opens with ("'method' must be one of ...") had
    # 'exact' on every bound of a fit that has exact intervals on some.
    model = dist.fit([1.0, 2.0, 3.0, 5.0])
    calls = {
        "cb": (3.0,),
        "mean_cb": (),
        "rmst_cb": (3.0,),
        "mrl_cb": (2.0,),
        "cs_cb": (3.0, 1.0),
    }
    for name, args in calls.items():
        bound = getattr(model, name)
        with pytest.raises(ValueError, match="must be one of") as refused:
            bound(*args, method="no-such-method")
        listed = str(refused.value).partition("; got")[0]
        assert ("'exact'" in listed) == (name in built), name
        if name in built:
            assert np.isfinite(bound(*args, method="exact")).all()
        else:
            with pytest.raises(ValueError, match="has no exact bound"):
                bound(*args, method="exact")
