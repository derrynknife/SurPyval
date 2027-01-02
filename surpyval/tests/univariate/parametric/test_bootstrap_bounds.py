"""Bootstrap bounds for univariate models (the case bootstrap, #1630), and
the warning on an offset model's Wald bounds (#645)."""

import pickle
import warnings

import numpy as np
import pytest

import surpyval as surv

W = surv.Weibull


@pytest.fixture(scope="module")
def offset_model():
    # A 3-parameter Weibull with a finite maximum (shape 3, 40 points)
    rng = np.random.default_rng(0)
    x = 50 + W.random(40, 100, 3, random_state=rng)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = W.fit(x, offset=True)
    assert model.maximum == "local maximum"
    return model


def _boot(fn, *args, method="bootstrap", **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*args, method=method, n_boot=40, **kwargs)


@pytest.mark.parametrize(
    "call",
    [
        lambda m: m.cb([60.0, 120.0]),
        lambda m: m.quantile_cb([0.01, 0.1]),
        lambda m: m.param_cb("alpha"),
    ],
)
def test_645_an_offset_wald_bound_warns_that_gamma_is_held(offset_model, call):
    with pytest.warns(UserWarning, match="hold the offset gamma"):
        call(offset_model)


def test_645_a_plain_wald_bound_and_the_plot_do_not_warn(offset_model):
    plain = W.fit(W.random(30, 10, 3, random_state=1))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        plain.cb([5.0])
        plain.quantile_cb(0.1)
        offset_model.get_plot_data()


def test_645_bootstrap_bounds_contain_the_estimate(offset_model):
    m = offset_model
    q = _boot(m.quantile_cb, [0.01, 0.1, 0.5], random_state=1)
    est = m.qf([0.01, 0.1, 0.5])
    assert np.all(q[:, 0] <= est) and np.all(est <= q[:, 1])
    s = _boot(m.cb, [60.0, 120.0, 200.0], random_state=1)
    est = m.sf([60.0, 120.0, 200.0])
    assert np.all(s[:, 0] <= est) and np.all(est <= s[:, 1])
    g = _boot(m.param_cb, "gamma", random_state=1)
    assert g[0] <= m.gamma <= g[1]


def test_645_the_bootstrap_bound_on_b1_is_wider_than_wald(offset_model):
    m = offset_model
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        wald = m.quantile_cb(0.01)
    boot = _boot(m.quantile_cb, 0.01, random_state=1)
    assert boot[0] < wald[0]


def test_645_sf_ff_and_hf_are_one_interval(offset_model):
    m = offset_model
    x = [70.0, 150.0]
    sf = _boot(m.cb, x, on="sf", random_state=2)
    ff = _boot(m.cb, x, on="ff", random_state=2)
    Hf = _boot(m.cb, x, on="Hf", random_state=2)
    np.testing.assert_allclose(ff, 1 - sf[:, ::-1])
    np.testing.assert_allclose(Hf, -np.log(sf[:, ::-1]))
    lower = _boot(m.cb, x, on="sf", bound="lower", random_state=2)
    np.testing.assert_allclose(lower, sf[:, 0], rtol=0.2)


def test_645_refits_are_kept_per_seed_and_not_pickled(offset_model):
    m = offset_model
    a = _boot(m.quantile_cb, 0.1, random_state=7)
    assert (40, 7) in m._bootstrap_refits
    b = _boot(m.quantile_cb, 0.1, random_state=7)
    np.testing.assert_array_equal(a, b)
    restored = pickle.loads(pickle.dumps(m))
    assert restored._bootstrap_refits is None


def test_645_a_fixed_parameter_is_its_value(offset_model):
    x = 50 + W.random(30, 100, 3, random_state=3)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = W.fit(x, offset=True, fixed={"beta": 3.0})
    np.testing.assert_array_equal(_boot(m.param_cb, "beta"), [3.0, 3.0])


@pytest.mark.parametrize(
    "build, match",
    [
        (
            lambda: surv.Parametric.from_dict(
                W.fit(W.random(30, 10, 2, random_state=6)).to_dict()
            ),
            "computed from the data",
        ),
    ],
)
def test_645_what_cannot_be_resampled_is_refused(build, match):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = build()
    with pytest.raises(ValueError, match=match):
        m.cb([5.0], method="bootstrap", n_boot=5)


def test_1630_interval_censored_data_are_resampled_as_they_are():
    # The case bootstrap draws the rows; nothing is simulated, so left- and
    # interval-censored rows need no inspection times (they were refused).
    m = W.fit(
        xl=[1, 2, 3, 4, 1, 2, 5, 3],
        xr=[2, 3, 4, 6, 3, 4, 7, 5],
        c=[2, 2, 2, 2, 2, 2, 2, 2],
    )
    for method in ("bootstrap", "bca"):
        lo, hi = _boot(m.param_cb, "alpha", method=method, random_state=1)
        assert lo <= m.params[0] <= hi


def _bootstrap_law_of_the_mean(x):
    """Every resample of the units ``x`` (n^n draws, each of probability
    n^-n): the exact bootstrap law of the sample mean, {mean: probability},
    in exact arithmetic."""
    from fractions import Fraction
    from itertools import product

    n = len(x)
    law: dict = {}
    for draw in product(x, repeat=n):
        v = Fraction(sum(draw), n)
        law[v] = law.get(v, 0) + Fraction(1, n**n)
    return law


def _law_quantile(law, p, n_boot):
    """The ``p`` quantile of ``law``, asserting that ``p`` lies at least
    5 standard errors of a proportion at ``n_boot`` from both ends of the
    quantile's jump, so that a percentile interval of ``n_boot`` refits
    reads that value."""
    below = 0
    for value in sorted(law):
        if below + law[value] >= p:
            break
        below += law[value]
    se = np.sqrt(p * (1 - p) / n_boot)
    assert p - float(below) > 5 * se
    assert float(below + law[value]) - p > 5 * se
    return float(value)


def test_1632_mean_and_cs_bootstrap_are_the_exact_bootstrap_quantiles():
    # An Exponential's maximum-likelihood mean is the sample mean, so the
    # case bootstrap's law of the refits' mean is the bootstrap law of the
    # sample mean (Efron & Tibshirani 1993, ch. 6 and 13), enumerated here
    # over all 3125 resamples in exact arithmetic. The percentile interval
    # (Efron & Tibshirani 1993, section 13.3) at alpha 0.2 is its 0.1 and
    # 0.9 quantiles: 1 and 23/5. The window's cumulative hazard is x / mean,
    # falling in the mean, so its interval is [x / 4.6, x / 1].
    x = [1, 1, 1, 1, 10]
    law = _bootstrap_law_of_the_mean(x)
    lo, hi = (_law_quantile(law, p, 4000) for p in (0.1, 0.9))
    assert (lo, hi) == (1.0, 4.6)
    m = surv.Exponential.fit(np.array(x, dtype=float))
    kw = dict(alpha_ci=0.2, n_boot=4000, random_state=7)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mean = m.mean_cb(method="bootstrap", **kw)
        H = m.cs_cb(2.0, 3.0, on="Hf", method="bootstrap", **kw)
        sf = m.cs_cb(2.0, 3.0, method="bootstrap", **kw)
        ff_lower = m.cs_cb(
            2.0, 3.0, on="ff", bound="lower", method="bootstrap", **kw
        )
    np.testing.assert_allclose(mean, [lo, hi], rtol=1e-9)
    np.testing.assert_allclose(H, [2 / hi, 2 / lo], rtol=1e-9)
    # R = exp(-H) and F = 1 - exp(-H) carry the interval through (the
    # survival's ends swap; the failure probability's lower end is H's)
    np.testing.assert_allclose(sf, np.exp([-2 / lo, -2 / hi]), rtol=1e-9)
    H_lower = m.cs_cb(
        2.0, 3.0, on="Hf", bound="lower", method="bootstrap", **kw
    )
    np.testing.assert_allclose(ff_lower, -np.expm1(-H_lower), rtol=1e-12)


def test_1632_mean_and_cs_bootstrap_are_the_intervals_of_the_refits():
    # The definition, on the model's own refits: the percentile interval
    # (Davison & Hinkley 1997, section 5.2.2) and the BCa interval with
    # the jackknife on the units (section 5.3.2) of each refit's mean and
    # window cumulative hazard.
    from surpyval._bootstrap import (
        bca_interval,
        jackknife_acceleration,
        jackknife_draws,
        percentile_interval,
    )
    from surpyval.univariate.parametric import _bootstrap as boot

    m = _fit(W, *_lfp_data(1))
    mean = _boot(m.mean_cb, random_state=3)
    H = _boot(m.cs_cb, [1.0, 2.0], 5.0, on="Hf", random_state=3)
    fits = m._bootstrap_refits[(40, 3)][1].fits
    means = np.array([[f.model.mean()] for f in fits])
    np.testing.assert_array_equal(mean, percentile_interval(means, 0.05)[0])
    dH = np.array(
        [f.model.Hf([6.0, 7.0]) - f.model.Hf([5.0, 5.0]) for f in fits]
    )
    np.testing.assert_allclose(H, percentile_interval(dH, 0.05), rtol=1e-12)
    bca = _boot(m.mean_cb, method="bca", random_state=3)
    jv, weights = jackknife_draws(
        boot.resampling(m), lambda f: [f.model.mean()]
    )
    a = jackknife_acceleration(jv, weights)
    np.testing.assert_allclose(
        bca, bca_interval(means, [m.mean()], a, 0.05)[0], rtol=1e-12
    )


def test_1632_cs_bootstrap_at_age_0_is_the_cb_bootstrap():
    # At given = 0 the window's hazard is H(x): the same refits, so the
    # same bounds as cb's, on each scale and side.
    m = W.fit(W.random(30, 10, 3, random_state=5))
    for on in ("sf", "ff", "Hf"):
        for bound in ("two-sided", "lower", "upper"):
            kw = dict(on=on, bound=bound, random_state=2)
            np.testing.assert_allclose(
                _boot(m.cs_cb, [2.0, 9.0], 0.0, **kw),
                _boot(m.cb, [2.0, 9.0], **kw),
                rtol=1e-12,
            )


def test_1632_cs_bootstrap_of_an_empty_window_is_its_value():
    # Nothing can happen in a window of length 0: the bound is cs = 1.
    m = W.fit(W.random(30, 10, 3, random_state=5))
    out = _boot(m.cs_cb, [0.0, 2.0], 8.0, random_state=2)
    np.testing.assert_array_equal(out[0], [1.0, 1.0])
    assert np.all(out[1] < 1)


@pytest.mark.parametrize("method", ["bootstrap", "bca"])
def test_1632_mean_and_cs_bootstrap_of_other_fits(method):
    # Weighted, discrete and interval-censored fits are resampled by case
    # too; each interval holds its estimate.
    x = np.linspace(1.0, 20.0, 30)
    weighted = W.fit(x, w=np.linspace(0.5, 1.5, 30))
    poisson = surv.Poisson.fit(np.array([0, 1, 1, 2, 2, 3, 3, 3, 4, 6]))
    interval = W.fit(
        xl=[1, 2, 3, 5, 2, 3, 6, 4],
        xr=[2, 3, 4, 6, 3, 4, 7, 5],
        c=[2, 2, 2, 2, 2, 2, 2, 2],
    )
    for m in (weighted, poisson, interval):
        lo, hi = _boot(m.mean_cb, method=method, random_state=1)
        assert lo <= m.mean() <= hi
        lo, hi = _boot(m.cs_cb, 1.0, 2.0, method=method, random_state=1)
        assert lo <= m.cs(1.0, 2.0) <= hi


def _weibull3_neg_ll(x):
    """The 3-parameter Weibull's negative log-likelihood of complete
    data ``x``, written out (not the package's)."""

    def nll(theta):
        g, a, b = theta
        z = (x - g) / a
        return -np.sum(np.log(b / a) + (b - 1) * np.log(z) - z**b)

    return nll


def test_1632_gamma_wald_is_the_inverse_observed_information(offset_model):
    # D4 (the maintainer, 10 Dec 2026): where the threshold is regular
    # (a Weibull with beta > 2; Smith 1985, Biometrika 72) its Wald bound
    # is gamma -+ z se, se from the inverse observed information over
    # (gamma, alpha, beta) (Cox & Hinkley 1974, section 9.3). The
    # reference Hessian is numdifftools' of the likelihood written out.
    import numdifftools as nd  # type: ignore[import-untyped]
    from scipy.stats import norm

    m = offset_model
    x = np.asarray(m.data["x"], dtype=float)
    H = nd.Hessian(_weibull3_neg_ll(x))([m.gamma, *m.params])
    se = np.sqrt(np.linalg.inv(H)[0, 0])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        two = m.param_cb("gamma")
        lower = m.param_cb("gamma", bound="lower", alpha_ci=0.1)
    z = norm.ppf(0.975)
    np.testing.assert_allclose(two, m.gamma + np.array([-z, z]) * se, 1e-5)
    np.testing.assert_allclose(two[0], m.gamma - z * se, rtol=1e-5)
    np.testing.assert_allclose(lower, [m.gamma - norm.ppf(0.9) * se], 1e-5)


def test_1632_gamma_wald_past_the_data_is_reported_with_a_warning():
    # No clamp: an upper end at or above the smallest observation is
    # outside the parameter space, reported as computed, and warned of.
    np.random.seed(0)
    x = W.random(50, 10, 2) + 5
    m = W.fit(x, offset=True)
    assert m.params[1] > 2
    with pytest.warns(UserWarning, match="outside the parameter space"):
        lo, hi = m.param_cb("gamma")
    assert hi > np.min(x) and lo < m.gamma < hi
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        m.param_cb("gamma", bound="lower")


@pytest.mark.parametrize(
    "dist, params",
    [
        (surv.Gamma, [6.0, 0.5]),
        (surv.LogNormal, [3.0, 0.4]),
        (surv.LogLogistic, [10.0, 4.0]),
    ],
)
def test_1632_gamma_wald_of_the_other_regular_families(dist, params):
    # Gamma and LogLogistic with shape above 2, and the LogNormal (its
    # threshold information is finite everywhere; Cohen 1951).
    y = 20 + dist.random(80, *params, random_state=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = dist.fit(y, offset=True)
        lo, hi = m.param_cb("gamma")
    assert np.isfinite([lo, hi]).all() and lo < m.gamma < hi


@pytest.mark.parametrize(
    "build, match",
    [
        # beta <= 2: not regular (Smith 1985)
        (
            lambda: W.fit(
                10 + W.random(60, 100, 1.2, random_state=2), offset=True
            ),
            "only where its shape beta is above 2",
        ),
        (
            lambda: surv.Exponential.fit(
                10 + surv.Exponential.random(60, 0.1, random_state=2),
                offset=True,
            ),
            "positive at its threshold",
        ),
        (
            lambda: surv.ExpoWeibull.fit(
                10 + surv.Weibull.random(60, 10, 3, random_state=2),
                offset=True,
            ),
            "not for the ExpoWeibull",
        ),
    ],
)
def test_1632_gamma_wald_is_refused_where_not_regular(build, match):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = build()
    with pytest.raises(ValueError) as refusal:
        m.param_cb("gamma")
    message = str(refusal.value)
    assert match in message and "Smith 1985" in message
    assert "method='lr'" in message and "method='bootstrap'" in message


def test_1632_a_fixed_gamma_is_its_value_under_wald():
    x = 50 + W.random(40, 100, 3, random_state=0)
    m = W.fit(x, offset=True, fixed={"gamma": 45.0})
    np.testing.assert_array_equal(m.param_cb("gamma"), [45.0, 45.0])


# ---------------------------------------------------------------------------
# Limited-failure and zero-inflated models (#286)
# ---------------------------------------------------------------------------


def _lfp_data(seed, lfp_p=0.6, n=100):
    rng = np.random.default_rng(seed)
    t = 10 * rng.weibull(2.0, n)
    t = np.where(rng.uniform(size=n) > lfp_p, np.inf, t)
    cens = rng.uniform(0, 30, n)
    return np.minimum(t, cens), (cens < t).astype(int)


def _zi_data(seed, f0=0.1, n=100):
    rng = np.random.default_rng(seed)
    t = 10 * rng.weibull(2.0, n)
    t = np.where(rng.uniform(size=n) < f0, 0.0, t)
    cens = rng.uniform(0, 30, n)
    return np.minimum(t, cens), (cens < t).astype(int)


def _fit(dist, x, c, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return dist.fit(x, c=c, **kw)


@pytest.mark.parametrize(
    "dist, data, kw, extra",
    [
        (W, _lfp_data, {"lfp": True}, "lfp_p"),
        (W, _zi_data, {"zi": True}, "f0"),
        (surv.LogNormal, _lfp_data, {"lfp": True}, "lfp_p"),
        (W, lambda s: _lfp_data(s), {"lfp": True, "zi": True}, "lfp_p"),
    ],
)
def test_286_bootstrap_bounds_of_lfp_and_zi_models(dist, data, kw, extra):
    x, c = data(1)
    m = _fit(dist, x, c, **kw)
    names = list(m.dist.parameter_names) + [extra]
    for name in names:
        lo, hi = _boot(m.param_cb, name, random_state=1)
        value = (
            getattr(m, extra)
            if name == extra
            else m.params[m.dist.param_map[name]]
        )
        assert lo <= value <= hi, (name, lo, value, hi)
    t = np.array([3.0, 8.0, 15.0])
    s = _boot(m.cb, t, random_state=1)
    est = m.sf(t)
    assert np.all(s[:, 0] <= est) and np.all(est <= s[:, 1])
    q = _boot(m.quantile_cb, [0.05, 0.2], random_state=1)
    est = m.qf([0.05, 0.2])
    assert np.all(q[:, 0] <= est) and np.all(est <= q[:, 1])
    # One set of refits, so on sf and ff they are one interval.
    ff = _boot(m.cb, t, on="ff", random_state=1)
    np.testing.assert_allclose(ff, 1 - s[:, ::-1])


def test_286_an_offset_lfp_model_bounds_gamma_and_lfp_p():
    x, c = _lfp_data(2)
    m = _fit(W, x + 5.0, c, lfp=True, offset=True)
    g = _boot(m.param_cb, "gamma", random_state=3)
    p = _boot(m.param_cb, "lfp_p", random_state=3)
    assert g[0] <= m.gamma <= g[1]
    assert p[0] <= m.lfp_p <= p[1]
    # The refits are of the same model: offset, lfp_p and all.
    refit = m._bootstrap_refits[(40, 3)][1].fits[0].model
    assert refit.offset and refit.lfp and not refit.zi


def test_286_lfp_p_bootstrap_bounds_track_the_likelihood_ratio_bounds():
    m = _fit(W, *_lfp_data(1), lfp=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        boot = m.param_cb(
            "lfp_p", method="bootstrap", n_boot=200, random_state=286
        )
        lr = m.param_cb("lfp_p", method="lr")
    np.testing.assert_allclose(boot, lr, atol=0.05)


def test_286_a_quantile_beyond_lfp_p_is_infinite():
    # (refits whose lfp_p is below p give an infinite quantile, and count
    # at that end: it was nan, from inf - inf, when every refit was drawn
    # by case)
    m = _fit(W, *_lfp_data(1), lfp=True)
    for method in ("bootstrap", "bca"):
        q = _boot(
            m.quantile_cb, [m.lfp_p + 0.1], method=method, random_state=1
        )
        assert np.isinf(q[0, 1])


def test_286_refits_on_the_edge_are_kept_there():
    # Every unit can fail: the estimate of lfp_p is on its edge, 1, and
    # so are many refits; they count at 1, so the upper bound is 1.
    rng = np.random.default_rng(5)
    t, cens = 10 * rng.weibull(2.0, 100), rng.uniform(0, 30, 100)
    m = _fit(W, np.minimum(t, cens), (cens < t).astype(int), lfp=True)
    assert m.lfp_p > 1 - 1e-6
    upper = _boot(m.param_cb, "lfp_p", bound="upper", random_state=1)
    assert upper[0] == 1.0
    from surpyval.univariate.parametric import _bootstrap as boot

    fits = m._bootstrap_refits[(40, 1)][1]
    assert len(fits.fits) == 40
    assert boot._at_edges(m, boot._rows(m))[-1] == 1.0
    # A zero-inflated fit with no zeros: f0 on its edge, 0.
    mz = _fit(W, np.minimum(t, cens), (cens < t).astype(int), zi=True)
    lower = _boot(mz.param_cb, "f0", bound="lower", random_state=1)
    assert lower[0] == 0.0


def test_286_a_fixed_lfp_p_is_its_value_and_is_held_in_the_refits():
    x, c = _lfp_data(4)
    m = _fit(W, x, c, lfp=True, fixed={"lfp_p": 0.6})
    np.testing.assert_array_equal(_boot(m.param_cb, "lfp_p"), [0.6, 0.6])
    _boot(m.param_cb, "beta", random_state=2)
    refits = m._bootstrap_refits[(40, 2)][1]
    assert np.all(refits.values[:, -1] == 0.6)


def test_286_unknown_parameters_name_the_extra_ones():
    m = _fit(W, *_lfp_data(1), lfp=True)
    with pytest.raises(ValueError, match="'lfp_p'"):
        m.param_cb("f0", method="bootstrap", n_boot=5)


def test_1630_bca_is_the_textbook_interval_with_the_jackknife_on_the_units():
    # method="bca": Efron's BCa interval of the refits, its acceleration
    # from the model refitted with each unit left out (one refit per
    # distinct row, weighted by its count).
    from surpyval._bootstrap import (
        bca_interval,
        jackknife_acceleration,
        jackknife_draws,
    )
    from surpyval.univariate.parametric import _bootstrap as boot

    m = _fit(W, *_lfp_data(1), lfp=True)
    q = _boot(m.quantile_cb, [0.1], method="bca", random_state=5)
    fits = m._bootstrap_refits[(40, 5)][1]
    rs = boot.resampling(m)
    jv, weights = jackknife_draws(rs, lambda f: [f.model.qf(0.1)])
    assert jv.shape[0] == np.asarray(m.data["x"]).shape[0]
    np.testing.assert_array_equal(weights, m.data["n"])
    a = jackknife_acceleration(jv, weights)
    assert a[0] != 0
    draws = np.array([[f.model.qf(0.1)] for f in fits.fits])
    expected = bca_interval(draws, [m.qf(0.1)], a, 0.05)
    np.testing.assert_allclose(q, expected)


def test_1630_bootstrap_is_the_percentile_interval_of_the_refits():
    from surpyval._bootstrap import percentile_interval

    m = _fit(W, *_lfp_data(1), lfp=True)
    q = _boot(m.quantile_cb, [0.1], random_state=11)
    fits = m._bootstrap_refits[(40, 11)][1]
    draws = np.array([[f.model.qf(0.1)] for f in fits.fits])
    np.testing.assert_array_equal(q, percentile_interval(draws, 0.05))


def test_286_counts_weight_the_jackknife_as_repeated_rows():
    from surpyval._bootstrap import jackknife_acceleration

    v = np.array([[1.0], [2.0], [6.0]])
    np.testing.assert_allclose(
        jackknife_acceleration(v, np.array([2.0, 1.0, 1.0])),
        jackknife_acceleration(
            np.array([[1.0], [1.0], [2.0], [6.0]]), np.ones(4)
        ),
    )


def test_286_more_refits_for_a_seed_extend_the_fewer():
    # The resamples come one after another from the seed's stream, so the
    # first k refits at a larger n_boot are the k at n_boot=k. The study
    # of n_boot (scripts/studies/lfp_zi_bootstrap/draws.py) relies on it
    # to compare 200 and 500 refits on the same draws.
    from surpyval.univariate.parametric import _bootstrap as boot

    m = _fit(W, *_lfp_data(1), lfp=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        few = boot.refits(m, 10, 7)
        many = boot.refits(m, 25, 7)
    assert few.index.size == 10
    assert few.failed == many.failed == 0
    np.testing.assert_array_equal(many.values[:10], few.values)


def test_no_covariance_refusal_says_which_bounds_to_use():
    """A maximum likelihood fit with no covariance (the Uniform, #460)
    refuses its Wald bounds saying why and which bounds it has
    (principles 2 and 22), and those work."""
    x = np.linspace(2.0, 15.0, 40)
    m = surv.Uniform.fit(x)
    for call in (
        lambda: m.cb([5.0]),
        lambda: m.param_cb("a"),
        lambda: m.quantile_cb(0.5),
        lambda: m.mean_cb(),
    ):
        with pytest.raises(ValueError) as refusal:
            call()
        message = str(refusal.value)
        assert "no parameter covariance" in message
        assert "sample's extremes" in message
        # (not the bootstrap, whose intervals on a Uniform's ends stop
        # at the estimate)
        assert "method='lr'" in message and "bootstrap" not in message
        # ... and says that bound is short of its level on a Uniform
        assert "covers less than its level" in message
    assert np.all(np.isfinite(m.cb([5.0], method="lr")))
    assert np.all(np.isfinite(m.mean_cb(method="lr")))
    # A model built from its parameters has no data to bound with, and
    # keeps the plain refusal.
    with pytest.raises(ValueError) as refusal:
        surv.Weibull.from_params([10.0, 2.0]).covariance()
    assert "method='lr'" not in str(refusal.value)


@pytest.mark.parametrize("method", ["bootstrap", "bca"])
def test_1630_a_uniform_bootstrap_warns_it_is_inconsistent(method):
    """Both bootstraps of a Uniform fit are kept, by their textbook
    definition, and each warns that the case bootstrap is inconsistent
    at the Uniform's ends, why, and what to use (the maintainer, 10 Dec
    2026; principles 2 and 22), once a call, on every bound."""
    x = np.random.default_rng(3).uniform(2.0, 15.0, 60)
    m = surv.Uniform.fit(x)
    more = {"method": method, "n_boot": 50, "random_state": 1}
    # (each with whether it has an exact bound to name)
    for call, exact in (
        (lambda: m.param_cb("b", **more), True),
        (lambda: m.cb([5.0, 8.0], **more), True),
        (lambda: m.quantile_cb([0.5], **more), True),
        (lambda: m.mrl_cb(5.0, **more), False),
        (lambda: m.rmst_cb(10.0, **more), False),
        (lambda: m.mean_cb(**more), True),
        (lambda: m.cs_cb(2.0, 5.0, **more), False),
    ):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            bounds = call()
        said = [
            str(w.message) for w in caught if "inconsistent" in str(w.message)
        ]
        assert len(said) == 1, said
        assert "Bickel and Freedman" in said[0] and "63%" in said[0]
        assert ("method='exact'" in said[0]) is exact
        assert "method='lr'" in said[0]
        assert all(w.filename == __file__ for w in caught), [
            w.filename for w in caught
        ]
        assert np.all(np.isfinite(bounds))
    # What it names answers.
    assert np.all(np.isfinite(m.param_cb("b", method="exact")))
    assert np.all(np.isfinite(m.param_cb("b", method="lr")))
    # Another family's bootstrap does not say it.
    w = surv.Weibull.fit(np.random.default_rng(3).weibull(2.0, 60) * 10)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        w.param_cb("beta", **more)
    assert not [c for c in caught if "inconsistent" in str(c.message)]


def test_1630_a_discrete_fit_is_bootstrapped_by_case():
    """The case bootstrap needs nothing continuous: a discrete fit's
    quantile_cb, cb and param_cb take it (they were refused)."""
    m = surv.Poisson.fit([3, 5, 4, 6, 5, 7, 2, 5, 4, 6])
    for method in ("bootstrap", "bca"):
        lo, hi = _boot(m.param_cb, "mu", method=method, random_state=3)
        assert lo <= m.params[0] <= hi
        q = _boot(m.quantile_cb, 0.5, method=method, random_state=3)
        assert q[0] <= m.qf(0.5) <= q[1]
        # Read outward onto the whole numbers the quantile takes, one- and
        # two-sided, as the other quantile bounds of a discrete model.
        for bound in ("two-sided", "lower", "upper"):
            q = _boot(
                m.quantile_cb,
                [0.2, 0.5, 0.9],
                method=method,
                bound=bound,
                random_state=3,
            )
            np.testing.assert_array_equal(q, np.round(q))
        lo, hi = _boot(m.quantile_cb, 0.5, method=method, random_state=3)
        assert lo <= _boot(
            m.quantile_cb, 0.5, method=method, bound="lower", random_state=3
        )
        assert hi >= _boot(
            m.quantile_cb, 0.5, method=method, bound="upper", random_state=3
        )


def test_no_covariance_refusal_of_a_weighted_fit_names_what_it_takes():
    """A weighted fit refuses the likelihood-ratio bounds, so with no
    covariance its refusal names the bootstrap alone, which works."""
    x = np.linspace(1.0, 20.0, 30)
    m = surv.Weibull.fit(x, w=np.linspace(0.5, 1.5, 30))
    m._covariance = None
    m.hess_inv = None
    with pytest.raises(ValueError) as refusal:
        m.cb([5.0])
    message = str(refusal.value)
    assert "method='bootstrap'" in message and "method='lr'" not in message
    with pytest.raises(ValueError, match="weights"):
        m.cb([5.0], method="lr")
    boot = dict(method="bootstrap", n_boot=10, random_state=1)
    assert np.all(np.isfinite(m.cb([5.0], **boot)))
    # A weighted discrete fit has neither: the plain refusal.
    d = surv.Poisson.fit([3, 5, 4, 6, 5, 7], w=[1.0, 2.0, 1.0, 1.5, 1.0, 2.0])
    d._covariance = None
    d.hess_inv = None
    with pytest.raises(ValueError) as refusal:
        d.cb([5])
    assert "method=" not in str(refusal.value)


def test_1630_no_usable_refit_gives_nan_with_a_warning(monkeypatch):
    # (a reshape error when every refit failed)
    import functools

    from surpyval.univariate.parametric import _bootstrap

    # (one by one: a Weibull's are worked out together, and none can fail)
    monkeypatch.setattr(_bootstrap, "_solved_together", lambda *_: None)
    m = W.fit(W.random(30, 10, 3, random_state=5))
    fit = m.dist.fit

    @functools.wraps(fit)
    def fails(*args, **kwargs):
        raise ValueError("the refit fails")

    monkeypatch.setattr(m.dist, "fit", fails)
    with pytest.warns(UserWarning, match="Only 0 bootstrap refits"):
        out = m.param_cb("beta", method="bootstrap", n_boot=5, random_state=0)
    assert out.shape == (2,) and np.all(np.isnan(out))


def test_1632_a_probability_plotting_fit_is_bootstrapped_by_mpp_refits():
    # The case bootstrap is the sampling law of the estimator, whatever it
    # is (Efron 1979; Efron & Tibshirani 1993, ch. 6): an MPP fit's refits
    # are MPP fits of the resamples, and its cb and quantile_cb are the
    # percentile intervals of those refits' values.
    from surpyval._bootstrap import percentile_interval

    x = W.random(25, 10, 2.5, random_state=4)
    m = W.fit(x, how="MPP")
    cb = _boot(m.cb, [6.0, 12.0], on="Hf", random_state=8)
    q = _boot(m.quantile_cb, [0.1, 0.5], random_state=8)
    fits = m._bootstrap_refits[(40, 8)][1].fits
    for f in fits[:5]:
        data = f.model.data
        again = W.fit(np.asarray(data["x"]), n=data["n"], how="MPP")
        np.testing.assert_allclose(f.model.params, again.params, rtol=1e-8)
        mle = W.fit(np.asarray(data["x"]), n=data["n"])
        assert not np.allclose(f.model.params, mle.params, rtol=1e-4)
    H = np.array([f.model.Hf([6.0, 12.0]) for f in fits])
    np.testing.assert_allclose(cb, percentile_interval(H, 0.05), rtol=1e-12)
    Q = np.array([f.model.qf([0.1, 0.5]) for f in fits])
    np.testing.assert_allclose(q, percentile_interval(Q, 0.05), rtol=1e-12)
    for method in ("bootstrap", "bca"):
        lo, hi = _boot(m.cb, [6.0], method=method, random_state=8)[0]
        assert lo <= m.sf(6.0) <= hi


def test_1632_a_probability_plotting_fit_refuses_bounds_that_need_mle():
    # Wald and likelihood-ratio bounds need the likelihood the MPP fit
    # did not maximise: refused, naming the bounds it has.
    m = W.fit(W.random(25, 10, 2.5, random_state=4), how="MPP")
    for call in (
        lambda: m.cb([6.0]),
        lambda: m.cb([6.0], method="lr"),
        lambda: m.quantile_cb(0.5, method="wald"),
        lambda: m.mean_cb(),
    ):
        with pytest.raises(ValueError) as refusal:
            call()
        message = str(refusal.value)
        assert "method='bootstrap' or 'bca'" in message
        assert "method='pivotal'" in message and "how='MLE'" in message


def test_1632_gamma_wald_needs_a_maximum_likelihood_fit_to_data():
    x = 50 + W.random(40, 100, 3, random_state=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mse = W.fit(x, offset=True, how="MSE")
        weighted = W.fit(x, offset=True, w=np.linspace(0.5, 1.5, 40))
    with pytest.raises(ValueError, match="how='MLE'"):
        mse.param_cb("gamma")
    # (a model built from parameters has no bound: refused, not a crash)
    with pytest.raises(ValueError, match="has no bound here"):
        W.from_params([10.0, 4.0], gamma=20.0).param_cb("gamma")
    # A weighted fit is pointed to the bootstrap alone (weights refuse
    # the likelihood-ratio bound)
    with pytest.raises(ValueError) as refusal:
        weighted.param_cb("gamma")
    assert "method='bootstrap'" in str(refusal.value)
    assert "Use method='lr'" not in str(refusal.value)


def test_1632_gamma_wald_warns_against_the_offsets_own_limit():
    # Right-censored times below the failures do not limit gamma: the
    # warning reads the smallest failure, not the smallest time.
    x = 50 + W.random(40, 100, 3, random_state=0)
    xs = np.concatenate([[5.0, 6.0], x])
    c = np.concatenate([[1, 1], np.zeros(40, int)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = W.fit(xs, c=c, offset=True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        lo, hi = m.param_cb("gamma")
    said = [str(w.message) for w in caught if "Wald upper" in str(w.message)]
    if hi >= x.min():
        assert said and f"{x.min():.6g}" in said[0]
    else:
        assert not said


def test_1632_cs_bootstrap_of_an_offset_model_reads_every_refits_window():
    # A window ending below the estimated gamma has no hazard at the
    # estimate but some at refits with a smaller gamma: its interval is
    # still the percentile interval of every refit's window hazard
    # H(given + x) - H(given), not the point 0.
    from surpyval._bootstrap import percentile_interval

    x = 50 + W.random(40, 100, 3, random_state=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = W.fit(x, offset=True)
    g = np.array([m.gamma - 10.0, m.gamma + 5.0])
    w = np.array([9.0, 30.0])
    got = _boot(m.cs_cb, w, g, on="Hf", random_state=4)
    fits = m._bootstrap_refits[(40, 4)][1].fits
    H = np.array([f.model.Hf(g + w) - f.model.Hf(g) for f in fits])
    np.testing.assert_allclose(got, percentile_interval(H, 0.05), 1e-12)
    assert m.Hf(g[0] + w[0]) == 0 and got[0, 1] > 0


def test_1632_mps_mse_and_mom_fits_are_bootstrapped_by_their_method():
    # The same refit-by-method path as MPP: each refit is a fit of the
    # resample by the model's own method, and the interval holds the
    # estimate; their Wald bounds refuse, naming the bootstrap.
    x = W.random(30, 10, 2.5, random_state=6)
    for how in ("MPS", "MSE", "MOM"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = W.fit(x, how=how)
        lo, hi = _boot(m.mean_cb, random_state=2)
        assert lo <= m.mean() <= hi
        fit = m._bootstrap_refits[(40, 2)][1].fits[0].model
        assert fit.method == how
        with pytest.raises(ValueError, match="method='bootstrap'"):
            m.param_cb("alpha")


def test_an_offset_bootstrap_warns_with_the_refits_beyond_the_first_failure():
    # #1716: the case bootstrap is inconsistent at a threshold (Bickel and
    # Freedman 1981, section 6). On the #1689 data an MPS fit's refits put
    # the offset beyond the data's first failure, 10.01 (the percentile
    # bound's upper end is above it); the bootstrap is kept, unclipped,
    # and warns once, with the count, as a Uniform's does (#1680).
    from surpyval.univariate.parametric import _bootstrap

    x = 10 + np.array([0.01, 0.05, 0.2, 0.4, 1.0, 2.5, 6, 15, 40, 90.0])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = surv.Weibull.fit(x, how="MPS", offset=True)
        fits = _bootstrap.refits(model, 200, 1)
    beyond = sum(1 for f in fits.fits if f.model.gamma > 10.01)
    assert beyond > 0
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        got = model.param_cb(
            "gamma", method="bootstrap", n_boot=200, random_state=1
        )
    offset = [
        str(w.message)
        for w in caught
        if "inconsistent at an offset" in str(w.message)
    ]
    assert len(offset) == 1
    assert f"{beyond} of the {len(fits.fits)} refits" in offset[0]
    assert "fixed={'gamma'" in offset[0] and "Bickel" in offset[0]
    assert got[1] > 10.01
    # Held fixed, the offset is not bootstrapped, and nothing is said
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fixed = surv.Weibull.fit(
            x, how="MPS", offset=True, fixed={"gamma": 9.0}
        )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fixed.param_cb("beta", method="bootstrap", n_boot=200, random_state=1)
    assert not any(
        "inconsistent at an offset" in str(w.message) for w in caught
    )
