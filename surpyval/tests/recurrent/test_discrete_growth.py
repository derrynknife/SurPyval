"""Reliability growth of one-shot items: Crow-AMSAA discrete, Lloyd-Lipow,
Gompertz and modified Gompertz, fitted to successes and trials by stage.

References: MIL-HDBK-189C (2011) section 6.2.4 and its table IX example
for the discrete AMSAA model; the closed-form least squares of
Lloyd-Lipow; exact recovery from noise-free reliabilities for the
Gompertz curves; and simulation recovery for every maximum likelihood
fit. (The fits were also checked, outside the suite, against the worked
examples of a commercial package's documentation: Lloyd-Lipow least
squares and maximum likelihood, Gompertz and modified Gompertz least
squares, all to the four figures printed.)
"""

import functools
import warnings

import numpy as np
import pandas as pd
import pytest
from autograd import grad
from scipy.optimize import brentq
from scipy.stats import chi2

from surpyval.recurrent import (
    CrowAMSAADiscrete,
    DiscreteGrowthModel,
    GompertzGrowth,
    LloydLipow,
    ModifiedGompertzGrowth,
)
from surpyval.utils.warnings import ignoring_warnings

# -- Crow-AMSAA discrete: MIL-HDBK-189C table IX --------------------------

HANDBOOK_FAILURES = [5, 3, 4, 4]
HANDBOOK_TRIALS = [14, 19, 15, 20]


@pytest.fixture(scope="module")
def amsaa():
    return CrowAMSAADiscrete.fit(HANDBOOK_FAILURES, HANDBOOK_TRIALS)


def test_amsaa_handbook_example(amsaa):
    lam, beta = amsaa.params
    assert lam == pytest.approx(0.595, abs=5e-4)
    assert beta == pytest.approx(0.780, abs=5e-4)
    np.testing.assert_allclose(
        1 - amsaa.reliability([1, 2, 3, 4]),
        [0.333, 0.234, 0.206, 0.190],
        atol=5e-4,
    )


def test_amsaa_is_the_maximum(amsaa):
    # The handbook's likelihood equations: the score is zero.
    fitter, data = amsaa._fitter, amsaa._d
    score = grad(lambda p: fitter._nll_params(p, data))(amsaa.params)
    np.testing.assert_allclose(score, 0.0, atol=1e-5)


def test_amsaa_configuration_reliability_formula(amsaa):
    lam, beta = amsaa.params
    T = np.cumsum(HANDBOOK_TRIALS, dtype=float)
    prev = np.concatenate([[0.0], T[:-1]])
    f = lam * (T**beta - prev**beta) / np.array(HANDBOOK_TRIALS)
    np.testing.assert_allclose(amsaa.reliability([1, 2, 3, 4]), 1 - f)
    # The next configuration of 20 trials, and of one trial.
    nxt = 1 - lam * ((68 + 20) ** beta - 68**beta) / 20
    assert amsaa.next_reliability() == pytest.approx(nxt)
    one = 1 - lam * (69**beta - 68**beta)
    assert amsaa.next_reliability(1) == pytest.approx(one)
    assert amsaa.limit == 1.0


def test_amsaa_handbook_lower_bound(amsaa):
    from scipy import stats

    r4 = amsaa.reliability(4)
    expected = 1 - (1 - r4) * stats.chi2.ppf(0.8, 34) / 32
    assert amsaa.handbook_lower_bound(0.2) == pytest.approx(expected)
    assert amsaa.handbook_lower_bound(0.2) < r4


def test_amsaa_refusals(amsaa):
    with pytest.raises(ValueError, match="takes no stage"):
        CrowAMSAADiscrete.fit([1, 2], [5, 5], stage=[1, 2])
    with pytest.raises(ValueError, match="not from reliabilities"):
        CrowAMSAADiscrete.fit(reliability=[0.5, 0.6])
    with pytest.raises(ValueError, match="maximum likelihood only"):
        CrowAMSAADiscrete.fit([1, 2], [5, 5], method="least_squares")
    with pytest.raises(ValueError, match="fitted configuration"):
        amsaa.reliability(5)


# -- Lloyd-Lipow --------------------------------------------------------------

LL_FAILURES = [6, 5, 4, 5, 3, 3, 2, 3, 2, 1]
LL_TRIALS = [10, 10, 12, 12, 12, 12, 14, 14, 14, 14]


def test_lloyd_lipow_least_squares_closed_form():
    model = LloydLipow.fit(LL_FAILURES, LL_TRIALS, method="least_squares")
    y = 1 - np.array(LL_FAILURES) / np.array(LL_TRIALS)
    X = np.column_stack([np.ones(10), -1.0 / np.arange(1, 11)])
    expected = np.linalg.lstsq(X, y, rcond=None)[0]
    np.testing.assert_allclose(model.params, expected, rtol=1e-12)
    # The same from the reliabilities alone.
    alone = LloydLipow.fit(reliability=y)
    np.testing.assert_allclose(alone.params, expected, rtol=1e-12)
    assert alone.method == "least_squares"
    assert np.isnan(alone.log_likelihood)
    # Ordinary least squares covariance.
    resid = y - X @ expected
    sigma2 = resid @ resid / 8
    np.testing.assert_allclose(
        model.cov, sigma2 * np.linalg.inv(X.T @ X), rtol=1e-8
    )


def test_lloyd_lipow_mle_is_the_maximum():
    model = LloydLipow.fit(LL_FAILURES, LL_TRIALS)
    score = grad(lambda p: model._fitter._nll_params(p, model._d))(
        model.params
    )
    np.testing.assert_allclose(score, 0.0, atol=1e-5)
    k = np.arange(1, 11)
    np.testing.assert_allclose(
        model.reliability(k), model.params[0] - model.params[1] / k
    )
    assert model.next_reliability() == pytest.approx(
        model.params[0] - model.params[1] / 11
    )
    assert model.limit == model.params[0]


# -- Gompertz -----------------------------------------------------------------


def test_gompertz_recovers_a_noise_free_curve():
    t = np.arange(0, 9, dtype=float)
    truth = np.array([0.95, 0.4, 0.65])
    r = truth[0] * truth[1] ** (truth[2] ** t)
    model = GompertzGrowth.fit(reliability=r, stage=t)
    np.testing.assert_allclose(model.params, truth, rtol=1e-7)
    assert model.reliability(20.0) == pytest.approx(
        truth[0] * truth[1] ** (truth[2] ** 20.0), rel=1e-7
    )


def test_modified_gompertz_recovers_a_noise_free_curve():
    t = np.arange(0, 10, dtype=float)
    truth = np.array([0.65, 0.01, 0.5, 0.3])
    r = truth[3] + truth[0] * truth[1] ** (truth[2] ** t)
    model = ModifiedGompertzGrowth.fit(reliability=r, stage=t)
    np.testing.assert_allclose(model.params, truth, rtol=1e-5)
    assert model.limit == pytest.approx(0.95, rel=1e-6)


# -- simulation recovery ------------------------------------------------------


def _amsaa_r(params, n):
    T = np.cumsum(n, dtype=float)
    prev = np.concatenate([[0.0], T[:-1]])
    return 1 - params[0] * (T ** params[1] - prev ** params[1]) / n


CASES = {
    "lloyd-lipow": (
        LloydLipow,
        np.array([0.92, 0.35]),
        lambda p, k, n: p[0] - p[1] / k,
    ),
    "gompertz": (
        GompertzGrowth,
        np.array([0.95, 0.45, 0.6]),
        lambda p, k, n: p[0] * p[1] ** (p[2] ** k),
    ),
    "modified-gompertz": (
        ModifiedGompertzGrowth,
        np.array([0.6, 0.02, 0.55, 0.35]),
        lambda p, k, n: p[3] + p[0] * p[1] ** (p[2] ** k),
    ),
    "crow-amsaa-discrete": (
        CrowAMSAADiscrete,
        np.array([0.5, 0.75]),
        lambda p, k, n: _amsaa_r(p, n),
    ),
}


@pytest.mark.parametrize("name", list(CASES))
def test_simulation_recovery(name):
    """Large stages (2000 trials each, 10 stages): the fit lands within
    four standard errors of the truth, and the standard errors are
    small."""
    fitter, truth, curve = CASES[name]
    rng = np.random.default_rng(20261125)
    k = np.arange(1, 11, dtype=float)
    n = np.full(10, 2000)
    failures = rng.binomial(n, 1 - curve(truth, k, n))
    model = fitter.fit(failures, n)
    se = np.sqrt(np.diag(model.cov))
    assert np.all(np.abs(model.params - truth) < 4 * se), (
        model.params,
        truth,
        se,
    )
    # The maximum is at least as high as the truth's likelihood, and the
    # truth is inside the fitted reliabilities' 99.99% Wald bounds (a
    # first check of 0.01 everywhere failed for the modified Gompertz at
    # stage 1, 0.0116 off, where b = 0.02 is weakly identified; that fit's
    # likelihood is 0.67 above the truth's).
    assert -model._fitter._nll_params(truth, model._d) <= (
        model.log_likelihood + 1e-9
    )
    stages = k if name != "crow-amsaa-discrete" else np.arange(1, 11)
    cb = model.reliability_cb(stages, alpha_ci=1e-4)
    r = curve(truth, k, n)
    assert np.all((cb[:, 0] <= r) & (r <= cb[:, 1]))


# -- bounds -------------------------------------------------------------------


@pytest.mark.parametrize("name", list(CASES))
def test_bounds_bracket_and_agree_for_large_samples(name):
    fitter, truth, curve = CASES[name]
    rng = np.random.default_rng(7)
    k = np.arange(1, 11, dtype=float)
    n = np.full(10, 2000)
    model = fitter.fit(rng.binomial(n, 1 - curve(truth, k, n)), n)
    r = model.reliability(10)
    wald = model.reliability_cb(10, alpha_ci=0.1)
    lr = model.reliability_cb(10, alpha_ci=0.1, method="lr")
    assert wald[0] < r < wald[1]
    assert lr[0] < r < lr[1]
    # With so much data the two agree closely.
    np.testing.assert_allclose(lr, wald, atol=0.15 * (wald[1] - wald[0]))
    # A one-sided bound at alpha is the two-sided bound at 2 alpha.
    assert model.reliability_cb(
        10, alpha_ci=0.05, bound="lower"
    ) == pytest.approx(wald[0])
    assert model.reliability_cb(
        10, alpha_ci=0.05, bound="upper", method="lr"
    ) == pytest.approx(lr[1], abs=1e-6)


def test_wald_bound_formula():
    model = LloydLipow.fit(LL_FAILURES, LL_TRIALS)
    from scipy import stats

    r = model.reliability(4)
    g = np.array([1.0, -1.0 / 4])
    se = np.sqrt(g @ model.cov @ g)
    w = stats.norm.ppf(0.975) * se / (r * (1 - r))
    expected = [r / (r + (1 - r) * np.exp(w)), r / (r + (1 - r) * np.exp(-w))]
    np.testing.assert_allclose(model.reliability_cb(4), expected)
    cb = model.reliability_cb([2, 4, 6])
    assert cb.shape == (3, 2)
    nxt = model.next_reliability_cb()
    assert nxt[0] < model.next_reliability() < nxt[1]


def test_lr_bound_is_where_the_profile_drops():
    from scipy import stats

    model = LloydLipow.fit(LL_FAILURES, LL_TRIALS)
    lo, hi = model.reliability_cb(5, alpha_ci=0.05, method="lr")
    drop = stats.chi2.ppf(0.95, 1) / 2
    for r in (lo, hi):
        profile = model._fitter._profile_nll(r, 5.0, model._d, model.params)
        assert profile + model.log_likelihood == pytest.approx(drop, abs=1e-5)


# Maximum likelihood fits of each model to small programmes (#1827).
SMALL = {
    "lloyd-lipow": lambda: LloydLipow.fit([5, 4, 3, 2, 2, 1], [10] * 6),
    "gompertz": lambda: GompertzGrowth.fit([9, 7, 6, 4, 3, 3], [20] * 6),
    "modified-gompertz": lambda: ModifiedGompertzGrowth.fit(
        [12, 10, 7, 5, 4, 3, 3], [20] * 7
    ),
    "crow-amsaa-discrete": lambda: CrowAMSAADiscrete.fit(
        HANDBOOK_FAILURES, HANDBOOK_TRIALS
    ),
}

_EVERY = ("reliability_cb", "next_reliability_cb", "param_cb")


def _call(model, what):
    args = (3,) if what == "reliability_cb" else ()

    def call(method):
        kw = {} if method is None else {"method": method}
        if method == "parametric_bootstrap":
            kw.update(n_boot=20, random_state=1)
        out = getattr(model, what)(*args, **kw)
        if what == "param_cb":
            return out[["lower", "upper"]].to_numpy()
        return out

    return call


#: The small programmes, the tests of one kept on one worker for what they
#: share (:func:`_asked`)
EACH_SMALL = [
    pytest.param(name, marks=pytest.mark.xdist_group(f"growth-{name}"))
    for name in SMALL
]


@functools.lru_cache(maxsize=None)
def _asked(name, what, method):
    """The bounds that ``what`` of a fresh fit gives with ``method`` and all
    else left out (stage 3), and the engines that it reached: worked out
    once for the tests that ask for the same."""
    from surpyval.tests.conformance.routing import routing

    model = SMALL[name]()
    with routing(stop=False) as reached, warnings.catch_warnings():
        # (an open end at the edge of a parameter's space warns)
        warnings.simplefilter("ignore")
        out = np.asarray(_call(model, what)(method))
    out.flags.writeable = False
    return out, frozenset(engine for engine, _ in reached)


# The likelihood-ratio bounds on the reliability at stage 3 before #1827
# (dev at 5b809ab8): two-sided at 0.05 and the lower and upper at 0.2.
# The critical value is now z(1 - tail) ** 2, not chi2.ppf(1 - 2 tail, 1):
# the same number to the last bits (moved by at most 1e-15 relative).
BEFORE_1827 = {
    "lloyd-lipow": (0.6331209715077833, 0.8484353451244072, 0.704757931988516),
    "gompertz": (0.6316226210293591, 0.8353397280381135, 0.6831175287564276),
    # (the two-sided one was 0.454258 to 0.808978, short of its region: the
    # curves at its ends have a b far below the least double, about
    # 1e-7559 at the lower. A search of the curve's own terms by
    # differential evolution gives 0.4484941046 and 0.8137234)
    "modified-gompertz": (
        0.44849410456289796,
        0.8137251850018246,
        0.5799409908323259,
    ),
    "crow-amsaa-discrete": (
        0.670308001405391,
        0.8888784433191517,
        0.7436270336547117,
    ),
}


@pytest.mark.parametrize("name", list(SMALL))
def test_lr_one_sided_above_one_half_is_the_other_side(name):
    # (#1827) A one-sided bound at alpha_ci above one half is the other
    # side's at 1 - alpha_ci; the old search took chi2.ppf(1 - 2 tail),
    # undefined there, and returned 0 (lower) or 1 (upper).
    model = SMALL[name]()
    for a in (0.2, 0.05):
        for bound, other in (("lower", "upper"), ("upper", "lower")):
            with pytest.warns(UserWarning, match="significance level"):
                far = model.reliability_cb(
                    3, alpha_ci=1 - a, bound=bound, method="lr"
                )
            near = model.reliability_cb(
                3, alpha_ci=a, bound=other, method="lr"
            )
            assert far == pytest.approx(near, rel=1e-12)
    with pytest.warns(UserWarning, match="significance level"):
        far = model.reliability_cb(3, alpha_ci=0.6, bound="lower", method="lr")
    assert far > model.reliability(3)


@pytest.mark.parametrize("name", EACH_SMALL)
def test_lr_below_one_half_unchanged(name):
    model = SMALL[name]()
    lo, hi, lower = BEFORE_1827[name]
    two, _ = _asked(name, "reliability_cb", "lr")  # (at 0.05)
    np.testing.assert_allclose(two, [lo, hi], rtol=1e-9)
    one = model.reliability_cb(3, alpha_ci=0.2, bound="lower", method="lr")
    assert one == pytest.approx(lower, rel=1e-9)


def test_lr_issue_1827_numbers():
    model = SMALL["lloyd-lipow"]()
    upper = model.reliability_cb(6, alpha_ci=0.2, bound="upper", method="lr")
    assert upper == pytest.approx(0.8853103092227383, rel=1e-9)
    with pytest.warns(UserWarning, match="significance level"):
        lower = model.reliability_cb(
            6, alpha_ci=0.8, bound="lower", method="lr"
        )
    assert lower == pytest.approx(upper, rel=1e-12)


def test_lr_bound_is_the_edge_where_the_profile_stays_below():
    # Few trials and a wide level: the deviance stays below the critical
    # value all the way to 1, and the upper bound is 1 (Meeker and Escobar
    # 1998, section 8.3).
    model = LloydLipow.fit([2, 1, 1, 0], [3, 3, 3, 3])
    lo, hi = model.reliability_cb(4, alpha_ci=0.01, method="lr")
    assert hi == 1.0
    assert 0 < lo < model.reliability(4)


def test_lr_numerical_failure_is_nan_with_a_warning(monkeypatch):
    model = SMALL["lloyd-lipow"]()
    monkeypatch.setattr(
        type(model._fitter), "_profile_nll", lambda *a, **k: np.nan
    )
    with pytest.warns(RuntimeWarning, match="could not be found"):
        out = model.reliability_cb(3, method="lr")
    assert np.all(np.isnan(out))


def test_param_cb():
    model = LloydLipow.fit(LL_FAILURES, LL_TRIALS)
    table = model.param_cb(0.1)
    assert list(table.index) == ["R_inf", "alpha"]
    assert np.all(table["lower"] < table["value"])
    assert np.all(table["value"] < table["upper"])
    assert table.loc["R_inf", "upper"] < 1


def test_param_cb_wald_default_unchanged():
    # The default table, bit for bit as before #1827 (Wald, two-sided).
    from scipy import stats

    model = LloydLipow.fit(LL_FAILURES, LL_TRIALS)
    table = model.param_cb(0.1)
    assert list(table.columns) == ["value", "lower", "upper"]
    z = stats.norm.ppf(1 - 0.1 / 2)
    p, sd = model.params[1], np.sqrt(model.cov[1, 1])
    assert table.loc["alpha", "lower"] == p * np.exp(-z * sd / p)
    assert table.loc["alpha", "upper"] == p * np.exp(z * sd / p)
    lower = model.param_cb(0.05, bound="lower")
    assert list(lower.columns) == ["value", "lower"]
    np.testing.assert_allclose(lower["lower"], table["lower"], rtol=1e-12)


@pytest.mark.parametrize("name", EACH_SMALL)
def test_param_cb_lr_is_where_the_profile_deviance_reaches_the_quantile(name):
    # Each finite end of a parameter's profile interval: the deviance of
    # the other parameters refitted (a multistart Nelder-Mead in the
    # parameters' space, independent of the searches, then polished on the
    # closed space) is the chi-squared quantile.
    from scipy import optimize, stats

    model = SMALL[name]()
    fitter, data = model._fitter, model._d
    crit = stats.chi2.ppf(0.95, 1)
    table, _ = _asked(name, "param_cb", "lr")
    for j, pname in enumerate(model.param_names):
        lo, hi = table[j]
        assert lo <= model.params[j] <= hi
        for v in (lo, hi):
            edges = [e for e in fitter.param_bounds[j] if e is not None]
            if v in edges:
                continue
            others = [i for i in range(len(model.params)) if i != j]

            def nll(x):
                p = model.params.copy()
                p[others], p[j] = x, v
                inside = all(
                    (a is None or q > a) and (b is None or q < b)
                    for (a, b), q in zip(fitter.param_bounds, p)
                ) and np.all(fitter._support(p) >= 0)
                if not inside:
                    return np.inf
                with np.errstate(all="ignore"):
                    value = float(fitter._nll_params(p, data))
                return value if np.isfinite(value) else np.inf

            rng = np.random.default_rng(1)
            best, best_x = np.inf, None
            for i in range(12):
                # (scaled down as well as up: a Crow-AMSAA lambda far
                # above its fit at a large beta has no likelihood)
                x0 = model.params[others] * 10 ** (
                    rng.uniform(-1.5, 0.5, size=len(others)) * (i > 0)
                )
                if not np.isfinite(nll(x0)):
                    continue
                res = optimize.minimize(
                    nll,
                    x0,
                    method="Nelder-Mead",
                    options=dict(xatol=1e-12, fatol=1e-14, maxfev=20000),
                )
                if res.fun < best:
                    best, best_x = res.fun, res.x

            # The profile's minimum can sit in a corner of the parameter
            # space (the modified Gompertz at its upper c: a -> 1, d -> 0,
            # with a + d <= 1). Nelder-Mead against the infinite wall
            # outside the open space stalls short of a corner by an amount
            # that depends on the last bits of its path (3.7e-6 in the
            # deviance on arm64, 2.5e-5 on x86-64 Linux). SLSQP, from the
            # best point, holds the bounds and the support as constraints
            # and lands on the corner (to about 1e-9 in the deviance at
            # either platform's bound). Its point is used when within 1e-10
            # of the closed space: the likelihood is continuous there, so
            # that moves the deviance by far less than the 1e-5 checked.
            # Polishing only lowers the refitted minimum toward the true
            # profile, so a bound too far out still fails.
            def closed_nll(x):
                p = model.params.copy()
                p[others], p[j] = x, v
                with np.errstate(all="ignore"):
                    return float(fitter._nll_params(p, data))

            def support(x):
                p = model.params.copy()
                p[others], p[j] = x, v
                return fitter._support(p)

            assert best_x is not None, (pname, v)
            res = optimize.minimize(
                closed_nll,
                best_x,
                method="SLSQP",
                bounds=[fitter.param_bounds[i] for i in others],
                constraints=(
                    [dict(type="ineq", fun=support)]
                    if np.size(support(best_x))
                    else []
                ),
                options=dict(ftol=1e-15, maxiter=1000),
            )
            lows = [a for a, _ in (fitter.param_bounds[i] for i in others)]
            highs = [b for _, b in (fitter.param_bounds[i] for i in others)]
            outside = max(
                [-np.min(support(res.x), initial=np.inf)]
                + [a - q for a, q in zip(lows, res.x) if a is not None]
                + [q - b for b, q in zip(highs, res.x) if b is not None]
            )
            if outside <= 1e-10 and np.isfinite(res.fun):
                best = min(best, res.fun)
            deviance = 2 * (best + model.log_likelihood)
            assert deviance == pytest.approx(crit, abs=1e-5), (pname, v)


@pytest.mark.parametrize("name", list(SMALL))
def test_param_cb_lr_one_sided(name):
    model = SMALL[name]()
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        two = model.param_cb(0.1, method="lr")
        upper = model.param_cb(0.05, bound="upper", method="lr")
        with pytest.warns(UserWarning, match="significance level"):
            far = model.param_cb(0.95, bound="lower", method="lr")
    np.testing.assert_allclose(upper["upper"], two["upper"], rtol=1e-6)
    np.testing.assert_allclose(far["lower"], upper["upper"], rtol=1e-6)


def test_param_cb_parametric_bootstrap_is_seeded_percentiles():
    model = SMALL["crow-amsaa-discrete"]()
    a = model.param_cb(
        method="parametric_bootstrap", n_boot=50, random_state=3
    )
    b = model.param_cb(
        method="parametric_bootstrap", n_boot=50, random_state=3
    )
    pd.testing.assert_frame_equal(a, b)
    assert np.all(a["lower"] < a["value"]) and np.all(a["value"] < a["upper"])


@pytest.mark.parametrize("name", EACH_SMALL)
def test_next_reliability_cb_lr(name):
    # The profile of the next stage's reliability: at each bound the
    # profile deviance is the quantile, and the bounds bracket the
    # projection; one side at 1 - alpha is the other side at alpha.
    from scipy import stats

    model = SMALL[name]()
    lo, hi = _asked(name, "next_reliability_cb", "lr")[0]
    r = model.next_reliability()
    assert lo < r < hi
    fitter, data = model._fitter, model._d
    where = fitter._next_where(data, None)
    for v in (lo, hi):
        profile = fitter._profile_nll(v, where, data, model.params)
        deviance = 2 * (profile + model.log_likelihood)
        assert deviance == pytest.approx(stats.chi2.ppf(0.95, 1), abs=1e-5)
    with pytest.warns(UserWarning, match="significance level"):
        far = model.next_reliability_cb(
            alpha_ci=0.8, bound="lower", method="lr"
        )
    near = model.next_reliability_cb(alpha_ci=0.2, bound="upper", method="lr")
    assert far == pytest.approx(near, rel=1e-12)


def test_next_reliability_cb_lr_of_a_new_configuration():
    # Crow-AMSAA discrete: a next configuration of 40 trials, its own
    # window after the last.
    model = SMALL["crow-amsaa-discrete"]()
    lo, hi = model.next_reliability_cb(40, method="lr")
    assert lo < model.next_reliability(40) < hi
    assert not np.allclose([lo, hi], model.next_reliability_cb(method="lr"))


@pytest.mark.parametrize("what", _EVERY)
@pytest.mark.parametrize("name", EACH_SMALL)
def test_method_contract(name, what):
    # The discrete growth models are out of the conformance registry
    # (registry.py: not xcnt data), so their method= contract is checked
    # here with the registry's own check: 'wald', 'lr' and
    # 'parametric_bootstrap' offered; 'bootstrap', 'bca' and 'exact'
    # refused by name.
    from surpyval.tests.conformance.test_options import (
        method_contract_problems,
    )

    engines = {}

    def call(method):
        out, engines[method] = _asked(name, what, method)
        return out

    problems = method_contract_problems(
        call,
        swept=(),
        offered=("wald", "lr", "parametric_bootstrap"),
        same=("wald",),
        reached=lambda method: set(engines.get(method, ())),
    )
    assert problems == []


@pytest.mark.parametrize("what", _EVERY)
def test_method_contract_of_a_least_squares_fit(what):
    from surpyval.tests.conformance.test_options import (
        method_contract_problems,
    )

    model = GompertzGrowth.fit(
        reliability=[0.58, 0.66, 0.725, 0.78, 0.82, 0.85],
        stage=[0, 1, 2, 3, 4, 5],
    )
    assert (
        method_contract_problems(
            _call(model, what), swept=(), offered=("wald",), same=("wald",)
        )
        == []
    )
    with pytest.raises(ValueError, match="fitted by least squares"):
        getattr(model, what)(
            *((3,) if what == "reliability_cb" else ()), method="lr"
        )


@pytest.mark.parametrize("what", _EVERY)
def test_the_case_bootstrap_is_refused_naming_the_parametric_one(what):
    # (#1730, the maintainer, 12 Dec 2026) 'bootstrap' is the case
    # bootstrap everywhere, and a growth test, one series of stages, has
    # none; until v0.34 it named the parametric bootstrap here.
    model = SMALL["lloyd-lipow"]()
    args = (3,) if what == "reliability_cb" else ()
    with pytest.raises(ValueError) as refusal:
        getattr(model, what)(*args, method="bootstrap")
    message = str(refusal.value)
    assert "no bootstrap bound" in message
    assert "one series" in message
    assert "method='parametric_bootstrap'" in message[message.index("Use ") :]


# -- refusals and display -----------------------------------------------------


def test_refusals():
    with pytest.raises(ValueError, match="Every trial succeeded"):
        LloydLipow.fit([0, 0, 0], [5, 5, 5])
    with pytest.raises(ValueError, match="needs the failures and trials"):
        LloydLipow.fit(reliability=[0.5, 0.6, 0.7], method="mle")
    with pytest.raises(ValueError, match="between 0 and trials"):
        LloydLipow.fit([6, 1], [5, 5])
    with pytest.raises(ValueError, match="not a\\s+percentage"):
        GompertzGrowth.fit(reliability=[58, 66, 72, 78], stage=[0, 1, 2, 3])
    with pytest.raises(ValueError, match="more than 3 stages"):
        GompertzGrowth.fit(reliability=[0.5, 0.6, 0.7])
    with pytest.raises(ValueError, match="stage must increase"):
        LloydLipow.fit([1, 1, 1], [5, 5, 5], stage=[1, 3, 2])
    with pytest.raises(ValueError, match="positive"):
        LloydLipow.fit([1, 1, 1], [5, 5, 5], stage=[0, 1, 2])
    ls = LloydLipow.fit(LL_FAILURES, LL_TRIALS, method="least_squares")
    with pytest.raises(ValueError, match="needs a likelihood"):
        ls.reliability_cb(3, method="lr")
    with pytest.raises(ValueError, match="CrowAMSAADiscrete only"):
        ls.next_reliability(10)
    with pytest.raises(ValueError, match="reliability_cb"):
        ls.handbook_lower_bound()


def test_repr_and_plot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    model = LloydLipow.fit(LL_FAILURES, LL_TRIALS)
    assert isinstance(model, DiscreteGrowthModel)
    assert "Lloyd-Lipow" in repr(model)
    ax = model.plot()
    assert len(ax.lines) == 1
    CrowAMSAADiscrete.fit(HANDBOOK_FAILURES, HANDBOOK_TRIALS).plot()
    plt.close("all")


# -- bootstrap bounds ---------------------------------------------------------


def _ll_least_squares(failures, trials):
    """Lloyd-Lipow's closed-form least squares fit, written out again."""
    y = 1 - np.asarray(failures, float) / trials
    x = 1 / np.arange(1, len(y) + 1, dtype=float)
    K = len(y)
    alpha = (x.sum() * y.sum() - K * (x * y).sum()) / (
        K * (x**2).sum() - x.sum() ** 2
    )
    return (y.sum() + alpha * x.sum()) / K, alpha


def test_bootstrap_is_the_percentiles_of_refits():
    # Least squares Lloyd-Lipow refits in closed form, so the bootstrap
    # can be repeated by hand, draw for draw.
    trials = np.array(LL_TRIALS)
    model = LloydLipow.fit(LL_FAILURES, LL_TRIALS, method="least_squares")
    cb = model.reliability_cb(
        [3, 6],
        alpha_ci=0.1,
        method="parametric_bootstrap",
        n_boot=400,
        random_state=5,
    )
    rng = np.random.default_rng(5)
    chance = 1 - model.reliability(np.arange(1, len(trials) + 1))
    draws = []
    for _ in range(400):
        r_inf, alpha = _ll_least_squares(rng.binomial(trials, chance), trials)
        draws.append([r_inf - alpha / 3, r_inf - alpha / 6])
    draws = np.array(draws)
    expected = np.column_stack(
        [np.quantile(draws, 0.05, axis=0), np.quantile(draws, 0.95, axis=0)]
    )
    np.testing.assert_allclose(cb, expected, rtol=1e-12)
    lower = model.reliability_cb(
        6,
        alpha_ci=0.05,
        bound="lower",
        method="parametric_bootstrap",
        n_boot=400,
        random_state=5,
    )
    assert lower == pytest.approx(expected[1, 0], rel=1e-12)


def test_bootstrap_is_seeded_and_agrees_with_wald_for_large_samples():
    fitter, truth, curve = CASES["crow-amsaa-discrete"]
    rng = np.random.default_rng(11)
    n = np.full(10, 2000)
    model = fitter.fit(
        rng.binomial(n, 1 - curve(truth, np.arange(1, 11.0), n)), n
    )
    kw = dict(
        alpha_ci=0.1, method="parametric_bootstrap", n_boot=300, random_state=3
    )
    boot = model.reliability_cb(10, **kw)
    np.testing.assert_array_equal(boot, model.reliability_cb(10, **kw))
    wald = model.reliability_cb(10, alpha_ci=0.1)
    assert boot[0] < model.reliability(10) < boot[1]
    np.testing.assert_allclose(boot, wald, atol=0.15 * (wald[1] - wald[0]))
    nxt = model.next_reliability_cb(**kw)
    assert nxt[0] < model.next_reliability() < nxt[1]


@pytest.mark.parametrize("name", list(CASES))
def test_bootstrap_starts_from_the_fit(name):
    # Each replicate's search starts at the fit's parameters, so the map
    # back to the search's coordinates must invert the forward map.
    from surpyval.recurrent.discrete_growth import _Data

    fitter, truth, _ = CASES[name]
    stage = np.arange(1, 11.0)
    frame = pd.DataFrame(
        {
            "stage": stage,
            "trials": np.full(10, 50.0),
            "failures": np.full(10, 5.0),
            "reliability": np.full(10, 0.9),
        }
    )
    data = _Data(frame)
    u = fitter._from_params(truth, data)
    np.testing.assert_allclose(fitter._to_params(u, data), truth, rtol=1e-12)


def test_bootstrap_refusals():
    model = GompertzGrowth.fit(
        reliability=[0.58, 0.66, 0.725, 0.78, 0.82, 0.85],
        stage=[0, 1, 2, 3, 4, 5],
    )
    with pytest.raises(ValueError, match="reliabilities alone"):
        model.reliability_cb(3, method="parametric_bootstrap")
    amsaa = CrowAMSAADiscrete.fit(HANDBOOK_FAILURES, HANDBOOK_TRIALS)
    with pytest.raises(ValueError, match="n_boot"):
        amsaa.reliability_cb(4, method="parametric_bootstrap", n_boot=1)
    with pytest.raises(ValueError, match="fitted configuration"):
        amsaa.reliability_cb(9, method="parametric_bootstrap", n_boot=10)
    with pytest.raises(ValueError, match="offers 'wald', 'lr' and"):
        amsaa.reliability_cb(4, method="no-such")


# -- saving -------------------------------------------------------------------


@pytest.mark.parametrize(
    "make",
    [
        lambda: CrowAMSAADiscrete.fit(HANDBOOK_FAILURES, HANDBOOK_TRIALS),
        lambda: LloydLipow.fit(LL_FAILURES, LL_TRIALS),
        lambda: LloydLipow.fit(LL_FAILURES, LL_TRIALS, method="least_squares"),
        lambda: GompertzGrowth.fit(
            reliability=[0.58, 0.66, 0.725, 0.78, 0.82, 0.85],
            stage=[0, 1, 2, 3, 4, 5],
        ),
        lambda: ModifiedGompertzGrowth.fit(
            reliability=[0.42, 0.5683, 0.7012, 0.7907, 0.8426, 0.8706, 0.8851],
            stage=[0, 1, 2, 3, 4, 5, 6],
        ),
    ],
)
def test_round_trip(make):
    import surpyval

    model = make()
    back = surpyval.from_json(model.to_json())
    assert isinstance(back, DiscreteGrowthModel)
    assert (back.name, back.method, back.param_names) == (
        model.name,
        model.method,
        model.param_names,
    )
    np.testing.assert_array_equal(back.params, model.params)
    np.testing.assert_array_equal(back.cov, model.cov)
    np.testing.assert_array_equal(back.data.to_numpy(), model.data.to_numpy())
    stage = back.data["stage"].iloc[-1]
    assert back.reliability(stage) == model.reliability(stage)
    np.testing.assert_array_equal(
        back.reliability_cb(stage), model.reliability_cb(stage)
    )
    assert back.next_reliability() == model.next_reliability()
    ll = model.log_likelihood
    assert back.log_likelihood == ll or (
        np.isnan(ll) and np.isnan(back.log_likelihood)
    )
    assert DiscreteGrowthModel.from_dict(model.to_dict()).name == model.name


def test_from_dict_refusals():
    d = LloydLipow.fit(LL_FAILURES, LL_TRIALS).to_dict()
    with pytest.raises(ValueError, match="Unknown discrete growth model"):
        DiscreteGrowthModel.from_dict({**d, "growth_model": "Duane"})
    with pytest.raises(ValueError, match="2 parameters"):
        DiscreteGrowthModel.from_dict({**d, "params": [0.5]})
    with pytest.raises(ValueError, match="'method'|method"):
        DiscreteGrowthModel.from_dict({**d, "method": "bayes"})
    bad = dict(d)
    del bad["cov"]
    with pytest.raises(ValueError, match="'cov'"):
        DiscreteGrowthModel.from_dict(bad)


def test_percentiles_of_fewer_than_two_replicates_are_nan_with_a_warning():
    # (#1730) every refit left out: the bounds are nan, said, not an error
    from surpyval.recurrent.discrete_growth import _percentiles

    with pytest.warns(UserWarning, match="need 2 or more"):
        out = _percentiles(np.empty((0, 3)), 0.05)
    assert out.shape == (3, 2) and np.isnan(out).all()


@pytest.mark.parametrize(
    "fitter, failures, curve, before",
    [
        (
            GompertzGrowth,
            [9, 7, 4, 8, 4, 4, 2, 9, 9, 5],
            [0.55] + [0.6888889] * 9,
            -122.925039,
        ),
        (
            GompertzGrowth,
            [8, 4, 2, 4, 1, 5, 7, 6, 5],
            [0.6] + [0.7875] * 8,
            -97.789101,
        ),
        (
            ModifiedGompertzGrowth,
            [4, 8, 6, 10, 4, 3, 3, 6],
            [0.65] * 4 + [0.8] * 4,
            -93.447349,
        ),
    ],
)
def test_gompertz_fit_finds_the_higher_peak(fitter, failures, curve, before):
    # A curve that rises between two stages and is level on both sides of it.
    # The fit stopped at a slow rise, at the log-likelihood ``before``.
    model = fitter.fit(failures, [20] * len(failures))
    failures = np.array(failures)
    curve = np.array(curve)
    step = np.sum(
        (20 - failures) * np.log(curve) + failures * np.log1p(-curve)
    )
    assert step > before + 0.5
    # (the step itself is a limit of these curves: a fit has a ``b`` that is
    # a double, and comes this near it)
    assert model.log_likelihood > max(before + 0.5, step - 0.6)


def test_gompertz_peaks_are_peaks_of_the_likelihood():
    model = ModifiedGompertzGrowth.fit([12, 10, 7, 5, 4, 3, 3], [20] * 7)
    fitter, data = model._fitter, model._d
    peaks = fitter._other_peaks(data)
    assert 1 <= len(peaks) <= 3
    values = [-float(fitter._nll_u(u, data)) for u in peaks]
    assert values == sorted(values, reverse=True)
    assert max(values) <= model.log_likelihood + 1e-9
    # (this one's highest is the fit's own)
    assert max(values) > model.log_likelihood - 0.05


# -- likelihood-ratio bounds of the Gompertz curves (#1831) ----------------


def _region_point(
    curve, stage, failures, trials, best, crit, sign, limit, at_fit
):
    """A far reliability at ``stage`` towards ``sign`` among the parameters
    whose deviance is at most ``crit``: the likelihood written out, SLSQP
    with its own differences from the fit and 12 scattered points."""
    from scipy.optimize import minimize
    from scipy.special import xlog1py, xlogy

    at = np.arange(1.0, len(failures) + 1)
    failures = np.asarray(failures, dtype=float)

    def room(p):
        r = curve(p, at)
        if np.any(r < 0) or np.any(r > 1):
            return -1e6
        ll = np.sum(xlogy(trials - failures, r) + xlog1py(failures, -r))
        return crit - 2 * (best - ll) if np.isfinite(ll) else -1e6

    holds = [{"type": "ineq", "fun": room}]
    holds += [{"type": "ineq", "fun": f} for f in limit]
    rng = np.random.default_rng(1831)
    found = [sign * curve(at_fit, stage)]
    size = 3 + len(limit)
    starts = [
        rng.uniform(0.05, [0.6, 0.6, 0.9, 0.35][:size]) for _ in range(12)
    ]
    for start in (np.clip(at_fit, 0.001, 0.999), *starts):
        p = minimize(
            lambda p: -sign * curve(p, stage),
            start,
            method="SLSQP",
            bounds=[(1e-9, 1 - 1e-9)] * size,
            constraints=holds,
            options={"ftol": 1e-13, "maxiter": 500},
        ).x
        if room(p) >= -1e-7 and all(f(p) >= -1e-9 for f in limit):
            found.append(sign * curve(p, stage))
    return sign * max(found)


#: fitter, failures, trials, stage, side, level; what 0.34 returned, with
#: no warning; the region's end, by brute force: the greatest likelihood
#: with the reliability held, over a grid of the curve's two shape terms
#: and a golden section along the third, and its crossing.
GOMPERTZ = [
    (GompertzGrowth, [20, 12, 11, 13, 9, 10, 6, 7], 20, 1, 1, 0.2)
    + (0.0117, 0.050075),
    (GompertzGrowth, [20, 12, 11, 13, 9, 10, 6, 7], 20, 1, 1, 0.05)
    + (0.0117, 0.133008),
    (ModifiedGompertzGrowth, [89, 70, 68, 57, 56, 53, 59], 100, 1, 0, 0.05)
    + (0.0700, 0.062847),
    (ModifiedGompertzGrowth, [9, 4, 6, 7, 7, 6, 9], 20, 7, 1, 0.01)
    + (0.7774, 0.805504),
]


@pytest.mark.parametrize(
    "fitter, failures, trials, stage, side, alpha_ci, before, end", GOMPERTZ
)
def test_gompertz_lr_bound_reaches_its_region(
    fitter, failures, trials, stage, side, alpha_ci, before, end
):
    from scipy.stats import chi2

    modified = fitter is ModifiedGompertzGrowth

    def curve(p, s):
        return p[0] * p[1] ** (p[2] ** s) + (p[3] if modified else 0.0)

    model = fitter.fit(failures, [trials] * len(failures))
    limit = [lambda p: 1 - p[0] - p[3]] if modified else []
    sign = 1 if side else -1
    inside = _region_point(
        curve,
        stage,
        failures,
        trials,
        model.log_likelihood,
        chi2.isf(alpha_ci, 1),
        sign,
        limit,
        model.params,
    )
    assert sign * (end - before) > 0.02 * before
    out = model.reliability_cb(stage, alpha_ci=alpha_ci, method="lr")
    assert out[side] == pytest.approx(end, rel=1e-4)
    # (no point of the region this file's own search finds is beyond it)
    assert sign * (out[side] - inside) > -1e-6
    one = model.reliability_cb(
        stage,
        alpha_ci=alpha_ci / 2,
        bound=("lower", "upper")[side],
        method="lr",
    )
    assert one == pytest.approx(out[side], rel=1e-6)


def test_gompertz_lr_bounds_widen_with_the_level():
    # The upper bound at stage 1 was the same at 80%, 95% and 99%.
    model = GompertzGrowth.fit([20, 12, 11, 13, 9, 10, 6, 7], [20] * 8)
    upper = [
        model.reliability_cb(1, alpha_ci=a, method="lr")[1]
        for a in (0.2, 0.05, 0.01)
    ]
    assert upper == pytest.approx([0.0501, 0.1330, 0.2244], abs=1e-4)


@pytest.mark.parametrize(
    "failures, trials, stage, side, alpha_ci, before, end",
    [
        ([25, 17, 19, 8, 12, 10, 18, 19], 50, 8, 1, 0.05, 0.776388, 0.78016),
        ([25, 17, 19, 8, 12, 10, 18, 19], 50, 8, 1, 0.2, 0.756983, 0.759683),
        ([42, 46, 43, 32, 32, 27], 100, 7, 1, 0.01, 0.996522, 1.0),
        # (0.435027 measured from the fit, which is 0.56 of log-likelihood
        # below the best step)
        ([30, 21, 24, 22, 26, 16, 16], 50, 3, 0, 0.05, 0.435027, 0.444147),
    ],
)
def test_modified_gompertz_lr_bound_at_a_step_with_a_stage_part_way(
    failures, trials, stage, side, alpha_ci, before, end
):
    # The furthest curve is a step with one stage part of the way up: that
    # one, the level before it and the level after it are free, and each is
    # its own binomial. (``before`` is what a search with no start there
    # gave, silently.)
    model = ModifiedGompertzGrowth.fit(failures, [trials] * len(failures))
    ask = {"alpha_ci": alpha_ci, "method": "lr"}
    if stage > len(failures):
        out = np.ravel(model.next_reliability_cb(**ask))
    else:
        out = np.ravel(model.reliability_cb(stage, **ask))
    assert abs(end - before) > 1e-3 * before
    assert out[side] == pytest.approx(end, abs=2e-6)


def _pooled(successes, trials, share):
    """The binomial log-likelihood of stages at one reliability."""
    return successes * np.log(share) + (trials - successes) * np.log1p(-share)


@pytest.mark.parametrize("alpha_ci", [0.2, 0.05, 0.001])
def test_modified_gompertz_lr_bounds_are_measured_from_the_best_step(alpha_ci):
    # Two levels, three stages each, neither rising within it: the best curve
    # is the step between them, which no b a double can hold comes near (the
    # fit is 6.8 of log-likelihood lower). The furthest that the first stage
    # goes up, and the last one down, is that level's own binomial. At 80%
    # and 95% the first was 0.352 for 0.251 and 0.364 for 0.276, silently.
    failures = np.array([40, 38, 41, 4, 5, 6])
    with ignoring_warnings():
        model = ModifiedGompertzGrowth.fit(failures, [50] * 6)
    low, high = 150 - failures[:3].sum(), 150 - failures[3:].sum()
    best = _pooled(low, 150, low / 150) + _pooled(high, 150, high / 150)
    short = 2 * (best - model.log_likelihood)
    assert short > 13
    crit = chi2.isf(alpha_ci, 1)

    def end(level, edge):
        return brentq(
            lambda r: 2
            * (_pooled(level, 150, level / 150) - _pooled(level, 150, r))
            - crit,
            level / 150,
            edge,
        )

    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        first = model.reliability_cb(1, alpha_ci=alpha_ci, method="lr")
        last = model.reliability_cb(6, alpha_ci=alpha_ci, method="lr")
    assert first[1] == pytest.approx(end(low, 0.999), rel=1e-6)
    assert last[0] == pytest.approx(end(high, 0.001), rel=1e-6)
    told = [w for w in said if "rejects the fit itself" in str(w.message)]
    assert len(told) == 2


def test_the_region_is_measured_from_the_best_curve_of_all():
    # Stages far from 0, rising late: the best curve is not a step, and its b
    # is still smaller than a double can be. Its likelihood is written out.
    stage = np.array([2, 32, 62, 92, 93, 94, 96, 97.0])
    failures = np.array([31, 40, 36, 28, 22, 22, 20, 18])
    with ignoring_warnings():
        model = ModifiedGompertzGrowth.fit(failures, [50] * 8, stage=stage)
    region = model._curve_region()
    floor, top, lag, c = region.peak
    rise = np.exp(-np.exp(lag + (stage - 2) * np.log(c)))
    r = floor + (top - floor) * rise
    ll = np.sum((50 - failures) * np.log(r) + failures * np.log1p(-r))
    assert ll == pytest.approx(region.best, abs=1e-9)
    assert region.best > model.log_likelihood + 1e-3
    assert region.best > region._best_step() + 1e-3


def test_param_cb_is_measured_from_the_best_curve_or_says_not(monkeypatch):
    # The search for a parameter's bound starts at the fit, so it cannot be
    # measured from a curve that puts the fit outside the region. (The walk
    # itself takes minutes on such a fit.)
    import surpyval._likelihood_ratio.profile as profile

    measured = []

    def bounds(region, name, alpha_ci, bound):
        measured.append(-region._lr_reference_nll())
        return [0.0, 1.0]

    monkeypatch.setattr(profile, "profile_bounds", bounds)
    with ignoring_warnings():
        model = ModifiedGompertzGrowth.fit([15, 16, 15, 3, 3, 2], [20] * 6)
    best = model._curve_region().best
    assert 1.64 < 2 * (best - model.log_likelihood) < 3.84
    model.param_cb(alpha_ci=0.05, method="lr")
    assert measured == pytest.approx([best] * 4, abs=1e-9)
    with pytest.warns(RuntimeWarning, match="so they are too wide"):
        model.param_cb(alpha_ci=0.2, method="lr")
    assert measured[4:] == pytest.approx([model.log_likelihood] * 4, abs=1e-9)


def test_a_bound_reaches_the_peak_that_the_fit_left():
    # The fit is at a rise between two stages, and the slow rise that bounds
    # the last stage from above is another peak: a profile followed from the
    # fit alone gave 0.4550.
    failures = np.array([14, 10, 15, 13, 11, 14, 13])
    model = GompertzGrowth.fit(failures, [20] * 7)
    slow = 0.291 ** (0.9301 ** np.arange(1, 8))
    ll = np.sum((20 - failures) * np.log(slow) + failures * np.log1p(-slow))
    assert 2 * (model.log_likelihood - ll) < 3.2
    upper = model.reliability_cb(7, method="lr")[1]
    assert upper > slow[-1] > 0.475
    assert upper == pytest.approx(0.491947, rel=1e-4)
