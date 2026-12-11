"""The empirical-likelihood bounds of the non-parametric estimates,
``cb(..., method='lr')`` and the quantile intervals built on them (#1638).

Reference values from R, by ``scripts/reference/
reference_r_empirical_likelihood.R`` (R 4.3.3, survival 3.5.8, km.ci 0.5.6,
emplik 1.3.3), recorded below with their source.
"""

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.optimize import brentq, minimize
from scipy.stats import chi2, norm

import surpyval as sp
from surpyval.univariate.nonparametric import _empirical_likelihood as el

Q95 = chi2.ppf(0.95, 1)

# survival::aml, all 23 units.
AML_T = [9, 13, 13, 18, 23, 28, 31, 34, 45, 48, 161]
AML_T += [5, 5, 8, 8, 12, 16, 23, 27, 30, 33, 43, 45]
AML_S = [1, 1, 0, 1, 1, 0, 1, 1, 0, 1, 0]
AML_S += [1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1]

# km.ci(survfit(Surv(time, status) ~ 1, aml), method = "grunkemeier"), 95%,
# at survfit's times (km.ci 0.5.6). km.ci stops its bisection where
# |-2 log R - chi2| < 1e-7, so these carry about 1e-8 of error.
AML_TIMES = [5, 8, 9, 12, 13, 16, 18, 23, 27, 28, 30, 31, 33, 34, 43, 45, 48]
AML_LOWER = [
    0.7549466445703372219,
    0.6409969634421381901,
    0.5895725671983642613,
    0.5406749190070198052,
    0.4938782693196019924,
    0.4938782693196019924,
    0.4388551832421032639,
    0.3389330948204231642,
    0.2929047686540308670,
    0.2929047686540308670,
    0.2415857054745946253,
    0.1944798955188426770,
    0.1510933445457056656,
    0.1113869028317129029,
    0.0756418328197639017,
    0.0445310171547562902,
    0.0054360957250160031,
]
AML_UPPER = [
    0.98499137582082941,
    0.94247021914864659,
    0.91598049157312322,
    0.88703632460254134,
    0.85603186318862878,
    0.85603186318862878,
    0.82010823644140796,
    0.74178454386382264,
    0.69958999361781327,
    0.69958999361781327,
    0.65207028375673848,
    0.60194769917761703,
    0.54905147398992094,
    0.49308071289725086,
    0.43352898128155276,
    0.36951467252692644,
    0.27690706201664594,
]

# emplik::emplikH1.test (Pan and Zhou's Poisson empirical likelihood of the
# cumulative hazard), inverted at qchisq(0.95, 1) by uniroot to 1e-13, on a
# set with no ties. (t0, lower, upper) of H(t0). emplik finds its own
# multiplier by uniroot to sqrt(eps), 1.5e-8, which bounds the agreement.
NA_X = [2, 3, 5, 6, 8, 9, 11, 13, 14, 17, 19, 22]
NA_D = [1, 0, 1, 1, 0, 1, 1, 0, 1, 1, 0, 1]
NA_REF = [
    (6, 0.072845716309122885, 0.77127956940023168),
    (11, 0.21234894015019126, 1.3425931039317018),
    (17, 0.47765221968860166, 2.5469942512675314),
]


def aml():
    return sp.KaplanMeier.fit(AML_T, c=1 - np.array(AML_S))


def test_kaplan_meier_matches_km_ci_grunkemeier():
    got = aml().cb(AML_TIMES, method="lr")
    assert_allclose(got[:, 0], AML_LOWER, rtol=0, atol=5e-8)
    assert_allclose(got[:, 1], AML_UPPER, rtol=0, atol=5e-8)


def binomial_lr_interval(k, n, q):
    """The binomial likelihood ratio interval of a proportion ``k / n``."""
    p_hat = k / n

    def loglik(p):
        return (k * np.log(p) if k else 0.0) + (
            (n - k) * np.log1p(-p) if n - k else 0.0
        )

    def g(p):
        return 2 * (loglik(p_hat) - loglik(p)) - q

    lower = brentq(g, 1e-300, p_hat, xtol=1e-300) if k else 0.0
    upper = brentq(g, p_hat, 1 - 1e-16, xtol=1e-300) if k < n else 1.0
    return lower, upper


@pytest.mark.parametrize("n", [6, 25])
def test_kaplan_meier_without_censoring_is_the_binomial_interval(n):
    # Thomas and Grunkemeier: with no censoring the constrained hazards
    # give the binomial likelihood of the proportion surviving.
    x = np.arange(1.0, n + 1)
    model = sp.KaplanMeier.fit(x)
    got = model.cb(x, method="lr")
    for i in range(n - 1):
        lower, upper = binomial_lr_interval(n - (i + 1), n, Q95)
        assert_allclose(got[i], [lower, upper], rtol=1e-12, atol=1e-15)
    # The estimate is 0 at the last failure: the lower bound is 0.
    assert got[-1, 0] == 0.0


def test_nelson_aalen_matches_emplik():
    model = sp.NelsonAalen.fit(NA_X, c=1 - np.array(NA_D))
    for t0, lower, upper in NA_REF:
        got = model.cb([t0], on="Hf", method="lr")[0]
        assert_allclose(got, [lower, upper], rtol=1e-8)


def test_nelson_aalen_at_a_final_step_where_all_fail_is_not_emplik():
    # At the last time (22), one unit at risk fails. emplikH1.test holds
    # such a jump of 1 fixed out of the constraint (its ``funh`` is set to
    # 0 there) and gives [1.4777, 3.5470]; the Poisson likelihood as
    # written has the jump as a parameter like any other.
    model = sp.NelsonAalen.fit(NA_X, c=1 - np.array(NA_D))
    lower, upper = model.cb([22], on="Hf", method="lr")[0]
    r, d = model.r[model.d > 0], model.d[model.d > 0]
    for value in (lower, upper):
        lam = brentq(lambda v: np.sum(d / (r + v)) - value, -0.99, 1e6)
        stat = 2 * np.sum(d * (np.log1p(lam / r) - lam / (r + lam)))
        assert_allclose(stat, Q95, rtol=1e-9)


def test_nelson_aalen_ties_weigh_each_event():
    # Tied events: -2 log R = 2 sum d_j [log(1 + lam / r_j) - lam / (r_j +
    # lam)], each of the d_j events counted (emplik counts a tied time
    # once; its data are assumed to have no ties).
    x = [1, 2, 2, 3, 4, 5, 5, 5, 7, 9]
    c = [0, 0, 0, 1, 0, 0, 0, 1, 0, 1]
    model = sp.NelsonAalen.fit(x, c=c)
    lower, upper = model.cb([5], on="Hf", method="lr")[0]
    r, d = np.array([10.0, 9, 6, 5]), np.array([1.0, 2, 1, 2])
    for value in (lower, upper):
        lam = brentq(lambda v: np.sum(d / (r + v)) - value, -4.999, 1e6)
        stat = 2 * np.sum(d * (np.log1p(lam / r) - lam / (r + lam)))
        assert_allclose(stat, Q95, rtol=1e-9)


def test_fleming_harrington_is_nelson_aalen_on_its_tie_ladder():
    # d tied deaths with r at risk are the steps (r, 1), (r - 1, 1), ...:
    # the Nelson-Aalen bound of the same data with the ties pulled apart.
    x = np.array([1, 2, 2, 2, 3, 4, 4, 6, 7, 8.0])
    c = np.array([0, 0, 0, 0, 1, 0, 0, 0, 1, 0])
    apart = x + np.array([0, 0, 0.1, 0.2, 0, 0, 0.1, 0, 0, 0])
    fh = sp.FlemingHarrington.fit(x, c=c)
    na = sp.NelsonAalen.fit(apart, c=c)
    t = [2.5, 4.5, 8]
    assert_allclose(
        fh.cb(t, on="Hf", method="lr"),
        na.cb(t, on="Hf", method="lr"),
        rtol=1e-13,
    )
    # Without ties the two are the same estimate and the same bound.
    y = np.arange(1.0, 9)
    assert_allclose(
        sp.FlemingHarrington.fit(y).cb(y, method="lr"),
        sp.NelsonAalen.fit(y).cb(y, method="lr"),
        rtol=1e-14,
    )


@pytest.mark.filterwarnings("ignore:alpha_ci is the significance level")
@pytest.mark.parametrize(
    "fitter", [sp.KaplanMeier, sp.NelsonAalen, sp.FlemingHarrington]
)
def test_edges_and_scales(fitter):
    model = fitter.fit(AML_T, c=1 - np.array(AML_S))
    # Before the first event: [1, 1].
    assert_allclose(model.cb([1.0, 4.9], method="lr"), [[1, 1], [1, 1]])
    two = model.cb(AML_TIMES, method="lr")
    assert np.all(two[:, 0] < model.sf(AML_TIMES))
    assert np.all(model.sf(AML_TIMES) < two[:, 1])
    # A one-sided bound is the end of the two-sided interval at 2 alpha.
    wide = model.cb(AML_TIMES, method="lr", alpha_ci=0.1)
    lower = model.cb(AML_TIMES, method="lr", bound="lower")
    upper = model.cb(AML_TIMES, method="lr", bound="upper")
    assert_allclose(lower, wide[:, 0], rtol=1e-13)
    assert_allclose(upper, wide[:, 1], rtol=1e-13)
    # ff and Hf are the same interval mapped.
    assert_allclose(
        model.cb(AML_TIMES, on="ff", method="lr"), 1 - two[:, ::-1]
    )
    assert_allclose(
        model.cb(AML_TIMES, on="Hf", method="lr"), -np.log(two[:, ::-1])
    )
    # The interval narrows onto the estimate as alpha_ci goes to 1: its
    # width is about 2.5e-9 times the Wald standard error there, and
    # the statistic keeps its digits (no cancellation near the estimate).
    near = model.cb(AML_TIMES, method="lr", alpha_ci=1 - 1e-9)
    sf = model.sf(AML_TIMES)
    assert np.all((near[:, 0] < sf) & (sf < near[:, 1]))
    assert np.all(near[:, 1] - near[:, 0] < 1e-9)
    # A tiny alpha_ci is not lost in 1 - alpha_ci.
    tiny = model.cb(AML_TIMES, method="lr", alpha_ci=1e-300)
    assert np.all(np.isfinite(tiny)) and np.all(tiny[:, 0] < two[:, 0])


@pytest.mark.filterwarnings("ignore:alpha_ci is the significance level")
def test_one_sided_past_one_half_is_on_the_other_side():
    # The signed root: a lower bound at alpha above 0.5 is above the
    # estimate, at the upper end of the two-sided interval at 2 - 2 alpha.
    model = aml()
    t = [13, 27]
    lower = model.cb(t, method="lr", bound="lower", alpha_ci=0.7)
    two = model.cb(t, method="lr", alpha_ci=0.6)
    assert_allclose(lower, two[:, 1], rtol=1e-13)
    z = norm.ppf(0.7) ** 2
    assert_allclose(z, chi2.ppf(0.4, 1), rtol=1e-12)


def test_kaplan_meier_at_zero_has_lower_bound_zero():
    model = sp.KaplanMeier.fit([1, 2, 3, 4], c=[0, 1, 0, 0])
    lower, upper = model.cb([4], method="lr")[0]
    assert lower == 0.0 and 0 < upper < 1


def test_quantile_and_median_invert_the_survival_bounds():
    model = aml()
    lower, upper = model.cb(model.x, method="lr").T
    for p in (0.25, 0.5):
        expected_low = model.x[np.argmax(lower <= 1 - p)]
        in_upper = upper < 1 - p
        expected_up = (
            model.x[np.argmax(in_upper)] if in_upper.any() else np.nan
        )
        got = model.quantile_cb(p, method="lr")
        assert_allclose(got, [expected_low, expected_up])
    assert_allclose(
        model.median_cb(method="lr"), model.quantile_cb(0.5, method="lr")
    )
    assert_allclose(model.median_cb(method="lr"), [13.0, 34.0])


# ---------------------------------------------------------------------------
# Turnbull, current-status data (decision D5, maintainer, 10 Dec 2026)
# ---------------------------------------------------------------------------
def current_status_data(seed=3, n=15):
    rng = np.random.default_rng(seed)
    t = np.sort(rng.exponential(1.0, n))
    failed = rng.exponential(1.0, n) <= t
    return t, failed


def test_banerjee_wellner_table():
    # Their Table 2, method 2.
    assert el.d_quantile(0.95) == 2.26916
    assert el.d_quantile(1 - 0.05) == 2.26916
    assert el.d_quantile(1 - 2 * 0.05) == 1.60246
    with pytest.raises(ValueError, match="tabled at the levels"):
        el.d_quantile(0.975)


def test_current_status_statistic_at_the_bounds_is_the_d_quantile():
    # The constrained maximum found by a general optimiser over monotone
    # vectors, independently of the isotonic-regression solution.
    t, failed = current_status_data()
    n = t.size
    delta = failed.astype(float)
    m = 7
    lower, upper = el.current_status_bounds(
        t, delta, np.ones(n), [t[m]], 2.26916
    )

    def loglik(w):
        w = np.clip(w, 1e-15, 1 - 1e-15)
        return np.sum(delta * np.log(w) + (1 - delta) * np.log1p(-w))

    mono = [
        {"type": "ineq", "fun": lambda w, i=i: w[i + 1] - w[i]}
        for i in range(n - 1)
    ]

    def best(cons):
        start = np.linspace(0.05, 0.95, n)
        fit = minimize(
            lambda w: -loglik(w),
            start,
            method="SLSQP",
            bounds=[(1e-9, 1 - 1e-9)] * n,
            constraints=cons,
            options={"ftol": 1e-14, "maxiter": 2000},
        )
        return -fit.fun

    full = best(mono)
    for theta in (lower[0], upper[0]):
        cons = mono + [
            {"type": "ineq", "fun": lambda w, th=theta: th - w[m]},
            {"type": "ineq", "fun": lambda w, th=theta: w[m + 1] - th},
        ]
        assert_allclose(2 * (full - best(cons)), 2.26916, rtol=1e-6)


def test_turnbull_current_status_cb():
    t, failed = current_status_data()
    c = np.where(failed, -1, 1)
    model = sp.Turnbull.fit(t, c=c)
    got = model.cb(t[[3, 7, 11]], method="lr")
    for row, i in zip(got, (3, 7, 11)):
        f_low, f_up = el.current_status_bounds(
            t, failed.astype(float), np.ones(t.size), [t[i]], 2.26916
        )
        assert_allclose(row, [1 - f_up[0], 1 - f_low[0]], rtol=1e-14)
    # One-sided at 0.05: the two-sided interval at 0.1, D's 0.9 quantile.
    lower = model.cb(t[[7]], method="lr", bound="lower")
    assert_allclose(lower, model.cb(t[[7]], method="lr", alpha_ci=0.1)[:, 0])
    with pytest.raises(ValueError, match="tabled at the levels"):
        model.cb(t[[7]], method="lr", alpha_ci=0.025)
    # Past 0.5 a one-sided bound is the other end, at |1 - 2 alpha_ci|.
    with pytest.warns(UserWarning, match="significance level"):
        other = model.cb(t[[7]], method="lr", bound="lower", alpha_ci=0.625)
        two = model.cb(t[[7]], method="lr", alpha_ci=0.75)
    assert_allclose(other, two[:, 1])
    assert np.isfinite(model.quantile_cb(0.5, method="lr")[0])


def test_turnbull_general_interval_censoring_refuses_naming_bootstrap():
    model = sp.Turnbull.fit([[1, 2], [2, 4], [3, 3], [1, 5]], c=[2, 2, 0, 2])
    with pytest.raises(ValueError, match=r"inconsistent.*method='bootstrap'"):
        model.cb([2], method="lr")
    # A quantile has no bootstrap: the refusal names the Wald interval.
    with pytest.raises(ValueError, match=r"current-status.*method='wald'"):
        model.quantile_cb(0.5, method="lr")
    # So does current-status data with truncation.
    trunc = sp.Turnbull.fit([1, 2, 3, 4], c=[-1, 1, -1, 1], tl=[0, 0.5, 0, 0])
    with pytest.raises(ValueError, match="current-status"):
        trunc.cb([2], method="lr")


# ---------------------------------------------------------------------------
# Refusals
# ---------------------------------------------------------------------------
@pytest.mark.filterwarnings("ignore:The weights leave an effective")
def test_weighted_estimate_refuses_lr():
    model = sp.KaplanMeier.fit([1, 2, 3, 4, 5], w=[1, 2, 1, 1, 2])
    with pytest.raises(ValueError, match=r"weighted.*method='wald'"):
        model.cb([2], method="lr")
    with pytest.raises(ValueError, match=r"weighted.*method='wald'"):
        model.median_cb(method="lr")


def test_model_without_counts_refuses_lr():
    model = sp.NonParametric.fit_from_ecdf([1, 2, 3], [0.9, 0.5, 0.2])
    with pytest.raises(ValueError, match="numbers at risk"):
        model.cb([2], method="lr")


@pytest.mark.parametrize("name", ["mean_cb", "rmst"])
def test_mean_and_rmst_lr_is_the_kaplan_meiers_alone(name):
    # The Kaplan-Meier's empirical likelihood of the mean is built (#1649;
    # test_empirical_likelihood_mean.py); a Nelson-Aalen estimate refuses.
    args = () if name == "mean_cb" else (30.0,)
    model = sp.NelsonAalen.fit(AML_T, c=1 - np.array(AML_S))
    with pytest.raises(ValueError, match="not the Nelson-Aalen"):
        getattr(model, name)(*args, method="lr")
