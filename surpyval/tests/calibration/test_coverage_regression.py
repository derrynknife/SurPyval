"""Coverage of regression coefficient intervals.

- **Cox**: 95% Wald intervals from the observed information of the partial
  likelihood (the standard errors behind ``p_values``) and from the robust
  (Lin-Wei) covariance, n = 200, two covariates, 30% censoring; once with
  continuous times (Breslow) and once with times grouped onto a coarse grid
  (heavy ties, Efron's method).
- **Fine-Gray**: 95% Wald intervals of the coefficients from the robust
  covariance (Fine and Gray's sandwich, the default), n = 200, two
  covariates, data from the model itself with about half the rows
  censored, independently of the covariates. The model-based intervals'
  coverage is printed beside it, and not checked.
- **Fine-Gray, stratified and clustered**: the same construction in three
  strata with their own baselines and censoring (``strata=``, n = 300),
  and in 150 clusters of two dependent units sharing a covariate
  (``cluster=``, a Gaussian copula on the units' uniforms); the robust
  intervals are checked, those of the fit without the strata or the
  clusters printed beside them.
- **Parametric families**: ``param_cb`` of every parameter of ``WeibullPH``,
  ``WeibullAFT``, ``LogNormalAFT``, ``WeibullPO`` and ``WeibullAH``, each
  simulated from its own model, n = 200.

Slack 0.01, except Cox with heavy ties (0.02): grouping the times makes the
partial likelihood an approximation to the grouped-data likelihood, Efron's
being the better one, and a small attenuation towards zero is expected.
"""

import os
import warnings

import numpy as np
import pytest
from scipy.stats import norm

import surpyval as sp
from surpyval.tests._helpers import random_right_censoring
from surpyval.tests.calibration._covers import covers
from surpyval.tests.calibration._montecarlo import (
    check_bias,
    check_coverage,
    process_pool,
    smoke_reps,
)

#: The code this study checks: a change to it re-runs the study in
#: the release run (.github/calibration_plan.py).
MODULES = (
    "surpyval/_likelihood_ratio/",
    "surpyval/univariate/competing_risks/regression/",
    "surpyval/univariate/parametric/distributions/weibull.py",
    "surpyval/univariate/regression/_fit_skeleton.py",
    "surpyval/univariate/regression/_penalised_fit.py",
    "surpyval/univariate/regression/_regression_fitter.py",
    "surpyval/univariate/regression/accelerated_failure_time/",
    "surpyval/univariate/regression/additive_hazards/",
    "surpyval/univariate/regression/proportional_hazards/",
    "surpyval/univariate/regression/proportional_odds/",
    "surpyval/univariate/regression/regression_data.py",
    "surpyval/univariate/regression/tvc_fit.py",
)
#: The bounds this study covers (_covers.py).
COVERS = (
    covers("test_fine_gray_cif_wald_coverage", "FineGray", "cb:cif", "wald"),
    covers(
        "test_fine_gray_cif_bootstrap_coverage",
        "FineGray",
        "cb:cif",
        "bootstrap",
    ),
    covers(
        "test_proportional_odds_coefficient_coverage",
        "ProportionalOdds",
        "param_cb",
        "wald",
    ),
    *(
        covers(
            f"test_parametric_regression_param_cb[{name}]",
            name,
            "param_cb",
            "wald",
        )
        for name in (
            "WeibullPH",
            "WeibullAFT",
            "LogNormalAFT",
            "WeibullPO",
            "WeibullAH",
        )
    ),
    covers(
        "test_583_cb_coverage_at_an_extrapolated_use_condition",
        "WeibullAFT",
        "cb:sf",
        "wald",
        "at an extrapolated use condition",
    ),
    covers(
        "test_583_cb_coverage_at_an_extrapolated_use_condition",
        "WeibullAFT",
        "cb:sf",
        "lr",
        "at an extrapolated use condition",
    ),
    covers(
        "test_617_cb_bootstrap_coverage_at_an_extrapolated_use_condition",
        "WeibullAFT",
        "cb:sf",
        "bootstrap",
        "at an extrapolated use condition",
    ),
)

N = 200
Z_CRIT = norm.ppf(0.975)


def _covariates(rng, n=N):
    return np.column_stack([rng.binomial(1, 0.5, n), rng.normal(0, 1, n)])


@pytest.mark.parametrize("tied", [False, True], ids=["continuous", "ties"])
def test_cox_coefficient_coverage(tied):
    rng = np.random.default_rng(301 + tied)
    beta = np.array([0.7, -0.5])
    reps = smoke_reps(1000)
    lo, hi = np.empty((reps, 2)), np.empty((reps, 2))
    rlo, rhi = np.empty((reps, 2)), np.empty((reps, 2))
    ties = 0.0
    for r in range(reps):
        Z = _covariates(rng)
        # Weibull(10, 1.5) baseline, proportional hazards exp(beta'Z).
        t = 10.0 * (rng.exponential(size=N) / np.exp(Z @ beta)) ** (1 / 1.5)
        x, c = random_right_censoring(t, rng, 25.0)
        if tied:
            x = np.ceil(x)  # unit grid: about 20 distinct times
        ties += (1 - np.unique(x).size / N) / reps
        method = "efron" if tied else "breslow"
        model = sp.CoxPH.fit(x=x, Z=Z, c=c, tie_method=method)
        b = np.asarray(model.params)
        se = np.sqrt(np.diag(np.linalg.inv(model.jac(b)[1])))
        rse = np.sqrt(np.diag(model.robust_covariance()))
        lo[r], hi[r] = b - Z_CRIT * se, b + Z_CRIT * se
        rlo[r], rhi[r] = b - Z_CRIT * rse, b + Z_CRIT * rse
    print(f"tied rows: {ties:.0%}")
    slack = 0.02 if tied else 0.01
    label = "CoxPH ({})".format("efron, ties" if tied else "breslow")
    check_coverage(lo, hi, beta, 0.95, label + " model-based", slack=slack)
    check_coverage(rlo, rhi, beta, 0.95, label + " robust", slack=slack)


def test_fine_gray_coefficient_coverage():
    rng = np.random.default_rng(331)
    beta = np.array([0.7, -0.5])
    reps, p = smoke_reps(1000), 0.5
    lo, hi = np.empty((reps, 2)), np.empty((reps, 2))
    mlo, mhi = np.empty((reps, 2)), np.empty((reps, 2))
    censored = 0.0
    for r in range(reps):
        Z = _covariates(rng)
        # Fine and Gray's (1999) construction: the cumulative incidence of
        # cause 1 is 1 - (1 - p (1 - exp(-t)))^exp(beta'Z); cause 2, with
        # exponential times, takes the rest.
        phi = np.exp(Z @ beta)
        p1 = 1 - (1 - p) ** phi
        first = rng.uniform(size=N) < p1
        v = rng.uniform(size=N)
        t1 = -np.log(1 - (1 - (1 - v * p1) ** (1 / phi)) / p)
        t = np.where(first, t1, rng.exponential(1.0, N))
        cens = rng.exponential(1.0, N)
        e = np.where(first, 1, 2).astype(object)
        e[cens < t] = None
        censored += np.mean(cens < t) / reps
        model = sp.FineGray.fit(np.minimum(t, cens), Z, e, event=1)
        b = np.asarray(model.params)
        se = model.standard_errors()
        mse = model.standard_errors(robust=False)
        lo[r], hi[r] = b - Z_CRIT * se, b + Z_CRIT * se
        mlo[r], mhi[r] = b - Z_CRIT * mse, b + Z_CRIT * mse
    print(f"censored rows: {censored:.0%}")
    covered = ((mlo <= beta) & (beta <= mhi)).mean(axis=0)
    print("FineGray model-based (not checked):", covered)
    check_coverage(lo, hi, beta, 0.95, "FineGray robust")


def _fine_gray_times(rng, Z, beta, p, u=None):
    """Times and causes from Fine and Gray's (1999) construction, as
    above: the cumulative incidence of cause 1 is ``1 - (1 - p (1 -
    exp(-t)))^exp(beta'Z)``, cause 2 (exponential times) takes the rest.
    ``u`` (one uniform per row) decides the cause and the time, so that
    dependent uniforms give dependent units with these margins."""
    phi = np.exp(Z @ beta)
    p1 = 1 - (1 - p) ** phi
    if u is None:
        u = rng.uniform(size=phi.size)
    first = u < p1
    with np.errstate(divide="ignore", invalid="ignore"):
        t1 = -np.log(1 - (1 - (1 - u) ** (1 / phi)) / p)
        v = (u - p1) / (1 - p1)
        t2 = -np.log1p(-v)
    return np.where(first, t1, t2), np.where(first, 1, 2)


def test_stratified_fine_gray_coefficient_coverage():
    # Three strata with their own baselines (p = 0.3, 0.5, 0.7) and their
    # own censoring (exponential, means 0.5, 1 and 2), 100 rows each: the
    # robust intervals of strata=... (the censoring within each stratum,
    # crrs's ctype = 1). The fit without strata, whose one baseline and
    # one censoring distribution are wrong here, is printed, not checked.
    rng = np.random.default_rng(341)
    beta = np.array([0.7, -0.5])
    reps, per = smoke_reps(1000), 100
    strata = np.repeat([0, 1, 2], per)
    p = np.array([0.3, 0.5, 0.7])[strata]
    mean_cens = np.array([0.5, 1.0, 2.0])[strata]
    lo, hi = np.empty((reps, 2)), np.empty((reps, 2))
    plain = np.empty((reps, 2))
    for r in range(reps):
        Z = _covariates(rng, strata.size)
        t, cause = _fine_gray_times(rng, Z, beta, p)
        cens = rng.exponential(mean_cens)
        e = cause.astype(object)
        e[cens < t] = None
        x = np.minimum(t, cens)
        model = sp.FineGray.fit(x, Z, e, event=1, strata=strata)
        b, se = np.asarray(model.params), model.standard_errors()
        lo[r], hi[r] = b - Z_CRIT * se, b + Z_CRIT * se
        plain[r] = sp.FineGray.fit(x, Z, e, event=1).params
    print("FineGray without strata, mean estimate (not checked):", end=" ")
    print(plain.mean(axis=0), "for", beta)
    check_coverage(lo, hi, beta, 0.95, "FineGray stratified robust")


def test_clustered_fine_gray_coefficient_coverage():
    # 150 clusters of two units sharing the first covariate (a cluster
    # property) whose uniforms are joined by a Gaussian copula (correlation
    # 0.8), so each unit follows the Fine-Gray model and the two are
    # dependent: the cluster-robust intervals of cluster=... (crrc). The
    # coverage of the intervals that ignore the clusters is printed, not
    # checked.
    rng = np.random.default_rng(342)
    beta = np.array([0.7, -0.5])
    reps, k = smoke_reps(1000), 150
    cluster = np.repeat(np.arange(k), 2)
    lo, hi = np.empty((reps, 2)), np.empty((reps, 2))
    nlo, nhi = np.empty((reps, 2)), np.empty((reps, 2))
    for r in range(reps):
        Z = np.column_stack(
            [
                np.repeat(rng.binomial(1, 0.5, k), 2),
                rng.normal(0, 1, 2 * k),
            ]
        )
        shared = rng.normal(size=k)
        own = rng.normal(size=2 * k)
        u = norm.cdf(np.sqrt(0.8) * np.repeat(shared, 2) + np.sqrt(0.2) * own)
        t, cause = _fine_gray_times(rng, Z, beta, 0.5, u)
        cens = rng.exponential(1.0, 2 * k)
        e = cause.astype(object)
        e[cens < t] = None
        x = np.minimum(t, cens)
        model = sp.FineGray.fit(x, Z, e, event=1, cluster=cluster)
        b, se = np.asarray(model.params), model.standard_errors()
        lo[r], hi[r] = b - Z_CRIT * se, b + Z_CRIT * se
        nse = sp.FineGray.fit(x, Z, e, event=1).standard_errors()
        nlo[r], nhi[r] = b - Z_CRIT * nse, b + Z_CRIT * nse
    covered = ((nlo <= beta) & (beta <= nhi)).mean(axis=0)
    print("FineGray ignoring the clusters (not checked):", covered)
    check_coverage(lo, hi, beta, 0.95, "FineGray cluster-robust")


def test_proportional_odds_coefficient_coverage():
    # The semi-parametric proportional odds NPMLE (#341): log-logistic
    # baseline odds (t / 10)^2, survival odds multiplied by exp(beta'Z),
    # about 50% censored. The intervals are param_cb's, from the profile
    # likelihood's information; the standard errors must match the spread.
    rng = np.random.default_rng(341)
    beta = np.array([1.0, -0.5])
    reps = smoke_reps(1000)
    lo, hi = np.empty((reps, 2)), np.empty((reps, 2))
    est, se = np.empty((reps, 2)), np.empty((reps, 2))
    for r in range(reps):
        Z = _covariates(rng)
        u = rng.uniform(size=N)
        t = 10.0 * (u / (1 - u) * np.exp(Z @ beta)) ** 0.5
        x, c = random_right_censoring(t, rng, 30.0)
        model = sp.ProportionalOdds.fit(x, Z, c=c)
        est[r], se[r] = model.beta, model.standard_errors()
        bounds = [model.param_cb(name) for name in model.parameter_names]
        lo[r], hi[r] = np.array(bounds).T
    check_coverage(lo, hi, beta, 0.95, "ProportionalOdds param_cb")
    check_bias(est, beta, "ProportionalOdds", standard_errors=se)


def _ph(rng, Z, phi):
    # Weibull(10, 1.5) baseline hazard times phi.
    return 10.0 * (rng.exponential(size=Z.shape[0]) / phi) ** (1 / 1.5)


def _aft_weibull(rng, Z, phi):
    # H(x | Z) = H0(phi x): T = T0 / phi.
    return 10.0 * rng.weibull(1.5, Z.shape[0]) / phi


def _aft_lognormal(rng, Z, phi):
    return np.exp(rng.normal(2.0, 0.5, Z.shape[0])) / phi


def _po(rng, Z, phi):
    # S / F = phi S0 / F0: S0 = S / (phi (1 - S) + S), then T = S0^{-1}.
    u = rng.uniform(size=Z.shape[0])
    s0 = u / (phi * (1 - u) + u)
    return sp.Weibull.from_params([10.0, 1.5]).qf(1 - s0)


def _ah(rng, Z, beta):
    # h = h0(x) + beta'Z: solve H0(t) + (beta'Z) t = E by bisection.
    e = rng.exponential(size=Z.shape[0])
    add = Z @ beta
    lo, hi = np.zeros_like(e), np.full_like(e, 100.0)
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        f = (mid / 10.0) ** 1.5 + add * mid - e
        lo, hi = np.where(f < 0, mid, lo), np.where(f < 0, hi, mid)
    return 0.5 * (lo + hi)


# fitter, simulator, baseline params, coefficients, whether the simulator
# takes phi = exp(beta'Z) (else beta itself), censoring limit, seed
FAMILIES = {
    "WeibullPH": (sp.WeibullPH, _ph, [10.0, 1.5], [0.7, -0.5], 1, 25, 311),
    "WeibullAFT": (
        sp.WeibullAFT,
        _aft_weibull,
        [10.0, 1.5],
        [0.7, -0.5],
        1,
        25,
        312,
    ),
    "LogNormalAFT": (
        sp.LogNormalAFT,
        _aft_lognormal,
        [2.0, 0.5],
        [0.7, -0.5],
        1,
        25,
        313,
    ),
    "WeibullPO": (sp.WeibullPO, _po, [10.0, 1.5], [0.7, -0.5], 1, 30, 314),
    # Additive: both covariates non-negative so the hazard stays positive.
    "WeibullAH": (sp.WeibullAH, _ah, [10.0, 1.5], [0.05, 0.03], 0, 25, 315),
}


@pytest.mark.parametrize("name", sorted(FAMILIES))
def test_parametric_regression_param_cb(name):
    fitter, simulate, base, coef, uses_phi, c_max, seed = FAMILIES[name]
    rng = np.random.default_rng(seed)
    coef = np.asarray(coef)
    truth = np.concatenate([base, coef])
    reps = smoke_reps(500)
    k = truth.size
    lo, hi = np.empty((reps, k)), np.empty((reps, k))
    for r in range(reps):
        Z = _covariates(rng)
        if not uses_phi:
            Z = np.column_stack([Z[:, 0], np.abs(Z[:, 1])])
        t = simulate(rng, Z, np.exp(Z @ coef) if uses_phi else coef)
        x, c = random_right_censoring(t, rng, c_max)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = fitter.fit(x=x, Z=Z, c=c)
            names = model.parameter_names
            for j, p in enumerate(names):
                lo[r, j], hi[r, j] = model.param_cb(p)
    check_coverage(lo, hi, truth, 0.95, name + " param_cb")


def _alt_sample(rng):
    # #583's accelerated life test: Arrhenius in temperature (0.7 eV), a
    # power law in voltage (n = -3), a Weibull shape of 2.2; 85/105/125 C
    # by 450/500 V, twelve units a cell, stopped at 3000 h.
    T, V = np.meshgrid(
        np.array([85.0, 105.0, 125.0]) + 273.15, [450.0, 500.0], indexing="ij"
    )
    Z = np.repeat(np.column_stack([T.ravel(), V.ravel()]), 12, axis=0)
    life = _ALT_C * np.exp(_ALT_A / Z[:, 0]) * Z[:, 1] ** -3.0
    t = life * rng.weibull(2.2, len(Z))
    return np.minimum(t, 3000.0), (t > 3000.0).astype(int), Z


_ALT_A = 0.7 / 8.617e-5
_ALT_C = 118.0


def _alt_terms(Z):
    # AcceleratedLife(Weibull, PowerExponential) is WeibullAFT on these:
    # the same model (#583 found the same estimate and Wald bounds, and
    # the likelihood-ratio bounds agree, test_likelihood_ratio_bounds.py),
    # twenty times as fast to fit.
    Z = np.atleast_2d(Z)
    return np.column_stack([1.0 / Z[:, 0], np.log(Z[:, 1])])


def test_583_cb_coverage_at_an_extrapolated_use_condition():
    # The 90% bounds on the five-year reliability at the use condition,
    # 45 C / 400 V, 40 C below the coolest cell: the Wald bound (the
    # default) and the likelihood-ratio bound (method="lr"). 46 of the 72
    # units fail on average; the reliability at use is 0.973. Both are
    # near nominal here (0.897 and 0.893 when this was written): #583's
    # 0.86 was 300 repetitions of a design with fewer failures, where
    # both fall short (0.877 and 0.866 with 11 failures, 900 repetitions).
    rng = np.random.default_rng(583)
    x_use, z_use = 5 * 8760.0, np.array([[318.15, 400.0]])
    life = _ALT_C * np.exp(_ALT_A / z_use[0, 0]) * z_use[0, 1] ** -3.0
    truth = np.exp(-((x_use / life) ** 2.2))
    reps = smoke_reps(1000)
    wald, lr = np.empty((reps, 2)), np.empty((reps, 2))
    for r in range(reps):
        x, c, Z = _alt_sample(rng)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = sp.WeibullAFT.fit(x, Z=_alt_terms(Z), c=c)
            zq = _alt_terms(z_use)
            wald[r] = model.cb(x_use, zq, alpha_ci=0.1)
            lr[r] = model.cb(x_use, zq, alpha_ci=0.1, method="lr")
    check_coverage(wald[:, 0], wald[:, 1], truth, 0.90, "#583 use, Wald")
    check_coverage(lr[:, 0], lr[:, 1], truth, 0.90, "#583 use, LR")


def _617_bootstrap_bounds(job):
    # One repetition of the #617 study: refit the drawn data set, then the
    # bootstrap bound at the use condition, with the repetition's seed.
    r, (x, c, Z), x_use, z_use = job
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sp.WeibullAFT.fit(x, Z=_alt_terms(Z), c=c)
        return model.cb(
            x_use,
            _alt_terms(z_use),
            alpha_ci=0.1,
            method="bootstrap",
            n_boot=200,
            random_state=r,
        )


def test_617_cb_bootstrap_coverage_at_an_extrapolated_use_condition():
    # The bootstrap bound of the same quantity on the same test (46
    # failures on average): the percentile interval of the case bootstrap
    # since 10 December 2026 (#1630). Before, it was the BCa interval of
    # the parametric bootstrap, for which a study of 1000 repetitions with
    # 1000 refits each (#617) found 0.903 against 0.880 (Wald), 0.875
    # (likelihood ratio) and 0.866 (the percentile interval of the same
    # parametric refits). Its first run with the case bootstrap (10
    # December 2026, at 2fe25ee): 0.890 (the docs quote it).
    # Each repetition here refits 200 resamples: a smaller check of the
    # same, about 40 minutes on one core (54 on a CI runner). The data
    # sets are drawn in order from the one stream, and each bootstrap has
    # its own seed, so the repetitions run in parallel, on every core, with
    # the same numbers as one after another.
    rng = np.random.default_rng(617)
    x_use, z_use = 5 * 8760.0, np.array([[318.15, 400.0]])
    life = _ALT_C * np.exp(_ALT_A / z_use[0, 0]) * z_use[0, 1] ** -3.0
    truth = np.exp(-((x_use / life) ** 2.2))
    reps = smoke_reps(200)
    jobs = [(r, _alt_sample(rng), x_use, z_use) for r in range(reps)]
    with process_pool(max_workers=os.cpu_count()) as pool:
        boot = np.array(list(pool.map(_617_bootstrap_bounds, jobs)))
    check_coverage(boot[:, 0], boot[:, 1], truth, 0.90, "#617 use, bootstrap")


def test_fine_gray_cif_bootstrap_coverage():
    # The case-bootstrap percentile bounds of FineGrayModel.cb on the
    # cumulative incidence at three times, at the covariates (1, 0.5):
    # n = 150 from Fine and Gray's construction, about half censored, 99
    # refits per replicate, 200 replicates (fixed before the first run).
    rng = np.random.default_rng(341)
    beta = np.array([0.7, -0.5])
    reps, p, n, n_boot = smoke_reps(200), 0.5, 150, 99
    times = np.array([0.25, 0.75, 1.5])
    z = np.array([1.0, 0.5])
    truth = 1 - (1 - p * (1 - np.exp(-times))) ** np.exp(z @ beta)
    lo, hi = np.empty((reps, 3)), np.empty((reps, 3))
    for r in range(reps):
        Z = _covariates(rng, n)
        t, cause = _fine_gray_times(rng, Z, beta, p)
        cens = rng.exponential(1.0, n)
        e = cause.astype(object)
        e[cens < t] = None
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = sp.FineGray.fit(np.minimum(t, cens), Z, e, event=1)
            bounds = model.cb(times, z, n_boot=n_boot, random_state=r)
        lo[r], hi[r] = bounds[:, 0], bounds[:, 1]
    check_coverage(lo, hi, truth, 0.95, "FineGray cif bootstrap")


def test_fine_gray_cif_wald_coverage():
    # The delta-method bounds of FineGray.cb(method="wald") on the
    # cumulative incidence at three times, at the covariates (1, 0.5): the
    # bootstrap study's design (n = 150, about half censored), 400
    # replicates, seed 342 (fixed before the first run).
    rng = np.random.default_rng(342)
    beta = np.array([0.7, -0.5])
    reps, p, n = smoke_reps(400), 0.5, 150
    times = np.array([0.25, 0.75, 1.5])
    z = np.array([1.0, 0.5])
    truth = 1 - (1 - p * (1 - np.exp(-times))) ** np.exp(z @ beta)
    lo, hi = np.empty((reps, 3)), np.empty((reps, 3))
    for r in range(reps):
        Z = _covariates(rng, n)
        t, cause = _fine_gray_times(rng, Z, beta, p)
        cens = rng.exponential(1.0, n)
        e = cause.astype(object)
        e[cens < t] = None
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = sp.FineGray.fit(np.minimum(t, cens), Z, e, event=1)
            bounds = model.cb(times, z, method="wald")
        lo[r], hi[r] = bounds[:, 0], bounds[:, 1]
    check_coverage(lo, hi, truth, 0.95, "FineGray cif wald")
