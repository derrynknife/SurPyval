"""Coverage of the copula models' Wald bounds (#540).

Every built-in family with a parameter, fitted both ways (``how="IFM"``,
the two-stage fit with the Godambe covariance, and ``how="MLE"``, the
joint fit with the inverse joint Hessian): the 95% ``param_cb`` interval
of each copula parameter, and the 95% ``cb`` interval of the joint
survival at one point, which carries the margins' uncertainty too. Data
are drawn from the family with Weibull(10, 2) and Weibull(20, 3) margins,
n = 200, 200 replications (the verification of #291 ran the same number);
once more for the Clayton with 27% and 30% of the series right-censored.
The draws use the families' samplers, which ``multivariate/
test_sampling.py`` checks against independent references.

Slack 0.01 (``_montecarlo``): with 200 replications the band is the
nominal 95% +- 5.6 points; the coverages the studies reach are printed
(``-rP``).

With ``KaplanMeier`` margins the fit is the maximum pseudo-likelihood
estimate from the ranks. On complete data its ``param_cb`` is the Wald
interval from Genest, Ghoudi and Rivest's (1995) rank-based covariance:
its 90% and 95% intervals are studied for three families at n = 100 and
n = 400, 500 replications each (the bands: 90% +- 5.0 points, 95% +- 3.9).
On censored data (27% and 30% of the series, as above) the bound is the
case bootstrap's percentile interval (200 refits): the Clayton's
``param_cb`` and ``cb`` of the joint survival at n = 100, 200
replications. The seeds, sizes and replication counts were fixed before
any of these were run.

The BCa interval of the case bootstrap (``method="bca"``, #1890's gap
list): a Clayton (``theta = 2``) with Weibull margins fitted by IFM to
n = 60 complete rows, 200 refits a replicate (the jackknife over the
60 rows for the acceleration), the 90% and 95% two-sided intervals of
``theta`` (``param_cb``), of the joint survival at ``POINT`` (``cb``)
and of Kendall's tau (``kendall_tau_cb``), 200 replications, seed
5700. Fixed before its first run (18 Dec 2026).
"""

import warnings

import numpy as np
import pytest

from surpyval import KaplanMeier, Weibull
from surpyval import multivariate as mv
from surpyval.tests.calibration._montecarlo import (
    check_coverage,
    process_pool,
    smoke_reps,
)

#: The code this study checks: a change to it re-runs the study in
#: the release run (.github/calibration_plan.py).
MODULES = (
    "surpyval/multivariate/parametric/copula/",
    "surpyval/univariate/nonparametric/kaplan_meier.py",
    "surpyval/univariate/nonparametric/nonparametric_fitter.py",
    "surpyval/univariate/parametric/distributions/gumbel.py",
    "surpyval/univariate/parametric/distributions/weibull.py",
)

N = 200
REPS = smoke_reps(200)
MARGINS = [Weibull.from_params([10.0, 2.0]), Weibull.from_params([20.0, 3.0])]
# A point near the joint median: sf about 0.4 to 0.5
POINT = np.array([[8.0, 18.0]])

# family, true parameters, seed
FAMILIES = {
    "Clayton": ([2.0], 540),
    "Gumbel": ([2.0], 541),
    "Frank": ([5.0], 542),
    "Gaussian": ([0.6], 543),
    "Joe": ([2.0], 544),
    "AMH": ([0.6], 545),
    "StudentT": ([0.6, 5.0], 546),
}


def _study(family, truth, seed, how, censored=False):
    copula = getattr(mv, family)
    true_model = copula.from_params(truth, MARGINS)
    rng = np.random.default_rng(seed)
    k = len(truth)
    lo, hi = np.empty((REPS, k)), np.empty((REPS, k))
    sf_lo, sf_hi = np.empty(REPS), np.empty(REPS)
    for r in range(REPS):
        X = true_model.random(N, random_state=rng)
        fit_kw = {}
        if censored:
            # Independent uniform censoring: 27% and 30% of the series
            limit = rng.uniform(0, [33.0, 60.0], size=(N, 2))
            fit_kw["c"] = (X > limit).astype(int)
            X = np.minimum(X, limit)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = copula.fit(
                X, margins=[Weibull, Weibull], how=how, **fit_kw
            )
            bounds = [model.param_cb(name) for name in model.parameter_names]
            sf_lo[r], sf_hi[r] = model.cb(POINT)[0]
        lo[r], hi[r] = np.array(bounds).T
    label = f"{family} ({how}{', censored' if censored else ''})"
    check_coverage(lo, hi, np.asarray(truth), 0.95, label + " param_cb")
    sf = true_model.sf(POINT)[0]
    check_coverage(sf_lo, sf_hi, sf, 0.95, label + " cb(sf)")


@pytest.mark.parametrize("how", ["IFM", "MLE"])
@pytest.mark.parametrize("family", list(FAMILIES))
def test_copula_bound_coverage(family, how):
    truth, seed = FAMILIES[family]
    _study(family, truth, seed, how)


@pytest.mark.parametrize("how", ["IFM", "MLE"])
def test_copula_bound_coverage_censored(how):
    _study("Clayton", [2.0], 547, how, censored=True)


# -- non-parametric margins -----------------------------------------------
RANK_REPS = smoke_reps(500)
# family, true parameter, seed (the sample size is added to it)
RANK_FAMILIES = {
    "Clayton": (2.0, 5200),
    "Gumbel": (2.0, 5300),
    "Frank": (5.0, 5400),
}
LEVELS = (0.90, 0.95)


@pytest.mark.parametrize("n", [100, 400])
@pytest.mark.parametrize("family", list(RANK_FAMILIES))
def test_rank_based_bound_coverage(family, n):
    truth, seed = RANK_FAMILIES[family]
    copula = getattr(mv, family)
    true_model = copula.from_params([truth], MARGINS)
    rng = np.random.default_rng(seed + n)
    bounds = {level: np.empty((RANK_REPS, 2)) for level in LEVELS}
    for r in range(RANK_REPS):
        X = true_model.random(n, random_state=rng)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = copula.fit(X, margins=[KaplanMeier, KaplanMeier])
            for level in LEVELS:
                bounds[level][r] = model.param_cb("theta", alpha_ci=1 - level)
    for level in LEVELS:
        check_coverage(
            bounds[level][:, 0],
            bounds[level][:, 1],
            truth,
            level,
            f"{family} (KaplanMeier margins, n={n}) param_cb",
        )


def test_case_bootstrap_coverage_censored():
    # The module's REPS (200); a replicate is a case bootstrap, about 8 s
    # locally (25 on a runner's core): eight in a smoke run.
    REPS = smoke_reps(200, smoke=8)
    n, n_boot, truth = 100, 200, 2.0
    true_model = mv.Clayton.from_params([truth], MARGINS)
    rng = np.random.default_rng(5500)
    theta = {level: np.empty((REPS, 2)) for level in LEVELS}
    sf = {level: np.empty((REPS, 2)) for level in LEVELS}
    for r in range(REPS):
        X = true_model.random(n, random_state=rng)
        limit = rng.uniform(0, [33.0, 60.0], size=(n, 2))
        c = (X > limit).astype(int)
        X = np.minimum(X, limit)
        # One seed per replication: every bound of it is from one set of
        # refits
        seed = int(rng.integers(2**31))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = mv.Clayton.fit(X, c=c, margins=[KaplanMeier, KaplanMeier])
            for level in LEVELS:
                kw = {
                    "alpha_ci": 1 - level,
                    "method": "bootstrap",
                    "n_boot": n_boot,
                    "random_state": seed,
                }
                theta[level][r] = model.param_cb("theta", **kw)
                sf[level][r] = model.cb(POINT, **kw)[0]
    label = f"Clayton (KaplanMeier margins, censored, n={n}) bootstrap"
    for level in LEVELS:
        check_coverage(
            theta[level][:, 0],
            theta[level][:, 1],
            truth,
            level,
            label + " param_cb",
        )
        check_coverage(
            sf[level][:, 0],
            sf[level][:, 1],
            true_model.sf(POINT)[0],
            level,
            label + " cb(sf)",
        )


def _bca_replicate(job):
    """One replicate of the BCa study: the data, the fit and its bounds
    (each from one set of refits and one jackknife)."""
    seed, n, n_boot, truth = job
    rng = np.random.default_rng(seed)
    true_model = mv.Clayton.from_params([truth], MARGINS)
    X = true_model.random(n, random_state=rng)
    boot = int(rng.integers(2**31))
    out = []
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        model = mv.Clayton.fit(X, margins=[Weibull, Weibull])
        for level in LEVELS:
            kw = {
                "alpha_ci": 1 - level,
                "method": "bca",
                "n_boot": n_boot,
                "random_state": boot,
            }
            out.append(
                np.r_[
                    model.param_cb("theta", **kw),
                    model.cb(POINT, **kw)[0],
                    model.kendall_tau_cb(**kw),
                ]
            )
    return np.array(out)


def bca_study(reps, n=60, n_boot=200, truth=2.0, seed=5700, workers=None):
    """The BCa study's bounds, ``(reps, levels, 6)``: ``theta``'s, the
    joint survival's and Kendall's tau's ends, each replicate from its
    own seed (``seed`` and its index), so which process ran it changes
    nothing."""
    jobs = [(seed * 1000 + r, n, n_boot, truth) for r in range(reps)]
    with process_pool(workers) as pool:
        return np.array(list(pool.map(_bca_replicate, jobs)))


def test_case_bca_coverage():
    # A replicate is 200 refits and a 60-row jackknife, about 10 s
    # locally: eight in a smoke run.
    REPS = smoke_reps(200, smoke=8)
    truth = 2.0
    true_model = mv.Clayton.from_params([truth], MARGINS)
    ends = bca_study(REPS, truth=truth, workers=4)
    label = "Clayton (Weibull margins, IFM, n=60) BCa"
    targets = (
        ("param_cb", truth),
        ("cb(sf)", float(true_model.sf(POINT)[0])),
        ("kendall_tau_cb", float(true_model.kendall_tau())),
    )
    for i, level in enumerate(LEVELS):
        for j, (what, target) in enumerate(targets):
            check_coverage(
                ends[:, i, 2 * j],
                ends[:, i, 2 * j + 1],
                target,
                level,
                f"{label} {what}",
            )
