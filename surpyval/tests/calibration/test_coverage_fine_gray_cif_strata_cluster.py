"""Coverage of the Fine-Gray model's Wald bound on the cumulative
incidence, ``cb(method="wald")``, on stratified and clustered fits (the
variances of Zhou, Latouche, Rocha and Fine 2011 and of Zhou, Fine,
Latouche and Labopin 2012; #1641).

The data are the designs of ``test_coverage_regression.py``'s stratified
and clustered coefficient studies, Fine and Gray's (1999) construction:
the cumulative incidence of cause 1 is ``1 - (1 - p (1 - exp(-t)))^
exp(beta'Z)`` with ``beta = (0.7, -0.5)``, the covariates a fair coin and
a standard normal, and cause 2 (exponential times) takes the rest.

- **Strata, censoring within**: three strata of 100 rows with their own
  baselines (``p = 0.3, 0.5, 0.7``) and their own censoring (exponential,
  means 0.5, 1 and 2), ``strata=``; each stratum's incidence.
- **Strata, common censoring**: the same strata and baselines with one
  censoring distribution (exponential, mean 1),
  ``strata_censoring="common"``; each stratum's incidence.
- **Clusters**: 150 clusters of two units sharing the coin, their
  uniforms joined by a Gaussian copula (correlation 0.8), ``p = 0.5``,
  censoring exponential with mean 1, ``cluster=``.

Each at the times 0.25, 0.75 and 1.5 and the covariates (1, 0.5), 400
replicates. Target 0.95 and slack 0.01 for each cell (three Monte Carlo
standard errors and the slack: 0.043 at 400 replicates). The seeds
(``SeedSequence([20261210, study])``), sizes, replicate counts and the
pass rule were committed before the first full run. Its first run
(10 Dec 2026) failed one cell, kept as an expected failure with its
numbers (``_FOUND``).
"""

import warnings

import numpy as np
import pytest
from scipy.stats import norm

import surpyval as sp
from surpyval.tests.calibration._covers import covers
from surpyval.tests.calibration._montecarlo import (
    Z_TOL,
    check_coverage,
    rate_se,
    smoke_reps,
    smoke_run,
)

#: The code this study checks: a change to it re-runs the study in
#: the release run (.github/calibration_plan.py).
MODULES = (
    "surpyval/univariate/competing_risks/regression/",
    "surpyval/univariate/regression/_fit_skeleton.py",
    "surpyval/univariate/regression/proportional_hazards/",
)
#: The bounds this study covers (_covers.py).
COVERS = (
    covers(
        "test_stratified_fine_gray_cif_wald_coverage",
        "FineGray[strata]",
        "cb:cif",
        "wald",
    ),
    covers(
        "test_stratified_common_censoring_fine_gray_cif_wald_coverage",
        "FineGray[strata]",
        "cb:cif",
        "wald",
        "strata_censoring='common'",
    ),
    covers(
        "test_clustered_fine_gray_cif_wald_coverage",
        "FineGray[cluster]",
        "cb:cif",
        "wald",
    ),
)

BETA = np.array([0.7, -0.5])
TIMES = np.array([0.25, 0.75, 1.5])
AT = np.array([1.0, 0.5])
REPS = smoke_reps(400)
P_STRATA = np.array([0.3, 0.5, 0.7])
PER = 100


def _rng(study):
    return np.random.default_rng(np.random.SeedSequence([20261210, study]))


def _times(rng, Z, p, u=None):
    """Times and causes by Fine and Gray's construction; ``u`` (one
    uniform per row) decides both, so dependent uniforms give dependent
    units with these margins."""
    phi = np.exp(Z @ BETA)
    p1 = 1 - (1 - p) ** phi
    if u is None:
        u = rng.uniform(size=phi.size)
    first = u < p1
    with np.errstate(divide="ignore", invalid="ignore"):
        t1 = -np.log(1 - (1 - (1 - u) ** (1 / phi)) / p)
        t2 = -np.log1p(-(u - p1) / (1 - p1))
    return np.where(first, t1, t2), np.where(first, 1, 2)


def _truth(p):
    return 1 - (1 - p * (1 - np.exp(-TIMES))) ** np.exp(AT @ BETA)


def _censored(t, cause, cens):
    e = cause.astype(object)
    e[cens < t] = None
    return np.minimum(t, cens), e


def _stratified(study, censoring):
    rng = _rng(study)
    strata = np.repeat([0, 1, 2], PER)
    p = P_STRATA[strata]
    mean_cens = (
        np.array([0.5, 1.0, 2.0])[strata]
        if censoring == "within"
        else np.ones(strata.size)
    )
    lo, hi = np.empty((REPS, 3, 3)), np.empty((REPS, 3, 3))
    for r in range(REPS):
        Z = np.column_stack(
            [rng.binomial(1, 0.5, strata.size), rng.normal(size=strata.size)]
        )
        t, cause = _times(rng, Z, p)
        x, e = _censored(t, cause, rng.exponential(mean_cens))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = sp.FineGray.fit(
                x, Z, e, event=1, strata=strata, strata_censoring=censoring
            )
            for s in range(3):
                bounds = model.cb(TIMES, AT, method="wald", stratum=s)
                lo[r, s], hi[r, s] = bounds[:, 0], bounds[:, 1]
    excused = []
    for s in range(3):
        truth = _truth(P_STRATA[s])
        label = f"FineGray strata ({censoring}) cif wald, stratum {s}"
        if smoke_run():
            cells = list(range(3))
        else:
            cells = [k for k in range(3) if (censoring, s, k) not in _FOUND]
        check_coverage(
            lo[:, s, cells], hi[:, s, cells], truth[cells], 0.95, label
        )
        for k in sorted(set(range(3)) - set(cells)):
            hit = (lo[:, s, k] <= truth[k]) & (truth[k] <= hi[:, s, k])
            excused.append(_excused((censoring, s, k), float(hit.mean())))
    if excused:
        # the cell still fails its rule: the test reports as an expected
        # failure, not as a pass
        pytest.xfail("; ".join(excused))


# The cells (censoring, stratum, time index) whose coverage fails its
# rule, kept as expected failures with their numbers (DECISIONS.md, 10
# Dec 2026): the design, seeds and rule are unchanged, every other cell
# is checked, and the record fails if the cell passes, or falls further
# from 0.95 than recorded, or onto the other side.
_FOUND = {
    ("within", 0, 2): (
        "the stratum with censoring mean 0.5 at t = 1.5 covers 0.870 "
        "(348 of 400; rule 0.95 +- 0.043): about 1.1 of its 100 rows are "
        "still observed past 1.5, where log Lambda has a bias of -0.14 "
        "and the mean standard error 0.341 against a Monte Carlo sd of "
        "0.417. The textbook variance's small-sample property, kept as "
        "it is (the maintainer's bounds principle)"
    ),
}

#: The coverage each recorded cell had when it was recorded.
_RECORDED_COVER = {("within", 0, 2): 348 / 400}


def _excused(cell, cover):
    """Check a recorded cell against its record; its reason."""
    was = _RECORDED_COVER[cell]
    tol = Z_TOL * rate_se(0.95, REPS) + 0.01
    assert abs(cover - 0.95) > tol, (
        f"{cell}: coverage {cover:.3f} now passes its rule; the record "
        "in _FOUND is out of date"
    )
    assert np.sign(cover - 0.95) == np.sign(was - 0.95), (
        f"{cell}: coverage {cover:.3f} is on the other side of 0.95 from "
        f"the {was:.3f} recorded"
    )
    assert abs(cover - 0.95) <= abs(was - 0.95) + 1e-12, (
        f"{cell}: coverage {cover:.3f} is further from 0.95 than the "
        f"{was:.3f} recorded"
    )
    return f"{cell}: coverage {cover:.3f}. {_FOUND[cell]}"


def test_stratified_fine_gray_cif_wald_coverage():
    _stratified(1, "within")


def test_stratified_common_censoring_fine_gray_cif_wald_coverage():
    _stratified(2, "common")


def test_clustered_fine_gray_cif_wald_coverage():
    rng = _rng(3)
    k = 150
    cluster = np.repeat(np.arange(k), 2)
    lo, hi = np.empty((REPS, 3)), np.empty((REPS, 3))
    for r in range(REPS):
        Z = np.column_stack(
            [np.repeat(rng.binomial(1, 0.5, k), 2), rng.normal(size=2 * k)]
        )
        shared = rng.normal(size=k)
        own = rng.normal(size=2 * k)
        u = norm.cdf(np.sqrt(0.8) * np.repeat(shared, 2) + np.sqrt(0.2) * own)
        t, cause = _times(rng, Z, 0.5, u)
        x, e = _censored(t, cause, rng.exponential(1.0, 2 * k))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = sp.FineGray.fit(x, Z, e, event=1, cluster=cluster)
            bounds = model.cb(TIMES, AT, method="wald")
        lo[r], hi[r] = bounds[:, 0], bounds[:, 1]
    check_coverage(lo, hi, _truth(0.5), 0.95, "FineGray cluster cif wald")
