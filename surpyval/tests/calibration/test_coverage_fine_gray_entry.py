"""Coverage of the Fine-Gray model's intervals with delayed entry (left
truncation, ``FineGray.fit(..., tl=)``, the weights of Geskus 2011).

The data are from the model itself, Fine and Gray's (1999) construction:
the cumulative incidence of cause 1 is ``1 - (1 - p (1 - exp(-t)))^
exp(beta'Z)`` with ``beta = (0.7, -0.5)`` and ``p = 0.5``, and cause 2
(exponential times) takes the rest. Censoring is exponential with mean 2.
Entry is at 0 for four units in ten and uniform on (0, 0.8) for the rest;
entry, censoring and the event are independent, and a unit is seen only
if it is still under observation at its entry. Each replicate is the
first ``n`` units seen (of the units drawn, about three in four are).
Some units enter at 0, so the incidence estimated is from time 0 and the
truth is the formula above.

- **Coefficients**: the 95% Wald intervals from the robust covariance
  (the sandwich with its terms for the estimated censoring and entry
  distributions, the default), ``n = 200``, 1000 replicates. The
  model-based intervals' coverage, and that of the fit that ignores the
  entry times, are printed beside it and not checked.
- **Cumulative incidence, Wald**: ``cb(method="wald")`` at three times at
  the covariates (1, 0.5), ``n = 200``, 400 replicates.
- **Cumulative incidence, bootstrap**: ``cb`` (the case bootstrap, the
  default), the same design, 99 refits per replicate, 200 replicates.

Target 0.95 and slack 0.01 for each cell (three Monte Carlo standard
errors and the slack: 0.031 at 1000 replicates, 0.043 at 400 and 0.056 at
200). The seeds (``SeedSequence([20261207, study])``), sizes, replicate
counts and the pass rule were committed before the first full run; only
the time of a few replicates at another seed was read beforehand.
"""

import warnings

import numpy as np
from scipy.stats import norm

import surpyval as sp
from surpyval.tests.calibration._covers import covers
from surpyval.tests.calibration._montecarlo import check_coverage, smoke_reps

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
        "test_fine_gray_entry_cif_wald_coverage",
        "FineGray[tl]",
        "cb:cif",
        "wald",
    ),
    covers(
        "test_fine_gray_entry_cif_bootstrap_coverage",
        "FineGray[tl]",
        "cb:cif",
        "bootstrap",
    ),
)

N = 200
BETA = np.array([0.7, -0.5])
P = 0.5
TIMES = np.array([0.25, 0.75, 1.5])
AT = np.array([1.0, 0.5])
Z_CRIT = norm.ppf(0.975)


def _rng(study):
    return np.random.default_rng(np.random.SeedSequence([20261207, study]))


def _sample(rng, n=N):
    """The first ``n`` units seen: covariates, time, cause (``None``
    censored) and entry time."""
    size = 2 * n
    Z = np.column_stack(
        [rng.normal(size=size), rng.binomial(1, 0.5, size).astype(float)]
    )
    phi = np.exp(Z @ BETA)
    u = rng.uniform(size=size)
    p1 = 1 - (1 - P) ** phi
    first = u < p1
    with np.errstate(divide="ignore", invalid="ignore"):
        t1 = -np.log(1 - (1 - (1 - u) ** (1 / phi)) / P)
        t2 = -np.log1p(-(u - p1) / (1 - p1))
    t = np.where(first, t1, t2)
    cens = rng.exponential(2.0, size)
    entry = np.where(
        rng.uniform(size=size) < 0.4, 0.0, rng.uniform(0, 0.8, size)
    )
    x = np.minimum(t, cens)
    e = np.where(first, 1, 2).astype(object)
    e[cens < t] = None
    seen = np.flatnonzero(x > entry)[:n]
    assert seen.size == n
    return x[seen], Z[seen], e[seen], entry[seen]


def _truth():
    return 1 - (1 - P * (1 - np.exp(-TIMES))) ** np.exp(AT @ BETA)


def test_fine_gray_entry_coefficient_coverage():
    rng = _rng(1)
    reps = smoke_reps(1000)
    lo, hi = np.empty((reps, 2)), np.empty((reps, 2))
    model_based = np.empty((reps, 2), dtype=bool)
    ignoring = np.empty((reps, 2), dtype=bool)
    late = censored = 0.0
    for r in range(reps):
        x, Z, e, entry = _sample(rng)
        late += np.mean(entry >= x.min()) / reps
        censored += np.mean([cause is None for cause in e]) / reps
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = sp.FineGray.fit(x, Z, e, event=1, tl=entry)
            naive = sp.FineGray.fit(x, Z, e, event=1)
        b = np.asarray(model.params)
        se = model.standard_errors()
        lo[r], hi[r] = b - Z_CRIT * se, b + Z_CRIT * se
        mse = model.standard_errors(robust=False)
        model_based[r] = np.abs(b - BETA) <= Z_CRIT * mse
        nb, nse = np.asarray(naive.params), naive.standard_errors()
        ignoring[r] = np.abs(nb - BETA) <= Z_CRIT * nse
    print(f"units entering late: {late:.0%}; censored: {censored:.0%}")
    print("FineGray entry model-based (not checked):", model_based.mean(0))
    print("FineGray ignoring the entries (not checked):", ignoring.mean(0))
    check_coverage(lo, hi, BETA, 0.95, "FineGray entry robust")


def test_fine_gray_entry_cif_wald_coverage():
    rng = _rng(2)
    reps = smoke_reps(400)
    lo, hi = np.empty((reps, 3)), np.empty((reps, 3))
    for r in range(reps):
        x, Z, e, entry = _sample(rng)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = sp.FineGray.fit(x, Z, e, event=1, tl=entry)
            bounds = model.cb(TIMES, AT, method="wald")
        lo[r], hi[r] = bounds[:, 0], bounds[:, 1]
    check_coverage(lo, hi, _truth(), 0.95, "FineGray entry cif wald")


def test_fine_gray_entry_cif_bootstrap_coverage():
    rng = _rng(3)
    reps, n_boot = smoke_reps(200), 99
    lo, hi = np.empty((reps, 3)), np.empty((reps, 3))
    for r in range(reps):
        x, Z, e, entry = _sample(rng)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = sp.FineGray.fit(x, Z, e, event=1, tl=entry)
            bounds = model.cb(TIMES, AT, n_boot=n_boot, random_state=r)
        lo[r], hi[r] = bounds[:, 0], bounds[:, 1]
    check_coverage(lo, hi, _truth(), 0.95, "FineGray entry cif bootstrap")
