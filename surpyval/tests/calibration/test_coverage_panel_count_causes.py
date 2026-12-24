"""Coverage of the bounds that add or compare causes, from panel counts by
cause with a frailty shared by the causes.

The truth: each of ``N = 150`` units has a binary covariate ``z``
(probability 0.5) and one gamma frailty ``f`` (mean 1, variance 0.5) that
multiplies the rates of both its causes. Given them, the events of cause
``k`` are a Poisson process with mean function ``f exp(beta_k z)
Lambda_k(t)``: ``Lambda_a(t) = 0.12 t^1.5``, ``beta_a = 0.5``;
``Lambda_b(t) = 0.3 t``, ``beta_b = -0.3``. So the counts are not Poisson
and a unit's counts of the two causes are positively correlated: bounds on
the total that took the causes as independent would be too narrow, and
bounds on a difference between them too wide.

The visits are ``test_coverage_panel_count.py``'s scheduled design: due at
times 1, 2, ..., 8, each kept with probability 0.6 (at least one kept).

Checked, with 95% percentile bootstrap bounds (``n_boot = 200``) from 300
replicates:

* ``CauseSpecificPanelCountMCF.total_mcf_cb`` (``how="MLE"``) at t = 2, 4
  and 6;
* ``CauseSpecificPanelCountRegression`` (``how="pseudo"``): ``total_cif_cb``
  at ``z = 1``, t = 4 and 6, and the percentile interval of ``beta_a -
  beta_b`` from the joint refits (:meth:`bootstrap`).

The design, the seed, the replicates, ``n_boot`` and the slack (0.01, the
suite's rule) were fixed before any run.
"""

import os
import warnings

import numpy as np

from surpyval.recurrent import (
    CauseSpecificPanelCountMCF,
    CauseSpecificPanelCountRegression,
)
from surpyval.tests.calibration._montecarlo import (
    check_coverage,
    process_pool,
    smoke_reps,
)

#: The code this study checks: a change to it re-runs the study in
#: the release run (.github/calibration_plan.py).
MODULES = (
    "surpyval/recurrent/panel_count.py",
    "surpyval/recurrent/competing_risks/_panel_causes.py",
    "surpyval/recurrent/competing_risks/nonparametric/"
    "cause_specific_panel_count_mcf.py",
    "surpyval/recurrent/competing_risks/regression/"
    "cause_specific_panel_count_regression.py",
)

N = 150
REPS = smoke_reps(300)
N_BOOT = 200
SEED = 20261224
BETA = {"a": 0.5, "b": -0.3}


def _mean(k, t):
    t = np.asarray(t, dtype=float)
    return 0.12 * t**1.5 if k == "a" else 0.3 * t


def _sample(r):
    rng = np.random.default_rng([SEED, r])
    x, n, i, e, z = [], [], [], [], []
    for u in range(N):
        zu = int(rng.random() < 0.5)
        frailty = rng.gamma(2.0, 0.5)
        keep = rng.random(8) < 0.6
        if not keep.any():
            keep[rng.integers(8)] = True
        visits = np.arange(1.0, 9.0)[keep]
        for k in ("a", "b"):
            means = np.diff(np.r_[0.0, _mean(k, visits)])
            n += list(rng.poisson(frailty * np.exp(BETA[k] * zu) * means))
            x += list(visits)
            i += [u] * visits.size
            e += [k] * visits.size
            z += [zu] * visits.size
    return x, n, i, e, z


def _total(r):
    x, n, i, e, _ = _sample(r)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = CauseSpecificPanelCountMCF.fit(x, n, i=i, e=e)
        return model.total_mcf_cb([2, 4, 6], n_boot=N_BOOT, random_state=r)


def _regression(r):
    x, n, i, e, z = _sample(r)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = CauseSpecificPanelCountRegression.fit(x, z, n, i=i, e=e)
        total = model.total_cif_cb([4, 6], [1], n_boot=N_BOOT, random_state=r)
        betas, _ = model.bootstrap(N_BOOT, r)
        gap = np.nanquantile(betas[:, 0, 0] - betas[:, 1, 0], [0.025, 0.975])
    return np.vstack([total, gap])


def _run(fn):
    with process_pool(max_workers=min(os.cpu_count() or 1, 4)) as pool:
        return np.array(list(pool.map(fn, range(REPS))))


def test_total_mcf_bootstrap_coverage():
    out = _run(_total)
    t = np.array([2.0, 4.0, 6.0])
    truth = sum(_mean(k, t) * (1 + np.exp(BETA[k])) / 2 for k in BETA)
    check_coverage(
        out[:, :, 0],
        out[:, :, 1],
        truth,
        0.95,
        "CauseSpecificPanelCountMCF total bootstrap, t = 2, 4, 6",
    )


def test_regression_total_and_contrast_bootstrap_coverage():
    out = _run(_regression)
    t = np.array([4.0, 6.0])
    total = sum(_mean(k, t) * np.exp(BETA[k]) for k in BETA)
    check_coverage(
        out[:, :, 0],
        out[:, :, 1],
        np.r_[total, BETA["a"] - BETA["b"]],
        0.95,
        "CauseSpecificPanelCountRegression bootstrap: total at t = 4, 6 "
        "(z = 1), beta_a - beta_b",
    )
