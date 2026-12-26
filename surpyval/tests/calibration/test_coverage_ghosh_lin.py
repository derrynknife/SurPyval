"""Coverage of ``GhoshLin``'s bounds, and the size of ``mcf_diff``'s
chi-squared test of two mean functions with a terminal event.

The truth is ``tests/recurrent/_ghosh_lin_sims.py``: a gamma frailty
(variance 0.5) acts on the recurrent events and on the terminal event, the
terminal event's hazard depends on the covariates (``gamma = (0.7, 0.3)``),
and the rate of events while a unit lives is chosen so that the mean is
``0.5 t exp(beta'Z)`` exactly, ``beta = (0.5, -0.4)``. Neither the hazard
of the events nor their independence of each other or of the terminal event
is assumed by the fit. ``n = 200`` units, a binary and a uniform covariate,
observation ending at a uniform time on (1, 6).

* ``test_wald_coverage``: the 95% Wald intervals of both coefficients and
  of the mean at t = 1, 3, 5 for ``Z = (0, 0)`` and ``(1, 0.5)``, from
  1000 replicates.
* ``test_bootstrap_coverage``: the 95% percentile intervals (200 refits)
  of the same coefficients and of the mean at t = 3, from 300 replicates.
* ``test_size_of_the_comparison_of_two_means``: two groups of 100 units
  with the same mean, ``0.5 t``, but terminal events at a hazard of 0.05 in
  one and 0.4 in the other, so that the rates of events while units live
  differ. ``mcf_diff(method="chi2")`` rejects at the 5% level; its
  difference's 95% band at t = 1, 3, 5 covers 0. 1000 replicates. (The
  method was the default, and is named since the permutation test is.)

  With few units that test is not at its level, and ``mcf_diff``'s
  docstring says by how much; the permutation test, the default, has a
  study of its own (``test_coverage_terminal_mcf_diff.py``). The numbers
  with 3 units are not checked here. They are from 2000 data sets of 3, 5,
  10, 20 and 30 units a group, drawn as above from
  ``default_rng([20261225, design, n, replicate])``, with the terminal
  hazards 0.05 and 0.4 (design 0) and 0.2 in both groups (design 1): 18%
  to 23% rejected with 3, 12% to 16% with 5, 7% to 11% with 10, 6.5% to 8%
  with 20 and 6% to 7% with 30.

The sizes, replicates and seeds were fixed before any run.
"""

import os
import warnings

import numpy as np

from surpyval.recurrent import GhoshLin, TerminalMCF, mcf_diff
from surpyval.tests.calibration._covers import covers
from surpyval.tests.calibration._montecarlo import (
    check_coverage,
    check_rate,
    process_pool,
    smoke_reps,
)
from surpyval.tests.recurrent import _ghosh_lin_sims as sims

#: The code this study checks: a change to it re-runs the study in
#: the release run (.github/calibration_plan.py).
MODULES = (
    "surpyval/recurrent/regression/_cox_runoff.py",
    "surpyval/recurrent/regression/ghosh_lin.py",
    "surpyval/recurrent/nonparametric/mcf_diff.py",
    "surpyval/recurrent/nonparametric/terminal_mcf.py",
    "surpyval/univariate/competing_risks/regression/repeated_events.py",
    "surpyval/univariate/competing_risks/regression/fine_gray.py",
)
#: The bounds this study covers (_covers.py).
COVERS = tuple(
    covers(test, "GhoshLin", ("param_cb", "mcf_cb:mcf"), method)
    for test, method in (
        ("test_wald_coverage", "wald"),
        ("test_bootstrap_coverage", "bootstrap"),
    )
)

N = 200
SEED = 20261224
TIMES = np.array([1.0, 3.0, 5.0])
ROWS = np.array([[0.0, 0.0], [1.0, 0.5]])


def _mean(t, z):
    return sims.R0 * np.asarray(t) * np.exp(np.asarray(z) @ sims.BETA)


def _fit(r):
    rng = np.random.default_rng([SEED, r])
    return GhoshLin.fit(**sims.draw(rng, sims.covariates(rng, N)))


def test_wald_coverage():
    out = []
    for r in range(smoke_reps(1000)):
        model = _fit(r)
        out.append(
            [model.param_cb(name) for name in model.parameter_names]
            + [cb for z in ROWS for cb in model.mcf_cb(TIMES, z)]
        )
    out = np.array(out)
    truth = np.r_[sims.BETA, [m for z in ROWS for m in _mean(TIMES, z)]]
    check_coverage(
        out[..., 0],
        out[..., 1],
        truth,
        0.95,
        "GhoshLin Wald: beta_1, beta_2, the mean at t = 1, 3, 5 for each Z",
    )


def _bootstrap(r):
    model = _fit(r)
    options = {"method": "bootstrap", "n_boot": 200, "random_state": r}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return [
            model.param_cb(name, **options) for name in model.parameter_names
        ] + [model.mcf_cb(3.0, z, **options) for z in ROWS]


def test_bootstrap_coverage():
    with process_pool(max_workers=min(os.cpu_count() or 1, 4)) as pool:
        out = list(pool.map(_bootstrap, range(smoke_reps(300))))
    out = np.array(out)
    truth = np.r_[sims.BETA, [_mean(3.0, z) for z in ROWS]]
    check_coverage(
        out[..., 0],
        out[..., 1],
        truth,
        0.95,
        "GhoshLin bootstrap: beta_1, beta_2, the mean at t = 3 for each Z",
    )


def test_size_of_the_comparison_of_two_means():
    reps = smoke_reps(1000)
    rejected, bands = 0, []
    for r in range(reps):
        rng = np.random.default_rng([SEED, r, 1])
        groups = []
        for hazard in (0.05, 0.4):
            d = sims.draw(
                rng,
                np.zeros((N // 2, 1)),
                beta=[0.0],
                h=np.full(N // 2, hazard),
            )
            del d["Z"]
            groups.append(TerminalMCF.fit(**d))
        result = mcf_diff(*groups, method="chi2")
        rejected += result.p_value < 0.05
        bands.append(result.diff_cb(TIMES))
    bands = np.array(bands)
    check_coverage(
        bands[..., 0],
        bands[..., 1],
        0.0,
        0.95,
        "mcf_diff with a terminal event: the difference at t = 1, 3, 5",
    )
    check_rate(
        rejected, reps, 0.05, "mcf_diff with a terminal event: size at 5%"
    )
