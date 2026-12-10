"""Recovery and coverage of ``ParametricPanelMultiState(clock="reset")``
with a way back, in a design that identifies every transition and fits a
hosted runner (SurPyval #1599).

The truth is that of ``test_coverage_multistate_panel_cycles.py``: an
illness-death model with recovery, Weibull hazards of the time in the
current state (healthy -> ill scale 8 shape 1.3, healthy -> dead scale
30 shape 1, ill -> healthy scale 4 shape 1.5, ill -> dead scale 10 shape
1.2), units healthy at 0 and seen at 0 and every 1 time unit to 5,
deaths timed exactly (``exact_entry``), at most ``max_moves = 3`` moves
counted between two visits (the default, the fit as offered). That
study (``N = 150``) failed because ill -> dead was not identified: 2 to
13 observed moves a replicate. Here ``N = 600``: on 30 data sets drawn
at seeds that are not this study's, ill -> dead had 24.4 observed moves
on average (10th percentile 19, fewest 14), and the other transitions
47 or more.

The design, fixed before any run (9 and 10 Dec 2026):

- ``N = 600``, ``REPS = 60`` replicates, replicate ``r`` at the seed
  ``[61599, r]``.
- Checks on the log scale of the eight parameters, with the suite's
  rules (``_montecarlo``): ``check_bias`` of the log estimates against
  the log truth, with the reported standard errors on that scale
  (``se / estimate``, the delta method) against the spread (standardised
  bias within 3 / sqrt(60) + 0.2 = 0.587; se / sd within
  3 / sqrt(120) + 0.1 = 0.374 of 1); and the 90% and 95% Wald bounds on
  the log of each parameter (``check_coverage``, slack 0.01). With 60
  replicates the Monte Carlo standard error of a coverage is 0.039 at
  90% and 0.028 at 95%, so a cell passes within 0.126 and 0.094 of its
  level: a study of gross failures (a parameter not identified, standard
  errors off by half), not of a point or two. The fewer replicates are
  the price of a runner; 100 would take over four hours.
- The truncation's own error and the fits that end at an unverified
  maximum are printed, not checked, as in the first study.

Runtime, measured on fits at seeds that are not the study's (10 Dec
2026, four fits at once on four cores): one fit of 600 units about 590
s and 1.8 GB at its peak (the truncation audit evaluates its hazards as
asked, #1599; before, 500 units peaked at 4.8 GB). Four at a time, 60
replicates take about 2.5 hours and 7.5 GB.
"""

import os
import warnings

import numpy as np
from scipy.stats import norm

from surpyval.multistate import ParametricPanelMultiState, TransitionMatrix
from surpyval.tests.calibration._montecarlo import (
    check_bias,
    check_coverage,
    process_pool,
)
from surpyval.tests.multistate._inspected import NAMES, visits_recovery

#: The code this study checks: a change to it re-runs the study in
#: the release run (.github/calibration_plan.py).
MODULES = ("surpyval/multistate/",)

N = 600
REPS = 60
SEED = 61599
PARS = {
    ("healthy", "ill"): (8.0, 1.3),
    ("healthy", "dead"): (30.0, 1.0),
    ("ill", "healthy"): (4.0, 1.5),
    ("ill", "dead"): (10.0, 1.2),
}
TM = TransitionMatrix(list(PARS))
TRUTH = np.concatenate([PARS[p] for p in TM.transitions])


def fit_one(seed, n=N):
    ids, times, states = visits_recovery(n, seed, PARS)
    s = np.array([NAMES[int(v)] for v in states], dtype=object)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = ParametricPanelMultiState.fit(
            times,
            s,
            ids,
            obstype=np.where(s == "dead", "exact_entry", "panel"),
            transitions=TM,
            clock="reset",
        )
    return (
        model.params,
        model.standard_errors(),
        model.truncation_error,
        model.maximum,
    )


def _one(r):
    return fit_one([SEED, r])


def test_recovery_and_coverage():
    # SURPYVAL_CALIBRATION_POOL caps the processes (each fit holds
    # under 2 GB); the results do not depend on it.
    workers = int(
        os.environ.get("SURPYVAL_CALIBRATION_POOL")
        or min(os.cpu_count() or 1, 4)
    )
    with process_pool(max_workers=workers) as pool:
        out = list(pool.map(_one, range(REPS)))
    est = np.array([o[0] for o in out])
    se = np.array([o[1] for o in out])
    unverified = [r for r, o in enumerate(out) if o[3] != "verified"]
    print(
        f"largest truncation error {max(o[2] for o in out):.3g}; "
        f"replicates at an unverified maximum: {unverified}"
    )
    label = "ParametricPanelMultiState, Weibull hazards (reset, recovery)"
    check_bias(
        np.log(est),
        np.log(TRUTH),
        f"{label}, log scale",
        standard_errors=se / est,
    )
    for level in (0.90, 0.95):
        z = norm.ppf(0.5 + level / 2)
        w = z * se / est
        check_coverage(
            est * np.exp(-w),
            est * np.exp(w),
            TRUTH,
            level,
            f"{label} log-scale Wald bounds at {level:.0%}",
        )
