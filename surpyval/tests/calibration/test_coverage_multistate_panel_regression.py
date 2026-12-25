"""Recovery and coverage of ``ParametricPanelMultiStateRegression``:
Weibull proportional hazards fitted to states seen only at visits.

The truth: an illness-death model without recovery, Weibull baselines
(healthy -> ill scale 6 shape 1.5, healthy -> dead scale 25 shape 1.2,
ill -> dead scale 8 shape 2) on the time since the start
(``clock="forward"``) and, in a second design, on the time since
entering the state (``clock="reset"``). ``male`` (0 or 1, fixed for a
unit) has effects 0.5, 0.3 and -0.4 on the three transitions; ``w`` (0
or 1, drawn afresh at each visit and holding until the next) has 0.6 on
healthy -> ill and 0 on the others. ``N = 300`` units start healthy and
are seen at 0 and every 1 time unit until a uniform (5, 10) end; deaths
are timed exactly, from a state not seen (``exact_entry``).

Checked over 200 replicates per design: the bias of each of the twelve
parameters against its spread (``check_bias``); the reported standard
errors against that spread on the scale the Wald bounds are formed on
(the log of each scale and shape, each coefficient itself; the bias is
checked there too); the 90% and 95% Wald bounds from the joint fit's
covariance. The seed, replicates, sizes and slack (0.01, the suite's
rule) were fixed before any run.

The standard errors were first checked against the spread on each
parameter's own scale. There the healthy -> dead scale's ratio was 1.76
(forward) and 1.27 (reset) on the 0.30 release run: few units move
healthy -> dead, and the scale (25) is far past the follow-up (5 to 10),
so its estimate is strongly right-skewed (skewness 11 over the forward
design's replicates, one at 518; a handful with standard errors near
100 make the root-mean-square standard error), and its likelihood is
not quadratic in it (one replicate's profile rises by 7.2 at 1.96
standard errors below the estimate and 2.4 above). The information is
right: at the truth the inverse of the mean observed information gives
that parameter's spread as 1.008 times the score's (0.91 to 1.03 for
the twelve), and the Hessian does not change with the step. On the log
scale, the bounds' scale, the forward design's ratio is 0.979, the
property the bounds rest on; see ``DECISIONS.md``.
"""

import os
import warnings

import numpy as np
import pytest
from scipy.stats import norm

from surpyval.multistate import (
    ParametricPanelMultiStateRegression,
    TransitionMatrix,
)
from surpyval.tests.calibration._covers import no_registered_bound
from surpyval.tests.calibration._montecarlo import (
    check_bias,
    check_coverage,
    process_pool,
    smoke_reps,
)
from surpyval.tests.multistate._inspected import (
    NAMES,
    TRANSITIONS,
    visits_covariates,
)

#: The code this study checks: a change to it re-runs the study in
#: the release run (.github/calibration_plan.py).
MODULES = ("surpyval/multistate/",)
#: The bounds this study covers (_covers.py).
COVERS = no_registered_bound(
    "the hazards' parameters, by the reported standard errors: the model has"
    " no param_cb"
)

N = 300
# The reset clock's fits take about a minute a replicate locally: two
# rounds of the pool of four in a smoke run.
REPS = smoke_reps(200, smoke=8)
SEED = 70741
PARS = {
    ("healthy", "ill"): (6.0, 1.5),
    ("healthy", "dead"): (25.0, 1.2),
    ("ill", "dead"): (8.0, 2.0),
}
BETAS = {
    ("healthy", "ill"): (0.5, 0.6),
    ("healthy", "dead"): (0.3, 0.0),
    ("ill", "dead"): (-0.4, 0.0),
}
CLOCKS = ("forward", "reset")
TRUTH = np.concatenate([[*PARS[p], *BETAS[p]] for p in TRANSITIONS])
# Scales and shapes are positive (log-scale bounds); coefficients are not.
POSITIVE = np.tile([True, True, False, False], 3)


def fit_one(clock, seed, n=N):
    ids, times, states, Z = visits_covariates(n, seed, PARS, BETAS, clock)
    s = np.array([NAMES[int(v)] for v in states], dtype=object)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = ParametricPanelMultiStateRegression.fit(
            times,
            Z,
            s,
            ids,
            obstype=np.where(s == "dead", "exact_entry", "panel"),
            transitions=TransitionMatrix(TRANSITIONS),
            clock=clock,
        )
    return model.params, model.standard_errors()


def _one(args):
    clock, r = args
    return fit_one(clock, [SEED, CLOCKS.index(clock), r])


def bounds(est, se, level):
    z = norm.ppf(0.5 + level / 2)
    with np.errstate(all="ignore"):
        w = z * se / np.abs(est)
        lower = np.where(POSITIVE, est * np.exp(-w), est - z * se)
        upper = np.where(POSITIVE, est * np.exp(w), est + z * se)
    return lower, upper


def on_the_bounds_scale(est, se):
    """The estimates and standard errors on the scale of the Wald bounds:
    the log of a scale or shape (its standard error over the estimate,
    the delta method's), a coefficient as it is."""
    with np.errstate(all="ignore"):
        return (
            np.where(POSITIVE, np.log(est), est),
            np.where(POSITIVE, se / np.abs(est), se),
        )


@pytest.mark.parametrize("clock", CLOCKS)
def test_recovery_and_coverage(clock):
    with process_pool(max_workers=min(os.cpu_count() or 1, 4)) as pool:
        out = list(pool.map(_one, [(clock, r) for r in range(REPS)]))
    est = np.array([o[0] for o in out])
    se = np.array([o[1] for o in out])
    label = f"ParametricPanelMultiStateRegression, Weibull PH ({clock})"
    check_bias(est, TRUTH, label)
    est_b, se_b = on_the_bounds_scale(est, se)
    truth_b, _ = on_the_bounds_scale(TRUTH, TRUTH)
    check_bias(
        est_b,
        truth_b,
        f"{label} (log scales and shapes)",
        standard_errors=se_b,
    )
    for level in (0.90, 0.95):
        lower, upper = bounds(est, se, level)
        check_coverage(
            lower,
            upper,
            TRUTH,
            level,
            f"{label} Wald bounds at {level:.0%}",
        )
