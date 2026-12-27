"""Recovery and coverage of the joint model with a weight on its
accumulated exposure: the hazard follows the area under the marker's
line with older exposure counting for less.

The truth is ``tests/univariate/joint/_fleet.simulate_links``' fleet:
200 items with ages in years, each marker a line from 3.0 (sd 0.6)
rising 1.0 a year (sd 0.5, correlation 0.2), read monthly with noise sd
0.7, followed for two years; the hazard Weibull (alpha 3.0 at an area of
0, beta 2.0) with 0.9 per unit-year of the weighted area under the line:
exposure that fades over half a year (``("exponential", 0.5)``) in one
study, and only the last half year's (``("window", 0.5)``) in the
other. Each replicate is fitted by ``JointPH(Weibull,
link="cumulative", weight=...)`` with the true weight, 200 replicates
a weight.

- **Parameters:** each parameter's two-sided 95% interval from
  ``summary()`` must cover the truth 95% of the time; the estimates'
  standardised bias and the ratio of the model's standard errors to their
  spread are within ``check_bias``'s rule.
- **The weight** (reported, not asserted): how often the fit with the
  true weight has a lower AIC than the fit with none (all the exposure,
  equally).

The seeds (8900 + r for the exponential weight, 9100 + r for the window)
and the rules were fixed before the first run. Slack: 0.02 for the
coverages (as the joint model's other coverage studies), the default
0.2 sd for the bias and 0.1 for the standard errors.

The study is 800 fits. The first run (20 November 2026, unchanged, two
workers) passed every rule, in 1.5 core-hours: 3,504 s for the
exponential weight and 1,980 s for the window. Its numbers, in the order
a, b, sd_a, sd_b, corr_a_b, sd_noise, alpha, beta, cumulative_effect
(the per-cell bounds at 200 replicates: coverage 0.95 +/- 0.066, bias
within 0.41 sd, se / sd within 0.25 of 1):

- **Exponential weight:** coverage 0.940, 0.960, 0.925, 0.960, 0.970,
  0.945, 0.910, 0.955, 0.915 (mean 0.942; the effect's 0.915 and
  alpha's 0.910 the lowest); standardised bias 0.02, -0.06, -0.13,
  -0.25, -0.04, 0.06, 0.19, 0.13, 0.06; se / sd 0.98, 1.05, 0.96,
  1.07, 1.04, 0.99, 1.02, 1.01, 0.92. Every maximum verified; the true
  weight's AIC lower than no weight's in 88.5%.
- **Window:** coverage 0.915, 0.945, 0.975, 0.960, 0.975, 0.965, 0.945,
  0.940, 0.935 (mean 0.951); standardised bias 0.09, -0.08, -0.17,
  -0.12, 0.15, -0.16, 0.25, 0.05, 0.16; se / sd 0.93, 0.97, 1.01, 0.97,
  0.98, 1.03, 0.98, 1.02, 0.94. Every maximum verified; the true
  weight's AIC lower in 98.5%.

The replicates run on every core (``process_pool``) since 2 December
2026, the 0.31 release run having taken 64 minutes over the exponential
weight's one at a time; each replicate's numbers are its seed's alone,
and the first replicates' were checked identical, bit for bit, both
ways.
"""

import os
import warnings

import numpy as np
import pytest

from surpyval import JointPH, Weibull
from surpyval.tests.calibration._covers import covers
from surpyval.tests.calibration._montecarlo import (
    check_bias,
    check_coverage,
    check_rate,
    process_pool,
    smoke_reps,
    smoke_run,
)
from surpyval.tests.univariate.joint._fleet import simulate_links
from surpyval.utils.no_maximum import PASSED_CHECKS

#: The code this study checks: a change to it re-runs the study in
#: the release run (.github/calibration_plan.py).
MODULES = (
    "surpyval/univariate/joint/",
    "surpyval/univariate/parametric/distributions/weibull.py",
    "surpyval/univariate/regression/accelerated_failure_time/",
    "surpyval/univariate/regression/proportional_hazards/",
)
#: The bounds this study covers (_covers.py).
COVERS = (
    covers(
        "test_joint_model_with_a_weight_recovers_and_covers",
        "WeibullJointPH[weight]",
        "param_cb",
        "wald",
        "the intervals of summary(), which are param_cb's",
    ),
)

UNITS = 200
REPS = smoke_reps(200)
WEIGHTS = {
    "exponential": (("exponential", 0.5), 8900),
    "window": (("window", 0.5), 9100),
}
TRUTH = dict(
    a=3.0,
    b=1.0,
    sd_a=0.6,
    sd_b=0.5,
    corr_a_b=0.2,
    sd_noise=0.7,
    alpha=3.0,
    beta=2.0,
    cumulative_effect=0.9,
)


def replicate(seed, weight):
    data = simulate_links(
        UNITS, seed=seed, alpha=3.0, beta=2.0, cumulative=0.9, weight=weight
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = JointPH(Weibull, link="cumulative", weight=weight).fit(data)
        plain = JointPH(Weibull, link="cumulative").fit(data)
        table = model.summary()
    return {
        "names": model.parameter_names,
        "estimates": np.asarray(model.params, dtype=float),
        "se": model.standard_errors(),
        "lower": table["coef lower 95%"].to_numpy(),
        "upper": table["coef upper 95%"].to_numpy(),
        "maximum": model.maximum,
        "weight_wins": model.aic() < plain.aic(),
    }


@pytest.mark.parametrize("name", sorted(WEIGHTS))
def test_joint_model_with_a_weight_recovers_and_covers(name):
    weight, first = WEIGHTS[name]
    seeds = [first + r for r in range(REPS)]
    with process_pool(max_workers=min(os.cpu_count() or 1, 4)) as pool:
        runs = list(pool.map(replicate, seeds, [weight] * REPS))
    names = runs[0]["names"]
    verified = np.mean([r["maximum"] in PASSED_CHECKS for r in runs])
    wins = np.mean([r["weight_wins"] for r in runs])
    print(f"joint ({name} weight) verified maxima: {verified:.3f}")
    print(f"joint ({name} weight) the true weight's AIC lower: {wins:.3f}")
    if smoke_run():
        label = f"joint ({name} weight) verified"
        check_rate(verified * REPS, REPS, 0.98, label, 0.0, "lower")
    else:
        assert verified >= 0.98
    target = np.array([TRUTH[n] for n in names])
    check_bias(
        np.array([r["estimates"] for r in runs]),
        target,
        f"joint ({name} weight) parameters",
        standard_errors=np.array([r["se"] for r in runs]),
    )
    check_coverage(
        np.array([r["lower"] for r in runs]),
        np.array([r["upper"] for r in runs]),
        target,
        0.95,
        f"joint ({name} weight) 95% intervals",
        slack=0.02,
    )
