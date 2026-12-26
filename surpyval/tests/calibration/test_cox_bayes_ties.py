"""Coverage of ``CoxPH.fit_bayes``'s credible interval on times rounded
up, with Efron's ties and with Breslow's (issue 1644).

Simulation-based calibration cannot test a tie method: Efron's and
Breslow's likelihoods approximate that of times which were grouped, and
neither is the likelihood of a model that data could be drawn from. So
this study draws continuous lives, rounds them, and asks whether the
interval of the coefficient covers the truth as often as it says.

The design, the seeds and the rule were fixed before the first run
(issue 1644, D4):

- 120 units, one covariate from a standard normal, coefficient 0.5 on
  the log hazard, a Weibull baseline of shape 1.5 and scale 10; an
  independent exponential censoring time of mean 23.9, which censors 30%
  of the units; the smaller of the two rounded up to a whole number
  (about four failures at a time, up to 19);
- 500 replicates, replicate ``r`` with seed ``14900 + r``, fitted with
  each tie method on the default grid with the default priors;
- the rule: the coverage of the 95% interval by ``check_coverage``,
  within 3 Monte Carlo standard errors and 0.01 of 0.95 (0.039 at 500
  replicates), for each method;
- reported, with no rule: the median over the replicates of the posterior
  median less 0.5.
"""

import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval.tests.calibration._covers import covers
from surpyval.tests.calibration._montecarlo import check_coverage, smoke_reps

#: The code this study checks: a change to it re-runs the study in
#: the release run (.github/calibration_plan.py).
MODULES = (
    "surpyval/bayes/",
    "surpyval/univariate/parametric/distributions/normal.py",
    "surpyval/univariate/regression/proportional_hazards/",
    "surpyval/univariate/regression/semi_parametric_regression_model.py",
)
#: The bounds this study covers (_covers.py).
COVERS = (
    covers(
        "test_coverage_with_tied_times",
        "CoxPH[bayes]",
        "param_cri",
        "credible",
        "tied times, each tie method",
    ),
)

pytestmark = pytest.mark.calibration

REPS = smoke_reps(500)
SEED = 14900
N = 120
BETA = 0.5
SHAPE, SCALE = 1.5, 10.0
CENSORING_MEAN = 23.9


def data(r):
    rng = np.random.default_rng(SEED + r)
    z = rng.normal(size=N)
    life = SCALE * (rng.exponential(size=N) / np.exp(BETA * z)) ** (1 / SHAPE)
    end = rng.exponential(CENSORING_MEAN, N)
    x = np.ceil(np.minimum(life, end))
    return x, z[:, None], (end < life).astype(int)


@pytest.mark.parametrize("tie_method", ["efron", "breslow"])
def test_coverage_with_tied_times(tie_method):
    medians, intervals, censored = [], [], []
    for r in range(REPS):
        x, Z, c = data(r)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = sp.CoxPH.fit_bayes(x, Z, c, tie_method=tie_method)
        medians.append(model.params[0])
        intervals.append(model.param_cri("coef_0"))
        censored.append(c.mean())
    print(
        f"CoxPH.fit_bayes {tie_method}: median bias of the coefficient "
        f"{np.median(medians) - BETA:+.4f} (sd {np.std(medians):.4f}, "
        f"{np.mean(censored):.0%} censored)"
    )
    lower, upper = np.array(intervals).T
    check_coverage(
        lower,
        upper,
        BETA,
        0.95,
        f"CoxPH.fit_bayes {tie_method} coef_0 n={N} 95% credible",
    )
