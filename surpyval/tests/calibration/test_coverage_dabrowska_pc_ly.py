"""Coverage of the Wald bound on the joint survival of Prentice and
Cai's (1992) and Lin and Ying's (1993) estimators, ``Dabrowska.fit(...,
estimator=...)`` then ``cb(method="wald")`` (#1641).

The design is ``test_coverage_dabrowska.py``'s, fixed before the first
run: pairs from a Clayton copula (theta 2, Kendall's tau 0.5) with
Weibull(10, 2) and Weibull(20, 3) margins; at n = 100 and n = 400 pairs,
the 95% and 90% two-sided ``cb`` of the joint survival at (8, 18) (true
sf 0.382) and (4, 10) (0.827), 400 replications.

- **Prentice-Cai**: each series right-censored independently, as in that
  study (uniform on 0 to 33 and 0 to 60).
- **Lin-Ying**: its assumption, one censoring time shared by both series
  of a pair, uniform on 0 to 45 (``common_censoring=True``; 20% and 40%
  of the series censored).

The seeds are ``SeedSequence([20261210, study, n])``. Slack 0.01
(``_montecarlo``); the band is +- 4.3 points at 95% and +- 5.5 at 90%.
"""

import warnings

import numpy as np
import pytest

from surpyval import multivariate as mv
from surpyval.tests.calibration._covers import covers
from surpyval.tests.calibration._montecarlo import (
    check_coverage,
    smoke_reps,
)
from surpyval.tests.calibration.test_coverage_dabrowska import (
    LEVELS,
    LIMITS,
    POINTS,
    TRUE,
)

#: The code this study checks: a change to it re-runs the study in
#: the release run (.github/calibration_plan.py).
MODULES = (
    "surpyval/multivariate/nonparametric/",
    "surpyval/multivariate/parametric/copula/",
    "surpyval/univariate/parametric/distributions/weibull.py",
)
#: The bounds this study covers (_covers.py).
COVERS = (
    covers(
        "test_prentice_cai_wald_coverage",
        "Dabrowska[prentice-cai]",
        "cb:sf",
        "wald",
    ),
    covers(
        "test_lin_ying_wald_coverage", "Dabrowska[lin-ying]", "cb:sf", "wald"
    ),
)

REPS = smoke_reps(400)
COMMON_LIMIT = 45.0


def _draw(n, rng, common):
    X = TRUE.random(n, random_state=rng)
    if common:
        limit = np.repeat(rng.uniform(0, COMMON_LIMIT, (n, 1)), 2, axis=1)
    else:
        limit = rng.uniform(0, LIMITS, size=(n, 2))
    return np.minimum(X, limit), (X > limit).astype(int)


def _study(estimator, study, n):
    common = estimator == "lin-ying"
    rng = np.random.default_rng(np.random.SeedSequence([20261210, study, n]))
    bounds = {level: np.empty((REPS, 2, len(POINTS))) for level in LEVELS}
    for r in range(REPS):
        X, c = _draw(n, rng, common)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = mv.Dabrowska.fit(
                X, c=c, estimator=estimator, common_censoring=common
            )
            for level in LEVELS:
                cb = model.cb(POINTS, alpha_ci=1 - level, method="wald")
                bounds[level][r] = cb.T
    truth = TRUE.sf(POINTS)
    for level in LEVELS:
        check_coverage(
            bounds[level][:, 0],
            bounds[level][:, 1],
            truth,
            level,
            f"{estimator} n={n} wald cb(sf) at {level:.0%}",
        )


@pytest.mark.parametrize("n", [100, 400])
def test_prentice_cai_wald_coverage(n):
    _study("prentice-cai", 1, n)


@pytest.mark.parametrize("n", [100, 400])
def test_lin_ying_wald_coverage(n):
    _study("lin-ying", 2, n)
