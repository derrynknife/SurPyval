"""Coverage of the bounds on a discrete growth model's reliability:
``reliability_cb`` by Wald (logit), likelihood ratio and (for the
Crow-AMSAA discrete design) the parametric bootstrap, two-sided 90%.

Designs, each a modest development programme (the bounds are
asymptotic, so this measures them where they are used):

- Lloyd-Lipow, R_k = 0.9 - 0.3 / k, 10 stages of 30 trials, the
  reliability at stage 10;
- Crow-AMSAA discrete, lambda = 0.6, beta = 0.7, 6 configurations of 25
  trials, the last configuration's reliability;
- Gompertz, R = 0.95 * 0.45 ** (0.6 ** k), 10 stages of 30 trials, the
  reliability at stage 10.

400 data sets each, seed 1126. A data set whose fit is refused, or whose
bound is nan, counts as a miss.
"""

import warnings

import numpy as np

from surpyval.recurrent import CrowAMSAADiscrete, GompertzGrowth, LloydLipow
from surpyval.tests.calibration._covers import no_registered_bound
from surpyval.tests.calibration._montecarlo import check_coverage, smoke_reps

#: The code this study checks: a change to it re-runs the study in
#: the release run (.github/calibration_plan.py).
MODULES = ("surpyval/recurrent/discrete_growth.py",)
#: The bounds this study covers (_covers.py).
COVERS = no_registered_bound(
    "the reliability_cb of the discrete growth models, which are not "
    "registry cases"
)

REPS = smoke_reps(400)
NOMINAL = 0.9


def _amsaa(n):
    T = np.cumsum(n, dtype=float)
    prev = np.concatenate([[0.0], T[:-1]])
    return 1 - 0.6 * (T**0.7 - prev**0.7) / n


DESIGNS = {
    "lloyd-lipow": (
        LloydLipow,
        np.full(10, 30),
        lambda n: 0.9 - 0.3 / np.arange(1, 11),
        10,
    ),
    "crow-amsaa-discrete": (CrowAMSAADiscrete, np.full(6, 25), _amsaa, 6),
    "gompertz": (
        GompertzGrowth,
        np.full(10, 30),
        lambda n: 0.95 * 0.45 ** (0.6 ** np.arange(1, 11)),
        10,
    ),
}


def test_discrete_growth_reliability_coverage():
    rng = np.random.default_rng(1126)
    for name, (fitter, n, curve, stage) in DESIGNS.items():
        r = curve(n)
        truth = r[stage - 1]
        bounds = {m: np.full((REPS, 2), np.nan) for m in ("wald", "lr")}
        for rep in range(REPS):
            failures = rng.binomial(n, 1 - r)
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    model = fitter.fit(failures, n)
                    for m in bounds:
                        bounds[m][rep] = model.reliability_cb(
                            stage, alpha_ci=1 - NOMINAL, method=m
                        )
            except ValueError:
                continue
        for m, b in bounds.items():
            check_coverage(b[:, 0], b[:, 1], truth, NOMINAL, f"{name} {m}")


def test_discrete_growth_bootstrap_coverage():
    # The parametric bootstrap's percentile bounds on the Crow-AMSAA
    # discrete design above (the one with the fewest failures, about 20 a
    # programme), 200 programmes of 200 replicates each, seed 1127.
    reps, n_boot = smoke_reps(200), 200
    fitter, n, curve, stage = DESIGNS["crow-amsaa-discrete"]
    r = curve(n)
    truth = r[stage - 1]
    rng = np.random.default_rng(1127)
    b = np.full((reps, 2), np.nan)
    for rep in range(reps):
        failures = rng.binomial(n, 1 - r)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model = fitter.fit(failures, n)
                b[rep] = model.reliability_cb(
                    stage,
                    alpha_ci=1 - NOMINAL,
                    method="parametric_bootstrap",
                    n_boot=n_boot,
                    random_state=rep,
                )
        except ValueError:
            continue
    check_coverage(
        b[:, 0], b[:, 1], truth, NOMINAL, "crow-amsaa-discrete bootstrap"
    )
