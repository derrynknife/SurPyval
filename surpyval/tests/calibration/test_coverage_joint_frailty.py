"""Recovery and coverage of the joint frailty model of recurrent and
terminal events, and the size of its test of no frailty.

The truth: ``N = 200`` units, half with ``z = 1``; a gamma frailty of
variance ``theta = 0.5``; recurrent events with the power-law (Weibull)
intensity of scale 10 and shape 1.2 on the unit's age, times ``u e^{0.5
z}``; a terminal event, Weibull with scale 20 and shape 1.5, times ``u^1
e^{0.3 z}`` (``alpha = 1``); each unit followed to a uniform (10, 20) age
or its terminal event. About 2.4 recurrent events and 0.4 terminal events
a unit.

Checked over 300 replicates: the bias of every parameter (with its
reported standard error against its spread); the coverage of the Wald
``param_cb`` of every parameter, of the profile-likelihood ``param_cb``
of ``theta`` and ``alpha``, and of the delta-method bands ``sf_cb`` and
``mcf_cb`` at age 10 for ``z = 1``; and the rejection rate of the test of
``alpha = 0`` (``frailty_tests``) under the truth, reported as its power.

The size of the test of ``theta = 0``: 300 replicates of the same design
with no frailty (``theta = 0``, so ``alpha`` has no meaning), at the 5%
level. ``alpha`` is not identified under this null, so the reference
distribution is an approximation (Davies 1987); the check is one sided
-- the test must not reject more often than 5% beyond the tolerance --
and the rate is printed. With the shared-frailty models' reference (a
50:50 mixture of chi-square(0) and chi-square(1)) this study rejected
18.0% of the time and failed; the test now uses the 50:50 mixture of
chi-square(1) and chi-square(2) (see ``frailty_tests``), with which the
same study, unchanged, gives 5.0%. The second size study at the end of
this file, designed and committed before its one run, gives 4.6%.

The seeds, replicates, sizes and tolerances (the suite's: 3 Monte Carlo
standard errors plus a slack of 0.01 for the rates and coverages, 0.2 of
a standard deviation for the bias) were fixed before any run.
"""

import os
import warnings

import numpy as np

from surpyval.recurrent import JointFrailty
from surpyval.tests.calibration._covers import covers
from surpyval.tests.calibration._montecarlo import (
    check_bias,
    check_coverage,
    check_rate,
    process_pool,
    smoke_reps,
)

#: The code this study checks: a change to it re-runs the study in
#: the release run (.github/calibration_plan.py).
MODULES = (
    "surpyval/_likelihood_ratio/",
    "surpyval/recurrent/joint_frailty.py",
)
#: The bounds this study covers (_covers.py).
COVERS = (
    covers(
        "test_recovery_and_coverage",
        "JointFrailty",
        ("param_cb", "sf_cb:sf", "mcf_cb:mcf"),
        "wald",
    ),
    covers(
        "test_recovery_and_coverage",
        "JointFrailty",
        "param_cb",
        "lr",
        "theta and alpha",
    ),
)

N = 200
# A replicate takes one to two CPU minutes locally (three to five on a
# runner's core): the smoke run is one round of the pool on four cores.
REPS = smoke_reps(300, smoke=4)
SEED = 24117
TRUTH = np.array([10.0, 1.2, 20.0, 1.5, 0.5, 1.0, 0.5, 0.3])
T_QUERY = 10.0
WORKERS = min(os.cpu_count() or 1, 4)


def _truth(theta=0.5, alpha=1.0):
    return JointFrailty.from_params(
        (10.0, 1.2), (20.0, 1.5), theta, alpha, beta=[0.5], gamma=[0.3]
    )


def _sample(r, theta=0.5):
    rng = np.random.default_rng([SEED, r, int(theta * 10)])
    Z = (np.arange(N) % 2)[:, None].astype(float)
    end = rng.uniform(10.0, 20.0, N)
    return _truth(theta).random(N, end=end, Z=Z, random_state=rng)


def _one(r):
    rows = _sample(r)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = JointFrailty.fit(**rows)
        wald = np.array([model.param_cb(n) for n in model.parameter_names])
        lr = np.array(
            [model.param_cb(n, method="lr") for n in ("theta", "alpha")]
        )
        sf = model.sf_cb(T_QUERY, [1.0])
        mcf = model.mcf_cb(T_QUERY, [1.0])
        p_alpha = float(model.frailty_tests().loc["alpha = 0", "p"])
        se = model.standard_errors()
    return model.params, se, wald, lr, sf, mcf, p_alpha


def _null(r):
    rows = _sample(r, theta=0.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = JointFrailty.fit(**rows)
        return float(model.frailty_tests().loc["theta = 0", "p"])


def test_recovery_and_coverage():
    with process_pool(max_workers=WORKERS) as pool:
        out = list(pool.map(_one, range(REPS)))
    params = np.array([o[0] for o in out])
    se = np.array([o[1] for o in out])
    wald = np.array([o[2] for o in out])
    lr = np.array([o[3] for o in out])
    sf = np.array([o[4] for o in out])
    mcf = np.array([o[5] for o in out])
    p_alpha = np.array([o[6] for o in out])
    truth = _truth()
    check_bias(params, TRUTH, "JointFrailty", standard_errors=se)
    check_coverage(
        wald[:, :, 0], wald[:, :, 1], TRUTH, 0.95, "JointFrailty Wald"
    )
    check_coverage(
        lr[:, :, 0],
        lr[:, :, 1],
        TRUTH[4:6],
        0.95,
        "JointFrailty profile LR (theta, alpha)",
    )
    check_coverage(
        sf[:, :1],
        sf[:, 1:],
        float(truth.sf(T_QUERY, [1.0])),
        0.95,
        "JointFrailty sf_cb at 10, z = 1",
    )
    check_coverage(
        mcf[:, :1],
        mcf[:, 1:],
        float(truth.mcf(T_QUERY, [1.0])),
        0.95,
        "JointFrailty mcf_cb at 10, z = 1",
    )
    # The power of the test of alpha = 0 at the truth (reported only)
    print(
        "JointFrailty power of the alpha = 0 test at 5%: {:.3f}".format(
            float(np.mean(p_alpha < 0.05))
        )
    )


def test_size_of_no_frailty_test():
    with process_pool(max_workers=WORKERS) as pool:
        p = np.array(list(pool.map(_null, range(REPS))))
    check_rate(
        int(np.sum(p < 0.05)),
        REPS,
        0.05,
        "JointFrailty size of the theta = 0 test at 5%",
        side="upper",
    )


# ---------------------------------------------------------------------------
# A second size study of the theta = 0 test, an independent check of its
# reference: the 50:50 chi-square(1):chi-square(2) mixture was chosen
# after the study above failed with the single-variance reference and was
# confirmed on that same study, so its 5.0% there is not independent
# evidence. This design was written down and committed before it was run
# once: a new seed; 1000 replicates of 120 units with no frailty; a
# decreasing recurrent intensity (Weibull scale 5, shape 0.8) and a
# steeply rising terminal hazard (scale 8, shape 2.5), so the terminal
# event closes most histories (heavier censoring by the terminal event
# than above); one standard-normal covariate with effects -0.4
# (recurrent) and 0.6 (terminal); follow-up uniform on (5, 15). The same
# nominal level (5%) and the file's tolerance rule (3 Monte Carlo
# standard errors plus 0.01, one sided).
# ---------------------------------------------------------------------------
N_2 = 120
# About 25 CPU seconds a replicate locally: two rounds of the pool.
REPS_2 = smoke_reps(1000, smoke=8)
SEED_2 = 24131


def _null_2(r):
    rng = np.random.default_rng([SEED_2, r])
    truth = JointFrailty.from_params(
        (5.0, 0.8), (8.0, 2.5), 0.0, 1.0, beta=[-0.4], gamma=[0.6]
    )
    Z = rng.normal(size=(N_2, 1))
    end = rng.uniform(5.0, 15.0, N_2)
    rows = truth.random(N_2, end=end, Z=Z, random_state=rng)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = JointFrailty.fit(**rows)
        return float(model.frailty_tests().loc["theta = 0", "p"])


def test_size_of_no_frailty_test_second_design():
    with process_pool(max_workers=WORKERS) as pool:
        p = np.array(list(pool.map(_null_2, range(REPS_2))))
    check_rate(
        int(np.sum(p < 0.05)),
        REPS_2,
        0.05,
        "JointFrailty size of the theta = 0 test at 5%, second design",
        side="upper",
    )
