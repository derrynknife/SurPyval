"""Recovery and coverage of ``CauseSpecificFrailty``, the size of its test
of no frailty, and the coverage of its forecast of one item from that
item's history.

The truth is ``tests/recurrent/_cause_frailty_sims.py``: two types of event
on each of ``N = 80`` items, a binary covariate with an effect on each, and
one gamma frailty of variance ``theta = 0.6``: some 1.6 events of each type
an item. Crow-AMSAA baselines are fitted.

* ``test_recovery_and_coverage`` (300 replicates): the bias of every
  parameter (with its standard error against its spread) and the coverage
  of its 95% Wald interval; of the Wald intervals of each type's and the
  total expected number of events by age 60 at ``Z = 1``, and of the
  correlation of the two counts there; of the profile-likelihood intervals
  of ``theta`` and of the correlation. For one new unit watched to 40, with
  a frailty of its own, the interval of its events of one type over the
  next 30 given its history of both: the count is discrete, so the check
  is one sided.
* ``test_size_of_the_test_of_no_frailty`` (1000 replicates, ``theta =
  0``): the test's size at 5%.

In the one run (24 December 2026) the size was 2.8%, below 5%, with theta
estimated at 0 in 62% of the samples, not half: the reference mixture is
that of many items. The estimate was 0 exactly where the score at theta = 0
of the model without frailty, ``sum((N - A)^2 - N) / 2``, was not positive
(150 of the replicates), so it is the law of a small sample and not a
search that stops at 0; at 1000 items the share was 50% of 100 samples.

The seeds, replicates, sizes and tolerances (the suite's: 3 Monte Carlo
standard errors plus 0.01 for rates, 0.2 of a standard deviation for the
bias) were fixed before any run.
"""

import os
import warnings

import numpy as np

from surpyval.recurrent import CauseSpecificFrailty, CrowAMSAA
from surpyval.tests.calibration._covers import covers
from surpyval.tests.calibration._montecarlo import (
    check_bias,
    check_coverage,
    check_rate,
    process_pool,
    smoke_reps,
)
from surpyval.tests.recurrent import _cause_frailty_sims as sims

#: The code this study checks: a change to it re-runs the study in
#: the release run (.github/calibration_plan.py).
MODULES = (
    "surpyval/_likelihood_ratio/",
    "surpyval/forecasting.py",
    "surpyval/recurrent/competing_risks/regression/_cause_frailty_engine.py",
    "surpyval/recurrent/competing_risks/regression/cause_specific_frailty.py",
    "surpyval/recurrent/inference.py",
    "surpyval/recurrent/parametric/",
    "surpyval/recurrent/shared_frailty.py",
)
#: The bounds this study covers (_covers.py).
COVERS = (
    covers(
        "test_recovery_and_coverage",
        "CauseSpecificFrailty",
        (
            "param_cb",
            "cif_cb:cif",
            "total_cif_cb:total_cif",
            "correlation_cb",
        ),
        "wald",
    ),
    covers(
        "test_recovery_and_coverage",
        "CauseSpecificFrailty",
        "param_cb",
        "lr",
        "theta",
    ),
    covers(
        "test_recovery_and_coverage",
        "CauseSpecificFrailty",
        "correlation_cb",
        "lr",
    ),
)

N = 80
REPS = smoke_reps(300)
REPS_NULL = smoke_reps(1000)
SEED = 20261225
THETA = 0.6
AT, NOW, AHEAD = 60.0, 40.0, 30.0
WORKERS = min(os.cpu_count() or 1, 4)


def _fit(r, theta):
    rng = np.random.default_rng([SEED, r, int(theta * 10)])
    data, _ = sims.draw(rng, N, theta)
    return CauseSpecificFrailty.fit(**data, baseline=CrowAMSAA), rng


def _forecast_covers(model, rng):
    """Whether the interval of a new unit's events of type ``leak`` over
    the time ahead, given its history of both types, holds them."""
    u = rng.gamma(1 / THETA, THETA)
    seen = [rng.poisson(u * sims.cif(NOW, 1, k)) for k in sims.TYPES]
    ahead = rng.poisson(
        u * (sims.cif(NOW + AHEAD, 1, "leak") - sims.cif(NOW, 1, "leak"))
    )
    # Its count ahead is negative binomial: a gamma mixture at the shape
    # and mean its history gives
    from scipy.stats import nbinom

    shape = 1 / model.theta + sum(seen)
    mean = model.expected_frailty(NOW, sum(seen), Z=[1.0]) * (
        model.cif(NOW + AHEAD, [1.0], "leak") - model.cif(NOW, [1.0], "leak")
    )
    lower, upper = nbinom.ppf([0.025, 0.975], shape, shape / (shape + mean))
    return bool(lower <= ahead <= upper)


def _one(r):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model, rng = _fit(r, THETA)
        names = model.parameter_names
        two = {"event": "leak", "other": "seize"}
        functions = [
            model.cif_cb(AT, [1.0], "leak"),
            model.cif_cb(AT, [1.0], "seize"),
            model.total_cif_cb(AT, [1.0]),
            model.correlation_cb(AT, [1.0], **two),
        ]
        lr = [
            model.param_cb("theta", method="lr"),
            model.correlation_cb(AT, [1.0], method="lr", **two),
        ]
        return (
            model.params,
            model.standard_errors(),
            np.array([model.param_cb(name) for name in names]),
            np.array(functions),
            np.array(lr),
            _forecast_covers(model, rng),
        )


def test_recovery_and_coverage():
    with process_pool(max_workers=WORKERS) as pool:
        out = list(pool.map(_one, range(REPS)))
    params, se, wald, functions, lr, held = (
        np.array(part) for part in zip(*out)
    )
    truth = np.r_[sims.TRUTH, THETA]
    a, b = (float(sims.cif(AT, 1, k)) for k in sims.TYPES)
    r = THETA * np.sqrt(a * b / ((1 + THETA * a) * (1 + THETA * b)))
    print("zeros of theta:", int(np.sum(params[:, -1] == 0)))
    label = "cause-specific frailty"
    check_coverage(
        wald[..., 0], wald[..., 1], truth, 0.95, f"{label} Wald: parameters"
    )
    check_coverage(
        functions[..., 0],
        functions[..., 1],
        np.array([a, b, a + b, r]),
        0.95,
        f"{label} Wald: cif of each type, total_cif, correlation at 60",
    )
    check_coverage(
        lr[..., 0],
        lr[..., 1],
        np.array([THETA, r]),
        0.95,
        f"{label} profile likelihood: theta, correlation at 60",
    )
    check_rate(
        int(np.sum(held)),
        REPS,
        0.95,
        f"{label} forecast interval of one unit given its history",
        side="lower",
    )
    check_bias(params, truth, label, standard_errors=se)


def _null(r):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model, _ = _fit(r, 0.0)
        return float(model.frailty_test()["p"].iloc[0])


def test_size_of_the_test_of_no_frailty():
    with process_pool(max_workers=WORKERS) as pool:
        p = np.array(list(pool.map(_null, range(REPS_NULL))))
    print("at the boundary: {:.3f}".format(np.mean(p == 1.0)))
    check_rate(
        int(np.sum(p < 0.05)),
        REPS_NULL,
        0.05,
        "cause-specific frailty: size of the theta = 0 test at 5%",
    )
