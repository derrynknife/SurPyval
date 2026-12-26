"""Coverage of the bounds on the life of a degrading unit: the quantiles
and mean of the time a Wiener or gamma process takes to its threshold
(``quantile_cb``, ``mean_cb``), and those of a life found by destructive
measurements (``DestructiveDegradation``: ``quantile_cb``, ``mean_cb``,
``param_cb``).

The processes: units read 6 times, 10 apart, a drift of 0.5 with a
volatility of 1 to a threshold of 100, and gamma increments of shape 0.4 a
unit of time and scale 1 to a threshold of 40. The destructive
measurements: 5 units at each of the ages 10, 20, 30 and 40, the log of the
strength ``4 - 0.02 t`` with a normal spread of 0.1, and a unit failed below
20: a normal life, of mean ``(4 - log 20) / 0.02`` and spread 5.

Checked at 90%: the Wald and likelihood-ratio bounds of the B10 and mean
lives with 8 units, of the destructive B10 and mean lives, slope and spread,
over 400 replicates; and the bootstrap (199) of the processes' B10 life
with 20 units, and of the destructive B10 life, over 200. (The bootstrap of
whole paths is short with fewer units: at 4 units 0.69 and 0.80, at 8 units
0.79 and 0.83, in the runs that chose this design.)

The seeds, replicates, sizes and tolerances (the suite's) were fixed before
any run of this file. One line missed, and is recorded (``SHORT``): the
Wald bound on the spread, 0.830. With 20 measurements and two coefficients
the estimate's square is a chi-squared on 18 degrees of freedom over 20, so
the coverage is known: 0.839 for that bound, and 0.860 for the likelihood
ratio's (0.8475 here). It is maximum likelihood's, whose estimate of a
spread is low, and closes with the size: 0.870 and 0.881 at 40.
"""

import warnings

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import gammaincc
from scipy.stats import invgauss, norm

from surpyval.degradation import (
    DestructiveDegradation,
    GammaProcess,
    WienerProcess,
)
from surpyval.tests.calibration._covers import covers
from surpyval.tests.calibration._functions import (
    check_lines,
    replicates,
    with_truth,
)
from surpyval.tests.calibration._montecarlo import smoke_reps

#: The code this study checks (.github/calibration_plan.py).
MODULES = (
    "surpyval/_function_bounds.py",
    "surpyval/_likelihood_ratio/",
    "surpyval/degradation/",
)
_LIFE = ("quantile_cb:qf", "mean_cb")
#: The bounds this study covers (_covers.py).
COVERS = (
    *(
        covers(
            "test_processes", ("WienerProcess", "GammaProcess"), _LIFE, method
        )
        for method in ("wald", "lr")
    ),
    *(
        covers(
            "test_destructive_measurements",
            "DestructiveDegradation",
            (*_LIFE, "param_cb"),
            method,
        )
        for method in ("wald", "lr")
    ),
    covers(
        "test_by_the_bootstrap",
        ("WienerProcess", "GammaProcess"),
        "quantile_cb:qf",
        "bootstrap",
    ),
    covers(
        "test_by_the_bootstrap",
        "DestructiveDegradation",
        "quantile_cb:qf",
        "bootstrap",
    ),
)

REPS = smoke_reps(400)
REPS_BOOT = smoke_reps(200, smoke=8)
SEED = 160204
READINGS = 6
# (the first passage of a drifting Brownian motion is inverse Gaussian, of
# mean 200 and shape 100^2; a gamma process is below 40 by t with the chance
# gammaincc(0.4 t, 40), whose integral is the mean)
WIENER = [float(invgauss.ppf(0.1, 200 / 1e4, scale=1e4)), 200.0]
GAMMA = [
    brentq(lambda t: gammaincc(0.4 * t, 40.0) - 0.1, 1.0, 400.0),
    quad(lambda t: 1 - gammaincc(0.4 * t, 40.0), 0, 600, limit=500)[0],
]
MEAN = (4 - np.log(20.0)) / 0.02
DESTRUCTIVE = [MEAN + 5 * float(norm.ppf(0.1)), MEAN, -0.02, 0.1]


#: The line known to miss, with why (see above).
SHORT = {
    "DestructiveDegradation Wald spread": (
        0.83,
        "A maximum likelihood estimate of a spread is low with 20 "
        "measurements: the exact coverage is 0.839.",
    )
}


def _paths(rng, units):
    size = (units, READINGS)
    t = np.tile(np.arange(READINGS + 1) * 10.0, units)
    unit = np.repeat(np.arange(units), READINGS + 1)
    for fitter, steps, threshold in (
        (WienerProcess, rng.normal(5.0, np.sqrt(10.0), size), 100.0),
        (GammaProcess, rng.gamma(4.0, 1.0, size), 40.0),
    ):
        y = np.hstack([np.r_[0.0, np.cumsum(s)] for s in steps])
        yield fitter.fit(t, y, unit, threshold=threshold)


def _strengths(rng):
    age = np.repeat([10.0, 20.0, 30.0, 40.0], 5)
    y = np.exp(4 - 0.02 * age + rng.normal(0, 0.1, age.size))
    return DestructiveDegradation.fit(age, y, threshold=20)


def _processes(r):
    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for model in _paths(np.random.default_rng([SEED, 1, r]), 8):
            for method in ("wald", "lr"):
                how = {"alpha_ci": 0.1, "method": method}
                rows += [model.quantile_cb(0.1, **how), model.mean_cb(**how)]
    return np.vstack(rows)


def _destructive(r):
    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = _strengths(np.random.default_rng([SEED, 2, r]))
        for method in ("wald", "lr"):
            how = {"alpha_ci": 0.1, "method": method}
            rows += [
                model.quantile_cb(0.1, **how),
                model.mean_cb(**how),
                model.param_cb("beta1", **how),
                model.param_cb("sigma", **how),
            ]
    return np.vstack(rows)


def _boot(r):
    how = {"method": "bootstrap", "n_boot": 199, "random_state": r}
    rng = np.random.default_rng([SEED, 3, r])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        models = [*_paths(rng, 20), _strengths(rng)]
        return np.vstack(
            [m.quantile_cb(0.1, alpha_ci=0.1, **how) for m in models]
        )


def test_processes():
    out = replicates(_processes, list(range(REPS)))
    labels = [
        f"{name} {method} {what}"
        for name in ("WienerProcess", "GammaProcess")
        for method in ("Wald", "LR")
        for what in ("B10 life", "mean life")
    ]
    check_lines(with_truth(out, WIENER * 2 + GAMMA * 2), labels, 0.9)


def test_destructive_measurements():
    out = replicates(_destructive, list(range(REPS)))
    labels = [
        f"DestructiveDegradation {method} {what}"
        for method in ("Wald", "LR")
        for what in ("B10 life", "mean life", "slope", "spread")
    ]
    check_lines(with_truth(out, DESTRUCTIVE * 2), labels, 0.9, SHORT)


def test_by_the_bootstrap():
    out = replicates(_boot, list(range(REPS_BOOT)))
    labels = [
        f"{name} bootstrap B10 life"
        for name in ("WienerProcess", "GammaProcess", "DestructiveDegradation")
    ]
    truth = [WIENER[0], GAMMA[0], DESTRUCTIVE[0]]
    check_lines(with_truth(out, truth), labels, 0.9)
