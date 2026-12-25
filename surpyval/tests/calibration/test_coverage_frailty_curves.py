"""Coverage of a shared-frailty model's bounds on its curves (``cb``,
``cs_cb``), its quantiles (``quantile_cb``) and the dependence within a
group (``kendall_tau_cb``).

The truth: 30 groups of 4 units, a gamma frailty of variance 0.5, a Weibull
baseline (scale 10, shape 2), a binary covariate with a log hazard ratio of
0.5, and censoring at 15. Every function is of the population at a
covariate of 1: ``S(t) = (1 + theta H(t))^(-1/theta)``. The data are
simulated from the definition, not with the package.

Checked at 90% over 400 replicates, the Wald and the likelihood-ratio
bounds of: the survival at 10, the hazard at 10, the B10 life, the survival
of a further 5 from 5, and Kendall's tau, ``theta / (theta + 2)``. The
cluster bootstrap (199 resamples) of the survival and the B10 life over the
first 150.

The seeds, replicates, sizes and tolerances (the suite's) were fixed before
any run of this file.
"""

import warnings

import numpy as np

from surpyval import WeibullFrailty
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
    "surpyval/univariate/regression/frailty/",
)
_BOUNDS = (
    "cb:sf",
    "cb:hf",
    "quantile_cb:qf",
    "cs_cb",
    "kendall_tau_cb",
)
#: The bounds this study covers (_covers.py).
COVERS = (
    covers("test_curves_quantiles_and_tau", "WeibullFrailty", _BOUNDS, "wald"),
    covers("test_curves_quantiles_and_tau", "WeibullFrailty", _BOUNDS, "lr"),
    covers(
        "test_by_the_cluster_bootstrap",
        "WeibullFrailty",
        ("cb:sf", "quantile_cb:qf"),
        "bootstrap",
    ),
)

GROUPS, SIZE = 30, 4
REPS = smoke_reps(400)
REPS_BOOT = smoke_reps(150, smoke=8)
SEED = 160202
THETA, SCALE, END = 0.5, np.exp(0.5) / 100, 15.0


def _sf(t):
    return (1 + THETA * SCALE * t**2) ** (-1 / THETA)


TRUTH = [
    _sf(10.0),
    2 * SCALE * 10 / (1 + THETA * SCALE * 100),
    np.sqrt((0.9**-THETA - 1) / THETA / SCALE),
    _sf(10.0) / _sf(5.0),
    THETA / (THETA + 2),
]


def _fit(r):
    rng = np.random.default_rng([SEED, r])
    group = np.repeat(np.arange(GROUPS), SIZE)
    u = rng.gamma(1 / THETA, THETA, GROUPS)[group]
    Z = rng.binomial(1, 0.5, (group.size, 1)).astype(float)
    H = rng.exponential(size=group.size) / (u * np.exp(0.5 * Z[:, 0]))
    x = 10 * np.sqrt(H)
    c = (x > END).astype(int)
    return WeibullFrailty.fit(np.minimum(x, END), Z=Z, c=c, groups=group)


def _one(r):
    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = _fit(r)
        for method in ("wald", "lr"):
            how = {"alpha_ci": 0.1, "method": method}
            rows += [
                model.cb(10.0, [1.0], **how),
                model.cb(10.0, [1.0], on="hf", **how),
                model.quantile_cb(0.1, [1.0], **how),
                model.cs_cb(5.0, 5.0, [1.0], **how),
                model.kendall_tau_cb(**how),
            ]
    return np.vstack(rows)


def _boot(r):
    how = {"method": "bootstrap", "n_boot": 199, "random_state": r}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = _fit(r)
        return np.vstack(
            [
                model.cb(10.0, [1.0], alpha_ci=0.1, **how),
                model.quantile_cb(0.1, [1.0], alpha_ci=0.1, **how),
            ]
        )


def test_curves_quantiles_and_tau():
    out = replicates(_one, list(range(REPS)))
    names = ("sf at 10", "hf at 10", "B10 life", "sf from 5 to 10", "tau")
    labels = [f"WeibullFrailty {m} {n}" for m in ("Wald", "LR") for n in names]
    check_lines(with_truth(out, TRUTH * 2), labels, 0.9)


def test_by_the_cluster_bootstrap():
    out = replicates(_boot, list(range(REPS_BOOT)))
    labels = [f"WeibullFrailty bootstrap {n}" for n in ("sf at 10", "B10")]
    check_lines(with_truth(out, [TRUTH[0], TRUTH[2]]), labels, 0.9)
