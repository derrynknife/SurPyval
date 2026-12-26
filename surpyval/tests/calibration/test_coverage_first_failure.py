"""Coverage of the parametric competing-risks models' bounds on the time to
the first failure of any cause (``quantile_cb``, ``mean_cb``) and on the
rate at which a cause's failures come (``iif_cb``).

The truth: 80 units with two causes, a Weibull life of scale 10 and shape 2
and an exponential one of mean 20, watched for 14 (about a tenth outlast
it). In the regression half of the units have the first cause's hazard
doubled, and the bounds are at those units' covariate. The data are
simulated from the definition, not with the package.

Checked at 90%: the Wald and likelihood-ratio bounds of the B10 life, the
mean life and the rate of the first cause at 5, over 400 replicates; the
bootstrap (199) of the three over the first 200; for the regression, the
Wald bounds over 400 and the likelihood ratio of the B10 life and the rate
over the first 150.

The seeds, replicates, sizes and tolerances (the suite's) were fixed before
any run of this file.
"""

import warnings

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq

from surpyval import ParametricCompetingRisksRegression, Weibull
from surpyval.tests.calibration._covers import covers
from surpyval.tests.calibration._functions import (
    check_lines,
    replicates,
    with_truth,
)
from surpyval.tests.calibration._montecarlo import smoke_reps
from surpyval.univariate.competing_risks import ParametricCompetingRisks

#: The code this study checks (.github/calibration_plan.py).
MODULES = (
    "surpyval/_function_bounds.py",
    "surpyval/_likelihood_ratio/",
    "surpyval/diagnostics/mixin.py",
    "surpyval/univariate/competing_risks/parametric/",
    "surpyval/univariate/competing_risks/regression/",
    "surpyval/univariate/parametric/distributions/weibull.py",
)
_ALL = ("quantile_cb:qf", "mean_cb", "iif_cb:iif")
#: The bounds this study covers (_covers.py).
COVERS = (
    *(
        covers("test_two_causes", "ParametricCompetingRisks", _ALL, method)
        for method in ("wald", "lr")
    ),
    covers(
        "test_two_causes_by_the_bootstrap",
        "ParametricCompetingRisks",
        _ALL,
        "bootstrap",
    ),
    covers(
        "test_regression", "ParametricCompetingRisksRegression", _ALL, "wald"
    ),
    covers(
        "test_regression_by_the_ratio",
        "ParametricCompetingRisksRegression",
        (_ALL[0], _ALL[2]),
        "lr",
    ),
)

N, END = 80, 14.0
REPS = smoke_reps(400)
REPS_BOOT = smoke_reps(200, smoke=8)
REPS_RATIO = smoke_reps(150, smoke=8)
SEED = 160205


def _truth(ratio):
    def H(t):
        return ratio * (t / 10) ** 2 + t / 20

    return [
        brentq(lambda t: H(t) + np.log(0.9), 1e-9, 100.0),
        quad(lambda t: np.exp(-H(t)), 0, 200, epsrel=1e-10, limit=300)[0],
        ratio * 0.1 * np.exp(-H(5.0)),
    ]


ONE, DOUBLE = _truth(1.0), _truth(2.0)


def _data(r, ratio):
    rng = np.random.default_rng([SEED, int(ratio), r])
    Z = (np.arange(N) % 2).astype(float)
    a = 10 * np.sqrt(rng.exponential(size=N) / ratio**Z)
    b = rng.exponential(20.0, N)
    x = np.minimum(a, b)
    c = (x > END).astype(int)
    e = np.where(c == 1, None, np.where(a < b, "a", "b"))
    return np.minimum(x, END), Z[:, None], e, c


def _bounds(r, methods, **options):
    x, _, e, c = _data(r, 1.0)
    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = ParametricCompetingRisks.fit(x, e, c=c, dist=Weibull)
        for method in methods:
            how = {"alpha_ci": 0.1, "method": method, **options}
            rows += [
                model.quantile_cb(0.1, **how),
                model.mean_cb(**how),
                model.iif_cb(5.0, "a", **how),
            ]
    return np.vstack(rows)


def _one(r):
    return _bounds(r, ("wald", "lr"))


def _boot(r):
    return _bounds(r, ("bootstrap",), n_boot=199, random_state=r)


def _regression(job):
    r, method = job
    x, Z, e, c = _data(r, 2.0)
    how = {"alpha_ci": 0.1, "method": method}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = ParametricCompetingRisksRegression.fit(x, Z, e, c=c)
        rows = [
            model.quantile_cb(0.1, [1.0], **how),
            model.iif_cb(5.0, [1.0], "a", **how),
        ]
        if method == "wald":
            rows.insert(1, model.mean_cb([1.0], **how))
    return np.vstack(rows)


NAMES = ["B10 life", "mean life", "rate of a at 5"]


def test_two_causes():
    out = replicates(_one, list(range(REPS)))
    labels = [
        f"ParametricCompetingRisks {m} {n}"
        for m in ("Wald", "LR")
        for n in NAMES
    ]
    check_lines(with_truth(out, ONE * 2), labels, 0.9)


def test_two_causes_by_the_bootstrap():
    out = replicates(_boot, list(range(REPS_BOOT)))
    labels = [f"ParametricCompetingRisks bootstrap {n}" for n in NAMES]
    check_lines(with_truth(out, ONE), labels, 0.9)


def test_regression():
    out = replicates(_regression, [(r, "wald") for r in range(REPS)])
    labels = [f"ParametricCompetingRisksRegression Wald {n}" for n in NAMES]
    check_lines(with_truth(out, DOUBLE), labels, 0.9)


def test_regression_by_the_ratio():
    out = replicates(_regression, [(r, "lr") for r in range(REPS_RATIO)])
    labels = [
        f"ParametricCompetingRisksRegression LR {n}"
        for n in (NAMES[0], NAMES[2])
    ]
    check_lines(with_truth(out, [DOUBLE[0], DOUBLE[2]]), labels, 0.9)
