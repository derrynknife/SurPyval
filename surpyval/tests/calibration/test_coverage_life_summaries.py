"""Coverage of the bounds on a life's mean, quantiles and conditional
survival of three models of one sample: a mixture (``mean_cb``,
``cs_cb``), a Royston-Parmar spline (``quantile_cb``, ``mean_cb``,
``param_cb``) and an equivalence of two clocks (``mean_cb_at_usage``).

The truths: 200 units, 35% of a Weibull of scale 4 and shape 1.5 and the
rest of one of scale 40 and shape 4, watched for 45; 100 units of a Weibull
of scale 10 and shape 1.6, watched for 12 (about a quarter outlast it),
fitted by a spline with one internal knot, which holds the Weibull (its
bend, ``gamma_2``, is 0); and 100 units that start 0.02, 0.1 or 0.5 times an
hour, of a combined age (hours and 10 for each start) that is a Weibull of
scale 2000 and shape 2, watched for 1200 hours. The data are simulated from
the definitions, not with the package.

Checked at 90%: the Wald and likelihood-ratio bounds over 300 replicates of
the mixture's mean and survival from 10 to 30, of the spline's B10 and mean
lives and bend, and of the mean life at 0.1 starts an hour; the bootstrap
(99 resamples: half a minute a replicate) of the spline's and the
equivalence's over the first 100.

The seeds, replicates, sizes and tolerances (the suite's) were fixed before
any run of this file.
"""

import warnings

import numpy as np
from scipy.special import gamma

from surpyval import (
    MixtureModel,
    RoystonParmar,
    Weibull,
    WeibullEquivalence,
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
    "surpyval/univariate/_equivalence_bounds.py",
    "surpyval/univariate/equivalence.py",
    "surpyval/univariate/parametric/_mixture_bounds.py",
    "surpyval/univariate/parametric/_royston_bounds.py",
    "surpyval/univariate/parametric/distributions/weibull.py",
    "surpyval/univariate/parametric/mixture_model.py",
    "surpyval/univariate/parametric/royston_parmar.py",
)
_SPLINE = ("quantile_cb:qf", "mean_cb", "param_cb")
#: The bounds this study covers (_covers.py).
COVERS = (
    *(
        covers("test_mixture", "MixtureModel", ("mean_cb", "cs_cb"), method)
        for method in ("wald", "lr")
    ),
    *(
        covers("test_spline", "RoystonParmar", _SPLINE, method)
        for method in ("wald", "lr")
    ),
    *(
        covers(
            "test_two_clocks",
            "WeibullEquivalence",
            "mean_cb_at_usage",
            method,
        )
        for method in ("wald", "lr")
    ),
    covers("test_by_the_bootstrap", "RoystonParmar", _SPLINE, "bootstrap"),
    covers(
        "test_by_the_bootstrap",
        "WeibullEquivalence",
        "mean_cb_at_usage",
        "bootstrap",
    ),
)

REPS = smoke_reps(300)
REPS_BOOT = smoke_reps(100, smoke=4)
SEED = 160206
SHARE = 0.35


def _between(t):
    old = np.exp(-((t / 4) ** 1.5)), np.exp(-((t / 40) ** 4))
    return SHARE * old[0] + (1 - SHARE) * old[1]


MIXTURE = [
    SHARE * 4 * gamma(1 + 1 / 1.5) + (1 - SHARE) * 40 * gamma(1.25),
    _between(30.0) / _between(10.0),
]
SPLINE = [10 * (-np.log(0.9)) ** (1 / 1.6), 10 * gamma(1 + 1 / 1.6), 0.0]
CLOCKS = [2000 * gamma(1.5) / 2]


def _mixture(r):
    rng = np.random.default_rng([SEED, 1, r])
    early = rng.random(200) < SHARE
    old = 40 * rng.weibull(4, 200)
    x = np.where(early, 4 * rng.weibull(1.5, 200), old)
    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = MixtureModel.fit(
            np.minimum(x, 45.0), c=(x > 45).astype(int), dist=Weibull, m=2
        )
        for method in ("wald", "lr"):
            how = {"alpha_ci": 0.1, "method": method}
            rows += [model.mean_cb(**how), model.cs_cb(20.0, 10.0, **how)]
    return np.vstack(rows)


def _spline_bounds(r, method, **options):
    x = 10 * np.random.default_rng([SEED, 2, r]).weibull(1.6, 100)
    how = {"alpha_ci": 0.1, "method": method, **options}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = RoystonParmar.fit(
            np.minimum(x, 12.0), c=(x > 12).astype(int), df=2
        )
        return [
            model.quantile_cb(0.1, **how),
            model.mean_cb(**how),
            model.param_cb("gamma_2", **how),
        ]


def _clock_bounds(r, method, **options):
    rng = np.random.default_rng([SEED, 3, r])
    rate = rng.choice([0.02, 0.1, 0.5], 100)
    x = 2000 * rng.weibull(2.0, 100) / (1 + 10 * rate)
    c, x = (x > 1200).astype(int), np.minimum(x, 1200.0)
    how = {"alpha_ci": 0.1, "method": method, **options}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = WeibullEquivalence.fit(x, rate * x, c=c)
        return [model.mean_cb_at_usage(0.1, **how)]


def _spline(r):
    return np.vstack(_spline_bounds(r, "wald") + _spline_bounds(r, "lr"))


def _clocks(r):
    return np.vstack(_clock_bounds(r, "wald") + _clock_bounds(r, "lr"))


def _boot(r):
    how = {"method": "bootstrap", "n_boot": 99, "random_state": r}
    return np.vstack(_spline_bounds(r, **how) + _clock_bounds(r, **how))


def _check(one, truth, model, names):
    out = replicates(one, list(range(REPS)))
    labels = [f"{model} {m} {n}" for m in ("Wald", "LR") for n in names]
    check_lines(with_truth(out, truth * 2), labels, 0.9)


def test_mixture():
    _check(_mixture, MIXTURE, "MixtureModel", ("mean", "sf from 10 to 30"))


def test_spline():
    names = ("B10 life", "mean life", "gamma_2")
    _check(_spline, SPLINE, "RoystonParmar", names)


def test_two_clocks():
    _check(_clocks, CLOCKS, "WeibullEquivalence", ("mean life at 0.1",))


def test_by_the_bootstrap():
    out = replicates(_boot, list(range(REPS_BOOT)))
    labels = [
        "RoystonParmar bootstrap B10 life",
        "RoystonParmar bootstrap mean life",
        "RoystonParmar bootstrap gamma_2",
        "WeibullEquivalence bootstrap mean life at 0.1",
    ]
    check_lines(with_truth(out, SPLINE + CLOCKS), labels, 0.9)
