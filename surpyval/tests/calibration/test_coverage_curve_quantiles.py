"""Coverage of the bounds on a quantile that are read from those of a
survival curve (Cox-Aalen, degradation analysis, a joint model), and of
those on the coefficients of models with no likelihood (Fine-Gray,
Andersen-Gill).

The truths, all simulated from their definitions and not with the package:

- Cox-Aalen: 200 units, a rate of ``(0.5 + 0.5 g) exp(0.4 z)`` for a binary
  ``g`` and a normal ``z``, censored uniformly on (1, 4); the quantiles at
  0.25 and 0.5 of a unit with both 0.
- Degradation: 30 units on straight paths from 0, read at 6 times to 300
  with a noise of 1, whose rates make the time to a threshold of 60 exactly
  a Weibull of scale 600 and shape 6; its B10 and median life.
- Joint: 80 units on a marker that starts at N(2, 0.4) and rises at
  N(0.02, 0.005) a unit of time, read every 10 with a noise of 0.2, whose
  current value multiplies a Weibull hazard (scale 100, shape 2) by
  ``exp(0.5 m)``, watched for 100; the median age of a new unit, by a
  simulation of 200,000 (its error, 0.1%, is far below a bound's).
- Fine-Gray: Fine and Gray's (1999) design, 200 units, ``p = 0.6`` and
  log subdistribution ratios of 0.5 and -0.5, censored uniformly on (1, 5).
- Andersen-Gill: 100 items with gamma frailties of variance 0.5, a rate of
  ``1.5 u exp(0.5 z)`` for a binary ``z``, watched for 2.

Checked at 90%: the Wald bounds over 400 replicates (150 for the joint
model), and the bootstraps (199) of the Cox-Aalen quantiles and of the two
models' coefficients over the first 150.

The seeds, replicates, sizes and tolerances (the suite's) were fixed before
any run of this file.
"""

import warnings
from functools import lru_cache

import numpy as np

from surpyval import CoxAalen, DegradationAnalysis, FineGray, WeibullJointPH
from surpyval.recurrent import AndersenGill
from surpyval.tests.calibration._covers import covers
from surpyval.tests.calibration._functions import (
    check_lines,
    replicates,
    with_truth,
)
from surpyval.tests.calibration._montecarlo import smoke_reps

#: The code this study checks (.github/calibration_plan.py).
MODULES = (
    "surpyval/degradation/",
    "surpyval/recurrent/regression/",
    "surpyval/univariate/competing_risks/regression/fine_gray.py",
    "surpyval/univariate/joint/",
    "surpyval/univariate/regression/cox_aalen/",
    "surpyval/univariate/regression/proportional_hazards/",
    "surpyval/utils/quantile_bounds.py",
)
#: The bounds this study covers (_covers.py).
COVERS = (
    covers("test_quantiles", "CoxAalen", "quantile_cb:qf", "wald"),
    covers(
        "test_quantiles",
        "DegradationAnalysis[linear]",
        "quantile_cb:qf",
        "wald",
    ),
    covers(
        "test_quantile_of_a_joint_model",
        "WeibullJointPH",
        "quantile_cb:qf",
        "wald",
    ),
    covers(
        "test_coefficients", ("FineGray", "AndersenGill"), "param_cb", "wald"
    ),
    covers("test_by_the_bootstrap", "CoxAalen", "quantile_cb:qf", "bootstrap"),
    covers(
        "test_by_the_bootstrap",
        ("FineGray", "AndersenGill"),
        "param_cb",
        "bootstrap",
    ),
)

REPS = smoke_reps(400)
REPS_JOINT = smoke_reps(150, smoke=8)
REPS_BOOT = smoke_reps(150, smoke=8)
SEED = 160207
P = np.array([0.25, 0.5])
COX_AALEN = -np.log1p(-P) / 0.5
DEGRADED = 600 * (-np.log1p(-np.array([0.1, 0.5]))) ** (1 / 6)


def _open(bounds):
    """An end the data do not reach is the end of time."""
    ends = np.array(bounds, dtype=float)
    ends[..., 0] = np.nan_to_num(ends[..., 0], nan=0.0)
    ends[..., 1] = np.nan_to_num(ends[..., 1], nan=np.inf)
    return ends


def _cox_aalen(r):
    rng = np.random.default_rng([SEED, 1, r])
    g, z = np.arange(200) % 2, rng.normal(size=200)
    x = rng.exponential(size=200) / ((0.5 + 0.5 * g) * np.exp(0.4 * z))
    end = rng.uniform(1, 4, 200)
    return CoxAalen.fit(
        np.minimum(x, end),
        np.column_stack([g, z]),
        c=(x > end).astype(int),
        additive=[0],
    )


def _degraded(r):
    rng = np.random.default_rng([SEED, 2, r])
    x = np.tile(np.linspace(50.0, 300.0, 6), 30)
    i = np.repeat(np.arange(30), 6)
    rate = 60 / (600 * rng.weibull(6.0, 30))
    y = rate[i] * x + rng.normal(0, 1, x.size)
    return DegradationAnalysis.fit(x, y, i, threshold=60.0)


def _fine_gray(r):
    rng = np.random.default_rng([SEED, 3, r])
    Z = np.column_stack([np.arange(200) % 2, rng.normal(size=200)])
    ratio = np.exp(Z @ [0.5, -0.5])
    first = rng.random(200) < 1 - 0.4**ratio
    # the first cause's time given that it comes, by its incidence
    # 1 - (1 - 0.6 (1 - exp(-t)))^ratio, inverted
    u = rng.random(200) * (1 - 0.4**ratio)
    t = -np.log(1 - (1 - (1 - u) ** (1 / ratio)) / 0.6)
    t = np.where(first, t, rng.exponential(size=200) / np.exp(Z @ [-0.5, 0.5]))
    end = rng.uniform(1, 5, 200)
    e = np.where(t > end, None, np.where(first, "a", "b"))
    return FineGray.fit(np.minimum(t, end), Z, e, event="a")


def _andersen_gill(r):
    rng = np.random.default_rng([SEED, 4, r])
    x, i, c, Z = [], [], [], []
    for item in range(100):
        z = item % 2
        rate = 1.5 * rng.gamma(2.0, 0.5) * np.exp(0.5 * z)
        times = np.sort(rng.uniform(0, 2, rng.poisson(2 * rate)))
        x += [*times, 2.0]
        i += [item] * (times.size + 1)
        c += [0] * times.size + [1]
        Z += [[z]] * (times.size + 1)
    return AndersenGill.fit(x, Z, i=i, c=c)


def _marker(rng, size):
    """The start and slope of a unit's marker, and its life, from its
    cumulative hazard on a fine grid."""
    start, slope = rng.normal(2.0, 0.4, size), rng.normal(0.02, 0.005, size)
    need = rng.exponential(size=size)
    grid = np.linspace(0, 400, 4001)
    middle = (grid[1:] + grid[:-1]) / 2
    life = np.full(size, 400.0)
    for a in range(0, size, 20000):
        s = slice(a, a + 20000)
        rate = (
            2
            / 100
            * (middle / 100)
            * np.exp(0.5 * (start[s, None] + slope[s, None] * middle))
        )
        H = np.cumsum(rate * np.diff(grid), axis=1)
        k = np.argmax(H >= need[s, None], axis=1)
        life[s] = grid[k + 1] - (H[np.arange(k.size), k] - need[s]) / (
            rate[np.arange(k.size), k]
        )
    return start, slope, life


@lru_cache(maxsize=1)
def _joint_truth():
    return float(np.median(_marker(np.random.default_rng(SEED), 200_000)[2]))


def _joint(r):
    rng = np.random.default_rng([SEED, 5, r])
    start, slope, life = _marker(rng, 80)
    end = np.minimum(life, 100.0)
    x, i, m = [], [], []
    for k in range(80):
        ages = np.arange(0.0, end[k], 10.0)
        x.append(ages)
        i += [k] * ages.size
        m.append(start[k] + slope[k] * ages + rng.normal(0, 0.2, ages.size))
    return end, (life > 100).astype(int), np.concatenate(x), i, m


def _wald_quantiles(r):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        curve = _cox_aalen(r).quantile_cb(P, [0.0, 0.0], alpha_ci=0.1)
        life = _degraded(r).quantile_cb([0.1, 0.5], alpha_ci=0.1)
    return np.vstack([_open(curve), life])


def _joint_quantile(r):
    from surpyval import ItemLifetime, SurpyvalData

    end, c, x, i, m = _joint(r)
    unit, y = np.asarray(i), np.concatenate(m)
    items = [
        ItemLifetime(
            k,
            **{"right_censored" if c[k] else "observed": float(end[k])},
            markers=dict(zip(x[unit == k].tolist(), y[unit == k].tolist())),
        )
        for k in range(80)
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = WeibullJointPH.fit(SurpyvalData.from_items(items))
        return np.vstack([model.quantile_cb(0.5, alpha_ci=0.1)])


def _coefficients(r):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = _fine_gray(r)
        return np.vstack(
            [
                model.param_cb("coef_0", alpha_ci=0.1),
                model.param_cb("coef_1", alpha_ci=0.1),
                _andersen_gill(r).param_cb("coef_0", alpha_ci=0.1),
            ]
        )


def _boot(r):
    how = {
        "alpha_ci": 0.1,
        "method": "bootstrap",
        "n_boot": 199,
        "random_state": r,
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        curve = _cox_aalen(r).quantile_cb(P, [0.0, 0.0], **how)
        return np.vstack(
            [
                _open(curve),
                _fine_gray(r).param_cb("coef_0", **how),
                _andersen_gill(r).param_cb("coef_0", **how),
            ]
        )


def test_quantiles():
    out = replicates(_wald_quantiles, list(range(REPS)))
    labels = [
        *(f"CoxAalen Wald quantile at {p}" for p in P),
        *(f"DegradationAnalysis Wald quantile at {p}" for p in (0.1, 0.5)),
    ]
    check_lines(with_truth(out, [*COX_AALEN, *DEGRADED]), labels, 0.9)


def test_quantile_of_a_joint_model():
    out = replicates(_joint_quantile, list(range(REPS_JOINT)))
    label = "WeibullJointPH Wald median age"
    check_lines(with_truth(out, [_joint_truth()]), [label], 0.9)


def test_coefficients():
    out = replicates(_coefficients, list(range(REPS)))
    labels = [
        "FineGray Wald coef_0",
        "FineGray Wald coef_1",
        "AndersenGill Wald coef_0",
    ]
    check_lines(with_truth(out, [0.5, -0.5, 0.5]), labels, 0.9)


def test_by_the_bootstrap():
    out = replicates(_boot, list(range(REPS_BOOT)))
    labels = [
        *(f"CoxAalen bootstrap quantile at {p}" for p in P),
        "FineGray bootstrap coef_0",
        "AndersenGill bootstrap coef_0",
    ]
    check_lines(with_truth(out, [*COX_AALEN, 0.5, 0.5]), labels, 0.9)
