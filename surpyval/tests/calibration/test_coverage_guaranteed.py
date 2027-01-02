"""How often the bounds that hold at least their level hold the truth
(``method="guaranteed"``; Theorems 1 and 2 of
``docs/proofs/guaranteed_bounds.rst``), with the likelihood-ratio bounds of
the same samples alongside.

The truth: a Weibull with scale 100 and shape 1.5. Samples of 5 to 30
units in four designs: complete; stopped at the age of 120, set beforehand;
units that leave at random ages (even between 20 and 220), with nothing to
do with when they fail; and units looked at every 40 until 240, so that no
failure has a known age. Checked over 1000 samples each, at the 95%
two-sided level: ``param_cb`` on the shape and the scale, ``quantile_cb``
on the B10 life, ``cb`` on the survival at 100; and the 95% lower bound on
the B10 life.

By the theorem each share is 0.95 or more in the long run, at any size, so
each is held to 0.95 with nothing taken off. That they lie well above it is
known: the bound is for all ages and both parameters at once, and the split
of the units costs the rest. A sample that no Weibull fits best (one
failure, say, or all at one look) has no bound; it counts as held, as
nothing is said of it, and how many there are is printed. The
likelihood-ratio bounds are printed and not checked. The seed, replicates,
sizes, designs and levels were fixed before any run.
"""

import os
import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval.tests.calibration._covers import covers
from surpyval.tests.calibration._montecarlo import process_pool, smoke_reps
from surpyval.utils.no_maximum import NoFiniteMaximumError

#: The code this study checks: a change to it re-runs the study in
#: the release run (.github/calibration_plan.py).
MODULES = (
    "surpyval/univariate/parametric/_guaranteed.py",
    "surpyval/univariate/parametric/distributions/weibull.py",
)
#: The bounds this study covers (_covers.py).
COVERS = (
    covers(
        "test_guaranteed_bounds_hold_at_least_their_level",
        ("Weibull", "Weibull[complete]"),
        ("param_cb", "quantile_cb:qf", "cb:sf"),
        "guaranteed",
    ),
)

REPS = smoke_reps(1000)
SEED = 20270102
ALPHA, BETA = 100.0, 1.5
LEVEL = 0.05
T = 100.0
B10 = ALPHA * (-np.log(0.9)) ** (1.0 / BETA)
TRUTH = np.array([BETA, ALPHA, B10, np.exp(-((T / ALPHA) ** BETA))])
DESIGNS = [
    ("complete", 5),
    ("complete", 10),
    ("complete", 30),
    ("stopped at 120", 10),
    ("stopped at 120", 30),
    ("leave at random", 10),
    ("leave at random", 30),
    ("looks", 15),
    ("looks", 30),
]


def _sample(design, n, rep):
    rng = np.random.default_rng([SEED, len(design), n, rep])
    x = ALPHA * rng.weibull(BETA, n)
    c = np.zeros(n, dtype=int)
    if design == "stopped at 120":
        return np.minimum(x, 120.0), (x > 120.0).astype(int)
    if design == "leave at random":
        out = rng.uniform(20.0, 220.0, n)
        return np.minimum(x, out), (x > out).astype(int)
    if design == "looks":
        start = np.minimum(np.floor(x / 40.0) * 40.0, 240.0)
        c = np.where(start >= 240.0, 1, 2)
        return np.column_stack((start, start + 40.0 * (c == 2))), c
    return x, c


def _bounds(model, method, **kw):
    kw = {"alpha_ci": LEVEL, "method": method, **kw}
    two = [
        model.param_cb("beta", **kw),
        model.param_cb("alpha", **kw),
        model.quantile_cb(0.1, **kw),
        np.ravel(model.cb(T, **kw)),
    ]
    lower = model.quantile_cb(0.1, bound="lower", **kw)
    return np.array(two), float(np.ravel(lower)[0])


def _one(job):
    design, n, rep = job
    x, c = _sample(design, n, rep)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            model = sp.Weibull.fit(x, c=c)
        except NoFiniteMaximumError:
            return None
        return (
            _bounds(model, "guaranteed", random_state=rep),
            _bounds(model, "lr"),
        )


@pytest.mark.parametrize("design, n", DESIGNS)
def test_guaranteed_bounds_hold_at_least_their_level(design, n):
    jobs = [(design, n, rep) for rep in range(REPS)]
    with process_pool(max_workers=min(os.cpu_count() or 1, 4)) as pool:
        out = list(pool.map(_one, jobs, chunksize=max(1, REPS // 40)))
    got = [o for o in out if o is not None]
    none = len(out) - len(got)
    shares = {}
    for k, name in enumerate(("guaranteed", "lr")):
        two = np.array([o[k][0] for o in got])
        lower = np.array([o[k][1] for o in got])
        # (a bound that is nan holds nothing)
        hit = (two[:, :, 0] <= TRUTH) & (TRUTH <= two[:, :, 1])
        each = np.column_stack((hit, lower <= B10))
        shares[name] = (each.sum(axis=0) + none) / len(out)
        print(
            f"{name} [beta, alpha, B10, sf(100), B10 lower], {design}, "
            f"n = {n}: {np.round(shares[name], 4)} ({none} with no fit)"
        )
    assert (shares["guaranteed"] >= 1 - LEVEL).all()
