"""Recovery and coverage of the nested-frailty Poisson process
(``CrowAMSAA.fit(..., frailty="gamma", cluster=..., nested=True)``), the
size of its three tests, and the coverage of its forecast and frailty
intervals.

The truth: ``C = 80`` clusters of ``J = 5`` items under a power-law
intensity (Crow-AMSAA, ``alpha = 20``, ``beta = 1.3``), each cluster with a
gamma frailty of variance 0.4 and each item with its own of variance 0.3,
each item watched from 0 to a uniform (60, 120) age: about 6 failures an
item. The data are simulated from the definition (the two frailties, a
Poisson count, the times given the count), not with the package.

Checked over 300 replicates: the bias of every parameter (with its
reported standard error against its spread); the coverage of the Wald
``param_cb`` of every parameter, of the likelihood-ratio ``param_cb`` of
the two variances, and of the Wald and likelihood-ratio ``cif_cb`` at age
50; the coverage of the 95% prediction interval of the first item's
failures over its next 30 time units, given its own history and its
cluster's, and of a new item's of the first cluster by age 100 (the count
is discrete, so an interval holds at least 95%: the check is one sided);
and of the 95% intervals of the first item's and the first cluster's
frailties. These four carry the histories but not the parameters'
uncertainty. The coverage of the forecast interval of the whole fleet's
failures over its next 30 time units is printed, not asserted, as in the
shared frailty's study: there the parameters' uncertainty is most of what
is left.

The size of the tests (``frailty_test``) at the 5% level, 300 replicates
each: of no cluster frailty where the items have one of variance 0.5, of
no item frailty where the clusters have one of 0.5, and of neither where
there is none.

The seeds, replicates, sizes and tolerances (the suite's: 3 Monte Carlo
standard errors plus a slack of 0.01 for the rates and coverages, 0.2 of
a standard deviation for the bias) were fixed before any run.
"""

import os
import warnings

import numpy as np
import pytest

from surpyval.recurrent import CrowAMSAA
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
    "surpyval/forecasting.py",
    "surpyval/recurrent/nested_frailty.py",
    "surpyval/recurrent/parametric/",
    "surpyval/recurrent/shared_frailty.py",
)
_CASE = "CrowAMSAA[frailty=gamma,nested]"
_TEST = "test_recovery_and_coverage"
#: The bounds this study covers (_covers.py).
COVERS = (
    covers(_TEST, _CASE, ("param_cb", "cif_cb:cif"), "wald"),
    covers(_TEST, _CASE, "param_cb", "lr", "theta_cluster and theta_item"),
    covers(_TEST, _CASE, "cif_cb:cif", "lr"),
)

C, J = 80, 5
N = C * J
REPS = smoke_reps(300)
SEED = 87811
ALPHA, BETA = 20.0, 1.3
THETA_C, THETA_I = 0.4, 0.3
T_QUERY = 50.0
T_NEW = 100.0
AHEAD = 30.0
WORKERS = min(os.cpu_count() or 1, 4)
SITE = np.repeat(np.arange(C), J)


def _cif(t):
    return (np.asarray(t, dtype=float) / ALPHA) ** BETA


def _gamma(rng, theta, size):
    return rng.gamma(1 / theta, theta, size) if theta else np.ones(size)


def _sample(r, theta_c, theta_i):
    rng = np.random.default_rng(
        [SEED, r, int(theta_c * 10), int(theta_i * 10)]
    )
    v, w = _gamma(rng, theta_c, C), _gamma(rng, theta_i, N)
    u = v[SITE] * w
    end = rng.uniform(60.0, 120.0, N)
    x, i, c = [], [], []
    for unit in range(N):
        top = _cif(end[unit])
        n = rng.poisson(u[unit] * top)
        times = ALPHA * np.sort(rng.uniform(0.0, top, n)) ** (1 / BETA)
        x += [*times, end[unit]]
        i += [unit] * (n + 1)
        c += [0] * n + [1]
    # What comes next: each item's failures over the time ahead, and those
    # by T_NEW of a new item of the first cluster.
    future = rng.poisson(u * (_cif(end + AHEAD) - _cif(end)))
    new = rng.poisson(v[0] * _gamma(rng, theta_i, 1)[0] * _cif(T_NEW))
    data = {"x": np.array(x), "i": np.array(i), "c": np.array(c)}
    return data, future, int(new), float(v[0]), float(u[0])


def _fit(data):
    return CrowAMSAA.fit(
        **data,
        frailty="gamma",
        cluster=dict(enumerate(SITE.tolist())),
        nested=True,
    )


def _one(r):
    data, future, new, v, u = _sample(r, THETA_C, THETA_I)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = _fit(data)
        wald = np.array([model.param_cb(n) for n in model.parameter_names])
        lr = np.array(
            [
                model.param_cb(name, method="lr")
                for name in ("theta_cluster", "theta_item")
            ]
        )
        cif = np.array(
            [model.cif_cb(T_QUERY, method=how) for how in ("wald", "lr")]
        )
        se = model.standard_errors()
        counts = [
            (f.lower[0], f.upper[0], count)
            for f, count in (
                (model.forecast(AHEAD, units=[0]), future[0]),
                (model.forecast(T_NEW, age=[0.0], cluster=[0]), new),
                (model.forecast(AHEAD), future.sum()),
            )
        ]
        item = model.frailties().iloc[0]
        site = model.frailties(level="cluster").iloc[0]
    known = [
        (row["lower 95%"], row["upper 95%"], truth)
        for row, truth in ((item, u), (site, v))
    ]
    return (
        model.params,
        se,
        wald,
        lr,
        cif,
        np.array(counts, dtype=float),
        np.array(known, dtype=float),
    )


def _null(args):
    r, theta_c, theta_i = args
    data = _sample(r, theta_c, theta_i)[0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return _fit(data).frailty_test()["p"].to_numpy()


def test_recovery_and_coverage():
    with process_pool(max_workers=WORKERS) as pool:
        out = list(pool.map(_one, range(REPS)))
    params, se, wald, lr, cif, counts, known = (
        np.array([o[k] for o in out]) for k in range(7)
    )
    truth = np.array([ALPHA, BETA, THETA_C, THETA_I])
    label = "nested-frailty NHPP"
    check_bias(params, truth, label, standard_errors=se)
    check_coverage(wald[:, :, 0], wald[:, :, 1], truth, 0.95, f"{label} Wald")
    check_coverage(
        lr[:, :, 0], lr[:, :, 1], truth[2:], 0.95, f"{label} variances LR"
    )
    for k, how in enumerate(("Wald", "LR")):
        check_coverage(
            cif[:, k, 0],
            cif[:, k, 1],
            float(_cif(T_QUERY)),
            0.95,
            f"{label} cif_cb at 50, {how}",
        )
    hits = np.sum(
        (counts[:, :, 0] <= counts[:, :, 2])
        & (counts[:, :, 2] <= counts[:, :, 1]),
        axis=0,
    )
    for k, what in enumerate(
        ("one fitted item over 30 ahead", "a new item of a fitted cluster")
    ):
        check_rate(
            hits[k],
            REPS,
            0.95,
            f"{label} forecast interval, {what}",
            side="lower",
        )
    for k, what in enumerate(("an item's", "a cluster's")):
        check_rate(
            np.sum(
                (known[:, k, 0] <= known[:, k, 2])
                & (known[:, k, 2] <= known[:, k, 1])
            ),
            REPS,
            0.95,
            f"{label} interval of {what} frailty",
        )
    print(
        f"{label} forecast interval of the fitted fleet over 30 ahead "
        f"(parameters taken as known): {hits[2] / REPS:.4f} (target 0.95, "
        "not asserted)"
    )


@pytest.mark.parametrize(
    "theta_c, theta_i, row, what",
    [
        (0.0, 0.5, 0, "theta_cluster = 0"),
        (0.5, 0.0, 1, "theta_item = 0"),
        (0.0, 0.0, 2, "both = 0"),
    ],
)
def test_size_of_the_tests(theta_c, theta_i, row, what):
    with process_pool(max_workers=WORKERS) as pool:
        p = np.array(
            list(pool.map(_null, [(r, theta_c, theta_i) for r in range(REPS)]))
        )
    check_rate(
        int(np.sum(p[:, row] < 0.05)),
        REPS,
        0.05,
        f"nested-frailty NHPP size of the {what} test at 5%",
    )
