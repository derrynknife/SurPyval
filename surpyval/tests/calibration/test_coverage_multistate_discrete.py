"""Coverage of the bounds of the discrete-time multi-state model
(``DiscreteTimeMultiState``): ``cb``, ``length_of_stay_cb`` and
``probability_of_reaching_cb``, by Wald and by the bootstrap.

The truth: units that are healthy, ill or dead, counted in whole counts,
who can recover. On each count the moves healthy -> ill, healthy -> dead,
ill -> healthy and ill -> dead have the rates 0.15, 0.04, 0.2 and 0.1 for
a unit with ``z = 0``, whatever the count. A binary covariate ``z`` (half
the units) multiplies them by ``exp(0.5)``, ``exp(0.4)``, ``exp(-0.3)`` and
``exp(0.4)``. A unit leaves its state on a count with probability
``1 - exp(-R)``, ``R`` the sum of the rates out of it, for each state in
proportion to its rate: the model's ``cloglog`` link. ``N = 300`` units
start healthy at 0 and are followed for 4 to 10 counts, each as likely.

The model fitted has a free baseline, on the forward clock and, as the
rates do not depend on the count, on the reset clock too. For a unit with
``z = 1``, healthy at 0, at counts 3 and 6: the probability of being ill,
the counts spent ill and the probability of having been ill, with their
standard errors against their spread, and their 95% bounds. The truth is
worked out here from the matrix of one count; "having been ill" from the
matrix in which nobody leaves "ill".

The Wald bounds are checked over 400 replicates on both clocks. The
bootstrap bounds (200 resamples each) are checked over the first 200 of
them on the forward clock. The seed, sizes, counts, replicates and slack
(0.01, the suite's rule) were fixed before any run.
"""

import os
import warnings

import numpy as np
import pytest

from surpyval.multistate import DiscreteTimeMultiState
from surpyval.tests.calibration._covers import covers
from surpyval.tests.calibration._montecarlo import (
    check_bias,
    check_coverage,
    process_pool,
    smoke_reps,
)

#: The code this study checks: a change to it re-runs the study in
#: the release run (.github/calibration_plan.py).
MODULES = (
    "surpyval/multistate/discrete_time.py",
    "surpyval/multistate/_base.py",
    "surpyval/multistate/_core.py",
    "surpyval/multistate/_counts.py",
    "surpyval/multistate/_data.py",
    "surpyval/multistate/_entry.py",
    "surpyval/multistate/transitions.py",
    "surpyval/univariate/competing_risks/regression/"
    "_discrete_time_engine.py",
    "surpyval/univariate/competing_risks/regression/discrete_time_causes.py",
    "surpyval/univariate/discrete_time_*.py",
    "surpyval/univariate/trial*.py",
    "surpyval/univariate/binomial_regression.py",
)

#: The registry's bounds whose coverage this study checks. (The reset clock
#: with a free baseline is no case of the registry.)
_BOUNDS = (
    "cb:occupancy",
    "length_of_stay_cb:length_of_stay",
    "probability_of_reaching_cb:probability_of_reaching",
)
COVERS = (
    covers(
        "test_wald_bounds[forward]",
        "DiscreteTimeMultiState[free]",
        _BOUNDS,
        "wald",
    ),
    covers(
        "test_bootstrap_bounds",
        "DiscreteTimeMultiState[free]",
        _BOUNDS,
        "bootstrap",
    ),
)

N = 300
REPS = smoke_reps(400)
BOOT_REPS = smoke_reps(200)
N_BOOT = 200
SEED = 26225
STATES = ("healthy", "ill", "dead")
#: The rates of the moves, by row the state left, at ``z = 0``, and the
#: logs of what ``z = 1`` multiplies them by.
RATES = np.array([[0.0, 0.15, 0.04], [0.2, 0.0, 0.1], [0.0, 0.0, 0.0]])
EFFECT = np.array([[0.0, 0.5, 0.4], [-0.3, 0.0, 0.4], [0.0, 0.0, 0.0]])
COUNTS = np.array([3, 6])
NAMES = ("P(ill)", "counts spent ill", "P(has been ill)")


def _one_count(z):
    """The matrix of the moves of one count."""
    rate = RATES * np.exp(EFFECT * z)
    out = rate.sum(axis=1, keepdims=True)
    P = -np.expm1(-out) * rate / np.where(out > 0, out, 1.0)
    return P + np.diag(1.0 - P.sum(axis=1))


def _truth():
    P = _one_count(1.0)
    held = P.copy()
    held[1] = [0.0, 1.0, 0.0]
    ill = [np.linalg.matrix_power(P, k)[0, 1] for k in range(7)]
    return np.array(
        [
            [ill[k] for k in COUNTS],
            [sum(ill[:k]) for k in COUNTS],
            [np.linalg.matrix_power(held, k)[0, 1] for k in COUNTS],
        ]
    )


def _sample(r):
    rng = np.random.default_rng([SEED, r])
    moves = [np.cumsum(_one_count(z), axis=1) for z in (0.0, 1.0)]
    rows = []
    for unit in range(N):
        z = int(rng.integers(0, 2))
        end = int(rng.integers(4, 11))
        state, since = 0, 0
        for k in range(1, end + 1):
            to = int(np.searchsorted(moves[z][state], rng.uniform()))
            if to != state:
                rows.append((since, k, STATES[state], STATES[to], unit, z))
                state, since = to, k
            if state == 2:
                break
        if state != 2 and since < end:
            rows.append((since, end, STATES[state], None, unit, z))
    return [list(column) for column in zip(*rows)]


def _fit(r, clock):
    tl, x, state, e, i, z = _sample(r)
    return DiscreteTimeMultiState.fit(
        x, np.array(z, dtype=float)[:, None], e, state, tl=tl, i=i, clock=clock
    )


def _asked(model, which, **kw):
    """The three quantities' ``which`` (``""``, ``"_se"``, ``"_cb"``)."""
    names = {
        "": ("occupancy", "length_of_stay", "probability_of_reaching"),
        "_se": (
            "occupancy_se",
            "length_of_stay_se",
            "probability_of_reaching_se",
        ),
        "_cb": ("cb", "length_of_stay_cb", "probability_of_reaching_cb"),
    }[which]
    return np.array(
        [
            getattr(model, name)(
                COUNTS, [1.0], "ill", from_state="healthy", **kw
            )
            for name in names
        ]
    )


def _wald(task):
    r, clock = task
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = _fit(r, clock)
        return [_asked(model, which) for which in ("", "_se", "_cb")]


def _bootstrap(r):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return _asked(
            _fit(r, "forward"),
            "_cb",
            method="bootstrap",
            n_boot=N_BOOT,
            random_state=r,
        )


@pytest.mark.parametrize("clock", ["forward", "reset"])
def test_wald_bounds(clock):
    with process_pool(max_workers=min(os.cpu_count() or 1, 8)) as pool:
        out = list(pool.map(_wald, [(r, clock) for r in range(REPS)]))
    found, se, band = (np.array(part) for part in zip(*out))
    for k, (name, truth) in enumerate(zip(NAMES, _truth())):
        label = f"discrete multi-state, {clock} clock, {name} at {COUNTS}"
        check_bias(found[:, k], truth, label, standard_errors=se[:, k])
        check_coverage(
            band[:, k, :, 0], band[:, k, :, 1], truth, 0.95, f"{label}, Wald"
        )


def test_bootstrap_bounds():
    with process_pool(max_workers=min(os.cpu_count() or 1, 8)) as pool:
        band = np.array(list(pool.map(_bootstrap, range(BOOT_REPS))))
    for k, (name, truth) in enumerate(zip(NAMES, _truth())):
        check_coverage(
            band[:, k, :, 0],
            band[:, k, :, 1],
            truth,
            0.95,
            f"discrete multi-state, {name} at {COUNTS}, bootstrap",
        )
