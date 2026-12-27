"""Coverage of the bootstrap bounds of the Cox model per transition on
the reset clock (``MultiStateProportionalHazards(clock="reset")``).

The truth: a semi-Markov illness-death model with recovery (healthy ->
ill, healthy -> dead, ill -> healthy, ill -> dead), each hazard a Weibull
function of the time spent in the state (scales 4, 15, 3 and 6, shapes
1.4, 1.0, 0.8 and 1.6 for a unit with ``z = 0``). A binary covariate
``z`` (half the units) multiplies every hazard by ``exp(0.5)``. ``N =
200`` units enter healthy at 0 and are followed for a uniform (4, 10)
time; each stay is recorded to two decimal places (rounded up), as data
recorded to a resolution are, so the times a state is entered at fall on
a grid.

The model fitted has a coefficient for each transition. Checked over 200
replicates: the coefficients against 0.5, with their standard errors
against their spread; the predicted probabilities of being ill and dead 2
and 5 after entering healthy, for a unit with ``z = 1``; and the 95%
percentile bootstrap ``cb`` on them (``n_boot = 200``, each replicate's
resampling seeded from the study's seed and its number). The true
probabilities are the frequencies over 2,000,000 simulated paths (Monte
Carlo standard error at most 0.0004). The seed, replicates, sizes, times
and slack (0.01 for the coverages, the suite's rule) were fixed before
any run; only the time of one replicate at another seed was read
beforehand.
"""

import os
import warnings

import numpy as np

from surpyval.multistate import MultiStateProportionalHazards, TransitionMatrix
from surpyval.tests.calibration._covers import covers
from surpyval.tests.calibration._montecarlo import (
    check_bias,
    check_coverage,
    process_pool,
    smoke_reps,
)

#: The code this study checks: a change to it re-runs the study in
#: the release run (.github/calibration_plan.py).
MODULES = ("surpyval/multistate/",)
#: The bounds this study covers (_covers.py).
COVERS = (
    covers(
        "test_bootstrap_bounds_on_the_reset_clock",
        "MultiStateProportionalHazards[reset]",
        "cb:occupancy",
        "bootstrap",
    ),
)

N = 200
# A replicate (a fit and 200 bootstrap refits) takes about 40 seconds
# locally: the smoke run is two rounds of a pool of four.
REPS = smoke_reps(200, smoke=8)
N_BOOT = 200
SEED = 20261207
STATES = ("healthy", "ill", "dead")
PAIRS = [
    ("healthy", "ill"),
    ("healthy", "dead"),
    ("ill", "healthy"),
    ("ill", "dead"),
]
SCALE = np.array([4.0, 15.0, 3.0, 6.0])
SHAPE = np.array([1.4, 1.0, 0.8, 1.6])
EFFECT = 0.5
TIMES = np.array([2.0, 5.0])
TRUTH_PATHS = 2_000_000


def _stays(rng, state, z):
    """For units in ``state`` (0 healthy, 1 ill) with covariates ``z``:
    the length of each one's stay and the state it moves to."""
    first = 2 * state  # the state's two transitions: first, first + 1
    u = -np.log(rng.uniform(size=(2, state.size))) / np.exp(EFFECT * z)
    t = SCALE[[first, first + 1]] * u ** (1 / SHAPE[[first, first + 1]])
    second = t[1] < t[0]
    # healthy -> ill (1) or dead (2); ill -> healthy (0) or dead (2)
    to = np.where(second, 2, 1 - state)
    return np.where(second, t[1], t[0]), to


def _truth():
    """P(ill) and P(dead) at ``TIMES`` after entering healthy, z = 1."""
    rng = np.random.default_rng([SEED, 10**6])
    out = np.zeros((2, TIMES.size))
    state = np.zeros(TRUTH_PATHS, dtype=int)
    clock = np.zeros(TRUTH_PATHS)
    at = np.zeros((TIMES.size, TRUTH_PATHS), dtype=int)
    live = np.arange(TRUTH_PATHS)
    while live.size:
        stay, to = _stays(rng, state[live], 1.0)
        end = clock[live] + stay
        for q, when in enumerate(TIMES):
            # in this state at `when`: entered by then, leaves after
            here = (clock[live] <= when) & (when < end)
            at[q, live[here]] = state[live][here]
        dead = to == 2
        for q, when in enumerate(TIMES):
            at[q, live[dead & (end <= when)]] = 2
        clock[live], state[live] = end, to
        live = live[~dead & (end <= TIMES.max())]
    for q in range(TIMES.size):
        out[0, q] = np.mean(at[q] == 1)
        out[1, q] = np.mean(at[q] == 2)
    return out


def _sample(r):
    rng = np.random.default_rng([SEED, r])
    rows = []
    for unit in range(N):
        z = float(rng.integers(0, 2))
        end = rng.uniform(4.0, 10.0)
        t, state = 0.0, 0
        while state != 2:
            stay, to = _stays(rng, np.array([state]), z)
            # the move, on the grid of two decimal places
            move = round(t + np.ceil(stay[0] * 100) / 100, 2)
            if move >= end:
                last = round(np.ceil(end * 100) / 100, 2)
                rows.append((t, last, state, None, unit, z))
                break
            rows.append((t, move, state, STATES[to[0]], unit, z))
            t, state = move, int(to[0])
    tl, x, state, e, i, z = zip(*rows)
    return (
        np.array(x),
        list(e),
        [STATES[s] for s in state],
        np.array(tl),
        np.array(i),
        np.array(z)[:, None],
    )


def _one(r):
    x, e, state, tl, i, Z = _sample(r)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = MultiStateProportionalHazards.fit(
            x,
            Z,
            e,
            state,
            tl=tl,
            i=i,
            transitions=TransitionMatrix(PAIRS, states=STATES),
            clock="reset",
        )
        out = [model.params, model.standard_errors()]
        for b in ("ill", "dead"):
            args = (TIMES, [1.0], b)
            out.append(model.occupancy(*args, from_state="healthy"))
            out.append(
                model.cb(
                    *args,
                    from_state="healthy",
                    method="bootstrap",
                    n_boot=N_BOOT,
                    random_state=np.random.default_rng([SEED, r, 1]),
                )
            )
    return out


def test_bootstrap_bounds_on_the_reset_clock():
    truth = _truth()
    with process_pool(max_workers=min(os.cpu_count() or 1, 8)) as pool:
        out = list(pool.map(_one, range(REPS)))
    coef = np.array([o[0] for o in out])
    se = np.array([o[1] for o in out])
    check_bias(
        coef,
        np.full(len(PAIRS), EFFECT),
        "multi-state Cox, reset clock",
        standard_errors=se,
    )
    for k, b in enumerate(("ill", "dead")):
        p = np.array([o[2 + 2 * k] for o in out])
        band = np.array([o[3 + 2 * k] for o in out])
        check_bias(
            p,
            truth[k],
            f"multi-state Cox, reset clock, P(healthy -> {b}) at {TIMES}",
        )
        check_coverage(
            band[:, :, 0],
            band[:, :, 1],
            truth[k],
            0.95,
            "multi-state Cox, reset clock, bootstrap cb of "
            f"P(healthy -> {b}) at {TIMES}",
        )
