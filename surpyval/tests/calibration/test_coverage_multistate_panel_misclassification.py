"""Coverage of the bounds of the panel-data multi-state model with
misclassified states (a hidden Markov model).

The truth: the illness-death model with recovery of
``test_coverage_multistate_panel.py`` (healthy -> ill 0.3, healthy ->
dead 0.05, ill -> healthy 0.2, ill -> dead 0.25 per unit of time), whose
visits misread the living states: a healthy unit is recorded as ill with
probability 0.1 and an ill one as healthy with 0.15. ``N = 500`` units,
70% healthy and 30% ill at their first visit, are visited at time 0 and
then every uniform (0.5, 1.5) time units until a uniform (4, 8) end of
follow-up; a death is recorded at its exact time (``exact_entry``),
without error. The fit estimates the four intensities, the two
misclassification probabilities and the first states' probabilities
(``initial_probabilities="estimate"``).

Checked over 400 replicates: the 95% Wald bound (``param_cb``) of each
of the four intensities (log scale), the two misclassification
probabilities and the initial probability of "ill" (logit scale); the
delta-method bound (``cb``, log(-log) scale) on the probability of
being ill, and of being dead, at time 3 for a unit healthy at 0
(elements of ``exp(3 Q)``); and the bound on the mean stay in "healthy"
(``sojourn_cb``).

Every replicate counts, whatever its fit reached: a fit that ran to an
edge of a probability's range (``maximum`` ``"unverified"`` or ``"no
finite maximum"``) keeps its bounds, and a bound that is NaN is a miss.
How many replicates did so is printed.

The seed, the sizes, the replicates, the truth, what is checked and the
slack (0.01, the suite's rule) were fixed and committed before any run.
"""

import os
import warnings

import numpy as np
from scipy.linalg import expm

from surpyval.multistate import PanelMultiState
from surpyval.tests.calibration._covers import covers
from surpyval.tests.calibration._montecarlo import (
    check_coverage,
    process_pool,
    smoke_reps,
)
from surpyval.tests.multistate._misclassified import simulate

#: The code this study checks: a change to it re-runs the study in
#: the release run (.github/calibration_plan.py).
MODULES = (
    "surpyval/multistate/",
    "surpyval/tests/multistate/_misclassified.py",
)
#: The bounds this study covers (_covers.py).
COVERS = (
    covers(
        "test_coverage_of_the_misclassification_model_bounds",
        "PanelMultiState[misclassification]",
        ("param_cb", "cb:occupancy", "sojourn_cb"),
        "wald",
    ),
)

N = 500
REPS = smoke_reps(400)
SEED = 26127
STATES = ("healthy", "ill", "dead")
TRANSITIONS = [
    ("healthy", "ill"),
    ("healthy", "dead"),
    ("ill", "healthy"),
    ("ill", "dead"),
]
MISCLASSIFICATION = [("healthy", "ill"), ("ill", "healthy")]
RATES = np.array([0.3, 0.05, 0.2, 0.25])
Q = np.array([[-0.35, 0.3, 0.05], [0.2, -0.45, 0.25], [0.0, 0.0, 0.0]])
E = np.array([[0.9, 0.1, 0.0], [0.15, 0.85, 0.0], [0.0, 0.0, 1.0]])
PI = np.array([0.7, 0.3, 0.0])
#: The truth of each parameter, in the order of ``parameter_names``.
TRUTH = np.r_[RATES, E[0, 1], E[1, 0], PI[1]]
T_QUERY = 3.0


def _one(r):
    rng = np.random.default_rng([SEED, r])
    x, s, i, _ = simulate(rng, N, Q, E, PI, STATES, exact="dead")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = PanelMultiState.fit(
            x,
            s,
            i,
            transitions=TRANSITIONS,
            exact_entry="dead",
            misclassification=MISCLASSIFICATION,
            initial_probabilities="estimate",
        )
        wald = np.array([model.param_cb(n) for n in model.parameter_names])
        occ = np.array(
            [
                model.cb(T_QUERY, state, s=0.0, from_state="healthy")
                for state in ("ill", "dead")
            ]
        )
        soj = model.sojourn_cb("healthy")
    return wald, occ, soj, model.maximum


def test_coverage_of_the_misclassification_model_bounds():
    with process_pool(max_workers=min(os.cpu_count() or 1, 4)) as pool:
        out = list(pool.map(_one, range(REPS)))
    wald = np.array([o[0] for o in out])
    occ = np.array([o[1] for o in out])
    soj = np.array([o[2] for o in out])
    reached = [o[3] for o in out]
    print(
        "PanelMultiState[misclassification] fits: "
        + ", ".join(
            f"{reached.count(state)} {state}" for state in sorted(set(reached))
        )
    )
    P = expm(T_QUERY * Q)[0]
    failures = []
    for label, lower, upper, truth in (
        (
            "PanelMultiState[misclassification] intensity",
            wald[:, :4, 0],
            wald[:, :4, 1],
            TRUTH[:4],
        ),
        (
            "PanelMultiState[misclassification] misclassification "
            "probability",
            wald[:, 4:6, 0],
            wald[:, 4:6, 1],
            TRUTH[4:6],
        ),
        (
            "PanelMultiState[misclassification] initial probability",
            wald[:, 6:, 0],
            wald[:, 6:, 1],
            TRUTH[6:],
        ),
        (
            "PanelMultiState[misclassification] P(ill), P(dead) at 3 "
            "from healthy",
            occ[:, :, 0],
            occ[:, :, 1],
            P[[1, 2]],
        ),
        (
            "PanelMultiState[misclassification] sojourn",
            soj[:, :1],
            soj[:, 1:],
            1 / 0.35,
        ),
    ):
        # every cell is checked and printed before any failure is raised
        try:
            check_coverage(lower, upper, truth, 0.95, label)
        except AssertionError as error:
            failures.append(str(error))
    assert not failures, "\n".join(failures)
