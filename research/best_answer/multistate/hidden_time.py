"""How long ``PanelMultiState`` with states recorded wrongly takes, and where
it ends, by a version of the package.

    PYTHONPATH=<version> python hidden_time.py UNITS SAMPLES FILE
    python hidden_time.py compare OLD NEW
"""

import json
import sys
import time
import warnings

import numpy as np

STATES = ("healthy", "ill", "dead")
MOVES = [
    ("healthy", "ill"),
    ("healthy", "dead"),
    ("ill", "healthy"),
    ("ill", "dead"),
]


def fits(units, samples, out):
    from surpyval import PanelMultiState
    from surpyval.tests.multistate._misclassified import simulate

    warnings.simplefilter("ignore")
    rows = []
    for k in range(samples):
        rng = np.random.default_rng([31, units, k])
        q = rng.uniform(0.05, 0.5, 4)
        Q = np.array([[-q[0] - q[1], q[0], q[1]], [q[2], -q[2] - q[3], q[3]]])
        Q = np.vstack([Q, np.zeros(3)])
        e = rng.uniform(0.02, 0.35, 2)
        E = np.array([[1 - e[0], e[0], 0], [e[1], 1 - e[1], 0], [0, 0, 1.0]])
        first = np.r_[rng.dirichlet([1, 1]), 0]
        x, s, i, _ = simulate(rng, units, Q, E, first, STATES, exact=None)
        began = time.process_time()
        try:
            fit = PanelMultiState.fit(
                x,
                s,
                i,
                transitions=MOVES,
                misclassification=[("healthy", "ill"), ("ill", "healthy")],
                initial_probabilities="estimate",
            )
            row = [fit.maximum, float(fit.neg_ll())]
        except ValueError as err:
            row = [type(err).__name__, None]
        rows.append([*row, time.process_time() - began])
    json.dump(rows, open(out, "w"))


def compare(old, new):
    pairs = list(zip(json.load(open(old)), json.load(open(new))))
    took = np.array([[a[2], b[2]] for a, b in pairs])
    by = np.array([a[1] - b[1] for a, b in pairs if a[1] and b[1]])
    ratio = took[:, 1] / took[:, 0]
    print(len(pairs), "fits; seconds", took.sum(axis=0), "in all")
    print("times as long: median, 90%, most", np.quantile(ratio, [0.5, 0.9, 1]))
    print("times as long, one by one", np.sort(ratio).round(1))
    print("higher", np.sum(by > 1e-6), "by", by.max(), "lower", min(by.min(), 0))


if sys.argv[1] == "compare":
    compare(*sys.argv[2:4])
else:
    fits(int(sys.argv[1]), int(sys.argv[2]), sys.argv[3])
