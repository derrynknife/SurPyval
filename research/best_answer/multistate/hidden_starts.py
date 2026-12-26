"""Misclassified states: which starts find the highest peak, and at what
cost. Arguments: seed, seconds, regime (second, mixed, first)."""

import sys, time, warnings, collections, itertools
import numpy as np
from surpyval import PanelMultiState as M
from surpyval.multistate import panel
from surpyval.utils.no_maximum import NoFiniteMaximumError

sys.path.insert(0, ".")
from surpyval.tests.multistate._misclassified import simulate

warnings.simplefilter("ignore")
seed, secs, regime = int(sys.argv[1]), float(sys.argv[2]), sys.argv[3]
rng = np.random.default_rng([seed, len(regime)])
ST = ("healthy", "ill", "dead")
TR = [
    ("healthy", "ill"),
    ("healthy", "dead"),
    ("ill", "healthy"),
    ("ill", "dead"),
]
calls = [0]
base = panel._Likelihood._call_hidden


def counted(self, th, d):
    calls[0] += 1
    return base(self, th, d)


panel._Likelihood._call_hidden = counted
kept = {}
real = panel._searched


def catch(lik, th0, *a):
    kept.update(lik=lik, th0=np.array(th0))
    return real(lik, th0, *a)


panel._searched = catch
rows = []
t0 = time.time()
while time.time() - t0 < secs:
    units = int(rng.choice([10, 20, 40]))
    q = rng.uniform(0.05, 0.5, 4)
    Q = np.array(
        [[-q[0] - q[1], q[0], q[1]], [q[2], -q[2] - q[3], q[3]], [0, 0, 0.0]]
    )
    e = rng.uniform(0.02, 0.35, 2)
    E = np.array([[1 - e[0], e[0], 0], [e[1], 1 - e[1], 0], [0, 0, 1.0]])
    pi = {
        "second": np.array([0, 1.0, 0]),
        "first": np.array([1.0, 0, 0]),
        "mixed": np.r_[rng.dirichlet([1, 1]), 0],
    }[regime]
    x, s, i, _ = simulate(
        rng, units, Q, E, pi, ST, exact="dead" if rng.random() < 0.5 else None
    )
    kept.clear()
    try:
        M.fit(
            x,
            s,
            i,
            transitions=TR,
            misclassification=[("healthy", "ill"), ("ill", "healthy")],
            initial_probabilities=None if regime == "first" else "estimate",
        )
    except (NoFiniteMaximumError, ValueError) as err:
        continue
    if not kept:
        continue
    lik, th0 = kept["lik"], kept["th0"]
    P = lik.engine.layout.P

    def run(th):
        c = calls[0]
        out = real(lik, th)
        return lik.fun(out), calls[0] - c

    got = {"default": run(th0)}
    for j in range(2):
        th = th0.copy()
        th[P + j] *= -1
        got[f"swap{j}"] = run(th)
    own = np.random.default_rng([seed, len(rows)])
    rnd = min(
        run(
            np.r_[
                th0[:P] + own.normal(0, 1.5, P), own.normal(0, 2, th0.size - P)
            ]
        )[0]
        for _ in range(4)
    )
    best = min(rnd, *(v[0] for v in got.values()))
    rows.append(
        [units]
        + [v[0] - best for v in got.values()]
        + [v[1] for v in got.values()]
        + [rnd - best]
    )
r = np.array(rows)
d, a, b = r[:, 1], r[:, 2], r[:, 3]
T = 0.1
print(
    regime,
    "fits",
    len(r),
    "default short",
    np.sum(d > T),
    "with swap0",
    np.sum(np.minimum(d, a) > T),
    "swap1",
    np.sum(np.minimum(d, b) > T),
    "both",
    np.sum(np.min(r[:, 1:4], axis=1) > T),
    "random6 alone short",
    np.sum(r[:, 7] > T),
    "calls",
    r[:, 4:7].mean(0).round(),
)
