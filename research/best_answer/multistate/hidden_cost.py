"""Misclassified states: what each further start finds and costs, step by
step. Arguments: seed, seconds, regime (second, mixed, first). Prints a line
for each sample: the first search's end and seconds; and for each other
start, how far it is below that end after some steps of scoring (minus:
higher), at its own end, and the seconds of the two parts."""

import json
import sys
import time
import warnings

import numpy as np

from surpyval import PanelMultiState as M
from surpyval.multistate import panel
from surpyval.tests.multistate._misclassified import simulate
from surpyval.univariate.parametric.fitters import preconditioned_bfgs

warnings.simplefilter("ignore")
STATES = ("healthy", "ill", "dead")
MOVES = [
    ("healthy", "ill"),
    ("healthy", "dead"),
    ("ill", "healthy"),
    ("ill", "dead"),
]


class Stop(Exception):
    pass


def problem(rng, regime):
    """The likelihood of a random sample, and the starts of its search."""
    q = rng.uniform(0.05, 0.5, 4)
    Q = np.array(
        [[-q[0] - q[1], q[0], q[1]], [q[2], -q[2] - q[3], q[3]], [0, 0, 0.0]]
    )
    e = rng.uniform(0.02, 0.35, 2)
    E = np.array([[1 - e[0], e[0], 0], [e[1], 1 - e[1], 0], [0, 0, 1.0]])
    first = {
        "second": np.array([0, 1.0, 0]),
        "first": np.array([1.0, 0, 0]),
        "mixed": np.r_[rng.dirichlet([1, 1]), 0],
    }[regime]
    units = int(rng.choice([15, 30, 60]))
    exact = "dead" if rng.random() < 0.5 else None
    x, s, i, _ = simulate(rng, units, Q, E, first, STATES, exact=exact)
    kept = []

    def catch(lik, theta, others=(), *_):
        kept.append((lik, np.array(theta), list(others)))
        raise Stop

    real, panel._searched = panel._searched, catch
    try:
        M.fit(
            x,
            s,
            i,
            transitions=MOVES,
            misclassification=[("healthy", "ill"), ("ill", "healthy")],
            initial_probabilities=None if regime == "first" else "estimate",
        )
    except (Stop, ValueError):
        pass
    finally:
        panel._searched = real
    return kept[0] if kept else None


def main():
    seed, seconds, regime = int(sys.argv[1]), float(sys.argv[2]), sys.argv[3]
    rng = np.random.default_rng([seed, len(regime)])
    began = time.time()
    while time.time() - began < seconds:
        found = problem(rng, regime)
        if found is None:
            continue
        lik, theta, others = found
        with np.errstate(all="ignore"):
            t = time.perf_counter()
            end = lik.fun(panel._searched(lik, theta))
            row = {"first": end, "s": time.perf_counter() - t, "others": []}
            for at in others:
                t, after = time.perf_counter(), {}
                for step in range(1, 11):
                    at = panel._scoring(lik, at, 1)[0]
                    if step in (2, 3, 5, 10):
                        after[step] = (
                            lik.fun(at) - end,
                            time.perf_counter() - t,
                        )
                res = preconditioned_bfgs(
                    lik.fun, at, jac=lik.jac, floor=1.0, obj_scale=lik.n_obs
                )
                row["others"].append(
                    {
                        "after": after,
                        "end": lik.fun(res.x) - end,
                        "s": time.perf_counter() - t,
                    }
                )
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
