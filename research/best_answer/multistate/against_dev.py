"""``ParametricPanelMultiState`` beside another version of the package: fits
the same samples, and compares the ends by one likelihood.

    PYTHONPATH=<version> python against_dev.py fit CLOCK SEED FITS (or FROM:TO) FILE
    PYTHONPATH=. python against_dev.py compare FILE_OLD FILE_NEW
"""

import json
import sys
import time
import warnings

import numpy as np

import surpyval as sp

sys.path.insert(0, __file__.rsplit("/", 1)[0])
warnings.simplefilter("ignore")
MOVES = [("a", "b"), ("b", "a"), ("a", "d"), ("b", "d")]


def sample(rng, clock):
    """Visits of 8 to 25 units, some sent back, by Weibull times in a state."""
    back = clock == "forward" and rng.random() < 0.5
    shape = rng.uniform(0.6, 3.0, 3)
    scale = rng.uniform(1.5, 5.0, 3)
    x, s, i = [], [], []
    for k in range(int(rng.integers(8, 26))):
        state, t = 0, scale[0] * rng.weibull(shape[0])
        for v in np.r_[0, np.cumsum(rng.uniform(0.6, 1.6, 4))]:
            while state < 2 and t <= v:
                on = rng.random()
                if state == 0:
                    state = 1 if on < 0.7 else 2
                else:
                    state = 0 if back and on < 0.4 else 2
                t += scale[state] * rng.weibull(shape[state])
            x.append(float(v))
            s.append("abd"[state])
            i.append(k)
    return x, s, i, MOVES if back else [MOVES[0], *MOVES[2:]]


def main():
    if sys.argv[1] == "compare":
        return compare(*sys.argv[2:4])
    clock, seed, fits, out = sys.argv[2:6]
    with open(out, "w") as file:
        for k in range(*map(int, fits.split(":"))):
            rng = np.random.default_rng([int(seed), k])
            x, s, i, moves = sample(rng, clock)
            began = time.perf_counter()
            try:
                model = sp.ParametricPanelMultiState.fit(
                    x, s, i, transitions=moves, dist=sp.Weibull, clock=clock
                )
                row = [np.ravel(model.params).tolist(), model.maximum]
            except ValueError as err:
                row = [None, type(err).__name__]
            row += [time.perf_counter() - began, clock, int(seed), k]
            print(json.dumps(row), file=file, flush=True)


def compare(old, new):
    one, two = ([json.loads(v) for v in open(f)] for f in (old, new))
    n, lower, higher, took = 0, 0, 0, [0.0, 0.0]
    for a, b in zip(one, two):
        assert a[3:] == b[3:]
        took[0] += a[2]
        took[1] += b[2]
        if a[0] is None or b[0] is None:
            if (a[0] is None) != (b[0] is None):
                print("refused by one:", a[1], b[1], a[3:])
            continue
        x, s, i, moves = sample(np.random.default_rng(a[4:]), a[3])
        value = []
        for row in (a, b):
            law = [
                sp.Weibull.from_params(p) for p in np.reshape(row[0], (-1, 2))
            ]
            value.append(level(x, s, i, moves, law, a[3]))
        n += 1
        gain = value[0] - value[1]
        lower += gain < -1e-5
        higher += gain > 1e-5
        if abs(gain) > 1e-5:
            print(round(gain, 5), a[1], "->", b[1], a[3:])
    print("fits", n, "lower", lower, "higher", higher, "seconds", took)


def level(x, s, i, moves, law, clock):
    """Minus the log-likelihood of the ``law`` of each move."""
    from surpyval.multistate.panel import _check_panel, _transition_matrix

    tm = _transition_matrix(moves)
    data = _check_panel(x, s, i, None, None, tm, None, None, None)
    model = sp.ParametricPanelMultiState
    lik = model._likelihood(data, [sp.Weibull] * len(law), clock)
    if clock == "forward":
        lik.plan(law)
    return float(lik.neg_ll(law))


if __name__ == "__main__":
    main()
