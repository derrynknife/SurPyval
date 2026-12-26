"""Where the time of a panel fit goes: the first search, the further starts,
and the proof; and which start found a higher answer. Works on dev too, for the
whole. Arguments: kind (back, covariate, shapes, wrong), seed, fits, clock."""

import collections
import sys
import time
import warnings

import numpy as np

import surpyval as sp
from surpyval.multistate import panel, parametric_panel

warnings.simplefilter("ignore")
MOVES = [("a", "b"), ("b", "a"), ("a", "d"), ("b", "d")]
SPENT: dict = collections.Counter()


def timed(owner, name, label):
    real = owner.__dict__.get(name) if isinstance(owner, type) else None
    real = real if real is not None else getattr(owner, name, None)
    if real is None:
        return
    inner = real.__func__ if isinstance(real, classmethod) else real

    def wrapped(*args, **kwargs):
        began = time.perf_counter()
        try:
            return inner(*args, **kwargs)
        finally:
            SPENT[label] += time.perf_counter() - began

    new = classmethod(wrapped) if isinstance(real, classmethod) else wrapped
    setattr(owner, name, new)


def sample(rng, kind):
    x, s, i, Z = [], [], [], []
    beta = 0.5 if kind == "covariate" else 0.0
    wrong = 0.15 if kind == "wrong" else 0.0
    for k in range(int(rng.integers(8, 30))):
        z = rng.normal()
        rate = 0.6 * np.exp(beta * z)
        state, t = int(rng.random() < 0.3), rng.exponential(1 / rate)
        for v in np.cumsum(np.r_[0, rng.uniform(0.5, 1.5, 4)]):
            while state < 2 and t <= v:
                state = 2 if rng.random() < 0.3 else 1 - state
                t += rng.exponential(1 / rate)
            seen = 1 - state if state < 2 and rng.random() < wrong else state
            x.append(v)
            s.append("abd"[seen])
            i.append(k)
            Z.append([z])
    return x, Z, s, i


def fitted(kind, data, clock):
    x, Z, s, i = data
    if kind == "covariate":
        return sp.PanelMultiStateRegression.fit(x, Z, s, i, transitions=MOVES)
    if kind == "shapes":
        return sp.ParametricPanelMultiState.fit(
            x, s, i, transitions=MOVES, dist=sp.Weibull, clock=clock
        )
    if kind == "wrong":
        return sp.PanelMultiState.fit(
            x,
            s,
            i,
            transitions=MOVES,
            misclassification=[("a", "b"), ("b", "a")],
            initial_probabilities="estimate",
        )
    return sp.PanelMultiState.fit(x, s, i, transitions=MOVES)


def main():
    kind, seed, fits = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    clock = sys.argv[4] if len(sys.argv) > 4 else "forward"
    timed(panel, "_second_look", "further (faster rates)")
    timed(panel, "_highest_of", "further (all of these)")
    timed(panel._PanelMultiStateBase, "_proven_gap", "proof")
    if hasattr(parametric_panel, "_constant_rates"):
        timed(parametric_panel._constant_rates, "panel_gap", "proof")
    base = parametric_panel._PanelFit
    real = base.__dict__["_search"].__func__
    ends: list = []

    def search(cls, *args, **kwargs):
        began = time.perf_counter()
        joint = real(cls, *args, **kwargs)
        ends.append((joint.neg_ll, joint.maximum, time.perf_counter() - began))
        return joint

    base._search = classmethod(search)
    if hasattr(panel, "_highest_of"):
        higher = panel._Usual.better

        def better(self, end, best):
            taken = higher(self, end, best)
            SPENT["higher ends taken" if taken else "passed over"] += 1
            return taken

        panel._Usual.better = better
    rng, total, said = np.random.default_rng(seed), 0.0, collections.Counter()
    for _ in range(fits):
        data = sample(rng, kind)
        ends.clear()
        began = time.perf_counter()
        try:
            said[fitted(kind, data, clock).maximum] += 1
        except ValueError:
            said["refused"] += 1
        total += time.perf_counter() - began
        if len(ends) == 2:
            SPENT["first search"] += ends[0][2]
            SPENT["second search"] += ends[1][2]
            gain = ends[0][0] - ends[1][0]
            if gain > 1e-4:
                SPENT[f"second higher, first said {ends[0][1]}"] += 1
            else:
                SPENT[f"second not higher, first said {ends[0][1]}"] += 1
    print(kind, clock, "fits", fits, "seconds", round(total, 1), dict(said))
    for name, value in SPENT.items():
        print("   ", name, round(value, 2))


if __name__ == "__main__":
    main()
