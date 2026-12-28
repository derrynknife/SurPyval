"""Misclassified states: every start's end, its cost, and where it is after a
few steps, saved for `hidden_read.py` to compare rules with. Arguments: seed,
seconds, regime (second, mixed, first), file."""

import sys, time, warnings, pickle
import numpy as np
from surpyval import PanelMultiState as M
from surpyval.multistate import panel
from surpyval.univariate.parametric.fitters import preconditioned_bfgs

sys.path.insert(0, ".")
from surpyval.tests.multistate._misclassified import simulate

warnings.simplefilter("ignore")
seed, secs, regime, out = (
    int(sys.argv[1]),
    float(sys.argv[2]),
    sys.argv[3],
    sys.argv[4],
)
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


class Stop(Exception):
    pass


def catch(lik, th0, *a):
    kept.update(lik=lik, th0=np.array(th0))
    raise Stop


panel._searched = catch
sets = []
t0 = time.time()
k = -1
while time.time() - t0 < secs:
    k += 1
    units = int(rng.choice([15, 30, 60]))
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
    except Stop:
        pass
    except ValueError:
        continue
    lik, th0 = kept["lik"], kept["th0"]
    P = lik.engine.layout.P
    own = np.random.default_rng([seed, k])
    starts = {}
    for slow in ("", "slow"):
        for name, flip in (("", ()), ("0", (0,)), ("1", (1,)), ("01", (0, 1))):
            th = th0.copy()
            for j in flip:
                th[P + j] *= -1
            if slow:
                th[:P] -= 1.5
            starts[slow + name] = th
    for r in range(4):
        starts[f"r{r}"] = np.r_[
            th0[:P] + own.normal(0, 1.5, P), own.normal(0, 2, th0.size - P)
        ]
    row = {}
    for name, th in starts.items():
        rec = []
        for steps in (8, 20):
            c = calls[0]
            at = (
                panel._scoring(lik, th, steps)[0]
                if np.isfinite(lik.fun(th))
                else th
            )
            rec += [lik.fun(at), calls[0] - c]
        c = calls[0]
        res = preconditioned_bfgs(
            lik.fun,
            panel._scoring(lik, th, 10)[0],
            jac=lik.jac,
            floor=1.0,
            obj_scale=lik.n_obs,
        )
        end = np.asarray(res.x)
        rec += [lik.fun(end), calls[0] - c, np.abs(end).max()]
        row[name] = rec
    c = calls[0]
    end = real(lik, th0)
    row["today"] = [0, 0, 0, 0, lik.fun(end), calls[0] - c, np.abs(end).max()]
    sets.append(row)
    pickle.dump(sets, open(out, "wb"))
print(regime, len(sets))
