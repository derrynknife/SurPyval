"""What the package says of random destructive tests, against the search of
trial_26.py: python code_26.py SEED SETS (in the package's tree)."""

import sys
import warnings
from collections import Counter

import numpy as np

import trial_26 as T
import surpyval as sp
from surpyval.degradation._destructive_proof import exists

warnings.simplefilter("ignore")
rng = np.random.default_rng(int(sys.argv[1]))
tr = {"linear": lambda t: t, "log": np.log, "sqrt": np.sqrt}
out, small, bad = Counter(), [], []
for k in range(int(sys.argv[2])):
    fam = "WL"[k % 2]
    K = int(rng.integers(2, 6))
    times = np.sort(rng.choice(np.arange(1, 12), K, replace=False)) * 1.0
    x = np.repeat(times, rng.integers(1, 4, K))
    how = ["linear", "linear", "log", "sqrt"][rng.integers(4)]
    phi = tr[how](x)
    s = rng.choice([-1.0, 1.0]) * rng.uniform(0.3, 1.0)
    mu = np.maximum(10 * T.path(phi, 0.5 + s / 2), 0.3)
    w = (
        np.log(rng.exponential(size=len(x)))
        if fam == "W"
        else rng.logistic(size=len(x))
    )
    y = np.maximum(mu * np.exp(w / rng.choice([0.5, 1.5, 4.0, 15.0])), 0.05)
    y = np.round(y, int(rng.integers(0, 3))) + 0.0
    y[y <= 0] = 0.5
    c = rng.choice([0, 0, 0, 1, -1], len(x))
    kind = rng.integers(0, 4)
    if kind in (1, 3):
        c[x == times[-1]] = -1
    if kind in (2, 3):
        c[x == times[0]] = -1
    if rng.random() < 0.15:
        c[(x != times[K // 2]) & (c == 0)] = rng.choice([1, -1])
    if not (c == 0).any():
        continue
    name = {"W": "Weibull", "L": "LogLogistic"}[fam]
    said, why = exists(getattr(sp, name), how, phi, x, y, c)
    n = np.ones(len(x))
    if T.turns(phi, c):
        truth = "none: turn"
    elif T.explained(phi, y, c):
        truth = "none: law"
    else:
        ends = [e for e in (phi.min(), phi.max()) if (c[phi == e] == -1).all()]
        L, at, va, grid = T.best(fam, phi, y, c, n)
        if not ends:
            truth = "one"
        else:
            lim = [T.limit(fam, phi, y, c, n, e) for e in ends]
            M = max(m[0] for m in lim)
            truth = "one" if L > M + 1e-8 * (1 + abs(M)) else "no gain seen"
            if said and truth != "one":
                small.append((L - M, fam, how, x, y, c, lim))
    out[truth, str(said), why[:40]] += 1
    if (truth.startswith("none") and said) or (
        truth == "one" and said is False
    ):
        bad.append(
            (k, truth, said, why, fam, how, x.tolist(), y.tolist(), c.tolist())
        )
for q, v in sorted(out.items()):
    print(v, *q)
print("against:", len(bad), *bad[:5], sep="\n")
print("True and no gain seen:", len(small))
import itertools

left = 0
for g, fam, how, x, y, c, lim in small:
    phi = tr[how](x)
    ends = [e for e in (phi.min(), phi.max()) if (c[phi == e] == -1).all()]
    i = int(np.argmax([m[0] for m in lim]))
    ok = T.lift_gains(
        fam, phi, y, c, np.ones(len(x)), ends[i], lim[i][1], lim[i][3]
    )
    if not ok:
        left += 1
        print("  not shown", fam, how, "b", lim[i][1], "D", lim[i][2], x, y, c)
print("shown in many digits:", len(small) - left)
