"""The package's best path that is 0 at an end (_lifted) against trial_26's."""

import warnings
from collections import Counter

import numpy as np
import trial_26 as T

import surpyval as sp
from surpyval.degradation._destructive_proof import (
    _alpha_exists,
    _lifted,
    law_of,
)

warnings.simplefilter("ignore")
rng = np.random.default_rng(77)
C, worst = Counter(), 0.0
for k in range(6000):
    fam = "WL"[k % 2]
    law = law_of(sp.Weibull if fam == "W" else sp.LogLogistic)
    K = int(rng.integers(3, 6))
    phi = np.repeat(np.sort(rng.uniform(0, 10, K)), rng.integers(1, 5, K))
    b = rng.choice([0.05, 0.3, 1, 5, 100, 1e4])
    w = (
        np.log(rng.exponential(size=len(phi)))
        if fam == "W"
        else rng.logistic(size=len(phi))
    )
    y = (
        phi.max()
        + rng.choice([-1e-3, 0.1, 2.0])
        - phi * rng.choice([1, 0.5])
        + 1e-2
    ) * np.exp(w / b)
    c = rng.choice([0, 0, 1, -1], len(phi))
    if rng.random() < 0.3:
        c[c == 0] = 1
        c[0] = 0
    c[phi == phi.max()] = -1
    if not (c == 0).any() or T.explained(phi, y, c) or T.turns(phi, c):
        continue
    if not np.all(np.isfinite(y)) or y.min() <= 0:
        continue
    got = _lifted(law, phi, y, c, phi.max())
    if got is None:
        C["gave up", b] += 1
        continue
    v, bb, D, al, dec = T.limit(fam, phi, y, c, np.ones(len(phi)), phi.max())
    if dec > 1e-9 or not np.isfinite(D):
        C["mine did not settle"] += 1
        continue
    rel = abs(got[1] / bb - 1)
    z = bb * np.log(y[phi != phi.max()] / al)
    g = T.terms(fam, z, c[phi != phi.max()])[1] / al
    mine = -g.sum() / np.abs(g).sum()
    C[
        "b off" if rel > 1e-5 else "b same",
        "slope off" if abs(mine - got[2]) > 1e-5 else "slope same",
        (
            "sign differs"
            if np.sign(mine) != np.sign(got[2]) and abs(got[2]) > 1e-6
            else "ok"
        ),
    ] += 1
for q, n in sorted(C.items(), key=str):
    print(n, q)
