"""Corollary 1 against the search: small data with two units without a window; whether
a rule explains every row, and whether the search runs off."""

import numpy as np
from surpyval.utils.covering_laws import LAWS
import surpyval.utils.covering_proof as P
from scipy.optimize import linprog


def rule(D):
    X, l, s, e, r, n = D
    A = []
    b = []
    for i in range(len(n)):
        if s[i] > l[i]:
            A.append(-X[i])
            b.append(-s[i])
        if e[i] < r[i]:
            A.append(X[i])
            b.append(e[i])
    return (
        linprog(
            np.zeros(X.shape[1]),
            A_ub=np.array(A),
            b_ub=np.array(b),
            bounds=(None, None),
        ).status
        == 0
    )


import collections

T = collections.Counter()
for seed in range(120):
    rng = np.random.default_rng([seed, 5])
    n = 5
    law = ["logit", "cloglog", "probit"][seed % 3]
    x = np.r_[0, 1, rng.integers(0, 3, n - 2)].astype(float)
    X = np.c_[np.ones(n), x]
    y = np.round(rng.random(n), 1)
    if seed % 2:
        y[:] = 0.2 + 0.3 * x  # a rule for the failures
    l = np.where(rng.random(n) < 0.6, y - 0.15, -np.inf)
    r = np.where(rng.random(n) < 0.6, y + 0.25, np.inf)
    l[:2] = -np.inf
    r[:2] = np.inf
    s = y.copy()
    e = y.copy()
    k = rng.random(n) < 0.3
    k[:2] = False
    e[k] = r[k]
    keep = ~((s == l) & (e == r))
    D = [a[keep] for a in (X, l, s, e, r, np.ones(n))]
    D[1:5] = [(v + 0.2) / 2 for v in D[1:5]]
    ru = rule(D)
    f = P.cover(LAWS[law](*D), np.array([0.0, 0.0, 1.0]), True, 4000)
    T[
        (
            law,
            "rule" if ru else "no rule",
            (
                "proven"
                if f.proven
                else (
                    "none"
                    if f.none
                    else "runs off b>50" if f.at[-1] > 50 else "open"
                )
            ),
        )
    ] += 1
for k in sorted(T):
    print(k, T[k])
