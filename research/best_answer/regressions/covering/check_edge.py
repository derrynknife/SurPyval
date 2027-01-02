"""Theorem 11 against the search: small data where every unit entered late, exact failures (and running units), and the
slope at the best law at the edge."""

import collections, numpy as np
from scipy.optimize import linprog, minimize
from surpyval.utils.covering_laws import LAWS
import surpyval.utils.covering_proof as P

np.seterr(all="ignore")
T = collections.Counter()
for seed in range(160):
    rng = np.random.default_rng([seed, 8])
    n = 6
    name = ("cloglog", "probit")[seed % 2]
    x = np.r_[0, 0, 1, 1, rng.integers(0, 2, n - 4)].astype(float)
    X = np.c_[np.ones(n), x]
    s = np.round(rng.uniform(0.2, 0.9, n), 2)
    l = np.round(s * rng.uniform(0.1, 0.95, n), 3)
    l = np.minimum(l, s - 0.01)
    e = s.copy()
    r = np.full(n, np.inf)
    if name == "probit":
        k = rng.random(n) < 0.5
        r[k] = np.round(s[k] + rng.uniform(0.02, 0.5, k.sum()), 2)
    else:
        k = rng.random(n) < 0.3
        k[[0, 2]] = False
        e[k] = np.inf
    A = []
    b = []
    for i in range(n):
        A.append(-X[i])
        b.append(-s[i])
        if e[i] < r[i]:
            A.append(X[i])
            b.append(e[i])
    one = (
        linprog(
            np.zeros(2),
            A_ub=np.array(A),
            b_ub=np.array(b),
            bounds=(None, None),
        ).status
        == 0
    )
    # condition 1: kappa with x'k<=0 all, >=0 for ends inside
    C = [-1.0 * -X[i] for i in range(n)] + [
        -X[i] for i in range(n) if e[i] < r[i]
    ]
    bad = False
    for sg in (1, -1):
        for j in range(n):
            q = linprog(
                sg * X[j],
                A_ub=np.array(C),
                b_ub=np.zeros(len(C)),
                bounds=(-1, 1),
            )
            bad |= q.fun < -1e-9
    law = LAWS[name](X, l, s, e, r, np.ones(n))
    f = lambda k: -law.value(np.r_[k, 1e-9 if name == "probit" else 0.0])[0]
    best = min(
        (
            minimize(
                lambda k: (lambda v: v if np.isfinite(v) else 1e9)(f(k)),
                k0,
                method="Nelder-Mead",
                options=dict(xatol=1e-9, fatol=1e-12, maxiter=4000),
            )
            for k0 in ([1.0, 0.0], [3.0, 0.0], [-1.0, 0.5])
        ),
        key=lambda o: o.fun,
    )
    at = lambda b: law.value(np.r_[best.x, b])[0]
    slope = (at(2e-6) - at(1e-6)) / 1e-6 if best.fun < 1e8 else np.inf
    say = "exists" if not one and not bad and slope > 0 else "none"
    c = P.cover(law, np.array([1.0, 0.0, 1.0]), True, 20000)
    got = (
        "proven"
        if c.proven
        else (
            "none proven"
            if c.none
            else (
                "to the edge"
                if c.at[-1] < 1e-3
                else "runs off" if np.abs(c.at).max() > 100 else "open"
            )
        )
    )
    T[name, say, got] += 1
for k in sorted(T):
    print(k, T[k])
