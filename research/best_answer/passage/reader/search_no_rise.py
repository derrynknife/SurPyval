import numpy as np, sys
from scipy.special import log_ndtr
from scipy.optimize import linprog

np.seterr(all="ignore")
from inverse_gaussian import logs

T = 10.0 ** np.linspace(-1.6, 3, 24)
n = len(T)
ix = [(i, j) for i in range(n) for j in range(i + 1, n)]


def rows(p, m, kind):
    a, b = logs(p, m, T)
    o = [a, b]
    if "i" in kind:
        o.append(
            np.array(
                [
                    (
                        a[j] + np.log(-np.expm1(a[i] - a[j]))
                        if a[j] < -0.7
                        else b[i] + np.log(-np.expm1(b[j] - b[i]))
                    )
                    for i, j in ix
                ]
            )
        )
    if "e" in kind:
        o.append(np.log(p) - (p - m * T) ** 2 / 2 / T)
    return np.concatenate(o)


nm = [("F", t) for t in T] + [("S", t) for t in T]
for kind in ("", "i", "e", "ie"):
    N = (
        nm
        + ([("I", T[i], T[j]) for i, j in ix] if "i" in kind else [])
        + ([("E", t) for t in T] if "e" in kind else [])
    )
    base = rows(1.0, 0.0, kind)
    h = 1e-4
    dp = (rows(np.exp(h), 0, kind) - rows(np.exp(-h), 0, kind)) / 2 / h
    dm = (rows(1, h, kind) - rows(1, 0, kind)) / h - 0
    dm = 2 * (rows(1, h / 2, kind) - base) / (h / 2) - dm if True else dm
    best = (-9,)
    for lp in np.linspace(-1.5, 4, 23):
        for lm in np.linspace(-5, 4, 28):
            d = rows(np.exp(lp), np.exp(lm), kind) - base
            ok = np.isfinite(d) & np.isfinite(dm) & np.isfinite(dp)
            r = linprog(
                -d[ok],
                A_ub=dm[ok][None],
                b_ub=[-1e-3],
                A_eq=np.c_[dp[ok], np.ones(ok.sum())].T,
                b_eq=[0, 1],
            )
            if r.success and -r.fun > best[0]:
                K = [N[i] for i in np.flatnonzero(ok)]
                best = (
                    -r.fun,
                    np.exp(lp),
                    np.exp(lm),
                    [
                        (K[i], round(w, 4))
                        for i, w in enumerate(r.x)
                        if w > 1e-7
                    ],
                )
    print(repr(kind), best, flush=True)
