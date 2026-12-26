"""A dependence that follows one covariate (Frank, Gaussian), rows seen in
both or one censored: proofs against a grid and a search written here."""

import sys, time, warnings
import numpy as np

sys.path.insert(0, sys.path[0])
import two
from scipy.optimize import minimize
from scipy.special import ndtri, log_ndtr
import surpyval.multivariate as M
from surpyval.multivariate.parametric.copula import _proof_dependence as D

warnings.simplefilter("ignore")
np.seterr(all="ignore")


def lc(name, e, u, v, cv):
    if name == "Gaussian":
        r = np.tanh(e)
        a, b = ndtri(u), ndtri(v)
        s = 1 / np.cosh(e)
        return np.where(
            cv == 0,
            -np.log(s)
            - (
                np.sinh(e) ** 2 * (a * a + b * b)
                - 2 * a * b * np.sinh(e) * np.cosh(e)
            )
            / 2,
            log_ndtr((r * a - b) / s),
        )
    V = np.where(e < 0, 1 - v, v)
    t = np.maximum(abs(e), 1e-9)
    m = np.minimum(u, V)
    n = np.maximum(u, V)
    r = np.exp(-t * (n - m)) - np.exp(-t * n) - np.exp(-t * (1 - m))
    lD = -t * m + np.log1p(r)
    c = np.log(t) + np.log(-np.expm1(-t)) - t * (u + V) - 2 * lD
    h = np.exp(-t * u - lD) * -np.expm1(-t * V)
    p = np.where(e < 0, h, 1 - h)
    return np.where(cv == 0, c, np.log(p))


name = sys.argv[1]
fam = getattr(M, name)
rng = np.random.default_rng([int(sys.argv[2]), 5])
t0 = time.time()
st = dict(n=0, proven=0, moved=0, mp=0, exists=0)
while time.time() - t0 < float(sys.argv[3]):
    N = int(rng.choice([4, 6, 12, 40]))
    w = np.column_stack([np.ones(N), np.round(rng.normal(size=N), 2)])
    g = (
        rng.normal(size=2)
        * rng.choice([0.3, 1.0])
        * (4 if name == "Frank" else 1)
    )
    r = np.tanh(w @ g / (4 if name == "Frank" else 1))
    z = rng.standard_normal((N, 2))
    z[:, 1] = r * z[:, 0] + np.sqrt(1 - r * r) * z[:, 1]
    U = two.ndtr(z)
    if rng.random() < 0.3:
        U = np.clip(np.round(U, 1), 0.1, 0.9)
    cv = (rng.random(N) < rng.choice([0, 0.3])).astype(int)
    n = rng.choice([1.0, 1, 3], N)
    st["n"] += 1
    f = lambda b: (lambda q: q if np.isfinite(q) else 1e300)(
        -float(n @ lc(name, w @ b, U[:, 0], U[:, 1], cv))
    )
    k = 40 if name == "Frank" else 4
    best = None
    G = [
        np.array([a, b])
        for a in np.linspace(-k, k, 21)
        for b in np.linspace(-k, k, 21)
    ]
    G = sorted(G + [g], key=f)[:5]
    for b in G:
        o = minimize(
            f,
            b,
            method="Nelder-Mead",
            options=dict(xatol=1e-9, fatol=1e-12, maxiter=2000),
        )
        best = o if best is None or o.fun < best.fun else best
    if abs(best.x).max() > 1e4:
        continue
    one = lambda u, c: dict(
        c=c,
        u=u,
        ulo=u,
        uhi=u,
        ul=0 * u,
        ur=0 * u + 1,
        has_trunc=False,
        logf=0 * u,
    )
    d = [one(U[:, 0], 0 * cv), one(U[:, 1], cv)]
    for drop in (0, 2e-6, 1e-3):
        x = best.x
        if drop:
            v = rng.standard_normal(2)
            a, b = 0.0, 1e-7
            while f(x + b * v) < best.fun + drop:
                b *= 2
            for _ in range(50):
                m = (a + b) / 2
                if f(x + m * v) < best.fun + drop:
                    a = m
                else:
                    b = m
            x = x + b * v
            st["moved"] += 1
        q = D.prove(fam, d, n, w, x)
        st["exists"] += (not drop) and bool(q.exists)
        if q.short_by is None:
            continue
        st["proven" if not drop else "mp"] += 1
        if f(q.entries) > best.fun + q.short_by + 1e-8 * (1 + abs(best.fun)):
            print(
                "FALSE",
                drop,
                U.tolist(),
                cv,
                w[:, 1],
                n,
                best.x,
                best.fun,
                q,
                f(q.entries),
            )
print(name, st, round(time.time() - t0))
