import numpy as np, sys, time
from scipy import special
from scipy.optimize import minimize

which = sys.argv[1]
rng = np.random.default_rng([21, len(which), ord(which[0])])
t0 = time.time()
n = f = 0


def nbLL(R, S, rows):  # arrays r, log m ; rows (y, tl) y exact given y>=tl
    p = 1 / (1 + np.exp(S) / R)
    L = 0
    for y, t in rows:
        L = (
            L
            + special.gammaln(R + y)
            - special.gammaln(R)
            - special.gammaln(y + 1)
            + R * np.log(p)
            + y * np.log1p(-p)
        )
        if t > 0:
            L = L - np.log(np.maximum(special.betaincc(R, t, p), 1e-300))
    return L


def hyLL3(u, x):
    r = np.exp(np.sort(u))
    r = r * (1 + np.array([0, 1e-6, 2e-6]))
    C = [
        np.prod([r[l] / (r[l] - r[j]) for l in range(3) if l != j])
        for j in range(3)
    ]
    d = sum(C[j] * r[j] * np.exp(-r[j] * x) for j in range(3))
    return np.sum(np.log(np.maximum(d, 1e-300)))


while time.time() - t0 < 80 and f < 3:
    n += 1
    if which == "nb":
        k = int(rng.integers(3, 8))
        t = rng.integers(0, 6, k)
        y = t + rng.integers(0, 10, k)
        rows = list(zip(y.tolist(), t.tolist()))
        lr = np.linspace(-5, 6, 45)
        s = np.linspace(-3, 5, 45)
        R, S = np.meshgrid(np.exp(lr), s, indexing="ij")
        L = nbLL(R, S, rows)
        I = L[1:-1, 1:-1]
        pk = np.ones_like(I, bool)
        for a in (-1, 0, 1):
            for b in (-1, 0, 1):
                if a or b:
                    pk &= I >= L[1 + a : 44 + a, 1 + b : 44 + b]
        P = np.argwhere(pk) + 1
        if len(P) < 2:
            continue
        o = []
        for i, j in P:
            q = minimize(
                lambda v: -nbLL(np.exp(v[0]), v[1], rows),
                [lr[i], s[j]],
                method="Nelder-Mead",
                options=dict(xatol=1e-9, fatol=1e-12, maxiter=3000),
            )
            if (
                -5 < q.x[0] < 6
                and -3 < q.x[1] < 5
                and not any(np.linalg.norm(q.x - z[1]) < 1e-3 for z in o)
            ):
                o.append((-q.fun, q.x))
        if len(o) > 1:
            f += 1
            print(
                rows,
                [(round(a, 6), b.round(4).tolist()) for a, b in o],
                flush=True,
            )
    else:
        k = int(rng.integers(4, 12))
        x = np.round(rng.weibull(rng.uniform(0.6, 2), k) * 3 + 0.05, 2)
        o = []
        for _ in range(8):
            q = minimize(
                lambda u: -hyLL3(u, x),
                -np.log(x.mean()) + rng.normal(1, 1.2, 3),
                method="Nelder-Mead",
                options=dict(xatol=1e-8, fatol=1e-11, maxiter=3000),
            )
            u = np.sort(q.x)
            if (
                np.ptp(u) < 8
                and np.min(np.diff(u)) > 1e-2
                and not any(np.linalg.norm(u - z[1]) < 1e-2 for z in o)
            ):
                o.append((-q.fun, u))
        o.sort(key=lambda z: -z[0])
        if len(o) > 1 and o[0][0] - o[1][0] > 1e-5:
            f += 1
            print(
                x.tolist(),
                [(round(a, 6), b.round(4).tolist()) for a, b in o],
                flush=True,
            )
print(which, n, "samples", f)
