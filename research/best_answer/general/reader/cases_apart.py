"""The cases' proofs against likelihoods written apart from them, on small and awkward samples."""

import sys

sys.path[:0] = [".", "research/best_answer/general"]
import numpy as np, time, collections
from scipy.optimize import minimize
from scipy.special import gammaln
import cases

np.seterr(all="ignore")
which, T = sys.argv[1], float(sys.argv[2])
t0 = time.time()
cnt = collections.Counter()
worst = -np.inf
s = 0


def climb(f, P, k=5):
    v = np.array([f(p) for p in P])
    v[~np.isfinite(v)] = -np.inf
    b = -np.inf
    for i in np.argsort(v)[::-1][:k]:
        if not np.isfinite(v[i]):
            continue
        q = minimize(
            lambda z: -f(z) if np.isfinite(f(z)) else 1e300,
            P[i],
            method="Nelder-Mead",
            options=dict(xatol=1e-10, fatol=1e-13, maxiter=2500),
        )
        b = max(b, -q.fun, v[i])
    return b


while time.time() - t0 < T:
    r = np.random.default_rng([401, s])
    s += 1
    if which == "kijima":
        x = []
        it = []
        c = []
        for i in range(int(r.integers(1, 4))):
            n = int(r.integers(1, 6))
            g = np.round(r.weibull(r.uniform(0.6, 2.5), n) * 5 + 0.1, 1)
            a = np.cumsum(g)
            x += list(a)
            it += [i] * n
            c += [0] * (n - 1) + [int(r.random() < 0.5)]
        x, it, c = map(np.array, (x, it, c))
        f1 = np.r_[True, it[1:] != it[:-1]]
        pr = np.where(f1, 0, np.r_[0, x[:-1]])
        g = x - pr
        F = c == 0
        N = F.sum()
        if N < 2 or f1.all():
            continue

        def L(z):
            q, b = np.exp(z[0]), np.exp(z[1])
            u = q * pr + g
            S = (
                np.sum(
                    np.where(
                        pr > 0,
                        u**b
                        * -np.expm1(b * np.log1p(-np.where(pr > 0, g / u, 0))),
                        u**b,
                    )
                )
                if q > 0
                else np.sum(u**b)
            )
            return (
                N * np.log(N / S)
                - N
                + N * z[1]
                + (b - 1) * np.sum(np.log(u[F]))
            )

        try:
            o = cases.kijima_one(x, it, c)
        except Exception as e:
            cnt["ERR " + type(e).__name__ + str(e)[:50]] += 1
            continue
        if o["status"] == "proven":
            q, al, b = o["params"]
            fit = L([np.log(q) if q > 0 else -800, np.log(b)])
            top = climb(
                L,
                np.c_[
                    r.uniform(-12, 60, 1500) * r.choice([0.2, 1], 1500),
                    r.normal(0, 1.5, 1500),
                ],
            )
    elif which == "goel":
        k = int(r.integers(1, 4))
        st = np.where(r.random(k) < 0.5, 0, np.round(r.uniform(0, 4, k), 1))
        e = st + np.round(r.uniform(2, 10, k), 1)
        ev = np.concatenate(
            [
                np.round(
                    a
                    + (b - a)
                    * r.beta(1, r.uniform(0.8, 3), int(r.integers(1, 6))),
                    1,
                )
                for a, b in zip(st, e)
            ]
        )
        C = [(st[0], e[0], int(r.integers(1, 5)))] if r.random() < 0.4 else []
        w = e - st
        N = ev.size + sum(q[2] for q in C)

        def L(z):
            b = np.exp(z[0])
            W = np.sum(np.exp(-b * st) * -np.expm1(-b * w))
            return (
                N * z[0]
                - b * ev.sum()
                - ev.size * 0
                - N * np.log(W)
                - sum(
                    n * (b * l + z[0] - np.log(-np.expm1(-b * (h - l))))
                    for l, h, n in C
                )
            )

        o = cases.goel_okumoto(ev, st, e, C)
        if o["status"] == "proven" and o["params"][1] > 0:
            fit = L([np.log(o["params"][1])])
            top = climb(L, r.uniform(-9, 6, (400, 1)))
        elif o["status"] == "proven":
            cnt["proven at b=0, exists " + str(o["exists"])] += 1
            fit = L([np.log(1e-7)])
            top = climb(L, r.uniform(-9, 6, (400, 1)))
    else:
        G = int(r.integers(2, 6))
        m = r.integers(1, 5, G)
        gr = np.repeat(np.arange(G), m)
        x = np.round(
            r.weibull(1.5, gr.size)
            * 10
            * np.exp(r.normal(size=G) * r.uniform(0, 1.2))[gr]
            + 0.2,
            1,
        )
        c = (r.random(gr.size) < 0.3) * 1
        if (c == 0).sum() < 3:
            continue
        D = np.array([np.sum((gr == i) & (c == 0)) for i in range(G)])
        lx = np.log(x)

        def L(z):
            la, b, th = z[0], np.exp(z[1]), np.exp(z[2])
            H = np.exp(b * (lx - la))
            A = np.bincount(gr, H)
            fr = (
                np.sum(
                    gammaln(D + 1 / th)
                    - gammaln(1 / th)
                    + D * z[2]
                    - (D + 1 / th) * np.log1p(th * A)
                )
                if th > 1e-7
                else -A.sum()
            )
            return fr + np.sum((np.log(b) + (b - 1) * lx - b * la)[c == 0])

        try:
            o = cases.weibull_gamma_frailty(x, c, gr)
        except Exception as e:
            cnt["ERR " + type(e).__name__ + str(e)[:50]] += 1
            continue
        if o["status"] == "proven":
            a, b, th = o["params"]
            fit = L([np.log(a), np.log(b), np.log(th) if th > 0 else -40])
            top = climb(
                L,
                np.c_[
                    r.normal(np.mean(lx), 2, 900),
                    r.normal(0.3, 0.8, 900),
                    r.uniform(-9, 4, 900),
                ],
                3,
            )
    cnt[o["status"], o.get("why", ""), str(o.get("exists"))] += 1
    if o["status"] == "proven":
        worst = max(worst, top - fit)
        if top - fit > 1.1e-6 and not (
            which == "goel" and o["params"][1] == 0
        ):
            print("BAD", s - 1, top - fit, o["params"], o["gap"])
print(which, s, dict(cnt), "highest found above a proven fit", worst)
