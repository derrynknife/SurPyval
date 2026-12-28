"""Theorem 19 and Lemma 5 of docs/proofs/frailty.rst (units inspected) on
random groups, in 60 digits: how near the integral along a shifted line, the
trapezoid rule and the mean next to a variance of 0 come to their limits. The seed
was fixed first. It looks for a mistake in the page; it proves nothing.

    python inspected.py        (about 40 s)
"""

import numpy as np, mpmath as mp

mp.mp.dps = 60
rng = np.random.default_rng([2026122606])


def group():
    H = [mp.mpf(float(v)) for v in rng.exponential(1, rng.integers(0, 3))]
    r = [mp.mpf(float(v)) for v in rng.exponential(1, rng.integers(0, 3))]
    iv = []
    for _ in range(rng.integers(1, 4)):
        a = 0.0 if rng.random() < 0.4 else rng.exponential(0.7)
        iv.append((mp.mpf(a), mp.mpf(a + rng.exponential(1) + 0.05)))
    return H, r, iv


def L(z, g):
    H, r, iv = g
    o = mp.mpf(1)
    for h in H:
        o *= z * h * mp.exp(-z * h)
    for h in r:
        o *= mp.exp(-z * h)
    for a, b in iv:
        o *= mp.exp(-z * a) - mp.exp(-z * b)
    return o


def prior(w, nu, law):
    return (
        mp.exp(nu * (w - mp.exp(w)))
        if law == "gamma"
        else mp.exp(-nu * w * w / 2)
    )


bad = 0
worst = -1e9
err = -1e9
for t in range(24):
    g = group()
    m = len(g[0]) + len(g[2])
    law = ["gamma", "lognormal"][t % 2]
    nu = mp.mpf(float(np.exp(rng.uniform(-3, 5))))
    f = lambda w: L(mp.exp(w), g) * prior(w, nu, law)
    G = [mp.mpf(k) / 20 for k in range(-1200, 240)]
    v = [f(w) for w in G]
    I = sum(v) / 20
    w0 = G[max(range(len(v)), key=lambda k: v[k])]
    for d in (0.4, 1.0):
        M = sum(abs(f(w + 1j * d)) for w in G) / 20
        dl = -mp.log(mp.cos(d))
        lim = (
            (m + nu) * dl
            if law == "gamma"
            else m * dl
            + nu * d * d / 2
            + nu * dl * (max(-w0, 0) + 1 / mp.sqrt(nu))
        )
        worst = max(worst, float(mp.log(M / I) - lim))
    K = m + nu if law == "gamma" else m + nu + nu * max(-w0, 0) + mp.sqrt(nu)
    h = min(mp.mpf(".33") / mp.sqrt(K), mp.mpf(".12"))
    q = lambda h, o=0: h * sum(
        f(w0 + o * h + k * h) for k in range(-int(60 / h), int(12 / h))
    )
    err = max(
        err,
        float(mp.log(abs(q(h, mp.mpf(".5")) / q(h) - 1) + mp.mpf(10) ** -50)),
    )
print(
    "log M/I over its limit, at most",
    worst,
    "; log relative error of the rule, at most",
    err,
    "(claim -44)",
)


# next to 0
def mom(law, th):
    return {
        "gamma": (2 * th**2, 3 * th**2 + 6 * th**3),
        "ig": (3 * th**2, 3 * th**2 + 15 * th**3),
    }[law]


w = -1e9
for t in range(16):
    g = group()
    th = mp.mpf(float(np.exp(rng.uniform(-8, -1))))
    law = ["gamma", "ig", "lognormal"][t % 3]
    nu = 1 / th
    if law == "lognormal":
        F = lambda x: L(mp.exp(x), g)
        D = mp.taylor(F, 0, 4)
        S = lambda k: (mp.mpf(k) / mp.e) ** k if k else mp.mpf(1)

        # e^-z: polys of (z d/dz)^j ; z e^-z likewise
        def sup(p0):
            out = []
            p = dict(p0)
            for j in range(5):
                out.append(sum(abs(c) * S(k) for k, c in p.items()))
                n = {}
                for k, c in p.items():
                    n[k] = n.get(k, 0) + k * c
                    n[k + 1] = n.get(k + 1, 0) - c
                p = {k: c for k, c in n.items() if c}
            return out

        r = sup({0: 1})
        f = sup({1: 1})
        i = [mp.mpf(1)] + [2 * a for a in r[1:]]
        P = [mp.mpf(1)] + [mp.mpf(0)] * 4
        for fac in [f] * len(g[0]) + [r] * len(g[1]) + [i] * len(g[2]):
            P = [
                sum(
                    P[a] * fac[b - a] / mp.factorial(b - a)
                    for a in range(b + 1)
                )
                for b in range(5)
            ]
        M4 = 24 * P[4]
        bound = D[0] + th * D[2] + M4 * 3 * th**2 / 24
        E = mp.quad(
            lambda x: F(x) * mp.exp(-x * x * nu / 2),
            [-12 * mp.sqrt(th) * (1 - k / 10) for k in range(21)],
        ) * mp.sqrt(nu / 2 / mp.pi)
    else:
        F = lambda s: L(s, g)
        D = mp.taylor(F, 1, 4)
        P = [mp.mpf(1)] + [mp.mpf(0)] * 4
        fs = (
            [
                [1 / mp.e] + [h**j * (1 / mp.e + j) for j in range(1, 5)]
                for h in g[0]
            ]
            + [[h**j for j in range(5)] for h in g[1]]
            + [[1] + [b**j for j in range(1, 5)] for a, b in g[2]]
        )
        for fac in fs:
            P = [
                sum(
                    P[a] * fac[b - a] / mp.factorial(b - a)
                    for a in range(b + 1)
                )
                for b in range(5)
            ]
        M4 = 24 * P[4]
        m3, m4 = mom(law, th)
        bound = D[0] + th * D[2] + m3 * D[3] + M4 * m4 / 24
        lp = (
            (
                lambda x: nu * mp.log(nu)
                - mp.loggamma(nu)
                + nu * (x - mp.exp(x))
            )
            if law == "gamma"
            else (
                lambda x: mp.log(nu / 2 / mp.pi) / 2
                - x / 2
                - nu * (mp.cosh(x) - 1)
            )
        )
        a = 14 * mp.sqrt(th) + 1
        E = mp.quad(
            lambda x: F(mp.exp(x)) * mp.exp(lp(x)),
            [-3 * a + k * 4 * a / 40 for k in range(41)],
        )
    w = max(w, float((E - bound) / D[0]))
print("mean over its limit (relative), at most", w)
