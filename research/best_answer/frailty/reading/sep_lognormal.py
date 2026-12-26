"""Separated data, lognormal Cox frailty: is the Laplace likelihood's supremum at an endless coefficient?"""

import warnings, numpy as np
from scipy.optimize import minimize

warnings.simplefilter("ignore")
import surpyval as sp


def lap(beta, s, x, z, c, g, G):
    f = [i for i in range(len(x)) if c[i] == 0]
    R = [x >= x[i] for i in f]
    E = np.eye(G)[g]
    b = np.zeros(G)

    def parts(b):
        eta = beta * z + b[g]
        v = 0
        gr = np.zeros(G)
        H = np.zeros((G, G))
        for i, r in zip(f, R):
            m = eta[r].max()
            w = np.exp(eta[r] - m)
            S = w.sum()
            p = w / S
            v += eta[i] - m - np.log(S)
            mu = p @ E[r]
            gr += E[i] - mu
            H += (E[r] * p[:, None]).T @ E[r] - np.outer(mu, mu)
        return v - b @ b / (2 * s * s), gr - b / s**2, H

    v, gr, H = parts(b)
    for _ in range(100):
        d = np.linalg.solve(H + np.eye(G) / s**2, gr)
        t = 1.0
        while True:
            q = parts(b + t * d)
            if q[0] >= v - 1e-13 or t < 1e-10:
                break
            t /= 2
        b = b + t * d
        v, gr, H = q
        if abs(t * d).max() < 1e-11:
            break
    return v - 0.5 * np.linalg.slogdet(np.eye(G) + s * s * H)[1]


rng = np.random.default_rng(1)
ref = tot = inner = 0
S = np.r_[1e-4, np.geomspace(0.05, 60, 40)]
B = np.r_[np.arange(-6, 12.1, 0.5), 30.0]
while tot < 40:
    n = int(rng.integers(5, 9))
    G = int(rng.integers(2, 4))
    x = np.arange(1.0, n + 1)
    c = (rng.random(n) < 0.4) * 1
    z = rng.integers(0, 3, n) * 1.0
    g = rng.integers(0, G, n)
    if len(np.unique(g)) < G or (c == 0).sum() < 2:
        continue
    ok = [z[i] >= z[x >= x[i]].max() for i in range(n) if c[i] == 0]
    st = [z[x >= x[i]].min() < z[i] for i in range(n) if c[i] == 0]
    if not (all(ok) and any(st)):
        continue
    tot += 1
    T = np.array([[lap(b, s, x, z, c, g, G) for s in S] for b in B])
    end = T[-1].max()
    best = T[:-1].max()
    try:
        m = sp.CoxFrailty.fit(
            x, Z=z[:, None], c=c, groups=g, family="lognormal"
        )
        r = (m.maximum, m.maximum_exists, round(float(m.beta[0]), 2))
    except Exception as e:
        r = type(e).__name__
        ref += 1
    if best > end + 1e-6:
        inner += 1
        k = np.unravel_index(T[:-1].argmax(), T[:-1].shape)
        print(
            "INNER best",
            round(best, 5),
            "end",
            round(end, 5),
            "beta",
            B[k[0]],
            "sd",
            round(S[k[1]], 3),
            r,
            list(z),
            list(c),
            list(g),
        )
print("cases", tot, "refused", ref, "inside is higher", inner)
