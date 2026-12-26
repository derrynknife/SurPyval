"""Arithmetic checks of how_many_peaks.md, theorems 4 and 5 (not evidence)."""
import numpy as np
np.seterr(all="ignore")
def turns(p):
    d = np.sign(np.diff(p)); i = np.arange(1, len(p) - 1)
    return i[(d[:-1] > 0) & (d[1:] < 0)], i[(d[:-1] < 0) & (d[1:] > 0)]
print("Theorem 5: LogNormal, exact failures only")
kappa, A, place = 0.2, [1.0, 0.2, 0.05], [1.0, 4.5]
for eps in (0.05, 0.02, 0.005):
    share = np.r_[eps * A[2], eps * (A[1] - A[2]), eps * (A[0] - A[1]), [(1 - eps * A[0]) / 2] * 2]
    logd = np.r_[-np.inf, -place[1] / eps, -place[0] / eps, [-(kappa / eps) ** .5, (kappa / eps) ** .5]]
    Q = np.linspace(0.02, 18, 200001); y = np.logaddexp(logd[:, None], -Q / eps)
    m = share @ y; P = -m - .5 * np.log(share @ (y - m) ** 2)
    a, b = turns(P); print(" eps", eps, "ages", np.exp(logd), "peaks at Q", Q[a].round(3), "dips", Q[b].round(3))
print("Theorem 4: running units before the first failure")
def solve(law, terms, a, b):
    """max over (a, b) of sum n * term(a + b y); terms (kind, y, n)"""
    def ev(a, b):
        f = 0.; g = np.zeros(2); H = np.zeros((2, 2))
        for k, y, n in terms:
            z = a + b * y; e = np.exp(z); G = e / (1 + e)
            if law == "Weibull": v, d1, d2 = (z - e, 1 - e, -e) if k == 0 else (-e, -e, -e)
            else: v, d1, d2 = (z - 2 * np.log1p(e), 1 - 2 * G, -2 * G * (1 - G)) if k == 0 else (-np.log1p(e), -G, -G * (1 - G))
            if k == 0: v = v + np.log(b) - y
            f += n @ v; g += [n @ d1, n @ (d1 * y)]
            H += [[n @ d2, n @ (d2 * y)], [n @ (d2 * y), n @ (d2 * y * y)]]
            if k == 0: g[1] += n.sum() / b; H[1, 1] -= n.sum() / b**2
        return f, g, H
    f, g, H = ev(a, b)
    for _ in range(100):
        st = np.linalg.solve(-H, g); s = 1.
        if st @ g < 1e-28: break
        while b + s * st[1] <= 0 or not ev(a + s * st[0], b + s * st[1])[0] >= f - 1e-15: 
            s /= 2
            if s < 1e-12: return f, a, b
        a += s * st[0]; b += s * st[1]; f, g, H = ev(a, b)
    return f, a, b
for law in ("Weibull", "LogLogistic"):
    eps = 0.1; d = np.array([0., 1., 2., 3., 4.]); n = np.r_[eps, [(1 - eps) / 4] * 4]
    def prof(v, units=(), mass=()):
        t = [(0, np.log(d + v), n)]
        w = [(v - u, m) for u, m in zip(units, mass) if v > u]
        if w: t.append((1, np.log([x for x, _ in w]), np.array([m for _, m in w])))
        return solve(law, t, -2., 1.5)
    q = np.linspace(-1, 60, 1200); p = np.array([prof(np.exp(-s))[0] for s in q]); pk, dp = turns(p)
    lo, hi = np.exp(-q[dp[0] + 1]), np.exp(-q[dp[0] - 1])
    for _ in range(100):
        a, b = lo + (hi - lo) * .382, lo + (hi - lo) * .618
        lo, hi = (lo, b) if prof(a)[0] < prof(b)[0] else (a, hi)
    vs = (lo + hi) / 2; f0, a0, b0 = prof(vs); h = 1e-3 * vs; c = (prof(vs + h)[0] - 2 * f0 + prof(vs - h)[0]) / h**2
    th = 0.01 * vs; F = lambda x, X, S: .5 * x * x - sum(s * np.maximum(x - u, 0) ** b0 for u, s in zip(X, S))
    X, S, x = [], [], np.linspace(0, 40, 40001)
    for l in range(4):   # each unit where the function rises, heavy enough to turn it
        f = F(x, X, S); up = np.flatnonzero(np.diff(f) < 0); u = 1. if l == 0 else x[up[-1]] + 1.
        X.append(u); S.append(1.3 * (F(u + 1, X[:-1], S) - F(u, X[:-1], S)))
    want = len(turns(F(np.linspace(0, X[-1] + 1, 4001), X, S))[0])
    mass = [s * c * th ** (2 - b0) / np.exp(a0) for s in S]; units = [vs + th * u for u in X]
    v = vs + th * np.linspace(0.01, X[-1] + 1, 4001); P = np.array([prof(s, units, mass)[0] for s in v])
    print(" ", law, "dip at v = %.4g, shape there %.4f; limit has %d peaks in this range, the likelihood" % (vs, b0, want), len(turns(P)[0]), "; units at (v - dip)/theta", np.round(X, 2), "masses", np.round(mass, 5), "peaks at", ((v[turns(P)[0]] - vs) / th).round(2))
