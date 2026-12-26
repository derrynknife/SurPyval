"""Running units do not bend the flat LogNormal's likelihood, so what a step
promises does not bound their part of the slope.  Failures at z = 0 and z = h,
units still running at z = 1 and z = -1 whose pulls on b cancel: b is known by
h alone.  The true top is Newton's in 60 digits, on the very numbers of Seen.
python runs.py SEEDS"""
import sys, numpy as np, mpmath as mp
import surpyval.utils.windowed_maximum_proof as W
from surpyval.utils.windowed_maximum_proof import Seen
np.seterr(all="ignore"); mp.mp.dps = 60; INF = np.inf; M = mp.mpf
def true(S, on, k):
    """Slope share at the exact top, units `on` running with a rate above 0."""
    X = [[M(float(a)) for a in x] for x in S.X]; p = S.X.shape[1]
    n, s, l = ([M(float(a)) for a in v] for v in (S.n, S.s, S.l)); ex = S.exact
    k = mp.matrix([M(float(a)) for a in k])
    for _ in range(60):
        g = mp.zeros(p, 1); H = mp.zeros(p, p)
        for i in range(len(n)):
            if not (ex[i] or on[i]): continue
            e = sum(X[i][j] * k[j] for j in range(p)); d = (1 / e if ex[i] else 0) - (s[i] - l[i])
            for a in range(p):
                g[a] += n[i] * d * X[i][a]
                if ex[i]:
                    for b in range(p): H[a, b] += n[i] / e**2 * X[i][a] * X[i][b]
        d = mp.lu_solve(H, g); k += d
        if mp.norm(d) < M(10)**-45: break
    up = dn = M(0); eta = []
    for i in range(len(n)):
        e = sum(X[i][j] * k[j] for j in range(p)); eta.append(float(e))
        if not (ex[i] or on[i]): continue
        if ex[i]: up += n[i] * (s[i] / e + 1 / e**2)
        dn += n[i] * ((s[i]**2 - l[i]**2) / 2 + (s[i] - l[i]) / e)
    return float((up - dn) / (up + dn)), eta
if __name__ == "__main__":
    out = []; got = 0
    for seed in range(int(sys.argv[1])):
        r = np.random.default_rng([seed, 73]); h = 10.0**-r.uniform(3, 6.5); m = int(r.integers(1, 4))
        lr = r.integers(0, 5) / 10; wr = r.integers(1, 5) / 10
        l0 = r.integers(0, 4) / 10; w0 = r.integers(1, 3) / 10
        # pulls: n0(1/e0 - w0) = 2 wr, e_h = 1/w_h ; b = (e_h - e0)/h = c
        need = w0 + 2 * wr / m; c = r.uniform(-.8, .8) / need
        wh = 1 / (1 / need + c * h)
        if wh > 1: lh, sh = 0., wh
        else: lh, sh = 0., wh
        s = np.r_[np.full(m, l0 + w0), np.full(m, sh), lr + wr, lr + wr]; l = np.r_[np.full(m, l0), np.full(m, lh), lr, lr]
        q = s.max(); s, l = s / q, l / q
        z = np.r_[np.zeros(m), np.full(m, h), 1., -1.]; z = (z - z.mean()) / z.std()
        f = np.r_[np.ones(2 * m, bool), False, False]
        S = Seen(s, np.where(f, s, INF), l, np.full(s.size, INF), np.c_[np.ones(s.size), z], np.ones(s.size), 1e-10, 0.)
        a = W._flat_probit(S)
        if a is None or a[1] is None: continue
        k = getattr(a[1], 'k', a[1]); g, clear = W._slope(S, "probit", k); eta = S.X @ k; on = (eta > 0) & ~f
        t, e = true(S, on, k)
        if not clear or not np.array_equal((np.array(e) > 0)[~f], on[~f]): continue
        got += 1; out.append((abs(g - t), seed, h, t, g))
    out.sort(reverse=True); print("answered", got, "off by > 1e-8:", sum(o[0] > 1e-8 for o in out), "> 1e-6:", sum(o[0] > 1e-6 for o in out), "wrong side beyond 1e-8:", sum((o[4] > 1e-8) & (o[3] < 0) for o in out))
    for o in out[:10]: print("off %.2g seed %d h %.2g true %.8g got %.8g" % o)
