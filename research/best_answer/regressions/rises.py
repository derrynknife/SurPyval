"""python rises.py SEED SECONDS: wherever parts() says that L comes down to its value from above, is L above it along that way? In as many digits as it takes."""
import sys, time, collections
import mpmath as mp, numpy as np, seen as sn, test_seen as ts
from ranges import Rows, inf
def L(D, b, c, link):
    m = mp.mpf; tail = (lambda z: mp.erfc(z/mp.sqrt(2))/2) if link == "probit" else (lambda z: mp.exp(-mp.exp(z))); t = m(0); b = m(b)
    for i in range(len(D.s)):
        u = mp.fsum(m(float(x))*v for x, v in zip(D.X[i], c)); S = lambda v: m(1) if v == -inf else m(0) if v == inf else tail(b*m(float(v))+u); t += mp.log((S(D.s[i])-S(D.e[i]))/S(D.l[i]))
    return t
def sample(rng):          # ages from a short list, so that ranges often only touch
    n = int(rng.integers(3, 9)); p = int(rng.integers(0, 3)); k = int(rng.integers(4, 9)); kind = rng.choice(3, n, p=[.45, .35, .2]); a = np.sort(np.array([rng.choice(k, 3, replace=False) for _ in range(n)]), axis=1).astype(float)
    l = a[:, 0]; s = np.where(kind == 1, l, a[:, 1]); e = np.select([kind == 0, kind == 1], [np.full(n, inf), a[:, 1]], a[:, 2]); new = rng.random(n) < .15; l = np.where(new, -inf, l); s = np.where(new & (kind == 1), -inf, s)
    return Rows(s, e, l, np.column_stack([np.ones(n)]+[rng.integers(0, 2+(k > 6), n) for _ in range(p)]), False)
if __name__ == "__main__":
    rng = np.random.default_rng(int(sys.argv[1])); t = time.time(); T = collections.Counter(); bad = []
    while time.time()-t < float(sys.argv[2]):
        D = sample(rng)
        if np.linalg.matrix_rank(D.X) < D.X.shape[1] or not D.J.any() or not D.R.any(): continue
        for link in ("cloglog", "probit"):
            try:
                if sn.verdict(D, link)[1] == inf: continue
                P = sn.parts(D.unit()[0], link)
            except ValueError: T["not told"] += 1; continue
            U = D.unit()[0]
            for q in P:
                if not q.rises or q.way is None: continue
                if q.name == "gather":
                    w = min(U.s[U.A & np.isfinite(U.l)]-U.l[U.A & np.isfinite(U.l)]); c = q.way(0); d = q.way(1)-c; up = []
                    for r in (4, 8, 16, 32, 64):          # c exactly along the way: b delta + c, and the touching rows' ages as they are
                        b = r/w*(1 if link == "probit" else 1.5); mp.mp.dps = int(60+(b*3)**2/4.6) if link == "probit" else int(60+4*b); mp.mp.dps = min(mp.mp.dps, 12000)
                        # B in the same digits: the pass/fail value at c on the rows that touch
                        cs = [mp.mpf(b)*mp.mpf(float(x))+mp.mpf(float(y)) for x, y in zip(d, c)]; F = (lambda z: mp.erfc(-z/mp.sqrt(2))/2) if link == "probit" else (lambda z: -mp.expm1(-mp.exp(z))); B = mp.mpf(0)
                        for i in range(len(U.s)):
                            v = U.s[i] if U.R[i] else U.e[i] if not U.A[i] else None
                            for v, run in ([(U.s[i], True)] if U.A[i] else [])+([(U.e[i], False)] if U.J[i] else []):
                                z = b*(v+U.X[i]@d)
                                if abs(z) < 1e-6*b: zz = mp.mpf(b)*mp.mpf(float(v))+mp.fsum(mp.mpf(float(x))*y for x, y in zip(U.X[i], cs)); B += mp.log(1-F(zz)) if run else mp.log(F(zz))
                        up.append(L(U, b, cs, link) > B)
                        if up[-1]: break
                    T[q.name, link, "rises" if up[-1] else "DOES NOT"] += 1
                    if not up[-1]: bad.append((link, D.s.tolist(), D.e.tolist(), D.l.tolist(), D.X.tolist()))
                elif q.name == "coin":
                    mp.mp.dps = 60; c = [mp.mpf(float(x)) for x in q.at]; b0 = mp.mpf(10)**-20; up = L(U, mp.mpf(10)**-6, c, link) > L(U, b0, c, link); T[q.name, link, "rises" if up else "DOES NOT"] += 1
                    if not up: bad.append((link, D.s.tolist(), D.e.tolist(), D.l.tolist(), D.X.tolist()))
    print(sys.argv[1], dict(T), len(bad), bad[:2])
