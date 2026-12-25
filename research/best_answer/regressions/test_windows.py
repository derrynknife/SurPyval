"""python test_windows.py SEED COUNT COVARIATES: part 5's verdict and B against a search of L in (log b, c) that knows neither."""
import sys, collections
from scipy.optimize import minimize
from windows import *
def sample(rng, p):
    n = rng.integers(p+3, p+10); style = rng.integers(0, 4); age = rng.integers(2, 30, n).astype(float); lo = age-rng.integers(1, 12, n); hi = age+rng.integers(1, 25, n); lo = np.where(lo < 1, .5, lo)
    if style == 1: hi = np.full(n, 30.+rng.integers(0, 10))                       # one closing age: the usual right truncation
    if style == 2: hi = age+rng.integers(0, 3, n)                                 # often failed at the very end of the window
    no_lo = rng.random(n) < [.5, .9, .4, 0][style]; no_hi = rng.random(n) < [.3, 0, .1, 0][style]
    return Seen(np.log(age), np.where(no_lo, -inf, np.log(lo)), np.where(no_hi, inf, np.log(hi)), np.column_stack([np.ones(n)]+[rng.integers(0, 3, n) for _ in range(p)]))
def best(D, rng, tries, small=None):
    q = D.X.shape[1]; top = -inf
    for i in range(tries):
        b0 = np.exp(rng.uniform(-2, 2.5)) if small is None else small
        if small is None: f = lambda v: -loglik(D, np.exp(np.clip(v[0], -12, 7)), v[1:]); x = np.r_[np.log(b0), -b0*rng.choice(D.y)+rng.normal(0, 1), rng.normal(0, .5+b0*.3, q-1)]
        else: f = lambda v: -loglik(D, small, v/small); x = rng.normal(0, 2, q)     # next to b = 0, in k = b c
        r = minimize(f, x, method="Nelder-Mead", options=dict(xatol=1e-9, fatol=1e-11, maxiter=3000)); r = minimize(f, r.x, method="Nelder-Mead", options=dict(xatol=1e-10, fatol=1e-12, maxiter=3000)); top = max(top, -r.fun)
    return top
if __name__ == "__main__":
    seed, count, p = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); rng = np.random.default_rng(seed); T = collections.Counter(); n = 0; off = 0; bad = []
    while n < count:
        D = sample(rng, p)
        if np.linalg.matrix_rank(D.X) < p+1: continue
        n += 1
        try: v, B, why = verdict(D)
        except ValueError as e: T[str(e)] += 1; continue
        if why == "a mix":        # L must not fall along it, from any start, and must rise
            _, ds, dk = mix(D, True); ok = True; size = 1/max(ds, np.abs(dk).max())
            for _ in range(5):
                s0, k0 = np.exp(rng.uniform(-2, 1)), rng.normal(0, 1, p+1); w = [loglik(D, (s0+a*size*ds)**.5, (k0+a*size*dk)/(s0+a*size*ds)**.5) for a in (0, 1, 3, 10, 30)]; ok &= all(y >= x-1e-7*(1+abs(x)) for x, y in zip(w, w[1:])) and w[-1] > w[0]
            T[v, why, "L rises along it" if ok else "L DOES NOT RISE"] += 1
            if not ok: bad.append((v, w, D.y.tolist(), D.l.tolist(), D.r.tolist(), D.X.tolist()))
            continue
        L = best(D, rng, 8); above = L > B+1e-7; T[v, why, "a point above B" if above else "none found"] += 1
        if B > -inf: e = best(D, rng, 6, 1e-4); off = max(off, abs(e-B)); 
        if (v == "maximum") != above and v != "compare": bad.append((v, B, L, D.y.tolist(), D.l.tolist(), D.r.tolist(), D.X.tolist()))
    print("seed", seed, count, "samples,", p, "covariates:", dict(T), "; a search at b = 1e-4 against B, at most", off, "; odd", len(bad), bad[:2])
