"""python test_weibull_windows.py SEED COUNT COVARIATES RUNNING: part 6's B against a search far out of its own (floating point, L in b and kappa)."""
import sys, time, collections
import numpy as np, weibull_windows as ww
from scipy.optimize import minimize
from ranges import cone
inf = np.inf
def sample(rng, p, run):
    n = int(rng.integers(p+3, p+9)); style = int(rng.integers(0, 4)); age = rng.integers(3, 30, n); lo = np.maximum(age-rng.integers(1, 12, n), 1); hi = age+rng.integers(1, 25, n)
    if style == 1: hi = np.full(n, 30+int(rng.integers(1, 10)))
    no_lo = rng.random(n) < [.4, .9, .3, 0][style]; no_hi = rng.random(n) < [.3, 0, .1, 0][style]; d = rng.random(n) >= run; d[0] = True; x = rng.integers(0, 3, n) if p else np.zeros(n, int)
    return [(int(d[i]), int(age[i]), None if no_lo[i] else int(lo[i]), None if no_hi[i] or not d[i] else int(hi[i]), int(x[i])) for i in range(n)]
def arrays(un):
    y = np.log([u[1] for u in un]); l = np.array([-inf if u[2] is None else np.log(u[2]) for u in un]); r = np.array([inf if u[3] is None else np.log(u[3]) for u in un]); return np.array([u[0] for u in un], bool), y, l, r, np.array([u[4] for u in un], float)
def mix(A):
    d, y, l, r, x = A; X = np.column_stack([np.ones(len(x)), x])[:, :1+(len(set(x)) > 1)]; i = np.arange(len(y)); j = np.flatnonzero(d & (y < r)); b, q, hi, hj = cone(y[i], y[j], X[i], X[j], True); return b > 0
def L(A, b, k0, k1):
    """k: the log hazard at y = 0. The log of the hazard over a stretch, without loss next to b = 0 or where it is tiny"""
    d, y, l, r, x = A; k = k0+k1*x
    def H(p, q):
        new = np.isneginf(p); w = np.where(new, 1, q-np.where(new, 0, p)); return k+b*q-np.log(b)+np.where(new, 0, np.log(-np.expm1(-b*np.where(w > 0, w, 1))))
    g = np.exp(np.minimum(H(l, y), 700)); end = np.isfinite(r) & d; h = H(l, np.where(end, r, y+1)); e = np.exp(np.clip(h, -40, 700)); v = (np.where(d, k+b*y, 0)-g-np.where(end, np.where(h < -40, h, np.log(-np.expm1(-e))), 0)).sum(); return v if np.isfinite(v) else -inf
if __name__ == "__main__":
    seed, count, p, run = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]); rng = np.random.default_rng(seed); T = collections.Counter(); n = 0; bad = []; over = -inf; wide = 0; under = -inf; sec = []; boxes = []
    V = collections.Counter(); wrong = []; go = lambda f, q: minimize(f, q, method="Nelder-Mead", options=dict(xatol=1e-9, fatol=1e-11, maxiter=2500))
    while n < count:
        un = sample(rng, p, run); A = arrays(un)
        if p and len(set(A[4])) < 2: continue
        n += 1
        if mix(A): T["a mix"] += 1; continue
        t = time.time()
        try: lo, hi, P = ww.limits(un, True)
        except ww.Open as e: T["open: "+str(e)] += 1; continue
        sec.append(time.time()-t); boxes += [q[3] for q in P]; q = 1+p; K = lambda v: (v[0], v[1] if p else 0.); far = -inf; m = A[1].mean()
        for i in range(8): r = go(lambda v: -L(A, 1e-5, *K(v)), rng.normal(0, 2, q)); far = max(far, -r.fun)                          # b next to 0
        vals = sorted(set(A[4]))
        for i in range(8):                                                                                                             # some hazards next to 0
            a, s = (vals[-1], 1) if i % 2 and p else (vals[0], -1); g = 40.
            if p: f = lambda v: -L(A, np.exp(np.clip(v[0], -12, 6)), v[1]-s*g*a, s*g)
            else: f = lambda v: -L(A, np.exp(np.clip(v[0], -12, 6)), -40.-m*np.exp(np.clip(v[0], -12, 6)), 0.)
            r = go(f, [rng.uniform(-2, 2.5), rng.normal(-2, 3)][:q]); far = max(far, -r.fun)
        best = max(-go(lambda v: -L(A, np.exp(np.clip(v[0], -12, 6)), *K(v[1:])), np.r_[(w := rng.uniform(-2, 3)), rng.normal(-m*np.exp(w), 1), rng.normal(0, 1, p)]).fun for _ in range(12))
        if not p:
            t = time.time(); w, why, *BB = ww.groups(un, True); sec[-1] += time.time()-t; V[w+(", "+why if w != "none" else "")] += 1
            if w == "none" and best > lo+1e-9 or hi > -inf and (BB[0] > hi+1e-9 or BB[1] is not None and BB[1] < lo-1e-9): wrong.append((best-lo, BB, lo, hi, un))
        if hi == -inf: T["no way out: a maximum"] += 1; continue
        wide = max(wide, hi-lo); over = max(over, far-hi); under = max(under, lo-far); T["above the ceiling: a maximum" if best > hi+1e-9 else "none found above it"] += 1
        if far > hi+1e-4: bad.append((far, lo, hi, [(q[0], q[1], q[2]) for q in P], un))
    print("seed", seed, count, "samples,", p, "covariates,", run, "running:", dict(T)); print("   ceiling less floor, at most", wide, "; far-out search above the ceiling, at most", over, ", below the floor", under, "; boxes most", max(boxes, default=0), "; seconds median", round(float(np.median(sec)), 2) if sec else 0, "most", round(max(sec, default=0), 1)); print("   without covariates:", dict(V)) if not p else 0; print("   odd", len(bad)+len(wrong), bad[:2], wrong[:2])
