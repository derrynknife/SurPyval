"""python test_weibull_groups.py SEED COUNT GROUPS RUNNING: groups() against a search of its own over b and each group's kappa (floating point)"""
import sys, time, collections
import numpy as np, weibull_windows as ww
from scipy.optimize import minimize_scalar
from ranges import cone
from test_weibull_windows import L
inf = np.inf
def sample(rng, G, run):
    n = int(rng.integers(3*G, 5*G+4)); style = int(rng.integers(0, 4)); age = rng.integers(3, 30, n); lo = np.maximum(age-rng.integers(1, 12, n), 1); hi = age+rng.integers(1, 25, n)
    if style == 1: hi = np.full(n, 30+int(rng.integers(1, 10)))
    no_lo = rng.random(n) < [.4, .9, .3, 0][style]; no_hi = rng.random(n) < [.3, 0, .1, 0][style]; d = rng.random(n) >= run; g = np.arange(n) % G; d[:G] = True
    return [(int(d[i]), int(age[i]), None if no_lo[i] else int(lo[i]), None if no_hi[i] or not d[i] else int(hi[i]), int(g[i])) for i in range(n)]
def arrays(un): return np.array([u[0] for u in un], bool), np.log([u[1] for u in un]), np.array([-inf if u[2] is None else np.log(u[2]) for u in un]), np.array([inf if u[3] is None else np.log(u[3]) for u in un]), np.zeros(len(un))
def one(A, b):
    """highest over kappa for one group at this b, and what it gives with (next to) no hazard. Concave in e^kappa, so one peak in kappa"""
    m = A[1].max(); f = lambda k: L(A, b, k-b*m, 0.); lo, hi = -60., 60.; w = (np.sqrt(5)-1)/2; a, c = hi-w*(hi-lo), lo+w*(hi-lo); fa, fc = f(a), f(c)
    for _ in range(60):
        if fa >= fc and fa > -inf or fc == -inf: hi, c, fc = c, a, fa; a = hi-w*(hi-lo); fa = f(a)
        else: lo, a, fa = a, c, fc; c = lo+w*(hi-lo); fc = f(c)
    return max(fa, fc), f(-60.)
if __name__ == "__main__":
    seed, count, G, run = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]); rng = np.random.default_rng(seed); T = collections.Counter(); n = 0; bad = []; gap = -inf; short = -inf; sec = []
    while n < count:
        un = sample(rng, G, run); n += 1; d, y, l, r, _ = arrays(un); X = np.eye(G)[[u[4] for u in un]]; X[:, 0] = 1; i = np.arange(len(y)); j = np.flatnonzero(d & (y < r))
        b, _, hi, hj = cone(y[i], y[j], X[i], X[j], True); mix = b > 0 or not (hi.all() and hj.all())
        if mix != ww.mixed(un) or mix and ww.groups(un, True)[:2] != ("none", "a mix"): bad.append(("mix", un))
        if mix: T["a mix"] += 1; continue
        t = time.time()
        try: v, why, lo, hi, k = ww.groups(un, True)
        except ww.Open as e: T["open: "+str(e)] += 1; continue
        sec.append(time.time()-t); T[v+(", "+why if why else "")] += 1; P = [arrays([u for u in un if u[4] == g]) for g in range(G)]; all_ = lambda b: (lambda z: (sum(q[0] for q in z), max(sum(q[0] for q in z)-q[0]+q[1] for q in z)))([one(p, b) for p in P])
        grid = np.exp(np.linspace(np.log(1e-5), np.log(60), 60)); V = [all_(b) for b in grid]; top = []
        for q in (0, 1):                                                          # around every point of the scan that comes within 0.2 of the best: a peak can lie between two
            high = max(v[q] for v in V); f = lambda t: -all_(np.exp(t))[q]
            top.append(max([high]+[-minimize_scalar(f, bounds=(np.log(grid[max(e-1, 0)]), np.log(grid[min(e+1, 59)])), method="bounded", options=dict(xatol=1e-7)).fun for e in range(60) if V[e][q] > high-.2]))
        near0 = V[0][0] if not (np.isneginf(l)).any() else -inf; B = max(top[1], near0)
        hi, sure = (lo+1e-6 if hi is None else hi), hi is not None
        if hi > -inf and sure: gap = max(gap, B-hi); short = max(short, lo-B)
        if hi > -inf and (B > hi+1e-3 or lo > B+1e-3) or v == "none" and top[0] > hi+1e-9 or v == "maximum" and hi > -inf and not top[0] > lo: bad.append((v, lo, hi, B, top, un))
    print("seed", seed, count, "samples,", G, "groups,", run, "running:", dict(T)); print("   own B above the ceiling at most", gap, ", below the floor at most", short, "; seconds median", round(float(np.median(sec)), 2), "most", round(max(sec), 1)); print("   odd", len(bad), bad[:1])
