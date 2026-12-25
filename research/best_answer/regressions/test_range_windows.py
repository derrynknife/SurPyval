"""python test_range_windows.py SEED COUNT GROUPS WINDOWS [exact|small]: part 7's groups() against a search of its own over b and each group's k (floating point). WINDOWS: the share of units whose window ends.
Without any, against part 2 as well (ranges.verdict); with exact failures only (exact), against part 6. small: 2 to 5 rows."""
import sys, time, collections
import numpy as np, range_windows as rw, weibull_windows as ww, ranges as rg
from scipy.optimize import minimize_scalar
inf = np.inf
def sample(rng, G, ends, exact=False, small=False):
    n = int(rng.integers(2, 6)) if small else int(rng.integers(3*G, 5*G+4)); out = []; early = rng.random() < .6; every = rng.random() < .5            # early: failures young and running units old; every: every unit joined late
    for i in range(n):
        a, b = sorted(rng.choice(np.arange(3, 31), 2, replace=False)); kind = 0 if i < G or exact and rng.random() < .8 else int(rng.integers(0, 4)); kind = 3 if exact and kind else kind
        if early and i >= G and not exact: kind = int(rng.choice([0, 1, 2, 3, 3, 3]))
        if early: a, b = (a+15, b+15) if kind == 3 else (a//3+2, a//3+2+max((b-a)//2, 1))
        lo = None if not every and rng.random() < .35 else int(max(a-rng.integers(1, 12), 1)); hi = int(b+rng.integers(1, 20)) if rng.random() < ends else None
        # exact; failed between a and b; found failed by b; still running at a
        s, e = [(a, a), (a, b), (lo, b), (a, hi)][kind]; out.append((None if s is None else int(s), None if e is None else int(e), lo, hi, i % G))
    return out
def arrays(un): f = lambda i, no: np.array([no if u[i] is None else np.log(u[i]) for u in un]); return f(0, -inf), f(1, inf), f(2, -inf), f(3, inf)
def L(A, b, k):
    """k: the log hazard at y = 0, a number or many at once"""
    s, e, l, r = A; ex = s == e; run = np.isposinf(e); k = np.atleast_1d(k)[:, None]; lm = lambda h: np.where(h < -40, h, np.log(-np.expm1(-np.exp(np.clip(h, -40, 700)))))
    def H(p, q):                                                                   # log of the hazard over (p, q), but for k
        new = np.isneginf(p); w = np.where(new, 1, q-np.where(new, 0, p)); return np.where(w > 0, b*np.where(np.isfinite(q), q, 0)-np.log(b)+np.where(new, 0, np.log(-np.expm1(-b*np.where(w > 0, w, 1)))), -inf)
    v = np.where(ex, k+b*np.where(ex, s, 0), 0); alive = np.where(np.isneginf(s), -inf, H(l, np.where(np.isneginf(s), 0, s))); v = v-np.exp(np.minimum(k+alive, 700)); j = ~ex & ~run
    v = v+np.where(j, lm(k+H(s, np.where(j, e, 1e3))), 0)-np.where(np.isfinite(r), lm(k+H(l, np.where(np.isfinite(r), r, 1e3))), 0); v = v.sum(1); return np.where(np.isfinite(v), v, -inf)
def one(A, b):
    """highest over k at this b, and what it gives with next to no hazard. Concave in e^k: one peak in k"""
    m = max(x[np.isfinite(x)].max() for x in A if np.isfinite(x).any()); ks = np.linspace(-80, 60, 141); v = L(A, b, ks-b*m); none = v[0]; step = 1.
    for _ in range(4): c = ks[v.argmax()]; ks = np.linspace(c-step, c+step, 21); v = L(A, b, ks-b*m); step /= 10
    return v.max(), none
def mix(un):
    s, e, l, r = arrays(un); G = max(u[4] for u in un)+1; X = np.eye(G)[[u[4] for u in un]]; X[:, 0] = 1; ex = s == e; i = np.flatnonzero(np.isfinite(s) & (s > l)); j = np.flatnonzero(np.isfinite(e) & (e < r)); b, d, hi, hj = rg.cone(s[i], e[j], X[i], X[j], True)
    return b > 0 or not (hi.all() and hj.all())
if __name__ == "__main__":
    seed, count, G, ends = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]); exact = sys.argv[5:] == ["exact"]; small = sys.argv[5:] == ["small"]; rng = np.random.default_rng(seed); T = collections.Counter(); O = collections.Counter(); n = 0; bad = []; gap = short = -inf; sec = []
    strips = [0, -inf]; dice = np.random.default_rng(seed+1000)
    def look(p, q, c, groups):                                                      # no strip's ceiling may be below a value inside it
        if c == inf: return
        U = [g.U for g in groups]; b = p+(q-p)*dice.random()
        for g in groups: g.U = 60.
        strips[0] += 1; strips[1] = max(strips[1], float(sum(g.hold(b)[0] for g in groups))-c)
        for g, u in zip(groups, U): g.U = u
    while n < count:
        un = sample(rng, G, ends, exact, small)
        if exact and any(u[1] is not None and u[0] != u[1] or u[1] is None and u[3] is not None for u in un): un = [u if u[0] == u[1] else (u[2] and u[2]+1 or 3, None, u[2], None, u[4]) for u in un]
        n += 1
        try:
            m = mix(un)
            if m != rw.mixed([u for u in un if not (u[1] is None and u[0] == u[2]) and not (u[1] is not None and u[1] == u[3] and u[0] == u[2])]) or m and rw.groups(un, True)[:2] != ("none", "a mix"): bad.append(("mix", m, un))
            if m: T["a mix"] += 1; continue
            t = time.time(); v, why, lo, hi, k = rw.groups(un, True, look=look)
        except (rw.Open, ValueError) as err: T["open: "+str(err)] += 1; continue
        sec.append(time.time()-t); T[v+(", "+why if why else "")] += 1; P = [arrays([u for u in un if u[4] == g]) for g in range(G)]; all_ = lambda b: (lambda z: (sum(q[0] for q in z), max(sum(q[0] for q in z)-q[0]+q[1] for q in z)))([one(p, b) for p in P])
        grid = np.exp(np.linspace(np.log(1e-5), np.log(60), 60)); V = [all_(b) for b in grid]; top = []
        for q in (0, 1):
            high = max(v_[q] for v_ in V); f = lambda t: -all_(np.exp(t))[q]
            top.append(max([high]+[-minimize_scalar(f, bounds=(np.log(grid[max(e-1, 0)]), np.log(grid[min(e+1, 59)])), method="bounded", options=dict(xatol=1e-7)).fun for e in range(60) if V[e][q] > high-.2] if high > -inf else [-inf]))
        B = max(top[1], V[0][0])
        if hi is not None and hi > -inf: gap = max(gap, B-hi); short = max(short, lo-B)
        if v == "none" and (top[0] > lo+1e-3 and top[0] > B+1e-6 or B > lo+1e-3 or lo > B+1e-3) or v == "maximum" and hi > -inf and (not top[0] > lo or B > hi+1e-3) or v == "maximum" and hi == -inf and not max(top[0], -1e9) > B: bad.append((v, why, lo, hi, B, top, un))
        if not any(u[3] is not None for u in un):
            D = rg.of_ages(*zip(*[(0 if u[0] is None else u[0], inf if u[1] is None else u[1], 0 if u[2] is None else u[2]) for u in un]), np.column_stack([np.ones(len(un))]+[[u[4] == g for u in un] for g in range(1, G)]).astype(float), True)
            try: w = rg.verdict(D, "cloglog")[0]
            except ValueError: w = "can't tell"
            O[v, "part 2: "+w] += 1
            if {v, w} == {"none", "maximum"}: bad.append((v, w, un))
        if all(u[1] is None or u[0] == u[1] for u in un):
            try: w = ww.groups([(int(u[1] is not None), u[0], u[2], u[3], u[4]) for u in un], True)[0]
            except ww.Open: w = "can't tell"
            O[v, "part 6: "+w] += 1
            if {v, w} == {"none", "maximum"}: bad.append((v, w, un))
    print("seed", seed, count, "samples,", G, "groups,", ends, "windows that end", *sys.argv[5:], dict(T)); print("   own B above the ceiling at most", gap, ", below the floor at most", short, "; seconds median", round(float(np.median(sec)), 2), "most", round(max(sec), 1)); print("   ", dict(O)); print("   strips looked into", strips[0], ", highest value less the ceiling", strips[1]); print("   odd", len(bad)+(strips[1] > 1e-9), bad[:1])
