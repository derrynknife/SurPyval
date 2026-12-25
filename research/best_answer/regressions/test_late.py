"""python test_late.py SEED COUNT COVARIATES SHARE_FROM_NEW
Random small samples. A search that knows nothing of B, over what lies far out (b <= 1/R, or a coefficient beyond R), against B;
and a search over everything, against the verdict."""
import sys, collections, numpy as np
from late import *

def excess(z):                       # hazard of the Normal less z, z > 0
    return np.where(z > 30, 1/z-2/z**3+10/z**5, (2/np.pi)**.5/erfcx(z/R2)-z)
def grad(D, link, b, c):
    """dL/db, dL/dc at one point"""
    u = D.X@c; l = np.where(D.new, 0, D.l); De = np.where(D.new, 0, D.D); zy = b*D.y+u; zl = b*l+u
    if link == "cloglog":
        hy, hl = np.exp(zy), np.where(D.new, 0, np.exp(zl)); s = D.d-np.where(D.new, hy, np.where(b*De > 1, hy-hl, hl*np.expm1(np.minimum(b*De, 2)))); return D.d.sum()/b+(np.where(D.new, (D.d-hy)*D.y, s*l+(D.d-hy)*De)).sum(), D.X.T@s
    h = lambda z: np.exp(-z*z/2-HL-logS(z)); both = ~D.new & (zl > 0); hy, hl = h(zy), np.where(D.new, 0, h(zl)); dy = np.where(D.d, -zy, np.where(both, -(zy+excess(np.maximum(zy, 1e-9))), -hy))
    s = np.where(both, -b*De+excess(np.maximum(zl, 1e-9))-np.where(D.d, 0, excess(np.maximum(zy, 1e-9))), dy+hl)
    return D.d.sum()/b+np.where(D.new, dy*D.y, s*l+dy*De).sum(), D.X.T@s
sp = lambda q: np.logaddexp(0, q)
def climb(D, link, chart, starts):
    """chart(q) -> (b, c). Gradient by the chain rule, the chart's part by differences of the chart alone."""
    best = (-inf, None)
    def f(q):
        b, c = chart(q)
        if not (b > 1e-100 and np.abs(c).max() < 1e100): return -inf, None     # beyond that doubles have nothing left
        v = loglik(D, link, b, c)[0]
        if not np.isfinite(v): return -inf, None
        gb, gc = grad(D, link, b, c); g = np.zeros(len(q))
        for i in range(len(q)):
            h = 1e-6*max(1, abs(q[i])); e = np.zeros(len(q)); e[i] = h; bp, cp = chart(q+e); bm, cm = chart(q-e); g[i] = (gb*(bp-bm)+gc@(cp-cm))/(2*h)
        return v, np.where(np.isfinite(g), g, 0)
    for q in starts:
        v, g = f(q)
        if g is None: continue
        H = np.eye(len(q)); fresh = True
        for _ in range(400):
            s = H@g
            if not g@s > 0: H = np.eye(len(q)); s = g; fresh = True
            m = np.abs(s).max(); t = min(1, 3/m) if m > 0 else 0; ok = False
            while t*m > 1e-13:
                n = f(q+t*s)
                if n[0] >= v+1e-4*t*(g@s) and n[0] > v: ok = True; break
                t /= 4
            if not ok:
                if fresh: break
                H = np.eye(len(q)); fresh = True; continue
            dx, dg = t*s, g-n[1]; r = dx@dg; q = q+dx; gain = n[0]-v; v, g = n; fresh = False
            if r > 1e-14*np.sqrt((dx@dx)*(dg@dg)): I = np.eye(len(q))-np.outer(dx, dg)/r; H = I@H@I.T+np.outer(dx, dx)/r
            if gain < 1e-13*(1+abs(v)) and np.abs(g).max() < 1e-7: break
        if v > best[0]: best = (v, chart(q))
    return best
def charts(D, link, R):
    q = D.X.shape[1]; e1 = np.eye(q)[0]
    flat = (lambda b, k: k/b) if link == "probit" else (lambda b, k: k-np.log(b)*e1)
    def thin(p): b = np.exp(-np.log(R)-sp(p[0])); return b, flat(b, p[1:])
    def far(p): b = np.exp(p[0]); w = p[2:]; return b, R*np.exp(sp(p[1]))*w/np.sqrt(w@w)
    def every(p): b = np.exp(p[0]); return b, flat(b, p[1:])
    return thin, far, every
def sample(rng, p, pnew):
    n = rng.integers(p+3, p+9); d = rng.random(n) < rng.choice([.3, .6, .9, 1.]); d[0] = True; age = rng.integers(1, 12, n)
    # half the samples fail soon after they join, where a maximum is often missing
    more = np.where(d, rng.integers(1, 3, n), rng.integers(4, 40, n)) if rng.random() < .5 else rng.integers(1, 12, n)
    if d.all() and rng.random() < .5: more[-1] = 60
    l = np.log(age); y = np.log(age+more)
    X = np.column_stack([np.ones(n)]+[rng.integers(0, 3, n) for _ in range(p)]); l = np.where(rng.random(n) < pnew, -inf, l); return Data(d, y, l, X)

if __name__ == "__main__":
    seed, count, p, pnew = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]); rng = np.random.default_rng(seed); T = collections.Counter(); W = {}; odd = []
    while sum(v for k, v in T.items() if k[0] == "probit") < count:
        D = sample(rng, p, pnew)
        if np.linalg.matrix_rank(D.X) < p+1: continue
        q = p+1; r0 = D.d.sum()/(D.y-np.where(D.new, D.y-1, D.l)).sum()
        for link in ("cloglog", "probit"):
            ver, B, why = verdict(D, link)
            if why == "a mix": T[link, ver, why] += 1; continue
            K = lambda n, s: [np.r_[(r0 if link == "probit" else np.log(r0)), np.zeros(p)]+np.r_[rng.normal(0, s, 1), rng.normal(0, s, p)]*(r0 if link == "probit" else 1) for _ in range(n)]
            sup = []
            for R in (1e3, 1e5):
                thin, far, every = charts(D, link, R)
                a = climb(D, link, thin, [np.r_[rng.uniform(-2, 6), k] for k in K(3, .7)+K(3, 3)])[0]
                w = [rng.normal(size=q) for _ in range(8)]
                f = climb(D, link, far, [np.r_[rng.uniform(np.log(1e-2/R), np.log(1e2/R)) if i % 2 else rng.uniform(-9, 9), rng.uniform(-3, 5), np.where(np.arange(q) == 0, abs(z), z)] for i, z in enumerate(w)])[0]
                sup.append(max(a, f))
            allv, at = climb(D, link, every, [np.r_[rng.uniform(-3, 2.5), k] for k in K(5, .7)+K(5, 3)])
            if B > -inf: err = [s-B for s in sup]; W[link] = [max(W.get(link, [0, 0, 0])[i], v) for i, v in enumerate((abs(err[0]), abs(err[1]), max(err[1], 0)))]
            else: W[link, "falls"] = max(W.get((link, "falls"), -inf), sup[1]-allv); err = [0, 0]
            found = "above" if B == -inf or allv > B+1e-9*(1+abs(B)) else "not above"; T[link, ver, why, found] += 1
            if (ver == "maximum" and found != "above") or (ver == "none" and found == "above") or max(map(abs, err[1:])) > 1e-2 or err[1] > 1e-4: odd.append((link, ver, why, B, sup, allv, at, D.d.tolist(), np.exp(D.y).round(6).tolist(), np.exp(D.l).round(6).tolist(), D.X.tolist()))
    print(f"seed {seed}, {count} samples, {p} covariates, {pnew} from new"); [print("  ", *k, v) for k, v in sorted(T.items())]
    print("   far-out search less B, largest (R = 1e3, R = 1e5, above at 1e5); where B is -inf, far-out less the best:", W); print("   odd", len(odd)); [print("     ", o) for o in odd[:3]]
