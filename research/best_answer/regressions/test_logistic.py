"""python test_logistic.py plane|limits SEED COUNT SHARE_FROM_NEW: part 3's numbers against searches of their own.
plane: no covariate, the verdict and the ceiling of L. limits: one covariate, the ceiling of B against a search far out."""
import sys, time, collections
import numpy as np, logistic as lg, test_late as tl
from late import mix
from scipy.optimize import minimize
sp = lambda z: np.logaddexp(0, z); ages = lambda D, x: [(int(d), int(round(np.exp(y))), None if not np.isfinite(l) else int(round(np.exp(l))), int(v)) for d, y, l, v in zip(D.d, D.y, D.l, x)]
def L(D, b, c):
    u = D.X@c; zy = b*D.y+u; zl = np.where(D.new, 0, b*np.where(D.new, 0, D.l)+u); far = ~D.new & (zl > 0)
    return np.where(far, -b*np.where(D.new, 0, D.D)+sp(-zl)-(1+D.d)*sp(-zy)+D.d*np.log(b), np.where(D.d, np.log(b)+zy-2*sp(zy), -sp(zy))+np.where(D.new, 0, sp(zl))).sum()
def go(f, q, n=1500): return -minimize(f, q, method="Nelder-Mead", options=dict(xatol=1e-10, fatol=1e-12, maxiter=n)).fun
if __name__ == "__main__":
    what, seed, count, pnew = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]); rng = np.random.default_rng(seed); T = collections.Counter(); sec = []; boxes = []; wide = over = 0; bad = []; n = 0; p = 0 if what == "plane" else 1
    while n < count:
        D = tl.sample(rng, p, pnew)
        if np.linalg.matrix_rank(D.X) < p+1 or mix(D) is not None: continue
        n += 1; t = time.time(); B = lambda q: np.exp(np.clip(q, -30, 9))
        if p == 0:
            un = ages(D, np.zeros(len(D.y)))
            try: v, hi, box, m = lg.plane(un, True)
            except lg.Open as e: T["open: "+str(e)] += 1; continue
            sec.append(time.time()-t); boxes.append(m); best = max(go(lambda q: -L(D, B(q[0]), q[1:]), [np.log(b), z-b*D.y.mean()]) for b in (.1, .5, 2, 8, 30) for z in (-3, 0, 3)); above = best > hi+1e-9; T[v, "a point above B" if above else "none found"] += 1
            if box: wide = max(wide, box[1]-box[0])
            if (v == "none" and above) or (v == "maximum" and not above) or (box and best > box[1]+1e-12): bad.append((v, hi, box, best, un))
        else:
            un = ages(D, D.X[:, 1]); lo, hi, P = lg.limits(un, True); sec.append(time.time()-t); boxes += [x[4] for x in P]; far = -np.inf; vals = np.unique(D.X[:, 1])
            for i in range(14):
                if i < 6: f = lambda q: -L(D, B(q[0]), 1e3*np.exp(sp(min(q[1], 50)))*q[2:]/np.sqrt(q[2:]@q[2:]+1e-300)); far = max(far, go(f, np.r_[rng.uniform(-1, 1.5), rng.uniform(-3, 1), rng.normal(size=2)]))
                else: v, k = rng.choice(vals), rng.choice([-1, 1]); far = max(far, go(lambda q: -L(D, B(q[0]), np.array([q[1]-k*1e3*v, k*1e3])), [rng.uniform(-1, 1.5), rng.uniform(-6, 4)]))
            best = max(go(lambda q: -L(D, B(q[0]), q[1:]), np.r_[rng.uniform(-1, 2.5), rng.normal(0, 3, 2)], 3000) for _ in range(10)); T["no way out: a maximum" if hi == -np.inf else "above the ceiling of B: a maximum" if best > hi else "no point above B found"] += 1
            if hi > -np.inf: wide = max(wide, hi-lo); over = max(over, far-hi)
            if hi > -np.inf and far > hi+1e-9: bad.append((far, lo, hi, un))
    print(what, "seed", seed, count, "samples,", pnew, "from new:", dict(T)); print("   ceiling less floor, at most", wide, "; far-out search above the ceiling, at most", over, "; boxes median", np.median(boxes) if boxes else 0, "most", max(boxes, default=0), "; seconds median", round(float(np.median(sec)), 3), "most", round(max(sec), 2)); print("   odd", len(bad), bad[:3])
