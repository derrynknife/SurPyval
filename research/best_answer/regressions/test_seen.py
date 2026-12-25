"""python test_seen.py SEED COUNT COVARIATES SHARE_FROM_NEW: part 4 against a search that knows nothing of it."""
import sys, collections, numpy as np
import test_late as tl, ranges as rg, seen as sn
from ranges import Rows, inf
tl.loglik = lambda D, link, b, c: np.array([rg.value(D, link, b, c)])
tl.grad = lambda D, link, b, c: rg.value(D, link, b, c, True)[1:]
def sample(rng, p, pnew):
    n = rng.integers(p+3, p+9); kind = rng.choice(3, n, p=[.4, .35, .25]); top = rng.choice([4, 6, 12]); age = rng.integers(1, top, n); a = rng.integers(1, top, n); b = rng.integers(1, top, n)
    l = np.log(age); mid = np.log(age+a); s = np.where(kind == 1, l, mid); e = np.select([kind == 0, kind == 1], [np.full(n, inf), mid], np.log(age+a+b))
    new = rng.random(n) < pnew; l = np.where(new, -inf, l); s = np.where(new & (kind == 1), -inf, s)
    return Rows(s, e, l, np.column_stack([np.ones(n)]+[rng.integers(0, 3, n) for _ in range(p)]), False)
def follow(D, link, rng, bs, tries=4):
    """the highest L at each b of a list, the coefficients followed from one to the next"""
    q = D.X.shape[1]; top = np.full(len(bs), -inf)
    for i in range(tries):
        c = rng.normal(0, 2, q)
        for j, b in enumerate(bs):
            best = (-inf, None)
            for c0 in ((c*(b/bs[j-1]), c) if j else (c, rng.normal(0, 1, q), np.zeros(q))):
                r = tl.climb(D, link, lambda v: (b, v), [c0]); best = max(best, r, key=lambda t: t[0])
            if best[1] is None: continue
            c = best[1][1]; top[j] = max(top[j], best[0])
    return top
if __name__ == "__main__":
    seed, count, p, pnew = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]); rng = np.random.default_rng(seed); T = collections.Counter(); W = {}; R = {}; odd = []; n = 0; q = p+1
    while n < count:
        D = sample(rng, p, pnew)
        if np.linalg.matrix_rank(D.X) < q or not D.J.any() or not D.R.any(): continue
        n += 1
        for link in ("cloglog", "probit"):
            try: ver, B, why = sn.verdict(D, link)
            except ValueError as x: T[link, str(x)] += 1; continue
            if B == inf: T[link, ver, why] += 1; continue
            steep = follow(D, link, rng, np.geomspace(.3, 1000, 22), 2)[-1]                                      # b large
            flat = max(tl.climb(D, link, tl.charts(D, link, 1e5)[0], [np.r_[rng.uniform(-2, 6), rng.normal(0, s, q)] for s in (.5, .5, 2, 2, 6)])[0], follow(D, link, rng, np.geomspace(.3, 1e-5, 6), 1)[-1])
            wide = tl.climb(D, link, tl.charts(D, link, 1e4)[1], [np.r_[rng.uniform(-9, 9), rng.uniform(-3, 5), rng.normal(size=q)] for _ in range(6)])[0]
            sup = max(steep, flat, wide); best = max(tl.climb(D, link, lambda v: (np.exp(v[0]), v[1:]), [np.r_[rng.uniform(-3, 2.5), rng.normal(0, s, q)] for s in (.5, 1, 2, 4, 4, 8)])[0], follow(D, link, rng, np.geomspace(.3, 30, 9), 1).max())
            for P in sn.parts(D, link):        # each part's own way out, far along it
                if P.way is None and P.name == "flat" and P.at is not None: b, c = 1e-7, (P.at/1e-7 if link == "probit" else P.at-np.log(1e-7)*np.eye(q)[0])
                elif P.way is None: continue
                else: b = 1e6 if P.name == "gather" else 1e-9; c = P.way(b)
                got = rg.value(D, link, b, c); R[P.name, link] = max(R.get((P.name, link), 0), float(abs(got-P.B))); T[link, "its own way out reaches", P.name] += 1
            found = "above" if B == -inf or best > B+1e-9*(1+abs(B)) else "not above"; T[link, ver, why, found] += 1
            if B > -inf: W[link] = [max(W.get(link, [0, 0])[0], float(sup-B)), max(W.get(link, [0, 0])[1], float(B-sup))]
            if (ver == "maximum" and found != "above") or (ver in ("none", "many") and found == "above") or (B > -inf and sup > B+1e-3): odd.append((link, ver, why, float(B), [float(v) for v in (steep, flat, wide, best)], D.s.tolist(), D.e.tolist(), D.l.tolist(), D.X.tolist()))
    print(f"seed {seed}, {count} samples, {p} covariates, {pnew} from new"); [print("  ", *k, v) for k, v in sorted(T.items())]
    print("   far-out search above B, below B, at most:", W); print("   each way out against its own value, at most:", R); print("   odd", len(odd)); [print("     ", o) for o in odd[:4]]
