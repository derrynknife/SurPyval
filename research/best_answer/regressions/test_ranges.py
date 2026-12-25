"""python test_ranges.py SEED COUNT COVARIATES SHARE_FROM_NEW: as test_late.py, for part 2."""
import sys, collections, numpy as np
import test_late as tl, ranges as rg
from ranges import Rows, inf
tl.loglik = lambda D, link, b, c: np.array([rg.value(D, link, b, c)])
tl.grad = lambda D, link, b, c: rg.value(D, link, b, c, True)[1:]
def sample(rng, p, pnew):
    n = rng.integers(p+3, p+9); early = rng.random() < .5; kind = rng.choice(4, n, p=[.35, .25, .2, .2]); kind[0] = 0; age = rng.integers(1, 12, n)
    a = np.where(kind == 1, rng.integers(4, 40, n), rng.integers(1, 3, n)) if early else rng.integers(1, 12, n); b = rng.integers(1, 3 if early else 12, n)
    l = np.log(age); mid = np.log(age+a); s = np.where(kind == 2, l, mid); e = np.select([kind == 0, kind == 1, kind == 2], [s, np.full(n, inf), mid], np.log(age+a+b))
    new = rng.random(n) < pnew; l = np.where(new, -inf, l); s = np.where(new & (kind == 2), -inf, s)
    return Rows(s, e, l, np.column_stack([np.ones(n)]+[rng.integers(0, 3, n) for _ in range(p)]))
if __name__ == "__main__":
    seed, count, p, pnew = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]); rng = np.random.default_rng(seed); T = collections.Counter(); W = {}; odd = []; n = 0
    while n < count:
        D = sample(rng, p, pnew)
        if np.linalg.matrix_rank(D.X) < p+1 or not (D.J | D.R).any(): continue
        n += 1; q = p+1; r0 = D.F.sum()/max(D.w.sum()+D.E.sum(), .1); start = lambda k, s: [np.r_[np.log(r0) if link == "cloglog" else r0, np.zeros(p)]+rng.normal(0, s, q)*(1 if link == "cloglog" else r0) for _ in range(k)]
        for link in ("cloglog", "probit"):
            try: ver, B, why = rg.verdict(D, link)
            except ValueError as x: T[link, str(x)] += 1; continue
            if why == "a mix": T[link, ver, why] += 1; continue
            sup = []
            for R in (1e3, 1e5):
                thin, far, every = tl.charts(D, link, R); w = [rng.normal(size=q) for _ in range(8)]
                a = tl.climb(D, link, thin, [np.r_[rng.uniform(-2, 6), k] for k in start(3, .7)+start(3, 3)])[0]
                f = tl.climb(D, link, far, [np.r_[rng.uniform(np.log(1e-2/R), np.log(1e2/R)) if i % 2 else rng.uniform(-9, 9), rng.uniform(-3, 5), np.where(np.arange(q) == 0, abs(z), z)] for i, z in enumerate(w)])[0]; sup.append(max(a, f))
            best, at = tl.climb(D, link, every, [np.r_[rng.uniform(-3, 2.5), k] for k in start(5, .7)+start(5, 3)])
            found = "above" if B == -inf or best > B+1e-9*(1+abs(B)) else "not above"; T[link, ver, why, found] += 1; err = [0, 0]
            if B > -inf: err = [s-B for s in sup]; W[link] = [max(W.get(link, [0, 0, 0])[i], float(v)) for i, v in enumerate((abs(err[0]), abs(err[1]), max(err[1], 0)))]
            else: W[link+" falls"] = max(W.get(link+" falls", -inf), float(sup[1]-best))
            if (ver == "maximum" and found != "above") or (ver == "none" and found == "above") or abs(err[1]) > 1e-2 or err[1] > 1e-3: odd.append((link, ver, why, B, sup, best, at, D.s.tolist(), D.e.tolist(), D.l.tolist(), D.X.tolist()))
    print(f"seed {seed}, {count} samples, {p} covariates, {pnew} from new"); [print("  ", *k, v) for k, v in sorted(T.items())]
    print("   far-out search less B, largest (R = 1e3, R = 1e5, above at 1e5); where B is -inf, far-out less the best:", W); print("   odd", len(odd)); [print("     ", o) for o in odd[:3]]
