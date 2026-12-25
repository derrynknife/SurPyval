"""python from_new.py ranges|seen SEED SECONDS: Weibull with covariates, units from new found failed and none of them running, against a search."""
import sys, collections, time
import numpy as np, ranges as rg, seen as sn, test_late as tl, test_ranges as tr, test_seen as ts
from ranges import inf
which, seed, sec = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]); rng = np.random.default_rng(seed); T = collections.Counter(); t = time.time(); w = [0, 0]; mod, sam = (rg, tr.sample) if which == "ranges" else (sn, ts.sample); bad = []
while time.time()-t < sec:
    p = int(rng.integers(1, 3)); D = sam(rng, p, .3); seen = D.new & D.J
    if not seen.any() or (D.new & (D.F | D.R | (D.J & D.A))).any() or np.linalg.matrix_rank(D.X) < p+1 or not (D.J | D.R).any(): continue
    v = mod.verdict(D, "cloglog"); T[v[0], v[2]] += 1
    if not np.isfinite(v[1]): continue
    q = p+1; f = max(tl.climb(D, "cloglog", tl.charts(D, "cloglog", 1e5)[0], [np.r_[rng.uniform(-2, 6), rng.normal(0, s, q)] for s in (.5, 1, 2, 4)])[0], ts.follow(D, "cloglog", rng, np.geomspace(.3, 1e-5, 6), 1)[-1])
    if which == "seen": f = max(f, ts.follow(D, "cloglog", rng, np.geomspace(.3, 1000, 22), 1)[-1])
    w = [max(w[0], f-v[1]), max(w[1], v[1]-f)]
    if abs(f-v[1]) > 1e-3: bad.append((v, f, D.s.tolist(), D.e.tolist(), D.l.tolist(), D.X.tolist()))
print(which, seed, dict(T), 'above B, below B at most', w, len(bad), bad[:2])
