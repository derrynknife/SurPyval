"""python scale.py SEED SECONDS: the same samples in other units and from other origins. A verdict may turn into "compare", never into another one."""
import sys, time, collections
import numpy as np, late, ranges as rg, seen as sn, test_ranges as tr, test_seen as ts, test_late as tl
from ranges import inf, of_ages
if __name__ == "__main__":
    rng = np.random.default_rng(int(sys.argv[1])); t = time.time(); T = collections.Counter(); bad = []
    while time.time()-t < float(sys.argv[2]):
        p = int(rng.integers(0, 2)); part = int(rng.integers(0, 3)); D = (tr.sample, ts.sample, tl.sample)[part](rng, p, .2*rng.integers(0, 2))
        if np.linalg.matrix_rank(D.X) < p+1: continue
        if part == 2: D = rg.Rows(D.y, np.where(D.d, D.y, inf), D.l, D.X)
        if not (D.J | D.R).any(): continue
        s, e, l = (np.where(np.isneginf(v), 0, np.exp(v)).round() for v in (D.s, D.e, D.l)); e = np.where(D.R, inf, e); say = {}
        for log in (True, False):
            moves = [(1, 0), (1e-6, 0), (1e7, 0), (3600*24*365.25, 0), (.3, 0)]+([] if log else [(1e-6, 21.25), (1, 1e6), (.01, -2.7e3), (1/3, 1e4)])
            for a, o in moves:
                f = lambda v: np.where(np.isfinite(v), v*a+o, v); lo = -inf if not log else 0; s_ = np.where(np.isneginf(D.s), lo, f(s)); l_ = np.where(D.new, lo, f(l))
                x = of_ages(s_, np.where(D.F, s_, f(e)), l_, D.X, log, bool(D.F.any()))
                for link in ("cloglog", "probit"):
                    m = rg if D.F.any() else sn
                    try: v = m.verdict(x, link)[0]
                    except ValueError as q: v = "error"
                    say.setdefault((log, link), []).append(v)
        for k, v in say.items():
            if v[0] == "error" or len(set(v)) == 1: T["the same"] += 1; continue
            firm = {x for x in v if x not in ("compare", "error")}; T["sometimes compare" if len(firm) <= 1 else "CHANGES"] += 1
            if len(firm) > 1: bad.append((k, v, s.tolist(), e.tolist(), l.tolist(), D.new.tolist(), D.X.tolist()))
    print(sys.argv[1], dict(T), len(bad), bad[:2])
