"""python tally.py COVARIATES SHARE_FROM_NEW SECONDS: how often the data alone decide, parts 2 and 4."""
import sys, collections, time
import numpy as np, seen as sn, ranges as rg, test_seen as ts, test_ranges as tr
p, pnew, sec = int(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]); rng = np.random.default_rng(77); t = time.time(); T = collections.Counter(); n = 0
while time.time()-t < sec:
    D = ts.sample(rng, p, pnew)
    if np.linalg.matrix_rank(D.X) < p+1 or not D.J.any() or not D.R.any(): continue
    n += 1
    for link in ("cloglog", "probit"):
        try: v = sn.verdict(D, link); T[link, v[0], v[2]] += 1
        except ValueError as e: T[link, str(e)] += 1
print('no exact failure', p, pnew, n); [print('  ', *k, round(100*v/n, 1), '%') for k, v in sorted(T.items())]
if p == 0:
    T = collections.Counter(); n = 0; t = time.time()
    while time.time()-t < sec/2:
        D = tr.sample(rng, 0, 0)
        if not (D.J | D.R).any(): continue
        n += 1
        for link in ("cloglog", "probit"): v = rg.verdict(D, link); T[link, v[0], v[2]] += 1
    print('part 2, no covariates', n); [print('  ', *k, round(100*v/n, 1), '%') for k, v in sorted(T.items())]
