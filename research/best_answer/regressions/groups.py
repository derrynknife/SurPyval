"""python groups.py SEED COVARIATES SECONDS: section 3 of part 1 against a search. Covariates name 1 to 3 groups. Is anything above B?"""
import sys, time, collections
from test_late import *
seed, p, sec = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]); rng = np.random.default_rng(seed); t = time.time(); T = collections.Counter(); w = -9
while time.time()-t < sec:
    D = sample(rng, p, 0); 
    if p: D.X[:, 1] = rng.integers(0, 2, len(D.y)); 
    if p == 2: D.X[:, 2] = np.where(D.X[:, 1] == 1, 0, rng.integers(0, 2, len(D.y)))
    if np.linalg.matrix_rank(D.X) < p+1: continue
    v = verdict(D, "probit"); T[v[0], v[2]] += 1
    if v[2] != "early in every group": continue
    r0 = D.d.sum()/D.D.sum(); every = charts(D, "probit", 1)[2]; L = climb(D, "probit", every, [np.r_[rng.uniform(-3, 3), r0*(np.eye(p+1)[0]+rng.normal(0, 2, p+1))] for _ in range(10)])[0]; w = max(w, (L-v[1])/(1+abs(v[1])))
print(seed, p, dict(T), 'largest (best found - B), relative', w)
