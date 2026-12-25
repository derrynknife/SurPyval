"""LogNormal with running units: a maximum although the likelihood falls from the flat law. The smallest found.
python example_no_rise.py SEED COVARIATES SECONDS"""
import sys, time
from test_late import *
def look(D, rng, tries=12):
    q = D.X.shape[1]; r0 = D.d.sum()/(D.y-D.l).sum(); every = charts(D, "probit", 1)[2]
    return climb(D, "probit", every, [np.r_[rng.uniform(-3, 2.5), r0*(np.eye(q)[0]+rng.normal(0, 1.5, q))] for _ in range(tries)])
if __name__ == "__main__":
    rng = np.random.default_rng(int(sys.argv[1])); best = None; t = time.time(); n = c = 0
    while time.time()-t < float(sys.argv[3]):
        p = int(sys.argv[2]); D = sample(rng, p, 0)
        if best is not None and (len(D.y), p) >= best[0]: continue
        if np.linalg.matrix_rank(D.X) < p+1: continue
        v = verdict(D, "probit"); n += 1
        if v[2] != "no rise" or D.d.all() or slope(D, "probit", bound(D, "probit")[2]) > -1e-6: continue
        c += 1; L, at = look(D, rng, 6)
        if L > v[1]+1e-6: best = ((len(D.y), p), D, v, L, at)
    print(n, "samples,", c, "with no rise"); 
    if best: k, D, v, L, at = best; print(k, D.d.astype(int).tolist(), np.exp(D.y).round().tolist(), np.exp(D.l).round().tolist(), D.X.tolist(), v, L, at)
