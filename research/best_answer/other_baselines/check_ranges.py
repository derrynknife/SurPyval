"""check_inequalities.py with units that failed between two ages, against the
likelihood of the package's test."""
import sys, numpy as np
from surpyval.tests.univariate.regression import test_baseline_cover as T
np.seterr(all="ignore"); seed, reps = map(int, sys.argv[1:3])
for i, (link, law) in enumerate(T.CURVES):
    rng = np.random.default_rng([seed, i]); worst = -np.inf; n = ranges = edge = 0
    for _ in range(reps):
        p, L = T._problem(rng, link, law); m, q = 20, p.Z.shape[1]
        if not p.many.size: continue
        t = np.c_[3*rng.normal(size=m), np.exp(rng.normal(size=m)-rng.choice([0, 3]))]
        E = rng.normal(size=(m, 2, 2))*10**rng.uniform(-3, .3, m)[:, None, None]
        top, _, f, _ = p.ceilings(t, E, np.zeros((m, q)))
        for j in np.flatnonzero(np.isfinite(top)):
            for _ in range(10):
                x = np.clip(rng.uniform(-1.6, 1.6, 2), -1, 1); at = t[j]+x@E[j]
                if at[1] <= 0: continue
                g = p.highest(at[None], f.gamma[j:j+1])[1].gamma[0]; v = L(at, g)
                if np.isfinite(v): n += 1; ranges += p.many.size; edge += (t[j]-np.abs(E[j]).sum(0))[1] < 0; worst = max(worst, (v-top[j])/(1+abs(v)))
    print(link, law, n, "points,", edge, "in cells at the edge b = 0, worst excess %.1e" % worst, flush=True)
