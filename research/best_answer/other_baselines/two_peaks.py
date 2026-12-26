"""Samples whose likelihood has two peaks, the coefficients at their best: the
local maxima of a fine grid of (a, b), each followed to its top."""
import sys, warnings
import numpy as np
from scipy.optimize import minimize
from surpyval.univariate.regression import _baseline_cover as C
np.seterr(all="ignore")
CASES = [("hazard","normal"),("hazard","logistic"),("hazard","largest"),("odds","normal"),("odds","smallest"),("odds","largest")]
def peaks(p):
    A = np.linspace(-9, 9, 61); L = np.linspace(-3, 3.5, 53)
    a, l = np.meshgrid(A, L, indexing="ij"); t = np.c_[a.ravel(), np.exp(l.ravel())]
    v = p.profile(t)[0].reshape(a.shape); w = np.pad(v, 1, constant_values=np.inf); ok = np.isfinite(v)
    for i in range(3):
        for j in range(3): ok &= v >= w[i:i+a.shape[0], j:j+a.shape[1]]
    out = []
    for i, j in np.argwhere(ok):
        f = lambda q: -p.profile(np.array([[q[0], np.exp(q[1])]]))[0][0]
        q = np.array([A[i], L[j]])
        for _ in range(3): q = minimize(f, q, method="Nelder-Mead", options=dict(xatol=1e-10, fatol=1e-12)).x
        if all(np.abs(q-o[0]).max() > .05 for o in out): out.append((q, -f(q)))
    return out
if __name__ == "__main__":
    for i, (link, law) in enumerate(CASES):
        rng = np.random.default_rng([int(sys.argv[1]), i]); two = 0; shown = 0
        for r in range(int(sys.argv[2])):
            n = int(rng.integers(6, 14)); g = np.arange(n) % 2
            x = np.round(rng.weibull(rng.choice([1., 3.]), n)*10*np.exp(rng.normal()*g)+.5, 0); k = (rng.random(n) < .3)*1
            if np.ptp(x) == 0 or not (k[g == 0] == 0).any() or not (k[g == 1] == 0).any(): continue
            p = C.Problem(link, law, np.log(x), g[:, None].astype(float), k, np.ones(n)); q = peaks(p)
            if len(q) > 1:
                two += 1
                if shown < 2: shown += 1; print(link, law, x.tolist(), k.tolist(), [(np.round(a, 3).tolist(), round(float(b), 5)) for a, b in q], flush=True)
        print(link, law, two, "with two of", sys.argv[2], flush=True)
