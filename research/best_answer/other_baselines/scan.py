"""How often does a search over (a, b), the coefficients at their best, find
more than the fit? Covariates at 30 and 31, and ordinary ones."""
import sys, time, warnings, collections
import numpy as np
from scipy.optimize import minimize
from study import B, NAMES, draw
from surpyval.univariate.regression import _covered as V
from surpyval.utils.no_maximum import NoFiniteMaximumError
warnings.simplefilter("ignore"); np.seterr(all="ignore")
def points(q):
    """(log r, logit of the angle over pi) -> (a, b)"""
    r = np.exp(q[:, 0]); u = np.pi/(1+np.exp(-q[:, 1]))
    return np.c_[r*np.cos(u), r*np.sin(u)]
def scan(p, top=4, far=14.0):
    R, F = np.meshgrid(np.arange(-3, far, .5), np.arange(-14, 14.1, .7), indexing="ij")
    q = np.c_[R.ravel(), F.ravel()]
    val = np.concatenate([p.profile(points(w))[0] for w in np.array_split(q, 4)]).reshape(R.shape)
    pad = np.pad(val, 1, constant_values=-np.inf); loc = np.isfinite(val)
    for i in (-1, 0, 1):
        for j in (-1, 0, 1): loc &= val >= pad[1+i:pad.shape[0]-1+i, 1+j:pad.shape[1]-1+j]
    idx = np.argwhere(loc); idx = idx[np.argsort(-val[tuple(idx.T)])][:top]
    at = np.array([[R[i, j], F[i, j]] for i, j in idx]); here = val[tuple(idx.T)]
    k = len(at); frame = np.tile(np.diag([.5, .7]), (k, 1, 1)); g = np.array([[i, j] for i in np.linspace(-1, 1, 5) for j in np.linspace(-1, 1, 5)])
    for _ in range(30):
        w = at[:, None]+np.einsum("gi,kij->kgj", g, frame)
        v = p.profile(points(w.reshape(-1, 2)))[0].reshape(k, -1)
        j = np.argmax(v, 1); m = np.arange(k); up = v[m, j] > here
        step = w[m, j]-at
        edge = np.abs(g[j]).max(1) == 1
        at = np.where(up[:, None], w[m, j], at); here = np.maximum(here, v[m, j])
        # along the last step where it went to the edge, else closer in
        for n in range(k):
            if up[n] and edge[n]:
                d = step[n]; frame[n] = np.array([1.5*d, .5*np.array([-d[1], d[0]])])
            else: frame[n] *= .5
    n = int(np.argmax(here)); return here[n], at[n]
if __name__ == "__main__":
    seed, reps, how = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    for name in sys.argv[4].split(","):
        f = B[name]; rng = np.random.default_rng([seed, NAMES.index(name), 99]); out = []; T = []
        for _ in range(reps):
            x, Z, c = draw(rng, how)
            try: m = f.fit(x, Z, c=c)
            except (NoFiniteMaximumError, ValueError): continue
            q = V._terms_of(f._penalised_kind, m.distribution, m.data, m.params, ())
            if q is None: continue
            a = time.perf_counter(); v, at = scan(q.problem); T.append(time.perf_counter()-a)
            out.append((round(v-q.problem.value(q.t, q.gamma), 5), m.maximum[:12], np.round(np.exp(at[0]), 1)))
        print(name, how, "short by > 1e-5:", [o for o in out if o[0] > 1e-5], "of", len(out), "| scan below fit:", [o for o in out if o[0] < -1e-5], "%.0f ms" % (1e3*np.median(T)), flush=True)
