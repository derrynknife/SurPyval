"""Random cells and wedges: no point in them is above their ceiling. The
likelihood is worked out here, from scipy.stats alone."""
import sys
import numpy as np
from scipy import stats
from surpyval.univariate.regression import _baseline_cover as B
from surpyval.univariate.regression._baseline_curves import _SIDES
LAWS = dict(normal=stats.norm, logistic=stats.logistic, smallest=stats.gumbel_l, largest=stats.gumbel_r)

def own(p, link, law, t, g):
    G = LAWS[law]; v = t[0]+t[1]*p.y; e = p.known+p.Z@g; k = p.kind
    lS, lF, lf = G.logsf(v), G.logcdf(v), G.logpdf(v)
    if link == "hazard":
        H = np.exp(e)*-lS
        out = np.where(k == 0, lf-lS+e-H, np.where(k == 1, -H, np.log(-np.expm1(-H))))
        small = (H < 1e-300) & (k == 2)
        out = np.where(small, lF+e, out)
    else:
        # odds of failing times e^e
        d = np.logaddexp(lS, lF+e)
        out = np.where(k == 0, lf+e-2*d, np.where(k == 1, lS-d, lF+e-d))
    return float(out@p.n+p.failures*np.log(t[1]))

def problem(rng, link, law):
    n = int(rng.integers(5, 40)); q = int(rng.integers(0, 3))
    Z = np.where(rng.random(q) < .5, rng.normal(size=(n, q)).round(2), rng.integers(0, 2, (n, q))).reshape(n, q)
    y = np.round(rng.normal(size=n)*rng.choice([1, 5]), int(rng.integers(0, 3)))
    k = rng.choice([0, 0, 1, 2], n); k[0] = 0
    if np.ptp(y) == 0: y[0] += 1
    return B.Problem(link, law, y, Z, k, rng.integers(1, 4, n).astype(float))

def run(seed, reps):
    np.seterr(all="ignore"); worst = {}; count = {}
    for i, (link, law) in enumerate(_SIDES):
        rng = np.random.default_rng([seed, i]); w1 = w2 = -np.inf; c1 = c2 = 0
        for _ in range(reps):
            p = problem(rng, link, law); q = p.Z.shape[1]
            m = 20
            t = np.c_[rng.normal(size=m)*3, np.exp(rng.normal(size=m))]
            E = rng.normal(size=(m, 2, 2))*10**rng.uniform(-3, .5, m)[:, None, None]
            top, here, found, _ = p.ceilings(t, E, np.zeros((m, q)))
            for j in range(m):
                if not np.isfinite(top[j]): continue
                for _ in range(12):
                    x = rng.uniform(-1, 1, 2)
                    if rng.random() < .5: x = np.sign(x)*np.where(rng.random(2) < .6, 1, abs(x))
                    at = t[j]+x@E[j]
                    if at[1] <= 0: continue
                    if rng.random() < .8:
                        _, b = p.highest(at[None], found.gamma[j:j+1]); g = b.gamma[0]
                    else: g = found.gamma[j]+rng.normal(size=q)*.3
                    val = own(p, link, law, at, g); c1 += 1
                    if np.isfinite(val): w1 = max(w1, (val-top[j])/(1+abs(val)))
            a = np.sort(rng.uniform(0, np.pi, (m, 2)), 1); a[:, 1] = a[:, 0]+(a[:, 1]-a[:, 0])*10**rng.uniform(-3, 0, m)
            a[:3, 0] = 0; a[3:6, 1] = np.pi
            f, l = a.T; r = np.exp(rng.uniform(-.5, 2.5, m)); u = f+rng.random(m)*(l-f)
            at = r[:, None]*np.c_[np.cos(u), np.sin(u)]
            n, most, here, fo = p.pulls(at, *p.arcs(f, l), np.zeros((m, q)), rng.random(m) < .3)
            to = r*rng.choice([1, 1.4], m)
            top, falls = p.beyond(r, to, f, l, n, fo)
            for j in range(m):
                if not np.isfinite(top[j]): continue
                for _ in range(12):
                    u = rng.choice([f[j], l[j], rng.uniform(f[j], l[j])])
                    d = rng.uniform(r[j], to[j]) if not falls[j] or rng.random() < .5 else r[j]*np.exp(rng.exponential(1.))
                    at = d*np.array([np.cos(u), np.sin(u)])
                    if at[1] <= 1e-14: continue
                    _, b = p.highest(at[None]); g = b.gamma[0]
                    val = own(p, link, law, at, g); c2 += 1
                    if np.isfinite(val): w2 = max(w2, (val-top[j])/(1+abs(val)))
        print(link, law, "cells: %d points, worst excess %.1e; wedges: %d, %.1e" % (c1, w1, c2, w2), flush=True)

if __name__ == "__main__":
    run(int(sys.argv[1]), int(sys.argv[2]))
