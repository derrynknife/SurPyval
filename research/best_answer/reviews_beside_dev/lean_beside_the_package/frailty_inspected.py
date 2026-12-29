"""The numbers that the check of a shared-frailty fit with units inspected rests on
(frailty.rst, Theorems 17, 19a and "How it is used", Lemma 5), on random samples, against
integrals worked out here by Gauss-Legendre in the log of the frailty."""
import sys, time, warnings
import numpy as np
from scipy.special import gammaln
warnings.filterwarnings("ignore")
from surpyval.univariate.regression.frailty import _inspected_variance_proof as P

X, W = np.polynomial.legendre.leggauss(40)

def group_logs(d, phi, theta, fam):
    """The log-likelihood: every group's mean over its frailty, by itself."""
    A, B = d.hazards(phi)
    out = d.events * np.log(phi[1]) if d.shaped else 0.0
    if theta == 0:
        edges = None
    nu = np.inf if theta == 0 else 1 / theta
    for g in range(d.G):
        r = d.inv == g
        def ll(w):
            u = np.exp(w)[:, None]
            a, b, n = A[r], B[r], d.n[r]
            f = -u * a
            ex, se = d.exact[r], d.inspected[r]
            f = f + np.where(ex, np.log(np.where(ex, a, 1)) + w[:, None], 0)
            f = f + np.where(se, np.log(np.where(se, -np.expm1(-u * np.where(se, b - a, 1.0)), 1)), 0)
            return f @ n
        if theta == 0:
            out += ll(np.zeros(1))[0]; continue
        def lf(w):
            if fam == "gamma":
                return ll(w) + nu * (w - np.exp(w)) + nu * np.log(nu) - gammaln(nu)
            return ll(w) - nu * w * w / 2 + .5 * np.log(nu / 2 / np.pi)
        lo, hi = -700.0, 12.0
        for _ in range(12):                     # close in on where it is
            w = np.linspace(lo, hi, 401); v = lf(w); v[~np.isfinite(v)] = -np.inf
            k = np.flatnonzero(v > v.max() - 45); lo2, hi2 = w[max(k[0]-1, 0)], w[min(k[-1]+1, 400)]
            if (hi2 - lo2) > .9 * (hi - lo): break
            lo, hi = lo2, hi2
        e = np.linspace(lo, hi, 61); m, h = (e[1:] + e[:-1]) / 2, (e[1:] - e[:-1]) / 2
        w = (m[:, None] + h[:, None] * X).ravel(); c = (h[:, None] * W).ravel()
        v = lf(w); t = v.max(); out += t + np.log(c @ np.exp(v - t))
    return out

rng = np.random.default_rng(20261229)
tally = dict(samples=0, near=0, end=0, proven=0, none=0, lower=0)
worst = dict(near=-np.inf, end=-np.inf, rule=0.0, whole=-np.inf)
t0 = time.time()
for s in range(int(sys.argv[1])):
    fam = ["gamma", "lognormal"][s % 2]; shaped = s % 4 < 2
    G, size = rng.integers(5, 16), rng.integers(2, 6)
    N = G * size; inv = np.repeat(np.arange(G), size); th = rng.choice([0., .2, .7, 1.5])
    u = np.ones(G) if th == 0 else (rng.gamma(1 / th, th, G) if fam == "gamma" else np.exp(rng.normal(0, th ** .5, G)))
    Z = rng.normal(size=(N, rng.integers(0, 2)))
    b = 1.6 if shaped else 1.0
    x = (rng.exponential(size=N) / (u[inv] * np.exp(Z.sum(1) * .5))) ** (1 / b)
    kind = rng.integers(0, 4, N); low, high = x.copy(), x.copy()
    look = np.array([0, .3, .6, 1., 1.6, 2.5, 4.])
    for i in range(N):
        if kind[i] == 1:
            c = rng.exponential(1.5) + .05
            if x[i] > c: low[i], high[i] = c, np.inf
        elif kind[i] == 2:
            j = np.searchsorted(look, x[i]); low[i] = look[j - 1]; high[i] = look[j] if j < look.size else np.inf
        elif kind[i] == 3:
            c = rng.uniform(.2, 2); low[i], high[i] = (0, c) if x[i] <= c else (c, np.inf)
    d = P.Data(low, high, np.ones(N), Z, inv, shaped); tally["samples"] += 1
    free = np.arange(d.d)
    phi = np.zeros(d.d); 
    if shaped: phi[1] = 1.0
    none = d.solve(phi, None, fam, free); value, top, S = d.top(none, None, fam, free)
    if not np.isfinite(top) or S is None: continue
    # a fit: the best over a grid of variances
    best, at, ph = value, 0.0, none
    for t in np.geomspace(.01, 8, 14):
        q = d.solve(ph, 1 / t, fam, free); v = d.terms(q, 1 / t, fam)[0]
        if np.isfinite(v):
            ph = q
            if v > best: best, at, pb = v, t, q
    if at:
        for t in at * np.linspace(.7, 1.4, 29):
            q = d.solve(pb, 1 / t, fam, free); v = d.terms(q, 1 / t, fam)[0]
            if v > best: best, at, pb = v, t, q
    else: pb = none
    worst["rule"] = max(worst["rule"], abs(group_logs(d, pb, at, fam) - best))
    near = P._beside_none(d, fam, none, top, S, best + 9e-7 - top) if at else P._beside_none(d, fam, none, top, S, 1.0)
    if near:
        tally["near"] += 1; t1, m = near
        for _ in range(25):
            t = t1 * rng.uniform() ** .5; q = none + S @ rng.normal(size=d.d) * rng.choice([.01, .1, .5, 1.5])
            if d.inside(q): worst["near"] = max(worst["near"], group_logs(d, q, t, fam) - m)
        q = d.solve(none, 1 / t1, fam, free); worst["near"] = max(worst["near"], group_logs(d, q, t1, fam) - m)
    low_nu = P._end(d, fam, pb, best)
    if low_nu:
        tally["end"] += 1
        for f in (1, .5, .1):
            q = d.solve(pb, low_nu * f, fam, free)
            for p in [q, *(q + S @ rng.normal(size=d.d) * .5 for _ in range(4))]:
                if d.inside(p):
                    v = group_logs(d, p, 1 / (low_nu * f), fam)
                    if np.isfinite(v): worst["end"] = max(worst["end"], v - best)
    c = P.cover(d, fam, pb, at)
    if c.gap is not None:
        tally["proven"] += 1
        for t in np.r_[np.geomspace(1e-3, 60, 25)]:
            v = d.terms(d.solve(pb, 1 / t, fam, free), 1 / t, fam)[0]
            if np.isfinite(v): worst["whole"] = max(worst["whole"], v - best - c.gap)
    elif c.better is not None: tally["lower"] += 1
    else: tally["none"] += 1
print(tally); print(worst); print(round(time.time() - t0), "s")
