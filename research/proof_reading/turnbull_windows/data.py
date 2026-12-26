"""Samples for comparing Turnbull fits: SEED fixed before any was fitted."""
import numpy as np, pickle
SEED = 20261226
rng = np.random.default_rng(SEED)
inf = np.inf
out = []
def cohort(units, d, scale=10.0, round_=None, cens=0.3, exact=0.3, right=0.2,
           onesided=False, open_=False):
    """units in d cohorts with windows closed on both sides"""
    m = 40 * units + 200
    x = rng.weibull(1.5, m) * scale
    a = np.sort(rng.uniform(0, 0.8 * scale, d)); a[0] = 0
    b = a + rng.uniform(0.7, 2.5, d) * scale
    if open_: b[-1] = inf
    k = rng.integers(0, d, m)
    tl, tr = a[k], b[k]
    if round_ is not None:
        x = np.maximum(np.round(x / round_), 1) * round_
        tl, tr = np.round(tl / round_) * round_, np.round(tr / round_) * round_
    ok = np.flatnonzero((x > tl) & (x <= tr))[:units]
    x, tl, tr = x[ok], tl[ok], tr[ok]
    if onesided: tr = np.full(len(x), inf)
    u = rng.random(len(x))
    xl, xr = x.copy(), x.copy(); c = np.zeros(len(x), int)
    g = 0.15 * scale
    iv = u > exact + right
    xl[iv] = np.maximum(np.floor(x[iv] / g) * g, tl[iv]); xr[iv] = np.minimum(np.ceil(x[iv] / g) * g, tr[iv])
    iv &= xr > xl; c[iv] = 2
    same = ~iv; xl[same] = x[same]; xr[same] = x[same]
    r = (u > exact) & (u <= exact + right)
    xl[r] = xr[r] = tl[r] + (x[r] - tl[r]) * rng.uniform(0.05, 1, r.sum()); c[r] = 1
    return dict(xl=xl, xr=xr, c=c, n=np.ones(len(x), int), tl=tl, tr=tr)
def add(kind, d): out.append((kind, d))
for s in (10, 30, 100):
    for d in (1, 2, 3, 5):
        for _ in range(6):
            add(f"cohorts", cohort(s, d)); add("rounded", cohort(s, d, round_=1.0))
            add("failures only", cohort(s, d, exact=1, right=0))
            add("interval only", cohort(s, d, exact=0, right=0))
            add("one side", cohort(s, d, onesided=True))
            add("one open", cohort(s, d, open_=True))
for f in (1e-6, 1e6):
    for d in (1, 2, 3):
        for _ in range(8):
            add(f"ages {f:g}", cohort(40, d, scale=10 * f))
for _ in range(20):
    c = cohort(30, 2)
    n = len(c["c"])
    e = {k: v.copy() for k, v in c.items()}; e["tl"][:] = 0; e["tr"][:] = inf; add("shuts out nothing, inf", e)
    e = {k: v.copy() for k, v in c.items()}; e["tl"][:] = 0; e["tr"][:] = 1e3; add("shuts out nothing, wide", e)
    e = {k: v.copy() for k, v in c.items()}; lo = e["xl"].min() * .5; e["tl"][:] = lo; e["tr"][:] = inf; add("one entry age", e)
    e = {k: v.copy() for k, v in c.items()}; e["tl"][:] = lo; e["tr"][:] = e["xr"].max(); add("one entry age, one end", e)
    e = dict(xl=np.full(n, 5.), xr=np.full(n, 5.), c=np.zeros(n, int), n=np.ones(n, int), tl=rng.choice([0, 1., 2], n), tr=rng.choice([6., 8, inf], n)); add("alike, failed", e)
    e = dict(e, xr=np.full(n, 6.), c=np.full(n, 2)); add("alike, interval", e)
    e = dict(e, xr=e["xl"], c=np.ones(n, int)); add("alike, running", e)
    x = rng.uniform(1, 9, n); cc = np.ones(n, int); cc[rng.integers(n)] = 0
    e = dict(xl=x, xr=x, c=cc, n=np.ones(n, int), tl=x * rng.random(n) * rng.integers(0, 2), tr=np.full(n, 10.)); add("one failure", e)
    x = rng.integers(2, 9, n).astype(float); tl = rng.integers(0, 3, n).astype(float); x = np.maximum(x, tl + 1)
    tl[: n // 3] = np.maximum(np.sort(x)[: n // 3] , 0); x[: n // 3] = tl[: n // 3] + rng.integers(1, 3, n // 3)
    e = dict(xl=x, xr=x, c=rng.integers(0, 2, n), n=rng.integers(1, 4, n), tl=tl, tr=np.full(n, inf)); add("entry tied with failure", e)
    e = dict(e, tr=np.where(rng.random(n) < .5, 12., 15.)); add("entry tied, both sides", e)
K = rng.integers
for _ in range(150):
    m, k = int(K(3, 9)), int(K(3, 7))
    a, lo, hi, b = np.sort(K(0, k, (m, 4)), axis=1).T
    add("small random", dict(xl=lo * 1., xr=hi + 1., c=np.full(m, 2), n=K(1, 10, m), tl=a * 1., tr=b + 1.))
big = [("2000 rounded", cohort(2000, 2, round_=1.0)), ("2000 cohorts 2", cohort(2000, 2)),
       ("2000 interval", cohort(2000, 3, exact=0, right=0)), ("2000 one side", cohort(2000, 3, onesided=True)),
       ("2000 failures", cohort(2000, 3, exact=1, right=0))]
sizes = [(f"time {s}", cohort(s, 2)) for s in (50, 100, 200, 400)] + [(f"time int {s}", cohort(s, 2, exact=0, right=0)) for s in (100, 1000)]
pickle.dump((out, big, sizes), open("data.pkl", "wb")); print(len(out))
