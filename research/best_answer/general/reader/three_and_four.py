"""Three and four parameters; a fit held at a limit; higher peaks elsewhere. Known by a search of its own."""

import sys

sys.path.insert(0, ".")
import numpy as np, time, collections
from scipy.optimize import minimize
from surpyval.utils import box_proof as bp, enclosures as en

np.seterr(all="ignore")
T = float(sys.argv[1])
t0 = time.time()
cnt = collections.Counter()
bad = 0
s = 0
while time.time() - t0 < T:
    r = np.random.default_rng([301, s])
    s += 1
    d = int(r.integers(3, 5))
    K = int(r.integers(2, 4))
    C = r.uniform(-1.5, 1.5, (K, d))
    R = np.exp(r.uniform(-0.3, 0.5, (K, d)))
    W = r.uniform(-0.6, 0, K)
    slope = np.where(r.random(d) < 0.4, -r.uniform(0.05, 0.4, d), 0.0)
    edge = r.random(d) < 0.4
    low = np.where(edge, 0.0, -3.0)
    lo = low
    hi = np.full(d, 3.0)

    def f(p, m=en):
        out = None
        for c, q, w in zip(C, R, W):
            one = w
            for i in range(d):
                u = (p[i] - c[i]) * q[i]
                one = (u * u if m is np else u.square()) * -0.5 + one
            out = one if out is None else m.logaddexp(out, one)
        for i in range(d):
            out = out + p[i] * slope[i]
        return out * 4.0

    g = lambda x: float(f([np.float64(v) for v in x], np))
    best = -np.inf
    for c in [*C, *r.uniform(lo, hi, (6, d))]:
        q = minimize(
            lambda x: -g(x),
            np.clip(c, lo, hi),
            bounds=list(zip(lo, hi)),
            method="L-BFGS-B",
            options=dict(ftol=1e-15, gtol=1e-10),
        )
        if -q.fun > best:
            best, x = -q.fun, q.x
    start = x if r.random() < 0.6 else np.clip(C[int(r.integers(K))], lo, hi)
    at = bp.climb(f, start, lower=low, upper=hi)
    if r.random() < 0.3:
        at = np.clip(
            at + r.choice([1e-5, 1e-3, 1e-2]) * r.normal(size=d), lo, hi
        )
    m = bp.prove_maximum(
        f, at, lo, hi, -np.inf, lower=low, upper=hi, boxes=60000
    )
    short = best - g(at)
    held = bool((at == low).any())
    cnt[d, m.status, "held" if held else ""] += 1
    if (
        m.status == "proven"
        and short > 1.0000001e-6
        or m.status == "higher"
        and short < 9e-7
    ):
        bad += 1
        print("BAD", s - 1, m.status, short, at, x)
    if m.only_one and m.gap < short - 1e-12:
        bad += 1
        print("GAP", s - 1, m.gap, short)
    L = bp.local_maximum(f, at, lower=low, upper=hi)
    if L is not None:
        P = np.clip(r.uniform(L.lo, L.hi, (300, d)), lo, hi)
        v = max(g(p) for p in P)
        if v > g(at) + L.gap + 1e-12:
            bad += 1
            print("LOCAL", s - 1)
print(dict(cnt), "wrong", bad)
