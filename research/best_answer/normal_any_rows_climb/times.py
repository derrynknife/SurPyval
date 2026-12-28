import numpy as np, surpyval as sp, time, warnings, sys
from unittest import mock
from surpyval.univariate.parametric.fitters import mle

warnings.simplefilter("ignore")
inf = np.inf


def go(D, kw, k):
    D.fit(**kw)
    t = time.time()
    for _ in range(k):
        m = D.fit(**kw)
    return (time.time() - t) / k * 1e3, m


for N in map(int, sys.argv[1:]):
    for D in (sp.Normal, sp.LogNormal):
        for what in ("run+entry", "run+ends", "found+entry", "ranges+both"):
            rng = np.random.default_rng([N, 8])
            z = rng.normal(size=6 * N)
            LN = D is sp.LogNormal
            x = np.exp(2 + 0.4 * z) if LN else 20 + 4 * z
            mid = np.exp(2) if LN else 20
            lo = np.full(6 * N, -inf)
            hi = np.full(6 * N, inf)
            if "entry" in what or "both" in what:
                lo = mid * rng.choice(np.linspace(0.4, 0.95, 12), 6 * N)
            if "ends" in what or "both" in what:
                hi = mid * rng.choice(np.linspace(1.2, 2.5, 12), 6 * N)
            q = np.flatnonzero((x > lo) & (x < hi))[:N]
            x, lo, hi = x[q], lo[q], hi[q]
            u = rng.random(N)
            c = np.zeros(N, int)
            X = x
            if "run" in what:
                cut = mid * rng.choice(np.linspace(1, 1.15, 5), N)
                c = np.where((x > cut) & (cut > lo) & (cut < hi), 1, 0)
                X = np.where(c == 1, cut, x)
            if "found" in what:
                cut = mid * rng.choice(np.linspace(1, 1.3, 5), N)
                c = np.where((x < cut) & (u < 0.4) & (cut < hi), -1, 0)
                X = np.where(c == -1, cut, x)
            if "ranges" in what:
                g = mid * 0.08
                a = np.maximum(np.floor(x / g) * g, lo)
                b = np.minimum(np.floor(x / g) * g + g, hi)
                c = np.where(u < 0.5, 2, 0)
                X = np.column_stack(
                    [np.where(c == 2, a, x), np.where(c == 2, b, x)]
                )
            kw = dict(x=X, c=c, tl=lo, tr=hi)
            k = 5 if N < 1e4 else 2
            a, m = go(D, kw, k)
            with mock.patch.object(mle, "_up_a_peak", lambda _: None):
                b, s = go(D, kw, k)
            print(
                f"{N:6d} {D.name:9s} {what:12s} new {a:7.1f} ms {m.maximum}  dev {b:7.1f} ms {s.maximum} dll {m.neg_ll()-s.neg_ll():.1e}",
                flush=True,
            )
