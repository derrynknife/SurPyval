import numpy as np, warnings, time, collections
import importlib

T = importlib.import_module("surpyval.univariate.nonparametric.turnbull")
from surpyval.univariate.nonparametric._npmle_proof import *
from surpyval.univariate.nonparametric import _npmle_proof as P
from surpyval.utils.data_formats import xcnt_handler

cap = {}
orig = T._em


def em(p, ranges, ident, tr, *a, **k):
    r = orig(p, ranges, ident, tr, *a, **k)
    cap["r"] = (ranges, r)
    return r


T._em = em


def sample(rng, N, kind):
    X = rng.weibull(1.5, 8 * N) * 10
    tl = (
        np.where(rng.random(8 * N) < 0.6, rng.uniform(0, 8, 8 * N), -np.inf)
        if "l" in kind
        else np.full(8 * N, -np.inf)
    )
    tr = (
        np.where(rng.random(8 * N) < 0.6, rng.uniform(6, 25, 8 * N), np.inf)
        if "r" in kind
        else np.full(8 * N, np.inf)
    )
    ok = (X > tl) & (X <= tr)
    X, tl, tr = X[ok][:N], tl[ok][:N], tr[ok][:N]
    N = len(X)
    c = np.zeros(N, int)
    xl = X.copy()
    xr = X.copy()
    if "c" in kind:
        u = rng.random(N)
        k = u < 0.3
        a = np.floor(X / 2) * 2
        b = a + 2
        a = np.maximum(a, tl)
        b = np.minimum(b, tr)
        c[k] = 2
        xl[k] = a[k]
        xr[k] = b[k]
        k = (u > 0.7) & ~np.isfinite(tr)
        c[k] = 1
        xl[k] = xr[k] = np.maximum(
            X[k] * 0.8, np.where(np.isfinite(tl[k]), tl[k] * 1.0001, 0)
        )
        k = (u > 0.6) & (u < 0.7) & ~np.isfinite(tl)
        c[k] = -1
        xl[k] = xr[k] = np.minimum(X[k] * 1.2, tr[k])
    return dict(xl=xl, xr=xr, c=c, tl=tl, tr=tr)


if __name__ == "__main__":
    for kind in ["l", "r", "lc", "rc", "lr", "lrc"]:
        cnt = collections.Counter()
        tt = [0, 0]
        for seed in range(60):
            rng = np.random.default_rng(seed)
            d = sample(rng, [8, 30, 150][seed % 3], kind)
            x, c, n, t = xcnt_handler(**d)
            cap.clear()
            t0 = time.perf_counter()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                out = T.turnbull(x, c, n, t, "Kaplan-Meier")
            t1 = time.perf_counter()
            if "r" not in cap:
                continue
            ra, r = cap["r"]
            xx = (
                np.column_stack([x, x]).astype(float)
                if x.ndim == 1
                else x.astype(float)
            )
            xl, xr = xx[:, 0].copy(), xx[:, 1].copy()
            xl[c == -1] = -np.inf
            xr[c == 1] = np.inf
            b = out["bounds"]
            et = np.unique(xl[c == 0])
            wl, wh = T._truncation_windows(b, t[:, 0], t[:, 1], et)
            t2 = time.perf_counter()
            a = prove(ra.lo, ra.hi, wl, wh, n, r.d / r.d.sum(), move=False)
            t3 = time.perf_counter()
            a2 = (
                prove(ra.lo, ra.hi, wl, wh, n, r.d / r.d.sum())
                if out["npmle"] not in ("does not exist",)
                else a
            )
            t4 = time.perf_counter()
            f = lambda g: "None" if g is None else "ok" if g <= 1e-6 else "big"
            cnt[(out["npmle"], out["converged"], f(a.gap), f(a2.gap))] += 1
            if f(a2.gap) == "big" and out["npmle"] in ("exists", "not unique"):
                print(kind, seed, len(n), a.gap, a2.gap)
            tt[0] += t1 - t0
            tt[1] += t3 - t2
        print(kind, tt, *cnt.items(), sep="\n   ")
