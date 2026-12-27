"""One-sample Gompertz with a right window end: exact, interval, left, right censored, counts, some windows without an end."""

import numpy as np, warnings, surpyval as sp, sys, json, time

warnings.simplefilter("ignore")
G = sp.Gompertz
np.seterr(all="ignore")
part = int(sys.argv[1])
out = open(sys.argv[2], "w")
for s in range(160):
    if s % 2 != part:
        continue
    r = np.random.default_rng([2385, 3, s])
    n = int([4, 7, 12, 30][s % 4])
    a = [-0.08, 0.001, 0.05, 0.15][(s // 4) % 4]
    N = 60 * n
    arg = 1 + a * r.exponential(1, N) / 0.06
    y = np.where(arg > 0, np.log(np.maximum(arg, 1e-300)) / a, 1e9)
    W = r.uniform(8, 60, N) if s % 3 else np.full(N, 30.0)
    L = r.uniform(0, 6, N) * (r.random(N) < 0.4)
    k0 = np.flatnonzero((y < W) & (y > L))[:n]
    y, W, L = np.round(y[k0], 1) + 0.1, W[k0] + 1.0, L[k0] * 0.9
    m = y.size
    if m < 3:
        continue
    w = np.ceil(W).astype(float)
    cnt = r.integers(1, 4, m)
    lo = np.floor(y / 3) * 3
    hi = np.minimum(lo + 3, w)
    lo = np.where(lo < L, L, lo)
    xi = np.column_stack([lo, hi])
    mix = np.where(
        (np.arange(m) % 2 == 0)[:, None], xi, np.column_stack([y, y])
    )
    c1 = (r.random(m) < 0.4).astype(int)
    c1[0] = 0
    wr = np.where((c1 == 1), np.inf, w)
    cl = np.where(r.random(m) < 0.25, -1, 0)
    cl[0] = 0
    D = {
        "exact": dict(x=y, tr=w),
        "exact late": dict(x=y, tr=w, tl=L),
        "interval": dict(x=xi, tr=w),
        "mixed": dict(x=mix, tr=w, n=cnt),
        "interval late": dict(x=xi, tr=w, tl=L),
        "running": dict(x=y, c=c1, tr=wr),
        "running late": dict(x=y, c=c1, tr=wr, tl=L),
        "left": dict(x=y, c=cl, tr=w),
    }
    for nm, d in D.items():
        for lf in (False, True):
            for k in ((1.0, 1e3) if not lf else (1.0,)):
                e = {
                    q: (v * k if q in ("x", "tr", "tl") else v)
                    for q, v in d.items()
                }
                t = time.time()
                try:
                    q = G.fit(**e, lfp=lf)
                    out.write(
                        json.dumps(
                            [
                                s,
                                nm + (" lfp" if lf else ""),
                                k,
                                -float(q.neg_ll()),
                                str(q.maximum),
                                np.ravel(q.params).tolist(),
                                0,
                                time.time() - t,
                            ]
                        )
                        + "\n"
                    )
                except Exception as ex:
                    out.write(
                        json.dumps(
                            [
                                s,
                                nm + (" lfp" if lf else ""),
                                k,
                                None,
                                type(ex).__name__ + " " + str(ex)[:70],
                                None,
                                0,
                                time.time() - t,
                            ]
                        )
                        + "\n"
                    )
                out.flush()
