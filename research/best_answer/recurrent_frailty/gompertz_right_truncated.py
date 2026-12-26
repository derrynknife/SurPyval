"""Right-truncated Gompertz: windows one end, own ends, wide and tight; plain, limited share, PH, AFT, PO; units."""

import numpy as np, warnings, surpyval as sp, sys, json, time

warnings.simplefilter("ignore")
Gz = sp.Gompertz
np.seterr(all="ignore")
from scipy.optimize import minimize

part = int(sys.argv[1])
out = open(sys.argv[2], "w")
best = len(sys.argv) > 3


def ll(m):
    v = getattr(m, "_neg_ll", None)
    v = m.neg_ll if v is None else v
    return -float(v() if callable(v) else v)


def nll(p, x, T):
    a, b = p[0], np.exp(p[1])
    f = lambda t: b * t if abs(a) < 1e-12 else b / a * np.expm1(a * t)
    v = -np.sum(np.log(b) + a * x - f(x) - np.log(-np.expm1(-f(T))))
    return v if np.isfinite(v) else 1e10


for s in range(60):
    if s % 2 != part:
        continue
    r = np.random.default_rng([2385, s])
    n = int([8, 20, 50][s % 3])
    a = [-0.08, -0.03, 0.001, 0.03, 0.1][s % 5]
    N = 20 * n
    arg = 1 + a * r.exponential(1, N) / 0.05
    y = np.where(arg > 0, np.log(np.maximum(arg, 1e-300)) / a, 1e9)
    W = (
        r.uniform(15, 60, N)
        if s % 4 == 1
        else np.full(N, [25.0, 60.0, 200.0][(s // 3) % 3])
    )
    k0 = np.flatnonzero(y < W)[:n]
    x, T = np.round(y[k0], 1) + 0.1, W[k0] + 0.2
    Z = r.normal(size=(x.size, 1))
    n = x.size
    if n < 5:
        continue
    if best:
        m = x.mean()
        v = min(
            minimize(
                nll,
                [q / m, np.log(b / m)],
                args=(x, T),
                method="Nelder-Mead",
                options=dict(
                    xatol=1e-9, fatol=1e-11, maxiter=3000, maxfev=3000
                ),
            ).fun
            for q in (-3, -1, -0.3, 0.01, 0.5, 2)
            for b in (0.1, 0.5, 2)
        )
        out.write(json.dumps([s, "plain", "search", -v]) + "\n")
        out.flush()
        continue
    for k in (1.0, 1e-3, 7.0, 1e3):
        F = {
            "plain": lambda: Gz.fit(x * k, tr=T * k),
            "lfp": lambda: Gz.fit(x * k, tr=T * k, lfp=True),
            "PH": lambda: sp.PH(Gz).fit(x * k, Z=Z, tr=T * k),
            "AFT": lambda: sp.AFT(Gz).fit(x * k, Z=Z, tr=T * k),
            "PO": lambda: sp.PO(Gz).fit(x * k, Z=Z, tr=T * k),
        }
        for nm, f in F.items():
            t = time.time()
            try:
                m = f()
                out.write(
                    json.dumps(
                        [
                            s,
                            nm,
                            k,
                            ll(m) + n * np.log(k),
                            str(m.maximum),
                            np.ravel(np.asarray(m.params, float)).tolist(),
                            0,
                            time.time() - t,
                        ]
                    )
                    + "\n"
                )
            except Exception as e:
                out.write(
                    json.dumps(
                        [
                            s,
                            nm,
                            k,
                            None,
                            "REF " + str(e)[:50],
                            None,
                            0,
                            time.time() - t,
                        ]
                    )
                    + "\n"
                )
            out.flush()
