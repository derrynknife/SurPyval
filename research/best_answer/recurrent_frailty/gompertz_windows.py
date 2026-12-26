"""PH, AFT, PO and AH with a Gompertz: windows with a right end, a left end and both; units."""

import numpy as np, warnings, surpyval as sp, sys, json, time

warnings.simplefilter("ignore")
Gz = sp.Gompertz
np.seterr(all="ignore")
part = int(sys.argv[1])
out = open(sys.argv[2], "w")
for s in range(36):
    if s % 2 != part:
        continue
    r = np.random.default_rng([2385, 1, s])
    n = int([8, 20, 50][s % 3])
    a = [-0.08, -0.03, 0.001, 0.03, 0.1][s % 5]
    N = 60 * n
    arg = 1 + a * r.exponential(1, N) / 0.05
    y = np.where(arg > 0, np.log(np.maximum(arg, 1e-300)) / a, 1e9)
    W = (
        r.uniform(15, 60, N)
        if s % 4 == 1
        else np.full(N, [25.0, 60.0, 200.0][(s // 3) % 3])
    )
    L = r.uniform(0, 12, N) * (r.random(N) < 0.7)
    z = r.normal(size=N)
    for side in ("right", "left", "both"):
        ok = (y < W if side != "left" else y < 1e8) & (
            y > L if side != "right" else True
        )
        k0 = np.flatnonzero(ok)[:n]
        x = np.round(y[k0], 1) + 0.1
        T = W[k0] + 0.2
        l = L[k0]
        Z = z[k0][:, None]
        m = x.size
        if m < 5:
            continue
        for k in (1.0, 1e-3, 7.0, 1e3):
            w = {}
            if side != "left":
                w["tr"] = T * k
            if side != "right":
                w["tl"] = l * k
            for nm in ("PH", "AFT", "PO", "AH"):
                t = time.time()
                try:
                    q = getattr(sp, nm)(Gz).fit(x * k, Z=Z, **w)
                    out.write(
                        json.dumps(
                            [
                                f"{s} {side}",
                                nm + " " + side,
                                k,
                                -float(q._neg_ll) + m * np.log(k),
                                str(q.maximum),
                                np.ravel(np.asarray(q.params, float)).tolist(),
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
                                f"{s} {side}",
                                nm + " " + side,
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
