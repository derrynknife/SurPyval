"""python compare.py NAME DEV NEW: against 60 digits"""

import os, pickle, sys
from collections import Counter
from multiprocessing import Pool
import mpmath as mp
import numpy as np

sys.path.insert(
    0,
    os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "../pymc_late_read"
    ),
)
import reference as R

mp.mp.dps = 60
name = sys.argv[1]
(x, p, a), (_, _, b) = (pickle.load(open(f, "rb")) for f in sys.argv[2:4])
law = R.LAWS[name]


def ref(i):
    X, P = mp.mpf(float(x[i])), [float(v[i]) for v in p]
    out = {}
    for j, k in ((1, "log_sf"), (2, "log_ff"), (0, "log_df")):
        g = (
            (lambda q: law(X, *q)[0])
            if j == 0
            else (lambda q, j=j: mp.log(law(X, *q)[j]))
        )  # noqa: E731
        try:
            if name == "GeneralizedGamma" and abs(P[2]) < 0.04:
                out[k] = None
            else:
                out[k] = R.with_slopes(g, P)
        except Exception:  # noqa: BLE001
            out[k] = None
    return out


if __name__ == "__main__":
    want = Pool(3).map(ref, range(len(x)), chunksize=8)
    C, bad = Counter(), []
    for k in a:
        for i, w in enumerate(want):
            w = w[k]
            if w is None or not np.isfinite(w).all():
                C[k, "no reference"] += 1
                continue
            w = np.array(w)
            s = np.array(
                [max(1, abs(w[0]))]
                + [max(1, np.abs(w[1:]).max())] * (len(w) - 1)
            )
            e = [
                np.where(np.isfinite(M[k][i]), np.abs(M[k][i] - w) / s, np.inf)
                for M in (a, b)
            ]
            ok = [bool(q[0] < 1e-9 and q[1:].max() < 1e-6) for q in e]
            C[
                k,
                ("ok" if ok[0] else "OFF") + "->" + ("ok" if ok[1] else "OFF"),
            ] += 1
            if e[1].max() > max(1e-9, 5 * e[0].max()):
                bad.append(
                    (
                        "WORSE",
                        k,
                        x[i],
                        [v[i] for v in p],
                        w.tolist(),
                        a[k][i].tolist(),
                        b[k][i].tolist(),
                        e[0].max(),
                        e[1].max(),
                    )
                )
            elif not ok[1]:
                bad.append(
                    (
                        "off",
                        k,
                        x[i],
                        [v[i] for v in p],
                        w.tolist(),
                        a[k][i].tolist(),
                        b[k][i].tolist(),
                        e[0].max(),
                        e[1].max(),
                    )
                )
    for q, n in sorted(C.items()):
        print(n, *q)
    bad.sort(key=lambda q: -q[-1])
    for kind in ("WORSE", "off"):
        some = [q for q in bad if q[0] == kind]
        print(kind, len(some))
        for q in some[:: max(1, len(some) // 5)][:5]:
            print(
                "  ",
                *[
                    (
                        np.round(v, 8).tolist()
                        if isinstance(v, (list, float))
                        else v
                    )
                    for v in q
                ],
            )
