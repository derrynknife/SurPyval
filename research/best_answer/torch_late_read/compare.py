"""python compare.py DEV NEW: each row's error in the two trees."""

import os, pickle, sys
from collections import Counter
from multiprocessing import Pool
import numpy as np

sys.path.insert(
    0,
    os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "../pymc_late_read"
    ),
)
import mpmath as mp
import reference as R

mp.mp.dps = 50
a, b = (pickle.load(open(f, "rb")) for f in sys.argv[1:3])


def ref(arg):
    name, r, p = arg
    lo, hi, c, tl, tr = r
    c = int(c)
    rows = [(lo if c != -1 else hi, hi if c != 1 else lo, c, 1, tl, tr)]
    try:
        if name == "GeneralizedGamma" and abs(p[2]) < 0.04:
            # near the lognormal: a polynomial in Q through values off it
            h = [mp.mpf(k) / 25 for k in range(-6, 7) if k]
            vals = [
                R.with_slopes(
                    lambda q: R.log_lik(name, rows, (q[0], q[1], x)), p[:2]
                )
                for x in h
            ]
            fit = lambda j, d: float(
                _poly(h, [v[j] for v in vals], p[2], d)
            )  # noqa: E731
            return [fit(0, 0), fit(1, 0), fit(2, 0), fit(0, 1)], 1e-6
        return R.with_slopes(lambda q: R.log_lik(name, rows, q), p), 0.0
    except Exception as e:  # noqa: BLE001
        return None, 0.0


def _poly(h, v, at, d):
    f = lambda x: sum(
        mp.mpf(v[i])
        * mp.fprod((x - h[j]) / (h[i] - h[j]) for j in range(len(h)) if j != i)
        for i in range(len(h))
    )  # noqa: E731
    return f(mp.mpf(at)) if d == 0 else mp.diff(f, mp.mpf(at))


if __name__ == "__main__":
    pool, C, show = Pool(4), Counter(), {}
    for name in dict.fromkeys(k[0] for k in a):
        rows, ps, _ = a[name, "float64"]
        want = pool.map(
            ref, [(name, r, p) for r, p in zip(rows, ps)], chunksize=8
        )
        for dt, eps in (("float64", 1e-10), ("float32", 1e-4)):
            A, B = a[name, dt][2], b[name, dt][2]
            for i, (w, slack) in enumerate(want):
                if w is None or not np.isfinite(w).all():
                    C[name, dt, "no reference"] += 1
                    continue
                w = np.array(w)
                size = np.array(
                    [max(1, abs(w[0]))]
                    + [max(1, np.abs(w[1:]).max())] * (len(w) - 1)
                )
                ea, eb = (
                    np.where(
                        np.isfinite(M[i]), np.abs(M[i] - w) / size, np.inf
                    ).max()
                    for M in (A, B)
                )
                tol = max(eps * 100, slack)
                k = (
                    "same bits"
                    if np.array_equal(A[i], B[i], equal_nan=True)
                    else "changed"
                )
                word = (
                    ("ok" if ea <= tol else "OFF")
                    + "->"
                    + ("ok" if eb <= tol else "OFF")
                )
                C[name, dt, k, word] += 1
                if k == "changed" and eb > max(3 * ea, eps):
                    C[name, dt, "WORSE"] += 1
                    show.setdefault((name, dt, "worse"), []).append(
                        (rows[i], ps[i], w, A[i], B[i], ea, eb)
                    )
                if eb > tol:
                    show.setdefault((name, dt, "off"), []).append(
                        (rows[i], ps[i], w, A[i], B[i], ea, eb)
                    )
    for k, v in sorted(C.items()):
        print(v, *k)
    for k, v in show.items():
        v.sort(key=lambda q: -q[6])
        for r, p, w, x, y, ea, eb in v[:: max(1, len(v) // 4)][:4]:
            print(
                k,
                len(v),
                "row",
                np.round(r, 6).tolist(),
                "p",
                np.round(p, 6).tolist(),
                "want",
                w.tolist(),
                "dev",
                x.tolist(),
                "new",
                y.tolist(),
                "err",
                f"{ea:.1e} {eb:.1e}",
            )
