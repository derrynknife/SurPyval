"""python fits_compare.py SEED SETS DEV NEW (in the new tree): fits that
differ, with the value of the one's parameters under the new likelihood."""

import pickle, sys
import numpy as np

seed, sets, A, B = sys.argv[1:5]
sys.argv = ["", seed, sets, ""]
import fits
import surpyval as sp

a, b = (pickle.load(open(f, "rb")) for f in (A, B))
data = [fits.make() for _ in range(int(sets))]
from collections import Counter

C = Counter()
kinds = Counter()
ta = sum(v[2] for v in a.values())
tb = sum(v[2] for v in b.values())
print("seconds in fits", round(ta), round(tb))
for k in a:
    (p, l, s, e), wa, _, late = a[k]
    (q, m, r, f), wb, _, _ = b[k]
    if p is None or q is None:
        if (p is None) != (q is None) or s[:60] != r[:60]:
            C["refusal differs"] += 1
            print("REFUSAL", k, (p, l, s, wa), "|", (q, m, r, wb))
        else:
            C["both refused"] += 1
        continue
    if (
        len(p) == len(q)
        and np.allclose(p, q, rtol=1e-4, atol=1e-6)
        and abs(l - m) < 1e-6 * max(1, abs(l))
        and s == r
    ):
        C["same"] += 1
        continue
    x, c, n, t, Z, _ = data[k[0]]
    d = sp.SurpyvalData(x, c, n, t=t)
    d.add_covariates(Z)
    n1, _, n2 = k[1].partition(":")
    g = getattr(sp, n1)(getattr(sp, n2)) if n2 else getattr(sp, n1)
    try:
        if k[1] in fits.PLAIN:
            true = [
                float(g._neg_ll_func(d, *u, *h)) for u, h in ((p, e), (q, f))
            ]
        else:
            try:
                true = [float(g.neg_ll(d, *u)) for u in (p, q)]
            except Exception:
                again = g.fit(x, c=c, n=n, t=t, Z=Z)
                true = [
                    float(again.model.neg_ll(again.data, *u)) for u in (p, q)
                ]
    except Exception as z:
        true = [np.nan, str(z)[:50]]
    better = (
        "equal"
        if np.isfinite(true[0]) and abs(true[0] - m) < 1e-5 * max(1, abs(m))
        else (
            "new better"
            if true[0] > m
            else "NEW WORSE" if true[0] < m else "?"
        )
    )
    kinds[k[1], better, "warned" if wa else "silent"] += 1
    C[better, "dev warned" if wa else "dev silent", s, r] += 1
    if (
        better != "equal"
        and (not wa or better != "new better")
        or (better == "equal" and s != r)
    ):
        print(
            better,
            k,
            "dev",
            np.round(p, 5),
            l,
            s,
            [z[:60] for z in wa],
            "true",
            true,
            "| new",
            np.round(q, 5),
            m,
            r,
            [z[:60] for z in wb],
        )
for z, v in sorted(C.items(), key=str):
    print(v, z)
print("--")
for z, v in sorted(kinds.items()):
    print(v, *z)
