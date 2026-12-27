import pickle, sys
from collections import Counter
import numpy as np

C = Counter()
for s in sys.argv[3:]:
    a, b = (pickle.load(open(f"{p}_{s}.pkl", "rb")) for p in sys.argv[1:3])
    for k in a:
        (p, l, m), fa, wa, na, ma = a[k]
        (q, h, r), fb, wb, nb, mb = b[k]
        if p is None or q is None:
            C[
                (
                    "refused both"
                    if p is None and q is None and m == r
                    else "REFUSAL DIFFERS"
                )
            ] += 1
            continue
        if not (len(p) == len(q) and np.array_equal(p, q) and l == h):
            C["PARAMETERS DIFFER"] += 1
            print("differ", s, k, p, q, l, h)
        C["same estimates"] += 1
        ra, rb = [f for f in fa if f], [f for f in fb if f]
        real = lambda f: bool(f) and abs(f[0][0] - f[0][1]) < 1e-3 * max(
            1, f[0][0]
        )  # noqa: E731
        if fa:
            C["second search made"] += 1
        key = (
            "dev: "
            + (
                "none"
                if not wa
                else (
                    "warns, true"
                    if real(ra)
                    else "warns, FALSE" if ra else "warns (other start)"
                )
            ),
            "new: "
            + (
                "none"
                if not wb
                else (
                    "warns, true"
                    if real(rb)
                    else "warns, FALSE" if rb else "warns (other start)"
                )
            ),
        )
        C[key] += 1
        if key[0][5:] != key[1][5:]:
            print(s, k, key, "dev", ra, m, "| new", rb, r)
        if na or nb:
            C[
                "numpy RuntimeWarnings: fits on dev", bool(na), "new", bool(nb)
            ] += 1
        if m != r:
            C["label", m, r] += 1
        if [x for x in ma if x not in mb] or [x for x in mb if x not in ma]:
            C[
                "words differ",
                tuple(x[:40] for x in ma if x not in mb),
                tuple(x[:40] for x in mb if x not in ma),
            ] += 1
for k, v in C.items():
    print(v, k)
