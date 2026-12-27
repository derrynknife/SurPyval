import pickle, sys, numpy as np
from collections import Counter, defaultdict
import warnings

warnings.simplefilter("ignore")


def ok(w, g, tv=1e-8, ts=1e-5):
    w, g = np.array(w), np.array(g)
    s = max(1, abs(w[0]))
    m = max(1, np.nanmax(np.abs(w[1:])))
    return (
        abs(w[0] - g[0]) <= tv * s,
        bool(np.all(np.abs(w[1:] - g[1:]) <= ts * m)),
    )


a, b = [pickle.load(open(f, "rb")) for f in sys.argv[1:3]]
C = defaultdict(Counter)
ex = {}
for k in a:
    w, g = a[k]
    h = b[k][1]
    if not np.all(np.isfinite(w)):
        C[k[:2]]["no ref"] += 1
        continue
    A, B = ok(w, g), ok(w, h)
    for i, t in enumerate(("value", "slope")):
        lab = (
            t
            + " "
            + ("ok" if A[i] else "OFF")
            + "->"
            + ("ok" if B[i] else "OFF")
        )
        C[k[:2]][lab] += 1
        if not B[i]:
            ex.setdefault((k[0], k[1], lab), []).append((k[2], w, h, g))
for k, c in C.items():
    print(k, dict(c))
print()
for k, v in ex.items():
    for p, w, h, g in v[:2]:
        print(
            k,
            len(v),
            np.round(p, 5),
            "want",
            ["%.7g" % q for q in w],
            "new",
            ["%.7g" % q for q in h],
            "old",
            ["%.7g" % q for q in g],
        )
