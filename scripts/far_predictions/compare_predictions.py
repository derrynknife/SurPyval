"""What differs between the ``.old`` and ``.new`` predictions of a folder
(``predictions_beside_a_release.py``)."""

import collections, glob, os, pickle, sys
import numpy as np

np.seterr(all="ignore")
S = os.path.join(sys.argv[1], "")
rows = []
stat = collections.Counter()
ownp = {}
bad = []


def cls(a, b):
    if isinstance(a, str) or isinstance(b, str):
        if isinstance(a, str) and isinstance(b, str):
            return [] if a == b else ["text"]
        return (
            ["NOW " + b.split(":")[0]]
            if isinstance(b, str)
            else ["was " + a.split(":")[0]]
        )
    if a.shape != b.shape:
        return ["shape"]
    out = []
    fa, fb = np.isfinite(a), np.isfinite(b)
    if (fa & ~fb).any():
        out.append("LOST " + ("nan" if np.isnan(b[fa & ~fb]).any() else "inf"))
    if (~fa & fb).any():
        out.append("gained")
    if (np.isinf(a) & np.isnan(b)).any():
        out.append("inf->nan")
    if (np.isnan(a) & np.isinf(b)).any():
        out.append("nan->inf")
    k = fa & fb
    s = np.maximum(np.abs(a), np.abs(b))[k]
    r = np.where(s > 0, np.abs(a - b)[k] / s, 0)
    if (r > 1e-6).any():
        out.append("differs")
    return out


for f in sorted(glob.glob(S + "*.old")):
    n = os.path.basename(f)[:-4]
    o = pickle.load(open(f, "rb"))
    if "own" not in o:
        bad.append((n, "old fit", o.get("fit")))
        continue
    if not os.path.exists(f[:-4] + ".new"):
        bad.append((n, "no new"))
        continue
    w = pickle.load(open(f[:-4] + ".new", "rb"))
    L = w.get("loaded")
    how = "loaded"
    if L is None:
        L = w.get("own")
        how = "own"
        if L is None:
            bad.append((n, w.get("fit"), w.get("ser")))
            continue
        p, q = o.get("params"), w.get("params")
        same = (
            p is not None
            and q is not None
            and np.shape(p) == np.shape(q)
            and np.allclose(p, q, rtol=1e-9, equal_nan=True)
        )
        how = "own, params " + ("same" if same else "differ/none")
    stat[how] += 1
    for key, (a, wa) in ((k, v) for k, v in o["own"].items()):
        if key == "budget" or key not in L or key == "budget":
            stat["calls missing"] += key != "budget"
            continue
        stat["calls"] += 1
        b, wb = L[key]
        c = cls(a, b)
        nw = [x for x in wb if x not in wa and not isinstance(b, str)]
        if (
            isinstance(a, str)
            and a == "timeout"
            or isinstance(b, str)
            and b == "timeout"
        ):
            stat["timeouts"] += 1
        if c or nw:
            rows.append((n, how, key, c, nw, a, b))
print(stat)
print("NOT COMPARED", bad)
g = collections.defaultdict(list)
for n, how, key, c, nw, a, b in rows:
    for x in c:
        g[n, how[:3], key[0], x].append((key[2], key[3], key[1]))
    for x in nw:
        g[n, how[:3], key[0], "WARN " + x[0] + " " + x[1][:80]].append(
            (key[2], key[3], key[1])
        )
for k, v in g.items():
    print(*k, "|", len(v), v[:3])
pickle.dump(rows, open(S + "rows.pkl", "wb"))
