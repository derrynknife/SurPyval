import glob
import json
import sys

S = sys.argv[1]  # the folder of the two runs


def rd(t):
    o = {}
    for f in glob.glob(S + f"bits_{t}_*.jsonl"):
        for l in open(f):
            try:
                r = json.loads(l)
            except ValueError:
                continue
            if "tag" in r:
                o[tuple(r["tag"])] = r
    return o


A, B = rd("m7"), rd("ol")
both = [k for k in A if k in B]
bad = 0
ta = tb = 0
for k in both:
    a, b = dict(A[k]), dict(B[k])
    sa, sb = a.pop("s"), b.pop("s")
    ta += sa
    tb += sb
    if a != b:
        bad += 1
        if bad <= 25:
            print(
                k,
                [
                    (q, str(a.get(q))[:230], str(b.get(q))[:230])
                    for q in a
                    if a.get(q) != b.get(q)
                ][:2],
            )
    if sb > 1.5 * sa + 0.3:
        print("SLOWER", k, round(sa, 2), round(sb, 2))
print(
    "compared", len(both), "different", bad, "fit time", round(ta), round(tb)
)
