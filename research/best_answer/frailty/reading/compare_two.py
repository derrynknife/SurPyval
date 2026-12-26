import json, numpy as np

a, b = json.load(open("dev.json")), json.load(open("new.json"))
r = []
from collections import Counter

C = Counter()
for p, q in zip(a, b):
    assert p[0] == q[0]
    C[(p[1], q[1])] += 1
    r.append((p[0].split(" ", 1)[1], q[4] / p[4], q[4] - p[4]))
    num = isinstance(p[2], float) and isinstance(q[2], float)
    if num and (q[2] < p[2] - 1e-6 or q[2] > p[2] + 1e-6):
        print("ll", p, q)
    if not num and p[:3] != q[:3]:
        print("refusal", p, q)
    if (
        num
        and abs(p[2] - q[2]) <= 1e-6
        and p[1] != q[1]
        and q[1] != "verified"
    ):
        print("label", p, q)
print(C)
for k in sorted({x[0] for x in r}):
    v = [x[1] for x in r if x[0] == k]
    print(k, "time new/dev median %.2f max %.2f" % (np.median(v), max(v)))
