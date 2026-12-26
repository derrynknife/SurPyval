import sys

sys.path.insert(0, ".")
import numpy as np, mpmath as mp

np.seterr(all="ignore")
mp.mp.dps = 80
from surpyval.utils import enclosures_special as es
from surpyval.utils.enclosures import Iv

r = np.random.default_rng(504)
near = []
bad = 0
E = mp.mpf
P = []
for k in range(1500):
    b = np.exp(r.uniform(-1, 34))
    x = min(np.exp(r.uniform(-4, 1)) / b, 0.5)
    P.append((1.0, b, x, mp.log(-mp.expm1(E(b) * mp.log1p(-E(x))))))
    b = float(r.integers(1, 6))
    a = np.exp(r.uniform(0, 30))
    x = 1 - min(np.exp(r.uniform(-4, 1)) / a, 0.4)
    X = E(x)
    A = E(a)
    t = E(1)
    s = E(0)
    for j in range(int(b)):
        s += t
        t = t * (A + j) / (j + 1) * (1 - X)
    P.append((a, b, x, A * mp.log(X) + mp.log(s)))
a, b, x = (np.array([p[i] for p in P]) for i in range(3))
o = es.log_betainc(Iv(a), Iv(b), Iv(x))
for p, lo, hi in zip(P, o.lo, o.hi):
    if not np.isfinite(lo - hi):
        near.append((9,) + p[:3])
        continue
    lo, hi, v = E(float(lo)), E(float(hi)), p[3]
    bad += not (lo <= v <= hi)
    if hi < -1e-6:
        near.append(
            (float(min(v - lo, hi - v) / (hi - lo)),)
            + p[:3]
            + (float(hi - lo),)
        )
print(
    "betainc against closed forms: missed",
    bad,
    "of",
    len(P),
    "no bound",
    sum(n[0] == 9 for n in near),
    "closest to an end, share of the width",
    min(near),
)
