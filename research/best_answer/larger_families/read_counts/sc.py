"""scipy's incomplete gamma and beta where _tail uses them, and the ratio to the allowance there."""

import sys, time, numpy as np, mpmath as mp

sys.path.insert(0, ".")  # the root of the branch that is read
from scipy import special
from surpyval.univariate.parametric import _negative_binomial_windows as W

np.seterr(all="ignore")
which = sys.argv[1]
rng = np.random.default_rng([20261254, len(which)])
mp.mp.dps = 60
T0 = time.time()
R = W._Rows(
    *(
        np.array(v, float)
        for v in ([1, 2], [1, np.inf], [0, 0], [np.inf, np.inf], [1, 1])
    )
)
out = []
fn = []
while time.time() - T0 < 50:
    k = int(rng.choice([5, 20, 60, 200, 500, 1000, 1500, 2000, 2500, 3000]))
    if which == "gamma":
        v = float(-rng.uniform(35, 90))
        u = float(
            np.log(k) + rng.normal(0, 1) * rng.choice([0.3, 1, 3]) / np.sqrt(k)
        )
    elif which == "low":
        v = float(-(10 ** rng.uniform(-0.15, 1.5)))
        u = float(
            np.log(k * -np.expm1(v))
            + rng.normal(0, 1) * rng.choice([0.3, 1, 3]) / np.sqrt(k)
        )
    else:
        v = float(-(10 ** rng.uniform(-10, -0.17)))
        u = float(
            np.log(k * -np.expm1(v))
            + rng.normal(0, 1)
            * rng.choice([0.1, 0.5, 1])
            * min(3, 1 + 1 / np.sqrt(k * -np.expm1(v)))
        )
    a, q = np.exp(u), np.exp(v)
    t, s = R._tail(k, np.array([a]), np.array([v]))
    if not np.isfinite(t[0]):
        continue
    A, Q = mp.exp(mp.mpf(u)), mp.exp(mp.mpf(v))
    ex = mp.log(mp.hyp2f1(k + A / Q, 1, k + 1, Q))
    off = float(abs(t[0] - ex))
    out.append(
        (off / (W._ULPS * W._EPS * (1 + abs(t[0]) + s[0])), k, u, v, off, s[0])
    )
    if which == "gamma":
        # the function by itself, at the double a
        ref = mp.gammainc(k, 0, mp.mpf(float(a)), regularized=True)
        fn.append(
            (
                float(abs(special.gammainc(k, a) / ref - 1)),
                k,
                float(a),
                float(ref),
            )
        )
out.sort(reverse=True)
fn.sort(reverse=True)
print(which, len(out), "over", sum(o[0] > 1 for o in out))
[print("  ", *("%.6g" % z for z in o)) for o in out[:4]]
[print("   scipy rel err", *("%.9g" % z for z in o)) for o in fn[:4]]
