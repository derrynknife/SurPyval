"""Tail sums of _negative_binomial_windows against mpmath: error over allowance."""

import sys, time, numpy as np, mpmath as mp

sys.path.insert(0, ".")  # the root of the branch that is read
from surpyval.univariate.parametric import _negative_binomial_windows as W

np.seterr(all="ignore")
mode = sys.argv[1]
seed = int(sys.argv[2])
rng = np.random.default_rng([20261252, seed])
T0 = time.time()
R = W._Rows(
    *(
        np.array(v, float)
        for v in ([1, 2], [1, np.inf], [0, 0], [np.inf, np.inf], [1, 1])
    )
)


def exact(k, u, v):
    a, q = mp.exp(mp.mpf(u)), mp.exp(mp.mpf(v))
    return mp.log(mp.hyp2f1(k + a / q, 1, k + 1, q))


def draw(n):
    m = rng.integers(0, 5, n)
    v = np.select(
        [m == 0, m == 1, m == 2, m == 3],
        [
            -(10 ** rng.uniform(-12, -2, n)),
            -(10 ** rng.uniform(-3, 0.5, n)),
            -rng.uniform(0.5, 0.9, n),
            -rng.uniform(5, 60, n),
        ],
        -(10 ** rng.uniform(-6, 1, n)),
    )
    u = np.where(
        rng.random(n) < 0.8, rng.uniform(-14, 9, n), rng.uniform(-200, -14, n)
    )
    if mode == "near":  # mass near k: mean about k
        k = K
        p = -np.expm1(v)
        u = np.log(k * p * np.exp(rng.normal(0, 0.3, n)) + 1e-300)
    return u, v


worst = []
n = 0
lost = 0
over = 0
while time.time() - T0 < float(sys.argv[3]):
    K = int(
        rng.choice(
            [0, 1, 2, 5, 20, 100, 500, 1500, 3000, int(rng.integers(1, 3000))]
        )
    )
    u, v = draw(12)
    t, size = R._tail(K, np.exp(u), v)
    for i in range(12):
        if not np.isfinite(t[i]):
            lost += 1
            continue
        try:
            with mp.workdps(50):
                ex = exact(K, u[i], v[i])
        except Exception:
            continue
        if not mp.isfinite(ex) or mp.im(ex) != 0:
            continue
        n += 1
        off = float(abs(mp.mpf(float(t[i])) - ex))
        al = W._ULPS * W._EPS * (1 + abs(t[i]) + size[i])
        r = off / al
        over += r > 1
        worst.append(
            (r, K, float(u[i]), float(v[i]), float(t[i]), off, float(size[i]))
        )
worst.sort(reverse=True)
print(mode, seed, "n", n, "nan", lost, "over", over)
[
    print("  %.3g k=%d u=%.8g v=%.8g t=%.6g off=%.3g size=%.4g" % w)
    for w in worst[:6]
]
