"""Finite sums and whole rows (at) against exact arithmetic: error over allowance. The share of a corner too."""

import sys, time, numpy as np, mpmath as mp

sys.path.insert(0, ".")  # the root of the branch that is read
from surpyval.univariate.parametric import _negative_binomial_windows as W

np.seterr(all="ignore")
rng = np.random.default_rng([20261253, int(sys.argv[1])])
T0 = time.time()
mp.mp.dps = 45


def lsum(e, s, b, d, a, q):  # log of sum_{s..b} w_e / sum_{e..d} w_e
    w = mp.mpf(1)
    tot = mp.mpf(0)
    part = mp.mpf(0)
    y = e
    while y <= d:
        tot += w
        if s <= y <= b:
            part += w
        w *= (a + q * y) / (y + 1)
        y += 1
    return mp.log(part) - mp.log(tot), mp.log(tot)


A = []
S = []
H = []
while time.time() - T0 < 60:
    e = int(rng.choice([0, 1, 5, 100, 1000, 2000]))
    d = e + int(rng.choice([5, 50, 500, 1000]))
    s = int(rng.integers(e, d + 1))
    b = int(rng.integers(s, d + 1))
    if s == e and b == d:
        continue
    kind = rng.integers(0, 3)
    v = np.array(
        [
            [-(10 ** rng.uniform(-12, -2))],
            [-(10 ** rng.uniform(-3, 0.5))],
            [-(10 ** rng.uniform(-9, -4))],
        ][kind]
    )
    u = np.array([rng.normal(0, 1) if kind != 1 else rng.uniform(-8, 8)])
    R = W._Rows(*(np.array([x], float) for x in (s, b, e, d, 1)))
    a, q = mp.exp(mp.mpf(float(u[0]))), mp.exp(mp.mpf(float(v[0])))
    ex, tot = lsum(e, s, b, d, a, q)
    val, off = R.at(u, v)
    A.append(
        (
            float(abs(mp.mpf(float(val[0])) - ex)) / off[0],
            e,
            s,
            b,
            d,
            float(u[0]),
            float(v[0]),
            float(off[0]),
        )
    )
    down, two = R.looked(u, v)
    S.append(
        (
            float(abs(mp.mpf(float(down[0])) - tot))
            / (W._ULPS * W._EPS * two[0]),
            e,
            d,
            float(u[0]),
            float(v[0]),
            float(two[0]),
        )
    )
    L = int(rng.choice([5, 100, 3000]))
    one = W._Sums(*np.array([[0.0], [L], [1.0]]))
    st = np.log(np.exp(u)[:, None] + np.exp(v)[:, None] * np.arange(L))
    RL = W._Rows(*(np.array([z], float) for z in (0, L - 1, 0, L, 1)))
    total, size = RL.sums(one, u, v, st)
    g = np.exp(total[0] + W._ULPS * W._EPS * size[0]) * (1 + 1e-15)
    if L <= 100 or rng.random() < 0.1:
        ex = mp.exp(lsum(0, 0, L, L, a, q)[1])
        H.append(
            (float((ex - mp.mpf(float(g))) / ex), L, float(u[0]), float(v[0]))
        )
for n, x in (
    ("at (row chance)", A),
    ("window sum", S),
    ("share: exact above the claimed, relative", H),
):
    x.sort(reverse=True)
    print(
        sys.argv[1],
        n,
        len(x),
        "over",
        sum(r[0] > (1 if n[0] != "s" else 0) for r in x),
    )
    [print("   ", *("%.6g" % z for z in r)) for r in x[:3]]
