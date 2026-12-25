"""One sample of two_peaks.py (Exponential, covariate on the share alone,
sample 15) in 50 digits: both peaks have slope 0 and curve down all ways."""
import mpmath as mp

mp.mp.dps = 50
x = "1.021 0.662 1.379 1.379 0.01 0.138 1.379 0.212 0.706 0.071".split()
run = [0, 1, 1, 1, 0, 0, 1, 0, 1, 0]
Z = "0.15 0.4 0.39 -3.76 0.71 -0.19 -1.19 -0.54 0.18 -1.46".split()
x, Z = [mp.mpf(v) for v in x], [mp.mpf(v) for v in Z]


def L(a, c, m):
    out = mp.mpf(0)
    for t, r, z in zip(x, run, Z):
        p, u = 1 / (1 + mp.exp(-a - c * z)), t * mp.exp(-m)
        out += (mp.log(1 - p + p * mp.exp(-u)) if r
                else mp.log(p) - m - u)
    return out


def slope(*v):
    return [mp.diff(L, v, tuple(int(i == j) for j in range(3)))
            for i in range(3)]


for start in ((0.44054, 0.45737, -0.99606), (4.12027, 2.06023, -0.01509)):
    at = mp.findroot(lambda a, b, c: slope(a, b, c), start)
    v = tuple(at)
    H = mp.matrix(3, 3)
    for i in range(3):
        for j in range(3):
            order = [0, 0, 0]
            order[i] += 1
            order[j] += 1
            H[i, j] = mp.diff(L, v, tuple(order))
    curves = mp.eigsy(H, eigvals_only=True)
    print("at", [mp.nstr(q, 12) for q in v], "log-likelihood",
          mp.nstr(L(*v), 12), "curvatures", [mp.nstr(q, 5) for q in curves],
          "slope", mp.nstr(mp.norm(mp.matrix(slope(*v))), 3))
