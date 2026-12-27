import mpmath as mp, numpy as np

mp.mp.dps = 40
rows = [(-1, 4, 2.9), (0, 7, 2.7), (1, 3, 2.1), (-1, 7, 2.3)]


def L(a, b, be):
    def S(k, z):
        return (
            1 / (1 + mp.exp(be * z) * mp.expm1(mp.exp(a) * mp.mpf(k) ** b))
            if k > 0
            else mp.mpf(1)
        )

    t = mp.mpf(0)
    for c, k, z in rows:
        z = mp.mpf(str(z))
        t += mp.log(
            S(k, z)
            if c == 1
            else 1 - S(k, z) if c == -1 else S(k - 1, z) - S(k, z)
        )
    return t


def g(f, x):
    return [
        mp.diff(f, tuple(x), tuple(int(i == j) for j in range(3)))
        for i in range(3)
    ]


for x0 in ([-6.456, mp.exp(1.315), 0.142], [-16.397, mp.exp(1.637), 3.223]):
    try:
        r = mp.findroot(
            lambda a, b, c: g(L, (a, b, c)), x0, tol=1e-20, maxsteps=60
        )
        x = list(r)
    except Exception as e:
        print("no root", e)
        x = x0
    H = mp.matrix(3, 3)
    for i in range(3):
        for j in range(3):
            H[i, j] = mp.diff(
                L, tuple(x), tuple(int(i == k) + int(j == k) for k in range(3))
            )
    print(
        [mp.nstr(v, 10) for v in x],
        "L",
        mp.nstr(L(*x), 12),
        "grad",
        [mp.nstr(v, 3) for v in g(L, x)],
        "eig",
        [mp.nstr(v, 5) for v in mp.eigsy(H, eigvals_only=True)],
    )
