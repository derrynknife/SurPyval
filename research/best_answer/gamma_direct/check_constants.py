"""The numbers of docs/proofs/gamma_direct, looked at over many points:
``python check_constants.py`` prints each beside its bound."""

import mpmath as mp
import numpy as np

mp.mp.dps = 120


def beta(k):
    return k * (mp.log(k) - mp.psi(0, k))


def spread(k):
    return k**2 * mp.psi(1, k) - k


def bend(k):
    """-k A'(k)"""
    return -(2 * k**2 * mp.psi(1, k) + k**3 * mp.psi(2, k) - k)


def lemma_1():
    most = max(bend(mp.mpf(float(k))) for k in np.geomspace(1e-4, 1e6, 400))
    print("-k A'(k):", mp.nstr(most, 5), "bound 0.2887")


def theorem_1():
    worst = [mp.mpf(0)] * 6
    for s in np.geomspace(1e-26, 700, 120):
        s = mp.mpf(float(s))

        def step(u):
            return u - (beta(1 / u) * u - s) / spread(1 / u)

        root = 2 * s
        for _ in range(12):
            root = step(root)
        u = 2 * s
        for j in range(6):
            off = u / root - 1
            assert off > -mp.mpf(10) ** -50
            worst[j] = max(worst[j], off)
            u = step(u)
    bounds = [1, 0.29, 0.025, 1.8e-4, 9e-9, 3e-17]
    for off, most in zip(worst, bounds):
        print("e_j:", mp.nstr(off, 4), "bound", most)


def lemma_2(points=4000):
    rng = np.random.default_rng(1)
    seen = [mp.mpf(0)] * 5
    for _ in range(points):
        k = mp.mpf(10.0 ** rng.uniform(-4, 13))
        q = max(mp.mpf(1), 1 / mp.sqrt(k))
        way = mp.mpf(rng.uniform()) / (500 * q)
        angle = rng.uniform(0, 2 * np.pi)
        a, b = mp.cos(angle) / mp.sqrt(spread(k)), mp.sin(angle)
        # (an age by its P: from 1e-4 to 1e3, on either side)
        P, side = mp.mpf(10.0 ** rng.uniform(-4, 3)), rng.choice([-1, 1])
        far = mp.sqrt(2 * P / k) + P / k
        start = -far if side < 0 else mp.log(1 + far)
        w = start - b * way / mp.sqrt(k)
        at = k * mp.exp(a * way)
        e = mp.expm1(w)
        there, P = at * (e - w), k * (mp.expm1(start) - start)
        size, B, A = 1 + there, beta(at), spread(at)
        c = b / mp.sqrt(k)
        slopes = (
            a * there - c * at * e,
            a * (B - there) + c * at * e,
            a**2 * (B - A - there) + 2 * a * c * at * e - c**2 * at * (1 + e),
            a**3 * (B - A + bend(at) - there)
            + 3 * a**2 * c * at * e
            - 3 * a * c**2 * at * (1 + e)
            + c**3 * at * (1 + e),
        )
        found = [
            abs(v) / (q**j * size) for v, j in zip(slopes, (1, 1, 2, 3))
        ] + [abs(there - P) / (1 + P)]
        seen = [max(u, v) for u, v in zip(seen, found)]
    names = ("slope of P", "g'", "g''", "g'''", "P moves by")
    for name, most, bound in zip(names, seen, (4.2, 4.2, 14, 40, 0.01)):
        print(name + ":", mp.nstr(most, 4), "bound", bound)


def lemma_3():
    tail = mp.quad(
        lambda t: (1 + t) ** 3 * mp.exp(t / 100 - t), [60.5, 80, 200, 2000]
    )
    print("beyond the net:", mp.nstr(tail, 3), "bound 5e-21")
    first = 2 * mp.mpf(2.01) + 2 * mp.mpf(2.01) + 2.01 + 0.05
    print("first entry:", mp.nstr(first, 4), "bound 10.1")
    ways = 2.01 * 2.71 + 3.72
    print("second:", 2 * 3.72 + ways, "bound 16.7")
    # (E e^2 - 1 / k: beyond c, and up to c)
    third = max(1.001 * (1 + 2.71**2), 1.001 * (2 + 1 + 2.71**2))
    print("third:", third + 3.72 + 2.001 * 2.71 * 3.72, "bound 34.5")
    print("slope:", (2 * 2.01**2 + 3.72**2) ** 0.5, "bound 5")
    size = (20.2**2 + 2 * (16.7 * 2**0.5) ** 2 + 34.5**2) ** 0.5
    print("matrix:", size, "bound 60")
    seen = 0
    for k in np.geomspace(1e-3, 1e4, 15):
        k = mp.mpf(float(k))

        def P(w):
            return k * (mp.expm1(w) - w)

        left, right = -mp.sqrt(120 / k) - 60 / k, mp.log(1 + 60 / k) + 10
        right = min(right, mp.sqrt(120 / k))
        ends = [left, left / 4, left / 20, left / 200, 0]
        ends += [right / 4, right / 2, right]
        mean = mp.quad(lambda w: (1 + P(w)) ** 2 * mp.exp(-P(w)), ends)
        seen = max(seen, mean / mp.quad(lambda w: mp.exp(-P(w)), ends))
    print("mean of Pi^2:", mp.nstr(seen, 4), "bound 7.15")


if __name__ == "__main__":
    lemma_1()
    theorem_1()
    lemma_2()
    lemma_3()
