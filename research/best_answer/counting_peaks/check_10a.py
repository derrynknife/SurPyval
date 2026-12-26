"""The four formulas of Theorem 10a against differences, in 40 digits.

Needs mpmath. A check of the formulas, not a proof. Prints the largest error.
"""

import random

from mpmath import mp, mpf, exp, log, expm1, sinh, quad, diff, inf

mp.dps = 40
random.seed(1)
eta = lambda z: z / expm1(z)
psi = lambda z: 1 - eta(z)
chi = lambda z: 1 - (z / 2 / sinh(z / 2)) ** 2


def z(b, phi, p, q):
    return exp(phi) * (
        exp(b * q) / b if p == -inf else (exp(b * q) - exp(b * p)) / b
    )


def mv(b, p, q):
    if p == -inf:
        return q - 1 / b, 1 / b**2
    w = [quad(lambda y: y**j * exp(b * (y - q)), [p, q]) for j in range(3)]
    m = w[1] / w[0]
    return m, w[2] / w[0] - m * m


worst = 0
for t in range(60):
    b = mpf(random.uniform(-3, 3))
    l = mpf(random.uniform(-2, -1)) if b < 0 or random.random() < 0.5 else -inf
    p = mpf(random.uniform(-0.9, -0.3))
    q = mpf(random.uniform(-0.2, 0.4))
    r = mpf(random.uniform(0.5, 1.5))
    f0, f1 = mpf(random.uniform(-1, 1)), mpf(random.uniform(-1, 1))
    ex = random.random() < 0.4
    ph = lambda x: f0 + f1 * (x - b)

    def T(x, ff=0):
        a = ph(x) + ff
        v = -z(x, a, l, p) - log(-expm1(-z(x, a, l, r)))
        return v + (a + x * p if ex else log(-expm1(-z(x, a, p, q))))

    z0, z1, z2 = z(b, f0, l, p), z(b, f0, p, q), z(b, f0, l, r)
    (m0, v0), (m1, v1), (m2, v2) = mv(b, l, p), mv(b, p, q), mv(b, l, r)
    s0, s1, s2 = f1 + m0, f1 + m1, f1 + m2
    g = lambda u: psi(u) - chi(u)
    D = -z0 * s0 - eta(z2) * s2 + (f1 + p if ex else eta(z1) * s1)
    D2 = (
        -z0 * (s0**2 + v0)
        - eta(z2) * v2
        + g(z2) * s2**2
        + (0 if ex else eta(z1) * v1 - g(z1) * s1**2)
    )
    S = -z0 + psi(z2) - (0 if ex else psi(z1))
    S1 = -z0 * s0 + g(z2) * s2 - (0 if ex else g(z1) * s1)
    e = [
        D - diff(T, b),
        D2 - diff(T, b, 2),
        S - diff(lambda k: T(b, k), 0),
        S1 - diff(lambda x: diff(lambda k: T(x, k), 0), b),
    ]
    worst = max(worst, *map(abs, e))
print(mp.nstr(worst, 3))
