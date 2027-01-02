"""Lemma 2 of docs/proofs/copulas.rst: the likelihood of a row at one
probability, over its limit, at two parameters. It has to come near 1 as
1/theta. A look for slips; it proves nothing.

    python check_touching.py
"""

from math import comb, factorial

import mpmath as mp

mp.mp.dps = 400
u = mp.mpf("0.6")


def generator(name, t):
    """``psi``, its inverse, and ``gamma(u)``."""
    G = 1 - mp.exp(-t)
    if name == "Clayton":
        return (
            lambda s: (1 + t * s) ** (-1 / t),
            lambda u: (u**-t - 1) / t,
            u,
        )
    if name == "Gumbel":
        return (
            lambda s: mp.exp(-(s ** (1 / t))),
            lambda u: (-mp.log(u)) ** t,
            -u * mp.log(u),
        )
    if name == "Joe":
        return (
            lambda s: 1 - (-mp.expm1(-s)) ** (1 / t),
            lambda u: -mp.log1p(-((1 - u) ** t)),
            1 - u,
        )
    return (
        lambda s: -mp.log1p(-G * mp.exp(-s)) / t,
        lambda u: -mp.log(-mp.expm1(-t * u) / G),
        mp.mpf(1),
    )


def ratio(name, k, a, b, t):
    psi, inverse, gamma = generator(name, mp.mpf(t))
    tau = inverse(u)

    def term(m):
        if k == 0:
            return psi(m * tau)
        h = mp.mpf(10) ** -60
        return abs(mp.diff(lambda m: psi(tau * m), m, k, h=h)) / tau**k

    signs = [(-1) ** j * comb(b, j) for j in range(b + 1)]
    chance = sum(c * term(k + a + j) for j, c in enumerate(signs))
    if k == 0:
        omega = -sum(c * mp.log(a + j) for j, c in enumerate(signs))
        return chance / (gamma / t * omega)
    chi = sum(c * (mp.mpf(k) / (k + a + j)) ** k for j, c in enumerate(signs))
    limit = factorial(k - 1) * mp.mpf(k) ** -k * (t / gamma) ** (k - 1) * chi
    return chance * abs(mp.diff(inverse, u)) ** k / limit


rows = [(1, 1, 0), (1, 0, 1), (2, 1, 0), (2, 0, 1), (2, 1, 2), (3, 0, 2)]
rows += [(3, 0, 0), (0, 1, 1), (0, 2, 1), (0, 1, 3)]
for name in ("Clayton", "Gumbel", "Joe", "Frank"):
    for k, a, b in rows:
        near, far = (ratio(name, k, a, b, t) for t in (40, 400))
        ok = abs(far - 1) < 0.2 * abs(near - 1) + 1e-6
        print(name, (k, a, b), mp.nstr(near, 7), mp.nstr(far, 7), ok)
