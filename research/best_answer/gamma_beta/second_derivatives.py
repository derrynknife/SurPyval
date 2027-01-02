"""The second derivatives of the log of the chance of a range of ages of an
InverseGaussian, by differences in 150 digits, at random (v, h, a, b): the
largest in v and in h, and the least and the largest across.
python second_derivatives.py SEED SECONDS"""

import sys
import time

import mpmath as mp
import numpy as np

mp.mp.dps = 150
E = mp.mpf(10) ** -25


def below(v, h, x):
    r = mp.sqrt(x)
    return mp.ncdf((v * x - h) / r) + mp.exp(2 * v * h) * mp.ncdf(
        -(v * x + h) / r
    )


rng, start, n = np.random.default_rng(int(sys.argv[1])), time.time(), 0
most_v = most_h = most = -mp.inf
least = mp.inf
while time.time() - start < float(sys.argv[2]):
    v, h = map(mp.mpf, np.exp(rng.uniform(np.log(1e-3), np.log(12), 2)))
    b = mp.mpf(np.exp(rng.normal()))
    a = b * mp.mpf(rng.random() ** rng.choice([0.05, 1, 4]))
    kind = rng.integers(3)

    def log(v, h):
        if kind == 0:
            return mp.log(below(v, h, b))
        if kind == 1:
            return mp.log(1 - below(v, h, a))
        return mp.log(below(v, h, b) - below(v, h, a))

    at = log(v, h)
    if at < -138:
        # (the digits of a chance below 1e-60 are used up in the differences)
        continue
    n += 1
    most_v = max(most_v, (log(v + E, h) + log(v - E, h) - 2 * at) / E**2)
    most_h = max(most_h, (log(v, h + E) + log(v, h - E) - 2 * at) / E**2)
    across = log(v + E, h + E) - log(v + E, h - E)
    across = (across - log(v - E, h + E) + log(v - E, h - E)) / (4 * E * E)
    least, most = min(least, across), max(most, across)
print(n, *(mp.nstr(x, 8) for x in (most_v, most_h, least, most)))
