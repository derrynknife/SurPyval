"""Proportional odds with late entry: a baseline with two peaks at one
coefficient, and a profile that falls and rises again, by hand.

One unit (z = 0) fails at 1, watched from the start. Four fail at 2, having
entered at 1.5, two with z = 1 and two with z = 2. With G1, G2 the odds after
each age, g = G2 - G1 and e = exp(gamma z), the parts are

    G1 / (1 + G1)^2 <= 1/4,    g e (1 + G1 e) / (1 + G2 e)^2 <= 1/4,

the second because A B / (A + B)^2 <= 1/4 with A = 1 + G1 e and B = g e. So
no likelihood is above (1/4)^5. It is that at gamma = 0 (G1 = 1, g = 2), and
it tends to that as gamma goes to infinity (G1 = 1, g = 1, where A = B but for
the 1). Between the two every part cannot be at its best at once, as A = B
asks g = 1 / e + G1 at both values of e: it is lower.
"""

import numpy as np

from surpyval.univariate.regression.proportional_odds import (
    proportional_odds as po,
)

x = np.array([1.0, 2, 2, 2, 2])
z = np.array([[0.0], [1], [1], [2], [2]])
tl = np.array([-np.inf, 1.5, 1.5, 1.5, 1.5])
lik = po._POLikelihood(x, np.zeros(5, int), np.ones(5), tl, z)
print("highest possible", -5 * np.log(4))
rng = np.random.default_rng(0)
with np.errstate(all="ignore"):
    for gamma in (-10.0, -4, -3, -2, -1, 0, 1, 2, 3, 4, 10):
        tops = set()
        for _ in range(8):
            u, der = po._inner(
                lik, np.array([gamma]), rng.normal(0, 4, 2), 1e-10
            )
            if np.max(np.abs(der["grad_u"])) < 1e-8:
                tops.add(round(der["value"], 6))
        print(gamma, sorted(tops))
