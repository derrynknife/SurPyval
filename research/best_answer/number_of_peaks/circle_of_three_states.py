"""Three states that lead round in a circle, 0 to 1 to 2 to 0, and three units, unit i seen in state i at 0 and at 1: the peaks of the likelihood over the three rates.

`python circle_of_three_states.py` works out, in 60 digits, the slope and the second derivatives in the logs of the rates at the points of Theorem 4 of docs/proofs/number_of_peaks.rst, and the likelihood of the package at the first of them.
"""
from mpmath import mp, mpf, matrix, expm, log, diff, pi, sqrt, exp

mp.dps = 60


def ell(x, y, z):
    a, b, c = exp(x), exp(y), exp(z)
    P = expm(matrix([[-a, a, 0], [0, -b, b], [c, 0, -c]]), method="taylor")
    return log(P[0, 0]) + log(P[1, 1]) + log(P[2, 2])


for j in (1, 2, 3, 4):
    s = 4 * pi * j / sqrt(3) - 2 * pi / (3 * sqrt(3))
    u = log(s)
    at = (u, u, u)
    slope = diff(ell, at, (1, 0, 0))
    own, two = diff(ell, at, (2, 0, 0)), diff(ell, at, (1, 1, 0))
    flat = 3 * log(mpf(1) / 3)
    print(
        f"j = {j}: rate {mp.nstr(s, 8)}, above 3 log(1/3) by {mp.nstr(ell(*at) - flat, 5)}, slope {mp.nstr(slope, 3)}, "
        f"second derivatives {mp.nstr(own + 2 * two, 5)} along (1,1,1) and {mp.nstr(own - two, 5)} across"
    )
