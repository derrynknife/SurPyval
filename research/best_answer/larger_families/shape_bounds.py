"""The two bounds on the best L at a GeneralizedGamma shape k (README,
section 2b), and a numerical check of them.

    Lam(k) - N h(k)            never rises with k
    Lam(k) - N (h(k) - log k)  never falls with k

h(k) = k log k - k - log Gamma(k), N the number of units, Lam(k) the best L
over location and scale at the shape k (Q = 1/sqrt k; the mirror image for
Q < 0), on rows without windows.
"""
import numpy as np
from scipy.special import gammaln

from concave import LogGamma, best, mirror


def h_tilde(k):
    """h(k) - log k, accurate near k = 0, where it tends to 0."""
    k = np.asarray(k, float)
    return k * np.log(k) - k - gammaln(k + 1)


def h(k):
    return h_tilde(k) + np.log(k)


def profile(rows, ks, sign=1):
    R = rows if sign > 0 else mirror(rows)
    return best(LogGamma(ks), R)[0]


if __name__ == "__main__":
    import sys
    import time

    from data import holds, ordinary, rows

    t0, worst, n = time.time(), [0.0, 0.0], 0
    ks = np.exp(np.linspace(np.log(1e-3), np.log(1e5), 300))
    seed = 0
    while time.time() - t0 < float(sys.argv[1]):
        rng = np.random.default_rng([20261230, seed])
        R = ordinary(rng) if seed % 2 else rows(rng)
        seed += 1
        if not holds(R) or not (np.isfinite(R[0]) & (R[0] == R[1]) | np.isfinite(R[0]) & np.isfinite(R[1])).any():
            continue
        N = R[2].sum()
        for sign in (1, -1):
            L = profile(R, ks, sign)
            a, b = np.diff(L - N * h(ks)), np.diff(L - N * h_tilde(ks))
            scale = 1e-9 * (1 + np.abs(L[1:]))
            worst[0] = max(worst[0], (a / scale).max())
            worst[1] = max(worst[1], (-b / scale).max())
        n += 1
    print(n, "samples, both branches, 300 shapes from 1e-3 to 1e5;",
          "largest rise of the first, and fall of the second, in units of 1e-9 |L|:", worst)
