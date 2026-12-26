"""Two equally high best answers under NormalPO, by symmetry: every group's
ages lie evenly about one age, so that (a, b, g) and (-a, b, -g) are as good,
and some point beats every one with a = g = 0 (the plain normal law)."""

import numpy as np
from mpmath import mp, mpf, ncdf, log, exp, pi, e, sqrt
from scipy.optimize import minimize
from scipy.stats import norm

mp.dps = 40


def exact(ages, z0, a, b, g):
    out = mpf(0)
    for y in ages:
        for Z in (z0, z0 + 1):
            v = mpf(b) * y - mpf(a)
            up, down = ncdf(v), ncdf(-v)
            z = log(up / down) + mpf(g) * Z
            out += (
                log(mpf(b))
                - v * v / 2
                - log(2 * pi) / 2
                - log(up * down)
                + z
                - 2 * log(1 + exp(z))
            )
    return out


def L(q, y, Z):
    a, lb, g = q
    v = np.exp(lb) * y - a
    up, down = norm.logcdf(v), norm.logsf(v)
    z = up - down + g * Z
    return np.sum(lb + norm.logpdf(v) - up - down + z - 2 * np.logaddexp(0, z))


if __name__ == "__main__":
    for ages in (
        [-30, -1, 1, 30],
        [-20, -1, 1, 20],
        [-30, -1, 0, 1, 30],
        [-30, -2, -1, 1, 2, 30],
    ):
        for z0 in (30, 100):
            n = 2 * len(ages)
            s2 = mpf(sum(y * y for y in ages)) / len(ages)
            middle = -mpf(n) / 2 * log(2 * pi * e * s2)
            y = np.array(ages * 2, float)
            Z = np.repeat([z0, z0 + 1.0], len(ages))
            best = None
            for a in (3, 5, 8, 12):
                for d in (0, -1, -2, -3):
                    r = minimize(
                        lambda q: -L([q[0], q[1], q[2] / z0], y, Z),
                        [
                            a,
                            -np.log(np.std(y)) + d,
                            norm.logcdf(a) - norm.logsf(a),
                        ],
                        method="Nelder-Mead",
                        options=dict(maxiter=6000, xatol=1e-9, fatol=1e-12),
                    )
                    if best is None or r.fun < best.fun:
                        best = r
            a, b, g = best.x[0], np.exp(best.x[1]), best.x[2] / z0
            A, B, G = round(a, 1), round(b, 3), round(g, 3)
            print(
                ages,
                z0,
                "middle %.5f" % middle,
                "best %.5f at %.4f %.5f %.5f" % (-best.fun, a, b, g),
                "| at",
                (A, B, G),
                "%.5f" % exact(ages, z0, A, B, G),
                "mirror %.5f" % exact(ages, z0, -A, B, -G),
                flush=True,
            )
