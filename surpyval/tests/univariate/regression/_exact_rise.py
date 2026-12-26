"""How far a function's maximum is above a point next to it, in many
digits."""

import pytest

mp = pytest.importorskip("mpmath")


def rise_near(fun, d):
    """The rise of ``fun``, of a list of ``d`` numbers, from 0 to the
    maximum next to it, by three steps of Newton's method with difference
    quotients, in the working precision (40 digits, say). ``fun`` is to be
    in units of about one standard error."""
    at = [mp.mpf(0)] * d
    value = here = fun(at)
    h = mp.mpf(10) ** -12

    def ahead(*steps):
        u = list(at)
        for i, v in steps:
            u[i] += v
        return fun(u)

    for _ in range(3):
        up = [ahead((i, h)) for i in range(d)]
        down = [ahead((i, -h)) for i in range(d)]
        g = mp.matrix([(up[i] - down[i]) / (2 * h) for i in range(d)])
        H = mp.matrix(d, d)
        for i in range(d):
            H[i, i] = (up[i] - 2 * here + down[i]) / h**2
            for j in range(i):
                both = ahead((i, h), (j, h)) - up[i] - up[j] + here
                H[i, j] = H[j, i] = both / h**2
        step = mp.lu_solve(-H, g)
        at = [a + b for a, b in zip(at, step)]
        here = fun(at)
    return float(here - value)
