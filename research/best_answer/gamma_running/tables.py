"""The cut integrals of a Gamma law, for whole boxes of shapes at once.

z = sqrt(k) log(x / k), e = 1 / sqrt(k), and the density is f = exp(-P) but for
a constant, with P = z^2 phi2(e z). A table holds, at each z of a grid and for
each box of e, bounds of

  low:  L_n = int_{-oo}^z P^n f / f(z),      n = 0, 1, 2,
  high: H_n = int_z^oo P^n f / f(z).
"""

import numpy as np
from ball import P1, P2, I, as_i, hull


def PQt(e, z):
    u = as_i(e) * z
    z = as_i(z)
    return z.sq() * P2(u), z * P1(u), u.exp()


def _curv(n, P, Q, t):
    """The size of (P^n f)'' / f on a cell."""
    if n == 0:
        g = Q.sq() - t
    elif n == 1:
        g = (P - 2.0) * Q.sq() + (1.0 - P) * t
    else:
        g = (P.sq() - 4.0 * P + 2.0) * Q.sq() + (2.0 * P - P.sq()) * t
    return np.maximum(np.abs(g.lo), np.abs(g.hi))


def _step(P0, P1_, d, c, L, h):
    """From z to the next point: d = P(next) - P(here), f relative to next."""
    r = d.exp()  # f(here) / f(next)
    out = []
    for n in range(3):
        g0 = [1.0, P0, P0.sq()][n]
        g1 = [1.0, P1_, P1_.sq()][n]
        trap = (r * g0 + g1) * (h / 2) * I(1 - 1e-12, 1 + 1e-12)
        # f on the cell is at most max(r, 1) f(next)  (one side of the mode)
        m = np.maximum(r.hi, 1.0) * c[n] * h**3 / 12 * (1 + 1e-12)
        out.append(L[n] * r + trap + I(-m, m))
    return out


def table(e, start, stop, h):
    """e: I, boxes. Grid from start to stop (either way), step h > 0.

    start is where the tail is bounded by an exponential: there
    |Q| rises outwards for low; for high Q rises too.
    """
    sign = 1.0 if stop > start else -1.0
    n = int(round(abs(stop - start) / h))
    zs = start + sign * h * np.arange(n + 1)
    P, Q, t = PQt(e, zs[0])
    q = Q if sign < 0 else -Q
    m = 1 / q
    zero = np.zeros_like(e.lo)
    L = [
        I(zero, m.hi),
        I(zero, ((P + 1.0) * m).hi),
        I(zero, ((P.sq() + 2.0 * P + 2.0) * m).hi),
    ]
    rows = [L]
    for i in range(n):
        z0, z1 = zs[i], zs[i + 1]
        Pn, Qn, tn = PQt(e, z1)
        # P(z1) - P(z0) is monotone in e: take it at the ends of the box
        a = PQt(I(e.lo), z1)[0] - PQt(I(e.lo), z0)[0]
        b = PQt(I(e.hi), z1)[0] - PQt(I(e.hi), z0)[0]
        d = hull(a, b)
        cP, cQ, ct = hull(P, Pn), hull(Q, Qn), hull(t, tn)
        c = [_curv(j, cP, cQ, ct) for j in range(3)]
        L = _step(P, Pn, d, c, L, h)
        rows.append(L)
        P, Q, t = Pn, Qn, tn
    out = [
        I(
            np.stack([r[j].lo for r in rows], -1),
            np.stack([r[j].hi for r in rows], -1),
        )
        for j in range(3)
    ]
    return zs, out


def mass(e):
    """int f dz over all z: sqrt(2 pi) exp(e^2/12 - ...) (Stirling)."""
    e2 = as_i(e).sq()
    r = e2 / 12.0
    r = I((r - e2 * e2 * e2 / 360.0).lo, r.hi)
    return r.exp() * I(2.5066282746310002, 2.506628274631001)
