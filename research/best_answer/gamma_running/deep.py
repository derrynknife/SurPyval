"""Shapes k >= 2, sigma >= 0.6, z <= -3: the elementary inequality Psi > 0.

    python deep.py

Boxes in (x, x0 / x, u) and, where x0 > 10 x, in (x0, x / x0, u); u = 1 / N.
What lies beyond x0 <= 12, x <= 18 is done by hand on the page.
"""

import numpy as np
from ball import I, P1, P2, Q1, ell, ess, falling, phi1, phi2, rising

THETA, ETA = 0.2, 0.5
E_MAX = 0.70711


def lam1(x):
    """The slope of x / (1 - e^-x), rising from 1/2 to 1."""
    f = lambda p: I(-p).exp() * phi2(p) / phi1(-p).sq()
    return rising(f, x).meet(I(0.5, 1.0))


def common(x, x0, u):
    phi = P1(-x)
    t = (-x).exp()
    e = (x * phi * u).meet(I(0.0, E_MAX))
    q = Q1(x0)
    m = 1.0 - falling(lambda p: Q1(I(p)) / phi1(p), x0)
    return phi, t, ell(e), ess(e), q, m


def psi(x, kap, u):
    """A lower bound of Psi, and which boxes hold no point of the domain."""
    x0 = kap * x
    phi, t, l, s, q, m = common(x, x0, u)
    g = kap * q / phi
    out = (3.0 * u * phi).lo > 1
    out |= (x * phi * u).lo > E_MAX
    out |= (g - 0.6 * u).hi < 0
    out |= x0.lo > 12
    v = u.sq()
    # a, with 1 / sigma^2 = u^2 / g^2: numerator and denominator times g^2
    g2 = g.sq()
    a = (g2 + (s - THETA * m.sq()) * v) / (l * v + g2 * P2(x0) / q.sq())
    # sigma >= 0.6: another bound, for boxes where g and u are near 0
    w2 = I(np.zeros_like(u.lo), np.full_like(u.lo, 1 / 0.36 * (1 + 1e-12)))
    a2 = (1.0 + (s - THETA * m.sq()) * w2) / (l * w2 + P2(x0) / q.sq())
    a = I(np.fmax(a.lo, a2.lo), np.fmin(a.hi, a2.hi))
    lx = I(
        lam1(I(np.minimum(x.lo, x0.lo))).lo,
        lam1(I(np.maximum(x.hi, x0.hi))).hi,
    )
    # the same chord as a quotient, sharper away from x0 = x
    num, den = Q1(x) - kap * q, 1.0 - kap
    neg = den.hi < 0
    c = I(np.where(neg, -num.hi, num.lo), np.where(neg, -num.lo, num.hi)) / I(
        np.where(neg, -den.hi, den.lo), np.where(neg, -den.lo, den.hi)
    )
    lx = I(np.fmax(lx.lo, c.lo), np.fmin(lx.hi, c.hi))
    H = a * P2(x0 - x) * v / lx.sq()
    de = t * v
    be = g * t - 1.0
    lb = l + be
    c2 = ETA - (1 - ETA) * de - H
    c1 = -2 * ETA * l + (1 - ETA) * 2.0 * (de * lb + g * de)
    c0 = (1 - ETA) * (be.sq() - 2.0 * g * de * lb - de * lb.sq())
    c0 = c0 + ETA * l.sq() - THETA * m.sq()
    r = (1.0 - kap) * lx / phi
    with np.errstate(all="ignore"):
        vl, vh = np.maximum(v.lo, 0), v.hi
        lo = np.where(r.lo < 0, r.lo / vl, r.lo / vh) * (
            1 - 1e-14 * np.sign(r.lo)
        )
        hi = np.where(r.hi > 0, r.hi / vl, r.hi / vh) * (
            1 + 1e-14 * np.sign(r.hi)
        )
    best = np.full(u.lo.shape, np.inf)
    ok = c2.lo > 0
    for sign in (1, -1):
        a_, b_ = (
            (np.maximum(lo, 0), hi) if sign > 0 else (np.maximum(-hi, 0), -lo)
        )
        b1 = c1.lo if sign > 0 else -c1.hi
        d = np.clip(-b1 / (2 * np.where(ok, c2.lo, 1)), a_, np.maximum(a_, b_))
        val = (I(np.where(b_ >= a_, d, 0)).sq() * c2.lo + b1 * I(d) + c0.lo).lo
        best = np.where(b_ >= a_, np.minimum(best, val), best)
    return np.where(ok, best, -np.inf), out


def psi_far(x0, r, u):
    """The same times u^4 / g^2, for x0 >= 10 x."""
    x = r * x0
    phi, t, l, s, q, m = common(x, x0, u)
    ga = r * phi / q  # 1 / g
    out = (3.0 * u * phi).lo > 1
    out |= (x * phi * u).lo > E_MAX
    v = u.sq()
    w2 = (ga * u).sq()  # 1 / sigma^2
    pi = P2(-x) / phi.sq()
    O = -(1.0 - pi * ga) - l * ga * v
    be = (t - ga) * v
    d = O - be
    E = THETA * (m * ga * v).sq() + v * (1.0 + (s - THETA * m.sq()) * w2) * (
        1.0 - r
    ).sq() * P2(x0 - x) / (l * q.sq() * w2 + P2(x0))
    T = (1 - ETA) * (be.sq() + 2.0 * t * v.sq() * d - t * v * d.sq())
    return (T + ETA * O.sq() - E).lo, out


def cover(f, box, first, depth=40, limit=2_000_000):
    """Bisect until f > 0 on every box that meets the domain."""
    grids = [np.linspace(a, b, n + 1) for (a, b), n in zip(box, first)]
    lo = np.stack(np.meshgrid(*[g[:-1] for g in grids], indexing="ij"), -1)
    hi = np.stack(np.meshgrid(*[g[1:] for g in grids], indexing="ij"), -1)
    lo, hi = lo.reshape(-1, 3), hi.reshape(-1, 3)
    size = np.array([b - a for a, b in box])
    total, least = 0, np.inf
    for _ in range(depth):
        val, out = f(*[I(lo[:, j], hi[:, j]) for j in range(3)])
        total += len(lo)
        good = (val > 0) & ~out
        if good.any():
            least = min(least, val[good].min())
        bad = ~(good | out)
        if not bad.any():
            return total, least
        lo, hi = lo[bad], hi[bad]
        if len(lo) > limit:
            break
        j = np.argmax((hi - lo) / size * WEIGHT, 1)
        i = np.arange(len(lo))
        mid = (lo[i, j] + hi[i, j]) / 2
        l2, h2 = lo.copy(), hi.copy()
        h2[i, j] = mid
        l2[i, j] = mid
        lo, hi = np.concatenate([lo, l2]), np.concatenate([h2, hi])
    k = np.argmin(f(*[I(lo[:, j], hi[:, j]) for j in range(3)])[0])
    raise SystemExit(f"NOT SHOWN: {len(lo)} boxes left, {lo[k]} {hi[k]}")


WEIGHT = np.array([1.0, 1.0, 1.0])

if __name__ == "__main__":
    U = 0.83  # 1 / N <= max of min(1 / (3 phi), e / (1 - e^-x))
    print(
        "x0 >= 10 x:",
        *cover(psi_far, [(0, 12), (0, 0.1), (0, U)], (24, 4, 16)),
    )
    print("near:", *cover(psi, [(0, 18), (0, 10), (0, U)], (36, 40, 16)))
    print("shown")
