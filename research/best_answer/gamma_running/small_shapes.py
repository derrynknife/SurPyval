"""Shapes k <= 2: the inequality of the page in (k, q), by enclosures.

    python small_shapes.py

q <= 0.004 is done by hand on the page, and q >= 8 there but for a polynomial. From 0.004 to 1.2 the
form J1 is used, from 1.2 to 8 the form J3.
"""

import numpy as np
from ball import I

STEP = 0.01


def moments(k, q):
    """int_0^oo v^n exp(k v - q (e^v - 1)) dv, n = 0, 1, 2, at points.

    The trapezoid rule, with step^2 / 8 times a bound of int |g''|.
    """
    k, q = np.broadcast_arrays(np.asarray(k, float), np.asarray(q, float))
    top = np.log1p(60 / q)
    n = int(np.ceil(top.max() / STEP))
    v = STEP * np.arange(n + 1)
    shape = k.shape + (1,)
    kk, qq = I(k.reshape(shape)), I(q.reshape(shape))
    g = (kk * v - qq * I(v).expm1()).exp()
    X = qq * I(v).exp()
    w = np.full(n + 1, STEP)
    w[0] = w[-1] = STEP / 2
    add = lambda t: I(
        (t * w).lo.sum(-1) * (1 - 1e-12), (t * w).hi.sum(-1) * (1 + 1e-12)
    )
    rate = (kk - X).sq() + X  # |g''| <= rate g, |g'| <= (k + X) g
    out = []
    for j in range(3):
        vj = [1.0, v, v * v][j]
        # |(v^j g)''| <= v^j rate g + 2 (v^j)' (k + X) g + (v^j)'' g
        b = rate * vj
        if j == 1:
            b = b + 2.0 * (kk + X)
        if j == 2:
            b = b + 4.0 * v * (kk + X) + 2.0
        # On a step the bound changes by less than a factor 1.5 (README.md)
        err = 1.5 * add(b * g).hi * STEP**2 / 8 + 1e-15
        out.append(add(g * vj) + I(-err, err))
    return out


def corners(k, q):
    """The moments over a box: they rise with k and fall with q."""
    a = moments(k.lo, q.hi)
    b = moments(k.hi, q.lo)
    return [I(x.lo, y.hi) for x, y in zip(a, b)]


def polygammas(k):
    """psi(1 + k) and psi'(1 + k) over boxes."""

    def at(p):
        s0 = I(np.zeros_like(p))
        s1 = s0
        for j in range(1, 11):
            r = 1.0 / (I(p) + float(j))
            s0, s1 = s0 + r, s1 + r.sq()
        r = 1.0 / (I(p) + 11.0)
        r2 = r.sq()
        # log x - 1/2x - 1/12x^2 + 1/120x^4 - ..., 1/x + 1/2x^2 + 1/6x^3 - 1/30x^5
        a = (I(p) + 11.0).log() - r / 2.0 - r2 / 12.0
        a = a + r2.sq() * I(0.0, 1 / 119.0)
        b = r + r2 / 2.0 + r * r2 / 6.0 - r * r2.sq() * I(0.0, 1 / 29.0)
        return a - s0, b + s1

    a, b = at(k.lo), at(k.hi)
    return I(a[0].lo, b[0].hi), I(b[1].lo, a[1].hi)


def series(k, q):
    """K0 - 1 = sum_{j >= 1} q^j / (k+1)_j, minus its slope, its second slope."""
    c = I(np.ones_like(k.lo))
    s1 = s2 = z = I(np.zeros_like(k.lo))
    a = b = d = z
    for j in range(1, 26):
        r = 1.0 / (k + float(j))
        c = c * q * r
        s1, s2 = s1 + r, s2 + r.sq()
        a, b, d = a + c, b + c * s1, d + c * (s1.sq() + s2)
    # the rest: ratios below q / 26 <= 0.05 each, s1 and s2 below 4 and 2
    return a + I(0.0, 1e-20), b + I(0.0, 1e-20), d + I(0.0, 1e-20)


def j1(k, q):
    """J / (h (1 + h / k)) times k^2: the form for small q."""
    h = 1.0 / corners(k, q)[0]
    y, p1 = polygammas(k)
    y = y - q.log()
    a, b, d = series(k, q)
    br = a * (y.sq() - p1) + 2.0 * y * b + d
    k2 = k.sq()
    kh = k + h
    low = 1.0 + k2 * br + h * k2 / kh * (a * y + b).sq()
    w = 1.0 + k2 * (br + y.sq()) + h * k * ((1.0 + a) * y + b).sq()
    return (low - q / kh * w).lo


def j3(k, q):
    g0, g1, g2 = corners(k, q)
    h = 1.0 / g0
    e = g1 / g0
    v = g2 / g0 - e.sq()
    v = I(np.maximum(v.lo, 0), v.hi)
    p = 1.0 + k.sq() * polygammas(k)[1]
    m = k - q + h
    m = I(np.maximum(m.lo, 0), m.hi)  # m > 0
    return (m * (p * (k + h) - k * k.sq() * v) - k * h * (1.0 + k * e).sq()).lo


def cover(f, box, first, depth=30, piece=2000):
    kg, qg = np.linspace(*box[0], first[0] + 1), np.geomspace(
        *box[1], first[1] + 1
    )
    lo = np.stack(np.meshgrid(kg[:-1], qg[:-1], indexing="ij"), -1).reshape(
        -1, 2
    )
    hi = np.stack(np.meshgrid(kg[1:], qg[1:], indexing="ij"), -1).reshape(
        -1, 2
    )
    total, least = 0, np.inf
    for _ in range(depth):
        val = np.concatenate(
            [
                f(
                    I(lo[i : i + piece, 0], hi[i : i + piece, 0]),
                    I(lo[i : i + piece, 1], hi[i : i + piece, 1]),
                )
                for i in range(0, len(lo), piece)
            ]
        )
        total += len(lo)
        good = val > 0
        if good.any():
            least = min(least, val[good].min())
        if good.all():
            return total, least
        lo, hi = lo[~good], hi[~good]
        if len(lo) > 100_000:
            break
        k_long = (hi[:, 0] - lo[:, 0]) > np.log(hi[:, 1] / lo[:, 1])
        mid = np.where(k_long[:, None], (lo + hi) / 2, np.sqrt(lo * hi))
        h2, l2 = hi.copy(), lo.copy()
        i = np.arange(len(lo))
        j = np.where(k_long, 0, 1)
        h2[i, j] = mid[i, j]
        l2[i, j] = mid[i, j]
        lo, hi = np.concatenate([lo, l2]), np.concatenate([h2, hi])
    raise SystemExit(f"NOT SHOWN: {len(lo)} boxes left, {lo[0]} {hi[0]}")


def beyond(k, m, v):
    """q >= 8, v = 1 / q: a lower bound of J3 / q (page), m = E(X - q | X > q)."""
    out = m * ((k + 0.5) * (1.0 + m * v) - 2.45 * k * k.sq() * v * v.sq())
    return (out - k * (1.0 + (m - k) * v) * (1.0 + k * m * v).sq()).lo


def far():
    least = np.inf
    for ka, kb, ma, mb in ((0, 1, 8 / 9, 1), (1, 2, 1, 10 / 9)):
        e = [
            np.linspace(a, b, 161) for a, b in ((ka, kb), (ma, mb), (0, 0.125))
        ]
        e[1] = e[1] + np.r_[-1e-9, np.zeros(159), 1e-9]
        lo = np.meshgrid(*[x[:-1] for x in e])
        hi = np.meshgrid(*[x[1:] for x in e])
        least = np.minimum(
            least, beyond(*[I(a, b) for a, b in zip(lo, hi)]).min()
        )
    if not least > 0:
        raise SystemExit("NOT SHOWN for q >= 8")
    return least


if __name__ == "__main__":
    print("q >= 8:", far())
    print("J1:", *cover(j1, [(0, 2), (0.004, 1.2)], (40, 60)), flush=True)
    print("J3:", *cover(j3, [(0, 2), (1.2, 8)], (100, 80)))
    print("shown")
