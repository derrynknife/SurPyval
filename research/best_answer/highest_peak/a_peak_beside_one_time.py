"""Data that one time explains, on which the likelihood has a peak as well.

n1 failures at 10, seen from l1; n2 units found failed by 10, without a window;
n3 units still running at 10, seen from l3 (a tl of 0 for a Normal, a Logistic,
a Gumbel or a GumbelLEV where that is 0). (For the Beta all ages are
divided by 20.) For each family a rectangle of two parameters is given. On its
border the log-likelihood is bounded from above, piece by piece: every term
rises or falls with each of its arguments, so its highest value over a piece is
at an end. If all are below the value at a point inside, the highest value over
the rectangle is inside, and is a peak.

`python a_peak_beside_one_time.py` checks the table CASES. The functions are
scipy's; every term is allowed to be off by 1e-9, so this is a computation and
not an enclosure in exact arithmetic.
"""

import numpy as np
from scipy import special

OFF = 1e-9
Iv = tuple  # (lowest, highest)


def iv(x):
    return x if isinstance(x, tuple) else (x, x)


def add(*xs):
    xs = [iv(x) for x in xs]
    return sum(x[0] for x in xs), sum(x[1] for x in xs)


def neg(x):
    x = iv(x)
    return -x[1], -x[0]


def mul(x, y):
    x, y = iv(x), iv(y)
    p = [a * b for a in x for b in y]
    return np.min(p, axis=0), np.max(p, axis=0)


def up(f, x):
    x = iv(x)
    return f(x[0]), f(x[1])


def down(f, x):
    x = iv(x)
    return f(x[1]), f(x[0])


def hill(f, x):
    """A function that is highest at 0 and falls on both sides."""
    x = iv(x)
    a, b = f(x[0]), f(x[1])
    top = np.where((x[0] < 0) & (x[1] > 0), f(0.0 * a), np.maximum(a, b))
    return np.minimum(a, b), top


def log1mexp(d):
    return np.log(-np.expm1(-d))


# log density (but for a constant), log S and log F of each law of z
LAWS = {
    "normal": (
        lambda z: -z * z / 2,
        lambda z: special.log_ndtr(-z),
        special.log_ndtr,
    ),
    "logistic": (
        lambda z: special.log_expit(z) + special.log_expit(-z),
        lambda z: special.log_expit(-z),
        special.log_expit,
    ),
    "smallest": (
        lambda z: z - np.exp(z),
        lambda z: -np.exp(z),
        lambda z: log1mexp(np.exp(z)),
    ),
    "largest": (
        lambda z: -z - np.exp(-z),
        lambda z: log1mexp(np.exp(-z)),
        lambda z: -np.exp(-z),
    ),
}
FAMILIES = {
    "Normal": ("normal", False),
    "LogNormal": ("normal", True),
    "Logistic": ("logistic", False),
    "LogLogistic": ("logistic", True),
    "Gumbel": ("smallest", False),
    "Weibull": ("smallest", True),
    "GumbelLEV": ("largest", False),
}


def terms(family, one, two, starts):
    """The log density at 10, log F(10), log S(10), and log S at each of the
    starts, for the parameters `one` (its log) and `two`."""
    size = up(np.exp, one)
    if family in FAMILIES:
        # one: log b. two: z at 10
        law, logs = FAMILIES[family]
        h, S, F = LAWS[law]
        at = []
        for l in starts:
            if logs and l == 0:
                at.append((0.0 * size[0],) * 2)
                continue
            d = np.log(10.0 / l) if logs else 10.0 - l
            at.append(down(S, add(two, neg(mul(size, d)))))
        return add(one, hill(h, two)), up(F, two), down(S, two), at
    if family == "Gamma":
        # one: log shape. two: 10 rate / shape
        v = mul(size, two)

        def S(x):
            w = mul(v, x / 10.0)
            return (
                np.log(special.gammaincc(size[0], w[1])),
                np.log(special.gammaincc(size[1], w[0])),
            )

        F = (
            np.log(special.gammainc(size[1], v[0])),
            np.log(special.gammainc(size[0], v[1])),
        )
        # k log v - v - log Gamma(k) = k (log k - 1) - log Gamma(k)
        #   + k (log two + 1 - two); the first rises with k
        own = up(lambda k: k * (np.log(k) - 1) - special.gammaln(k), size)
        rest = hill(lambda t: np.log1p(t) - t, add(two, -1.0))
        return add(own, mul(size, rest)), F, S(10.0), [S(l) for l in starts]
    if family == "Beta":
        # one: log (p + q). two: the logit of p / (p + q). x = age / 20
        p = mul(size, up(special.expit, two))
        q = mul(size, down(lambda t: special.expit(-t), two))

        def F(x):
            return (
                np.log(special.betainc(p[1], q[0], x)),
                np.log(special.betainc(p[0], q[1], x)),
            )

        def S(x):
            return (
                np.log(special.betainc(q[1], p[0], 1 - x)),
                np.log(special.betainc(q[0], p[1], 1 - x)),
            )

        # (x = 1/2 at 10: the density is 2^-(p + q) / B(p, q))
        own = special.betaln(p[1], q[1]), special.betaln(p[0], q[0])
        density = add(mul(size, -np.log(2.0)), neg(own))
        return density, F(0.5), S(0.5), [S(l / 20.0) for l in starts]
    if family == "InverseGaussian":
        # u = lam / 20, v = 5 lam / mu^2: one is log (2 sqrt(u v)), two is
        # log (u / v) / 2; ages over 10
        u = mul(size, up(lambda t: np.exp(t) / 2, two))
        v = mul(size, down(lambda t: np.exp(-t) / 2, two))

        def F(x, u, v):
            r, s = np.sqrt(2 * v * x), np.sqrt(2 * u / x)
            second = special.log_ndtr(-(r + s)) + 4 * np.sqrt(u * v)
            return np.logaddexp(special.log_ndtr(r - s), second)

        def S(x, u, v):
            r, s = np.sqrt(2 * v * x), np.sqrt(2 * u / x)
            a = special.log_ndtr(s - r)
            second = special.log_ndtr(-(r + s)) + 4 * np.sqrt(u * v)
            return a + np.log(-np.expm1(second - a))

        def both(x):
            return S(x, u[0], v[1]), S(x, u[1], v[0])

        # log u / 2 + 2 sqrt(u v) - u - v = log u / 2 - k (cosh t - 1)
        fall = hill(lambda t: 1 - np.cosh(t), two)
        density = add(mul(0.5, add(one, two)), mul(size, fall))
        return (
            density,
            (F(1.0, u[1], v[0]), F(1.0, u[0], v[1])),
            both(1.0),
            [both(l / 10.0) if l else (0 * u[0],) * 2 for l in starts],
        )
    if family == "BirnbaumSaunders":
        # z = U sqrt(x) - V / sqrt(x), x = age / 10. one: log (U + V).
        # two: U - V, which is z at 10
        h, S, F = LAWS["normal"]

        def z(x):
            r = np.sqrt(x)
            return add(
                mul(two, (r + 1 / r) / 2), mul(size, (r - 1 / r) / 2)
            )

        at = [down(S, z(l / 10.0)) if l else (0 * size[0],) * 2 for l in starts]
        return add(one, hill(h, two)), up(F, two), down(S, two), at
    raise ValueError(family)


def bounds(family, data, one, two):
    """The lowest and the highest that the log-likelihood can be."""
    l1, l3, n1, n2, n3 = data
    f, F, S, at = terms(family, one, two, (l1, l3))
    whole = add(
        mul(n1, add(f, neg(at[0]))),
        mul(n2, F),
        mul(n3, add(S, neg(at[1]))),
    )
    slack = OFF * 4 * (n1 + n2 + n3)
    return whole[0] - slack, whole[1] + slack


def border(family, data, box, pieces=4000):
    """The highest over the border of a box."""
    a1, a2, b1, b2 = box
    top = -np.inf
    for lo, hi, fixed, first in (
        (a1, a2, b1, True), (a1, a2, b2, True),
        (b1, b2, a1, False), (b1, b2, a2, False),
    ):  # fmt: skip
        cut = np.linspace(lo, hi, pieces + 1)
        run = cut[:-1], cut[1:]
        held = (np.full(pieces, fixed),) * 2
        args = (run, held) if first else (held, run)
        found = bounds(family, data, *args)[1]
        if np.isnan(found).any():
            return np.inf
        top = max(top, float(np.max(found)))
    return top


def value(family, data, one, two):
    at = (np.array([one]),) * 2, (np.array([two]),) * 2
    return float(bounds(family, data, *at)[0][0])


def corners(box):
    return [(a, b) for a in box[:2] for b in box[2:]]


def is_member(family, one, two):
    """Whether the family has a member there: a BirnbaumSaunders has both of
    U and V above 0, a Gamma its rate."""
    if family == "BirnbaumSaunders":
        return abs(two) < np.exp(one)
    return family != "Gamma" or two > 0


#: family: (l1, l3, n1, n2, n3), (first from, to, second from, to), and the
#: point inside
CASES = {
    "Normal": ((9, 0, 2, 20, 1), (-1.5, 0.7, 1.1, 2.2), (-0.38, 1.61)),
    "LogNormal": ((2, 9, 1, 5, 2), (0.4, 2.5, 0.4, 1.5), (1.44, 0.92)),
    "Gumbel": ((5, 7, 5, 5, 5), (-4.8, -1.5, 0.3, 2.3), (-3.25, 1.34)),
    "Weibull": ((9, 5, 2, 10, 1), (-2.3, 1.0, 0.7, 2.7), (-0.44, 1.58)),
    "Logistic": ((9, 0, 1, 20, 1), (-0.6, 0.9, 2.2, 3.7), (0.15, 2.95)),
    "LogLogistic": ((2, 9, 1, 5, 2), (0.9, 2.9, 0.8, 2.2), (1.93, 1.51)),
    "GumbelLEV": ((1, 9, 1, 5, 2), (-1.2, 0.2, 1.0, 2.4), (-0.52, 1.66)),
    "Gamma": ((2, 0, 2, 50, 1), (-5.0, 1.0, 2.3, 44.0), (-3.24, 14.0)),
    "Beta": ((2, 0, 5, 50, 1), (-1.4, 1.7, -5.9, -1.4), (0.03, -3.5)),
    "InverseGaussian": (
        (5, 0, 1, 50, 1), (-5.3, 2.8, -3.7, -0.1), (-1.39, -1.98)
    ),
    "BirnbaumSaunders": (
        (9, 0, 5, 50, 1), (1.286, 3.486, 1.404, 3.504), (2.286, 2.004)
    ),
}  # fmt: skip


# The Gompertz: two peaks, a rectangle about each
# ----------------------------------------------

#: from, to, window from, to, how many
ROWS = [
    (5, 5, 2, 9, 2),
    (3, 3, 2, 9, 3),
    (4, 4, 2, 5, 3),
    (1, 1, 0, 5, 1),
    (2, 6, 2, np.inf, 1),
    (5, np.inf, 0, np.inf, 3),
]


def gompertz(slope, level):
    """Bounds of the log-likelihood for the hazard e^(level + slope (y -
    4)). The integral of e^(slope t) falls with the slope where t is below 0
    and rises where it is above."""

    def part(a, t):
        # (the integral from 0 to t, t above 0)
        near = np.abs(a * t) < 1e-8
        safe = np.where(near, 1.0, a)
        return np.where(near, t + a * t * t / 2, np.expm1(safe * t) / safe)

    def hazard(s, t):
        s, t = s - 4.0, t - 4.0
        zero = 0.0 * slope[0]
        up_, down_ = (zero, zero), (zero, zero)
        if t > 0:
            up_ = tuple(part(a, t) - part(a, max(s, 0.0)) for a in slope)
        if s < 0:
            down_ = tuple(
                part(-a, -s) - part(-a, max(-t, 0.0)) for a in slope[::-1]
            )
        return mul(up(np.exp, level), add(up_, down_))

    total = 0.0, 0.0
    for p, q, l, r, n in ROWS:
        row = neg(hazard(l, p)) if p > l else (0.0, 0.0)
        if p == q:
            row = add(row, level, mul(slope, p - 4.0))
        elif q < np.inf:
            row = add(row, up(log1mexp, hazard(p, q)))
        if r < np.inf:
            row = add(row, neg(up(log1mexp, hazard(l, r))))
        total = add(total, mul(n, row))
    return total[0] - 1e-7, total[1] + 1e-7


#: from, to for the slope and for the level, and a point inside
GOMPERTZ = [
    ((-0.65, 0.55, -5.7, -1.7), (-0.25, -3.22)),
    ((0.2, 1.0, -1.58, -0.38), (0.59, -0.98)),
]


def about(box, point, pieces=4000):
    a1, a2, b1, b2 = box
    top = -np.inf
    for lo, hi, fixed, first in (
        (a1, a2, b1, True), (a1, a2, b2, True),
        (b1, b2, a1, False), (b1, b2, a2, False),
    ):  # fmt: skip
        cut = np.linspace(lo, hi, pieces + 1)
        run, held = (cut[:-1], cut[1:]), (np.full(pieces, fixed),) * 2
        found = gompertz(run, held) if first else gompertz(held, run)
        top = max(top, float(np.max(found[1])))
    at = [(np.array([v]),) * 2 for v in point]
    return float(gompertz(*at)[0][0]), top


if __name__ == "__main__":
    np.seterr(all="ignore")
    for family, (data, box, point) in CASES.items():
        inside = value(family, data, *point)
        assert all(is_member(family, *v) for v in corners(box)), family
        assert box[0] < point[0] < box[1] and box[2] < point[1] < box[3]
        top = border(family, data, box)
        assert top < inside, (family, top, inside)
        print(f"{family:17s} {data} inside > {inside:.4f}, border < {top:.4f}")
    for box, point in GOMPERTZ:
        inside, top = about(box, point)
        assert top < inside, (box, inside, top)
        print(f"Gompertz {box} inside > {inside:.4f}, border < {top:.4f}")
