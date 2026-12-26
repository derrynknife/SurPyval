"""Two smaller computations of docs/proofs/counting_peaks.rst.

    python more_examples.py        (seconds)

1. A Weibull with at least three peaks (Theorem 7).
2. The number in Theorem 9: that a function of one number is below 1 from 3 on.
"""

import numpy as np
from ball import I
from count_peaks import chi, m, psi, total

INF = np.inf
# range, window, units: failed in (a, b], seen in (l, r]
ROWS = [
    (0, 5, 0, 600, 2),
    (0, 10, 0, 30, 20),
    (0, 10, 0, 600, 4),
    (0, 150, 0, 600, 60),
    (5, 250, 0, 600, 12),
    (5, 250, 2, INF, 7),
    (5, INF, 2, INF, 65),
    (10, INF, 2, INF, 30),
]
UNIT = 20.0


def value_and_slope(b, rate):
    """The log-likelihood and its slope in the rate, at a point."""

    def power(t):
        return (I(b) * (I(float(t)) / UNIT).log()).exp() if t > 0 else I(0.0)

    v, s = [], []
    for a, e, l, r, n in ROWS:
        A, L = power(a), power(l)
        value, slope = -(rate * (A - L)), -(A - L)
        for end, sign in (((a, e), 1.0), ((l, r), -1.0)):
            if end[1] == INF:
                continue
            d = power(end[1]) - power(end[0])
            z = (-(rate * d)).exp()
            value = value + sign * (1.0 - z).log()
            slope = slope + sign * d * z / (1.0 - z)
        v.append(n * value)
        s.append(n * slope)
    stack = lambda q: I(
        np.array([x.lo for x in q]), np.array([x.hi for x in q])
    )
    return total(stack(v)), total(stack(s))


def highest_on_line(b):
    """An upper bound over all rates at the shape b (concave in the rate)."""
    lo, hi = 1e-9, 1e9
    for _ in range(80):
        c = np.sqrt(lo * hi)
        _, s = value_and_slope(b, c)
        if s.lo > 0:
            lo = c
        elif s.hi < 0:
            hi = c
        else:
            break
    if not (value_and_slope(b, lo)[1].lo > 0 > value_and_slope(b, hi)[1].hi):
        raise SystemExit("NOT SHOWN: no best rate on the line")
    v, s = value_and_slope(b, lo)
    return float((v + s * (I(hi) - lo)).hi)


def three_peaks():
    lines = [0.02, 0.385, 2.0, 15.0]
    points = [(0.1289, -0.4543), (0.9037, -0.5367), (4.572, 2.635)]
    tops = [highest_on_line(b) for b in lines]
    print("a Weibull with three peaks: bounds on the lines")
    for b, t in zip(lines, tops):
        print(f"   shape {b}: below {t:.4f}")
    for i, (b, log_rate) in enumerate(points):
        v = float(value_and_slope(b, float(np.exp(log_rate)))[0].lo)
        print(f"   at shape {b}: above {v:.4f}")
        if not (v > tops[i] and v > tops[i + 1]):
            raise SystemExit("NOT SHOWN")
    print("   shown: a peak between each two lines")


def number_of_theorem_9():
    """(M log M)^2 (1 / m'(c) - c / M) < 1 for 3 <= c <= 20, M = m(-c)."""
    e = np.geomspace(3, 20, 4001)
    e[0], e[-1] = 3.0, 20.0
    c = I(e[:-1], e[1:])
    M = m(-c)
    # 1 / m' - c / M = c^2 (1 / chi - 1 / psi)
    f = (M * M.log()).sq() * c.sq() * (1.0 / chi(c) - 1.0 / psi(c))
    if not f.hi.max() < 1:
        raise SystemExit("NOT SHOWN")
    print(f"Theorem 9, 3 <= c <= 20: below {f.hi.max():.3f}")


if __name__ == "__main__":
    three_peaks()
    number_of_theorem_9()
