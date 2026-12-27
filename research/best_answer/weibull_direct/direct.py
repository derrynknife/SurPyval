"""The best Weibull shape with one exponential for each age and a number of
passes known beforehand: Theorem 3 of docs/proofs/weibull_direct_looks.rst.

    python direct.py      a look for mistakes, and times. Nothing is proven here
"""

import math
import time

import numpy as np
from scipy.special import lambertw

Q, DEGREE = 8, 16
OVER = np.array([1 / math.factorial(k) for k in range(DEGREE + 1)])


def shape(y, n=None, failed=None, node=False):
    """The best shape for the log ages ``y`` of ``n`` units each, of which the
    share ``failed`` failed there and the others were still running."""
    y = np.asarray(y, float)
    n = np.ones(len(y)) if n is None else np.asarray(n, float)
    r = n if failed is None else n * failed
    u = y - (r @ y) / r.sum()
    M = u.max()
    if not M > 0:
        raise ValueError("no unit is older than the mean of the failures")
    top = n[u == M].sum()
    B = 1 + lambertw((n.sum() - top) / (math.e * top)).real
    e = u / (Q * M)
    # the one exponential, and its powers 1, 2, 4, ...
    powers = [np.exp(e)]
    last = math.ceil(Q * B)
    while 2 ** len(powers) < last:
        powers.append(powers[-1] ** 2)
    j, w = 0, None
    for i in reversed(range(len(powers))):
        k = j + 2**i
        if k >= last:
            continue
        there = powers[i] if w is None else w * powers[i]
        if k <= Q or (n * there) @ (k * e - 1) <= 0:
            j, w = k, there
    v, part, m = j * e, n * w, np.empty(DEGREE + 2)
    for k in range(DEGREE + 2):
        m[k] = part.sum()
        part = part * v
    c = np.zeros(DEGREE + 2)
    c[:-1] += (m[1:] - m[:-1]) * OVER
    c[1:] += m[1:] * OVER
    low, high = 0.0, 1.0 / j
    f = np.polynomial.polynomial.polyval
    slope, d = np.polynomial.polynomial.polyder(c), 0.0
    for _ in range(8):
        d = min(max(d - f(d, c) / f(d, slope), low), high)
    b = (1 + d) * j / (Q * M)
    return (b, j) if node else b


def newton(u, n):
    b, M = 1.28 / u.std(), u.max()
    for i in range(100):
        w = n * np.exp(b * (u - M))
        s = w.sum()
        a = (w @ u) / s
        g = b * a - 1
        new = b - g / (a + b * (w @ (u - a) ** 2) / s)
        new = new if new > 0 else b / 2
        if abs(new / b - 1) < 1e-15:
            break
        b = new
    return new, i + 1


KINDS = {
    "Weibull": lambda g, n: g.weibull(1.0, n),
    "lognormal": lambda g, n: np.exp(1.3 * g.normal(size=n)),
    "Gamma, shape 0.3": lambda g, n: g.gamma(0.3, size=n) + 1e-300,
    "uniform": lambda g, n: g.uniform(size=n),
    "2% 30 times later": lambda g, n: _some(g, n, max(1, n // 50), 30.0),
    "2% 1000 times earlier": lambda g, n: _some(g, n, max(1, n // 50), 1e-3),
    "one 1000 times later": lambda g, n: _some(g, n, 1, 1e3),
    "one 1e12 times earlier": lambda g, n: _some(g, n, 1, 1e-12),
    "all but one level, it earlier": lambda g, n: np.r_[
        2.9, np.full(n - 1, 3.0)
    ],
    "all but one level, it later": lambda g, n: np.r_[
        3.1, np.full(n - 1, 3.0)
    ],
}


def _some(g, n, many, by):
    x = g.weibull(2.0, n)
    x[:many] *= by
    return x


def exact(b, u, n):
    """The root by Newton's steps in long double, from next to it."""
    b, u = np.longdouble(b), u.astype(np.longdouble)
    for _ in range(3):
        w = n * np.exp(b * (u - u.max()))
        s = w.sum()
        a = (w @ u) / s
        b -= (b * a - 1) / (a + b * (w @ (u - a) ** 2) / s)
    return b


if __name__ == "__main__":
    g = np.random.default_rng(24072)
    print("1,000 samples of 3 to 3,000 units each: largest error, nodes met")
    for running in (False, True):
        for name, draw in KINDS.items():
            worst, nodes = 0.0, []
            for _ in range(1000):
                n = int(np.exp(g.uniform(np.log(3), np.log(3000))))
                y, failed = np.log(draw(g, n)), np.ones(n)
                if running:
                    failed = 1.0 * (g.random(n) < g.uniform(0.1, 1))
                    failed[:2] = 1.0
                b, j = shape(y, failed=failed, node=True)
                u = y - (failed @ y) / failed.sum()
                worst = max(worst, abs(float(b / exact(b, u, np.ones(n)) - 1)))
                nodes.append(j)
            print(
                "with running units," if running else "failures alone,",
                name,
                f"{worst:.1e}",
                (min(nodes), max(nodes)),
            )
    print("microseconds: this, Newton (steps), one exponential for each age")
    for n in (10, 100, 1000, 100_000):
        y, many = np.log(g.weibull(1.7, n)), max(3, 20_000 // n)
        u, one = y - y.mean(), np.ones(n)
        took = []
        for f in (lambda: shape(y), lambda: newton(u, one), lambda: np.exp(u)):
            t = time.perf_counter()
            for _ in range(many):
                f()
            took.append(round((time.perf_counter() - t) / many * 1e6, 1))
        print(n, took[0], took[1], (newton(u, one)[1],), took[2])
