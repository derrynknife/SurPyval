"""The LogLogistic with different entry ages: the two computations behind
Theorem 18 of docs/proofs/truncated.rst. Run: python entry_ages.py

Values are of the density of the log of the age. In a rectangle of (shape, log
of the scale) the border is cut into pieces, and on each piece every term is
taken where it is the highest, so what is printed for the border is above the
likelihood on all of it (but for rounding, near 1e-13).
"""

import numpy as np

PIECES = 4000


def soft(t):
    return np.logaddexp(0.0, t)


def value(rows, shape, scale):
    """The log-likelihood of ``rows``, ``(age, entry, count)``, all failures."""
    m = np.log(scale)
    out = 0.0
    for x, e, n in rows:
        t = shape * (np.log(x) - m)
        s = shape * (np.log(e) - m)
        out += n * (np.log(shape) + t - 2 * soft(t) + soft(s))
    return float(out)


def above(rows, b1, b2, m1, m2):
    """At least the log-likelihood anywhere on [b1, b2] x [m1, m2]."""

    def times(v):
        ends = np.array([b * (v - m) for b in (b1, b2) for m in (m1, m2)])
        return ends.min(0), ends.max(0)

    out = 0.0
    for x, e, n in rows:
        low, high = times(np.log(x))
        # (t - 2 log(1 + e^t) is even, and falls away from 0)
        near = np.where((low <= 0) & (high >= 0), 0.0, 1.0)
        near = near * np.minimum(abs(low), abs(high))
        out = out + n * (np.log(b2) + near - 2 * soft(near))
        out = out + n * soft(times(np.log(e))[1])
    return out


def border(rows, b, scales):
    """At least the log-likelihood on the border of a rectangle."""
    m = np.log(scales)
    bs = np.linspace(*b, PIECES + 1)
    ms = np.linspace(*m, PIECES + 1)
    one = np.ones(PIECES)
    sides = [above(rows, bs[:-1], bs[1:], one * v, one * v) for v in m] + [
        above(rows, one * v, one * v, ms[:-1], ms[1:]) for v in b
    ]
    return float(max(side.max() for side in sides))


def edge(rows):
    """The best Pareto: its shape, its log-likelihood and ``D_+``."""
    d = sum(n for *_, n in rows)
    b = d / sum(n * np.log(x / e) for x, e, n in rows)
    slope = sum(n * (0.5 * e**-b - x**-b) for x, e, n in rows)
    return float(b), float(d * np.log(b) - d), float(slope)


TWO = [(15.0, 10.0, 10), (4.0, 1.0, 1)]
DOWN = [(26.0, 15.0, 10), (5.0, 4.0, 1)]

if __name__ == "__main__":
    for at, b, scales in (
        ((2.77, 5.63), (2.0, 3.6), (2.0, 8.8)),
        ((6.27, 14.03), (4.1, 10.0), (11.3, 17.0)),
    ):
        print("inside", value(TWO, *at), "border", border(TWO, b, scales))
    print("a member", value(DOWN, 5.5, 24.5), "the best Pareto", edge(DOWN))
