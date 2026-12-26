"""The ranges of the package's ``_curvature`` against derivatives in 400 digits.

Random cells of the parameter and boxes of ``(u, v)``, and a random point in
each: the slope and the second derivative of every kind of row there, by
central differences, have to be in the ranges.

    python check_curvature.py FAMILY SEED COUNT
"""

import sys

import mpmath as mp
import numpy as np
from likelihoods import C, Cu, density

from surpyval.multivariate.parametric.copula import _curvature
from surpyval.utils.intervals import Interval

mp.mp.dps = 400
np.seterr(all="ignore")
KINDS = {
    "density": density,
    "below": Cu,
    "above": lambda n, u, v, t: 1 - Cu(n, u, v, t),
    "low": C,
    "high": lambda n, u, v, t: 1 - u - v + C(n, u, v, t),
    "side": lambda n, u, v, t: u - C(n, u, v, t),
}


def main(name, seed, count):
    rng = np.random.default_rng(seed)
    family = getattr(_curvature, name + "Cells")
    wrong = tried = unknown = 0
    for _ in range(count):
        z = rng.logistic(size=2) * rng.choice([0.3, 1, 2.5])
        u, v = (float(p) for p in 1 / (1 + np.exp(z)))
        if rng.random() < 0.1:
            v = u
        x = rng.choice(
            [
                rng.uniform(0, 0.05),
                rng.uniform(0, 1),
                np.exp(rng.uniform(0, 4)),
            ]
        )
        wide = rng.choice([0, 0.01, 0.1])
        lo = float(x + (name in ("Gumbel", "Joe")))
        hi = float(lo + wide * x)
        if name == "AMH":
            lo = float(rng.uniform(-1, 1))
            hi = float(min(1, lo + wide))
        t = min(max(float(rng.uniform(lo, hi)), lo), hi)
        size = rng.choice([0, 1e-3, 0.03])
        ends = [
            (p * (1 - size * rng.random()), p + (1 - p) * size * rng.random())
            for p in (u, v)
        ]
        sides = []
        for a, b in ends:
            sides += [Interval(*map(np.atleast_1d, (a, b)))]
            sides += [Interval(*map(np.atleast_1d, (1 - b, 1 - a)))]
        p = _curvature.Points(*sides)
        cells = family(np.array([[lo]]), np.array([[hi]]))
        mu, mv, mt = map(mp.mpf, (u, v, t))
        h = mp.mpf(10) ** -60 * max(abs(mt), mp.mpf("1e-3"))
        for kind, f in KINDS.items():
            a, b, c = (
                mp.log(f(name, mu, mv, s)) for s in (mt - h, mt, mt + h)
            )
            if not all(
                isinstance(s, mp.mpf) and mp.isfinite(s) for s in (a, b, c)
            ):
                continue
            d, dd = float((c - a) / (2 * h)), float((a - 2 * b + c) / h**2)
            if kind == "side":
                got = cells.side(p)
            elif kind in ("low", "high"):
                m = [
                    f(name, mp.mpf(q), mp.mpf(r), mp.mpf(s or 1e-30))
                    for q in ends[0]
                    for r in ends[1]
                    for s in (lo, hi)
                ]
                mass = Interval(
                    np.array([float(min(m)) * (1 - 1e-10)]),
                    np.array([float(max(m)) * (1 + 1e-10)]),
                )
                got = cells.quadrant(p, 1.0, mass)
            else:
                got = {
                    "density": cells.density,
                    "below": cells.below_given,
                    "above": cells.above_given,
                }[kind](p)
            tried += 1
            r = [
                float(np.ravel(s)[0])
                for s in (got.slope.lo, got.slope.hi, got.bend.lo, got.bend.hi)
            ]
            if np.isnan(r).any():
                unknown += 1  # (the package reads it as no limit)
                continue
            e = 1e-6 * (1 + abs(dd))
            if not (
                r[0] - 1e-9 <= d <= r[1] + 1e-9 and r[2] - e <= dd <= r[3] + e
            ):
                wrong += 1
                print("WRONG", name, kind, u, v, (lo, hi), t, d, dd, r)
    print(f"{name}: {wrong} wrong of {tried}, {unknown} not known")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
