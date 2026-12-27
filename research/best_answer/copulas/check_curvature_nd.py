"""The ranges of the package's ``_curvature_nd`` against derivatives in high
precision: random cells of the parameter and rows of two to six series, and a
random parameter in each. The slope and the second derivative of a term there,
and of a row with differences, have to be in the ranges; so has the integrand
of a row at a random share of each of its differences.

    python check_curvature_nd.py FAMILY SEED COUNT
"""

import sys

import mpmath as mp
import numpy as np
from likelihoods_nd import inverse, inverse_slope, row, slope

from surpyval.multivariate.parametric.copula import _proof_nd, archimedean_nd

np.seterr(all="ignore")


def integrand(name, g, z, t):
    """The log of the likelihood of the row's part at the shares ``z``."""
    seen, below, above, least, most = (
        [mp.mpf(float(x)) for x in c[0]]
        for c in (g.seen, g.below, g.above, g.least, g.most)
    )
    steps = [inverse(name, u, t) for u in above]
    steps += [
        inverse(name, a, t) - inverse(name, b, t) for a, b in zip(least, most)
    ]
    T = mp.fsum(inverse(name, u, t) for u in [*seen, *below, *most])
    T += mp.fsum(x * s for x, s in zip(z, steps))
    out = mp.log(slope(name, T, t, len(seen) + len(steps)))
    out += mp.fsum(mp.log(s) for s in steps)
    return out + mp.fsum(mp.log(abs(inverse_slope(name, u, t))) for u in seen)


def main(name, seed, count):
    rng = np.random.default_rng(seed)
    wrong = tried = unknown = 0

    def compare(what, f, curve, t):
        nonlocal wrong, tried, unknown
        h = mp.mpf(10) ** -30 * max(t, mp.mpf("1e-3"))
        a, b, c = (f(t + s * h) for s in (-1, 0, 1))
        d, dd = float((c - a) / (2 * h)), float((a - 2 * b + c) / h**2)
        r = [
            float(np.ravel(s)[0])
            for s in (
                *(getattr(curve[0], e) for e in ("lo", "hi")),
                *(getattr(curve[1], e) for e in ("lo", "hi")),
            )
        ]
        tried += 1
        if np.isnan(r).any():
            unknown += 1  # (the package reads it as no limit)
            return
        e = 1e-7 * (1 + abs(d) + abs(dd))
        if not (r[0] - e <= d <= r[1] + e and r[2] - e <= dd <= r[3] + e):
            wrong += 1
            print("WRONG", name, what, g, edges, t, d, dd, r)

    for _ in range(count):
        D = int(rng.integers(2, 7))
        family = archimedean_nd.for_axes(name, D)
        codes = rng.choice([0, 0, 0, -1, 1, 2], size=D)
        z = rng.logistic(size=D) * rng.choice([0.3, 1, 2])
        if rng.random() < 0.2:
            z = np.full(D, z[0])
        u = 1 / (1 + np.exp(z))
        wide = rng.choice([1e-3, 0.1, 0.5])
        lo, hi = u * (1 - wide * 0.5), u + (1 - u) * wide * 0.5
        x = rng.choice(
            [
                rng.uniform(1e-3, 0.05),
                rng.uniform(0, 1),
                np.exp(rng.uniform(0, 3)),
            ]
        )
        first = float(x + (name in ("Gumbel", "Joe")))
        edges = np.array([first, first + x * rng.choice([1e-6, 0.02, 0.3])])
        g = _proof_nd.Group(
            u[codes == 0][None],
            u[codes == -1][None],
            u[codes == 1][None],
            lo[codes == 2][None],
            hi[codes == 2][None],
            np.ones(1),
        )
        t = mp.mpf(float(rng.uniform(*edges)))
        cells = _proof_nd.CELLS[name](edges[:1, None], edges[1:, None])
        seen = _proof_nd._points(g.seen, g.seen)
        below = _proof_nd._points(g.below, g.below)
        with mp.workdps(400):
            if not g.differences:
                f = cells.term(seen, below)
                compare(
                    "term",
                    lambda s: mp.log(
                        row(name, g.seen[0], g.below[0], [], [], s)
                    ),
                    (f.d, f.dd),
                    t,
                )
                continue
            problem = _proof_nd.ProblemND.__new__(_proof_nd.ProblemND)
            problem.family, problem.name = family, name
            compare(
                "row",
                lambda s: mp.log(
                    row(
                        name,
                        g.seen[0],
                        g.below[0],
                        g.above[0],
                        zip(g.least[0], g.most[0]),
                        s,
                    )
                ),
                problem._signed(cells, g, edges),
                t,
            )
            parts = [(p, None) for p in _proof_nd._points(g.above, g.above)]
            parts += list(
                zip(
                    _proof_nd._points(g.least, g.least),
                    _proof_nd._points(g.most, g.most),
                )
            )
            f = cells.term(seen, below, parts)
            if f is not None:
                share = [mp.mpf(float(s)) for s in rng.random(len(parts))]
                compare(
                    "part",
                    lambda s: integrand(name, g, share, s),
                    (f.d, f.dd),
                    t,
                )
    print(f"{name}: {wrong} wrong of {tried}, {unknown} not known")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
