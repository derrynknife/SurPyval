"""The allowance for rounding of ``_proof_nd`` against 60 digits and more:
random rows of three to six series of every kind, near the corners too, and
the largest share of its allowance that a row's error uses.

    python check_rounding_nd.py FAMILY SEED COUNT
"""

import sys

import mpmath as mp
import numpy as np
from likelihoods_nd import row

from surpyval.multivariate.parametric.copula import _proof_nd, archimedean_nd

np.seterr(all="ignore")


def main(name, seed, count):
    rng = np.random.default_rng(seed)
    worst = []
    for _ in range(count):
        D = int(rng.integers(3, 7))
        family = archimedean_nd.for_axes(name, D)
        codes = rng.choice([0, 0, -1, 1, 2], size=D)
        z = rng.logistic(size=D) * rng.choice([0.3, 1, 3, 8])
        if rng.random() < 0.3:
            z = z[0] + 0.1 * rng.normal(size=D)
        u = np.clip(1 / (1 + np.exp(z)), 1e-10, 1 - 1e-10)
        wide = rng.choice([1e-6, 1e-3, 0.1, 0.5])
        lo, hi = u * (1 - wide * 0.5), u + (1 - u) * wide * 0.5
        low = float(name in ("Gumbel", "Joe"))
        theta = low + float(np.exp(rng.uniform(-7, 4)))
        g = _proof_nd.Group(
            u[codes == 0][None],
            u[codes == -1][None],
            u[codes == 1][None],
            lo[codes == 2][None],
            hi[codes == 2][None],
            np.ones(1),
        )
        got = float(_proof_nd.log_mass(family, g, theta)[0])
        with mp.workdps(2500 if theta > 8 else 500):
            exact = row(
                name,
                g.seen[0],
                g.below[0],
                g.above[0],
                zip(g.least[0], g.most[0]),
                theta,
            )
            exact = float(mp.log(exact)) if exact > 0 else np.nan
        if not (np.isfinite(exact) and np.isfinite(got)):
            worst.append((np.inf if np.isfinite(got) else 0, codes, u, theta))
            continue
        allowed = float(_proof_nd._rounding(g)[0]) * (1 + abs(got))
        if g.differences:
            allowed += float(
                _proof_nd._lost(family, g, theta, np.array([got]))[0]
            )
        allowed *= 1 + theta / 30
        worst.append((abs(got - exact) / allowed, codes, u, theta))
    worst.sort(key=lambda w: -w[0])
    print(name, "largest shares:")
    for share, codes, u, theta in worst[:4]:
        print(f"  {share:.3g}  codes {codes}  u {u}  theta {theta:.6g}")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
