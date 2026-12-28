"""slope_ranges and tails against the slopes at random points of random cells.

python check_slopes.py LAW COVARIATES FIRST LAST
"""

import sys

import numpy as np
from samples import sample

from surpyval.utils.covering_laws import LAWS

np.seterr(all="ignore")
law, p, first, last = sys.argv[1], *map(int, sys.argv[2:5])
points = finite = 0
for seed in range(first, last):
    for kind in ("late", "end", "both"):
        rng = np.random.default_rng([seed, 9])
        M = LAWS[law](*sample(rng, 10, p, kind, law))
        C, m = 400, len(M.n)
        a = rng.normal(size=(C, 1)) * 4 + rng.normal(size=(C, m))
        width = np.exp(rng.normal(size=(C, 1)) * 2 - 2)
        low, high = a - width * rng.random((C, m)), a + width * rng.random(
            (C, m)
        )
        low[rng.random((C, m)) < 0.1] = -np.inf
        high[rng.random((C, m)) < 0.05] = np.inf
        b = np.sort(np.exp(rng.normal(size=(C, 2)) * 2), 1)
        b[rng.random(C) < 0.3, 0] = 0.0
        # (cells that go on for ever in b)
        ever = rng.random(C) < 0.3
        top = np.where(ever, np.inf, b[:, 1])
        r = M.slope_ranges(low, high, b[:, 0], top)
        finite += np.isfinite(r[0]).mean() / 3 / (last - first)
        for _ in range(30):
            t = rng.random((C, m))
            lo = np.where(np.isfinite(low), low, a - 40 * rng.random((C, m)))
            hi = np.where(np.isfinite(high), high, a + 5 * rng.random((C, m)))
            mu = lo + t * (hi - lo)
            far = np.where(ever, np.exp(3 * rng.random(C)), 1.0)
            at = b[:, 0] + rng.random(C) * (b[:, 1] - b[:, 0]) * far
            y, z = M.slopes(mu, at[:, None])
            lost = 1e-9 * (1 + np.abs(mu) + at[:, None])
            for x, k in ((y, 0), (z, 2)):
                ok = np.isfinite(x)
                points += ok.sum()
                bad = ok & ((x < r[k] - lost) | (x > r[k + 1] + lost))
                if bad.any():
                    i, j = np.argwhere(bad)[0]
                    print("OUTSIDE", law, seed, kind, "in b" if k else "in mu")
                    print(M.l[j], M.s[j], M.e[j], M.r[j], mu[i, j], at[i])
                    print(
                        low[i, j],
                        high[i, j],
                        b[i],
                        x[i, j],
                        r[k][i, j],
                        r[k + 1][i, j],
                    )
                    sys.exit(1)
        # one direction, far out on it
        if law != "probit":
            for _ in range(20):
                way = M.G @ rng.normal(size=p + 1)
                side = np.broadcast_to(np.sign(way), (50, len(way)))
                near = -rng.random((50, len(way))) * 6
                b1 = np.sort(np.exp(rng.normal(size=(50, 2))), 1)
                c0, c1 = M.tails(side, near, b1[:, 0], b1[:, 1])
                for _ in range(10):
                    minus = near - rng.exponential(size=near.shape) * 3
                    mg = -minus * side
                    at = b1[:, 0] + rng.random(50) * (b1[:, 1] - b1[:, 0])
                    y = M.slopes(mg[:, M.g], at[:, None])[0]
                    y = M._by_group(y) * side
                    e = np.exp(minus)
                    ok = np.isfinite(c0) & np.isfinite(c1)
                    points += ok.sum()
                    lost = 1e-9 * (1 + np.abs(c0) + np.abs(c1)) + 1e-14 / e
                    bad = ok & ((y / e < c0 - lost) | (y / e > c1 + lost))
                    if bad.any():
                        i, j = np.argwhere(bad)[0]
                        print(
                            "TAIL",
                            law,
                            seed,
                            kind,
                            y[i, j] / e[i, j],
                            c0[i, j],
                            c1[i, j],
                        )
                        sys.exit(1)
print(
    law,
    p,
    "covariates:",
    points,
    "slopes, all within; known",
    round(finite, 2),
)
