"""Proofs of ``_proof_nd`` against a separate search: small samples of three
to five series, every kind of row, counts, ties and windows. The likelihood of
the search is ``likelihoods_nd``'s, in high precision, on a grid of the
parameter refined around its best points. Counts proofs with something higher,
bounds far out that are passed, samples refused that have a highest point, and
"no maximum exists" or "one exists" that the grid contradicts.

    python check_proof_nd.py FAMILY SEED COUNT
"""

import sys

import mpmath as mp
import numpy as np
from likelihoods_nd import row

from surpyval.multivariate.parametric.copula import _proof_nd, archimedean_nd

np.seterr(all="ignore")


class Uniform:
    def ff(self, x):
        return np.asarray(x, dtype=float)

    def df(self, x):
        return np.ones_like(np.asarray(x, dtype=float))


def sample(rng, D):
    N = int(rng.integers(1, 6))
    spread = rng.choice([0.1, 0.5, 1.5])
    z = rng.logistic(size=(N, 1)) + spread * rng.normal(size=(N, D))
    u = np.clip(1 / (1 + np.exp(z)), 0.002, 0.998)
    if rng.random() < 0.15:
        u[:] = u[:, :1]
    p = [
        [1, 0, 0, 0],
        [0.5, 0.1, 0.4, 0],
        [0.4, 0.2, 0.2, 0.2],
        [0, 0.1, 0.8, 0.1],
    ]
    c = rng.choice([0, -1, 1, 2], size=(N, D), p=p[rng.integers(4)])
    lo, hi = u * 0.9, u + 0.1 * (1 - u)
    left = np.full((N, D), -np.inf)
    if rng.random() < 0.25:
        left = np.where(rng.random((N, D)) < 0.5, 0.5 * lo, -np.inf)
    n = rng.integers(1, 4, size=N)
    return u, c, lo, hi, left, n


def main(name, seed, count):
    rng = np.random.default_rng(seed)
    low = float(name in ("Gumbel", "Joe"))
    tally = dict.fromkeys(
        ("proven", "not", "refused", "exists", "unknown", "WRONG"), 0
    )
    for case in range(count):
        D = int(rng.integers(3, 6))
        family = archimedean_nd.for_axes(name, D)
        u, c, lo, hi, left, n = sample(rng, D)
        dims = [
            family._prepare_dim(
                Uniform(),
                u[:, d],
                c[:, d],
                lo[:, d],
                hi[:, d],
                left[:, d],
                np.full(len(n), np.inf),
            )
            for d in range(D)
        ]

        def value(t):
            total = mp.mpf(0)
            with mp.workdps(60 + int(8 * t)):
                for i in range(len(n)):
                    r = row(
                        name,
                        u[i][c[i] == 0],
                        u[i][c[i] == -1],
                        u[i][c[i] == 1],
                        zip(lo[i][c[i] == 2], hi[i][c[i] == 2]),
                        t,
                    )
                    total += int(n[i]) * mp.log(r)
                    a = left[i][left[i] > 0]
                    if a.size:
                        total -= int(n[i]) * mp.log(
                            row(name, [], [], a, [], t)
                        )
            return float(total)

        grid = low + np.r_[1e-9, np.geomspace(0.02, 40, 22)]
        at = [value(t) for t in grid]
        i = int(np.argmax(at))
        a, b = grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)]
        for _ in range(3):
            fine = np.linspace(a, b, 7)
            there = [value(t) for t in fine]
            j = int(np.argmax(there))
            a, b = fine[max(j - 1, 0)], fine[min(j + 1, 6)]
        best, theta = max(there[j], at[i]), float(fine[j])
        problem = _proof_nd.ProblemND(family, dims, n)
        wrong = []
        for t, f in zip(grid[1:], at[1:]):
            # (the problem leaves out rows of one series, which are level)
            far = problem.beyond(t, 1) + value(theta) - problem.value(theta)[0]
            if any(far < g - 1e-9 for s, g in zip(grid, at) if s >= t):
                wrong.append(f"beyond {t} {far}")
        way = _proof_nd.runs_off(problem.groups)
        exists = _proof_nd.exists(family, dims, n, theta)
        if way is not None:
            tally["refused"] += 1
            if at[i] > at[-1] + 1e-9 or exists is not False:
                wrong.append(f"refused {way}")
        else:
            tally["unknown" if exists is None else "exists"] += 1
            # (past the grid nothing is much higher than its best)
            t, now = 40.0, at[-1]
            top = max(best, now)
            while exists and now >= top - 1e-9 and t < 700 and problem.groups:
                t, last = 1.6 * t, now
                now = value(t)
                top = max(top, now)
                if now <= last + 1e-12:
                    break
            if t >= 700:
                wrong.append(f"exists, but highest at {t}")
        proof = _proof_nd.prove(family, dims, n, theta, times=2.0)
        if proof.short_by is None:
            tally["not"] += 1
        else:
            tally["proven"] += 1
            if best > value(proof.theta) + proof.short_by:
                wrong.append(f"proof {proof} best {best} at {theta}")
            if way is not None:
                wrong.append("proven and refused")
        if wrong:
            tally["WRONG"] += 1
            print("WRONG", name, seed, case, wrong[:3])
    print(name, tally)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
