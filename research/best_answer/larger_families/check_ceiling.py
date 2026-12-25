"""Seeds fixed before the run. On samples with a best GeneralizedGamma
(found by decide.py), can the ceiling show that no shape with |Q| >= 0.01 is
above the best found + 1e-6? python check_ceiling.py SECONDS"""
import collections
import sys
import time
from multiprocessing import Pool

import numpy as np

from data import holds, ordinary, rows
from decide import generalized_gamma
from shape_ceiling import ceiling


def one(seed):
    rng = np.random.default_rng([20261231, seed])
    R = ordinary(rng) if seed % 2 else rows(rng)
    if not holds(R):
        return None
    g = generalized_gamma(R)
    if not g["exists"]:
        return seed, "no best answer", None, None
    t = time.time()
    c = ceiling(R, g["member"][0] + 1e-6)
    return seed, "best answer", c, time.time() - t, g["member"]


if __name__ == "__main__":
    T, t0 = float(sys.argv[1]), time.time()
    C, notes = collections.Counter(), []
    with Pool(int(sys.argv[2]) if len(sys.argv) > 2 else 4) as pool:
        for r in pool.imap_unordered(one, range(100000)):
            if time.time() - t0 > T:
                pool.terminate()
                break
            if r is None or r[2] is None:
                continue
            seed, _, c, dt, m = r
            v = (c[1][0], c[-1][0])
            C[str(v)] += 1
            C["shapes used"] += c[1][1] + c[-1][1]
            C["seconds"] += dt
            if False in v:
                notes.append(("a member above the best found", seed, c, m))
    print(dict(C))
    for x in notes[:5]:
        print(x)
