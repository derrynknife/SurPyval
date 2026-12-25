"""Seeds fixed before the first run. python check_gg.py SECONDS WORKERS"""
import collections
import sys
import time
from multiprocessing import Pool

import numpy as np

import direct
from data import holds, ordinary, rows
from decide import generalized_gamma
from rises import from_cut_above, from_cut_below


def one(seed):
    rng = np.random.default_rng([20261227, seed])
    R = ordinary(rng) if seed % 3 == 0 else rows(rng)
    if not holds(R):
        return None
    g = generalized_gamma(R)
    v, p = direct.search(direct.gg, R, 6, rng)
    if v > max(g["B"], g["member"][0]) + 1e-7 or g["exists"] is False and v > g["B"]:
        v = direct.exact(p, R)
    up = from_cut_above(R, g["up"]) if g["up"][0] > -1e300 else None
    dn = from_cut_below(R, g["down"]) if g["down"][0] > -1e300 else None
    return seed, g, v, p, up, dn, [a.tolist() for a in R]


if __name__ == "__main__":
    T, t0 = float(sys.argv[1]), time.time()
    C, bad, n = collections.Counter(), [], 0
    with Pool(int(sys.argv[2])) as pool:
        for r in pool.imap(one, range(100000), chunksize=1):
            if time.time() - t0 > T:
                pool.terminate()
                break
            if r is None:
                continue
            n += 1
            seed, g, v, p, up, dn, R = r
            sup = max(g["B"], g["member"][0])
            C[("ordinary" if seed % 3 == 0 else "small", {True: "exists", False: "none", None: "level"}[g["exists"]])] += 1
            C["B is " + ("cut above" if g["up"][0] == g["B"] else "cut below" if g["down"][0] == g["B"] else "flat")] += 1
            if v > sup + 1e-7:
                bad.append(("search above", seed, v, sup))
            if g["exists"] and v < g["member"][0] - 1e-5:
                C["search below the profile"] += 1
            if g["exists"] is False and v > g["B"]:
                bad.append(("search reaches B", seed, v, g["B"]))
            for w, rise in (("up", up), ("down", dn)):
                if rise and g[w][0] == g["B"]:
                    C["data decide yes"] += 1
                    if g["exists"] is False:
                        bad.append(("rise but none", seed, g))
    print("samples", n, dict(C))
    print("disagree", len(bad))
    for b in bad[:6]:
        print(b)
