"""Seeds fixed before the first run. python check_gf.py SECONDS WORKERS"""
import collections
import sys
import time
from multiprocessing import Pool

import numpy as np

import direct
from data import holds, ordinary, rows
from decide import generalized_f, generalized_gamma
from rises import f_from_gamma, from_two_tails


def one(seed):
    rng = np.random.default_rng([20261228, seed])
    R = ordinary(rng) if seed % 3 == 0 else rows(rng)
    if not holds(R):
        return None
    g = generalized_gamma(R)
    f = generalized_f(R, g)
    v, p = direct.search(direct.gf, R, 6, rng)
    if v > max(f["B"], f["member"][0]) + 1e-7 or f["exists"] is False and v > f["B"]:
        v = direct.exact(p, R)
    return seed, g, f, v, p, f_from_gamma(R, g["member"]), from_two_tails(R, f["two"])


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
            seed, g, f, v, p, slope, rise = r
            C[("ordinary" if seed % 3 == 0 else "small", {True: "exists", False: "none", None: "level"}[f["exists"]])] += 1
            inner = g["exists"] and g["member"][0] == f["B"]
            C["B is " + ("a GeneralizedGamma" if inner else "flat" if f["B"] == g["flat"] else "two tails or cut")] += 1
            if v > max(f["B"], f["member"][0]) + 1e-7:
                bad.append(("search above", seed, v, f["B"], f["member"]))
            elif f["exists"] is False and v > f["B"] + 1e-9:
                bad.append(("search reaches B", seed, v, f["B"]))
            if f["exists"] and v < f["member"][0] - 1e-5:
                C["search below the profile"] += 1
            if inner:
                C["slope into the GeneralizedF " + ("up" if slope > 1e-4 else "down" if slope < -1e-4 else "0"), f["exists"]] += 1
                if slope > 1e-4 and f["exists"] is False:
                    bad.append(("slope up but none", seed, slope, f))
            if rise and f["two"][0] == f["B"]:
                C["data decide yes"] += 1
                if f["exists"] is False:
                    bad.append(("rise but none", seed, f))
    print("samples", n, dict(C))
    print("disagree", len(bad))
    for b in bad[:6]:
        print(b)
