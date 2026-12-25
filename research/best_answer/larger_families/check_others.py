"""Seeds fixed before the run. For each family: B, the best member, the
family's own tests, and a search far out that knows nothing of the limits.
python check_others.py FAMILY SECONDS"""
import collections
import sys
import time
from multiprocessing import Pool

import numpy as np

import others as o
from data import ordinary, rows

FAM = sys.argv[1]


def far(R, rng):
    """Starts all over a wide box, and on the way to each limit."""
    v = o._ages(R)
    m = np.log(np.median(v))
    out = []
    for _ in range(10):
        if FAM == "gamma":
            a = rng.uniform(-8, 12)
            out.append((a, a - m + rng.normal()))
        elif FAM == "beta":
            out.append(tuple(rng.uniform(-8, 12, 2)))
        elif FAM == "inverse_gaussian":
            out.append((m + rng.uniform(-3, 40), m + rng.uniform(-8, 10)))
        else:
            lm = rng.uniform(-12, 40)
            out.append((m + rng.normal(), rng.uniform(-6, 5), lm))
    if FAM == "expo_weibull":
        # on the way to each limit: the Frechet law and the power law cut off
        fr = o._climb(o.frechet, [(m, 0.0), (m, 1.5)], R)[1]
        for lm in (10.0, 40.0, 150.0):
            b = np.exp(fr[1]) / lm
            out.append((fr[0] - np.log(lm) / b, np.log(b), lm))
        y = (np.where(R[0] > 0, np.log(np.where(R[0] > 0, R[0], 1)), -np.inf), np.log(R[1]), R[2])
        _, c, r = o.cut_above(y)
        for lb in (6.0, 12.0):
            out.append((c + np.exp(-lb / 2), lb, np.log(r) - lb))
    return out


def one(seed):
    rng = np.random.default_rng([20270101, len(FAM), seed])
    y = ordinary(rng) if seed % 3 == 0 else rows(rng)
    s, e, n = y
    if FAM == "beta":
        tr = lambda t: 1 / (1 + np.exp(-t))
    else:
        tr = np.exp
    R = (np.where(np.isneginf(s), 0.0, tr(s)), np.where(np.isposinf(e), np.inf, tr(e)), n)
    if not o.test1(R):
        return None
    B, parts = o.limits_of(FAM, R)
    M, at = o.member(FAM, R)
    f = {"gamma": o.gamma, "beta": o.beta, "inverse_gaussian": o.inverse_gaussian, "expo_weibull": o.expo_weibull}[FAM]
    D, dat = o._climb(f, far(R, rng), R, iters=400)
    # a member above B near a limit may be rounding: 50 digits decide
    if M > B - 1e-6:
        M = o.exact(FAM, at, R)
    if D > B - 1e-6:
        D = o.exact(FAM, dat, R)
    t2 = o.test2(R, logit=FAM == "beta")
    rise = o.ig_rise(R) if FAM == "inverse_gaussian" else None
    return seed, R, B, parts, M, at, D, dat, t2, rise


if __name__ == "__main__":
    T, t0 = float(sys.argv[2]), time.time()
    C, bad, far_off = collections.Counter(), [], []
    with Pool(int(sys.argv[3]) if len(sys.argv) > 3 else 4) as pool:
        for r in pool.imap_unordered(one, range(100000), chunksize=2):
            if time.time() - t0 > T:
                pool.terminate()
                break
            if r is None:
                continue
            seed, R, B, parts, M, at, D, dat, t2, rise = r
            top = max(M, D)
            exists = None if abs(top - B) <= 1e-9 else bool(top > B)
            kind = "pass/fail" if t2 is not None else ("exact and running" if np.all((R[0] == R[1]) | np.isinf(R[1])) else "other")
            C[kind, {True: "exists", False: "none", None: "level"}[exists]] += 1
            if exists is False:
                gap = B - D
                C["none: the far search came within " + ("1e-6" if gap < 1e-6 else "1e-3" if gap < 1e-3 else "0.1" if gap < 0.1 else "more than 0.1") + " of B"] += 1
                if gap >= 0.1:
                    far_off.append((seed, B, parts, M, D, dat))
            if D > M + 1e-6:
                C["the far search beat the member search"] += 1
            if FAM in ("gamma", "beta"):
                says = t2 if t2 is not None else True
                if exists is not None and says != exists:
                    bad.append(("tests 1 and 2 say", says, seed, B, M, D, at, dat))
            if FAM == "inverse_gaussian" and rise is not None:
                C["(b) " + ("rises" if rise > 1e-9 else "doesn't rise"), kind, exists] += 1
                if rise > 1e-9 and exists is False:
                    bad.append(("(b) rises, none found", seed, rise, B, M, D))
                if kind == "exact and running" and rise <= -1e-9 and exists:
                    bad.append(("(b) doesn't rise, found one", seed, rise, B, M, D, dat))
            if FAM == "expo_weibull":
                C["B from " + max(parts, key=parts.get)] += 1
    print(FAM, dict(C))
    print("disagree", len(bad))
    for b in bad[:6]:
        print(b)
    for f in far_off[:3]:
        print("far from B:", f)
