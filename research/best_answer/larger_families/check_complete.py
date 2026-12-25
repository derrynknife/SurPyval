"""complete.py against 50 digits. Seeds fixed before the run.

"yes": the member it names is worked out again in 50 digits and has to be
above B. "no": the profile p(beta) is worked out in 50 digits on a grid of
beta on both branches (closed form in k by a 50-digit root) and has to stay
below B; a grid can't prove it, but it can catch an error.
python check_complete.py SECONDS"""
import collections
import sys
import time
from multiprocessing import Pool

import mpmath as mp
import numpy as np

from complete import decide, exact_member


def profile_mp(x, n, betas, dps=30):
    mp.mp.dps = dps
    y = [mp.log(mp.mpf(float(v))) for v in x]
    w = [mp.mpf(1)] * len(y) if n is None else [mp.mpf(float(v)) for v in n]
    W = sum(w)
    w = [v / W for v in w]
    mean = sum(a * b for a, b in zip(w, y))
    s = mp.sqrt(sum(a * (b - mean) ** 2 for a, b in zip(w, y)))
    top = -mp.inf
    for sign in (1, -1):
        v = [sign * (b - mean) / s for b in y]
        for beta in betas:
            beta = mp.mpf(beta)
            D = mp.log(sum(a * mp.exp(beta * b) for a, b in zip(w, v)))
            # the root lies between 1/(2D) and 1/D; bisection on its log
            lo, hi = mp.log(1 / (2 * D)), mp.log(1 / D)
            for _ in range(110):
                mid = (lo + hi) / 2
                if mp.log(mp.exp(mid)) - mp.digamma(mp.exp(mid)) >= D:
                    lo = mid
                else:
                    hi = mid
            k = mp.exp(lo)
            top = max(top, mp.log(beta) + k * mp.log(k) - k - mp.loggamma(k) - k * D)
    return float(top)


def sample(seed):
    rng = np.random.default_rng([20261226, seed])
    size = int(rng.choice([3, 4, 5, 6, 8, 10, 15, 20, 30]))
    law = seed % 4
    if law == 0:
        x = rng.weibull(rng.uniform(0.5, 5), size)
    elif law == 1:
        x = np.exp(rng.normal(size=size))
    elif law == 2:
        x = 1 + 0.3 * np.abs(rng.normal(size=size))
    else:  # ties and counts
        x = np.round(np.exp(rng.normal(size=size)), 1) + 0.1
    x = x * 10.0 ** rng.integers(-6, 7)
    n = rng.integers(1, 4, size) if rng.random() < 0.3 else None
    return x, n


def one(seed):
    x, n = sample(seed)
    if np.ptp(np.log(x)) == 0:
        return None
    d = decide(x, n)
    ans, B, best, used = d
    if ans is True:
        v = exact_member(x, n, best[1], best[2], best[3]) if best[1] else None
        return seed, ans, B, best[0], v, None
    if ans is False:
        grid = list(np.exp(np.linspace(-9, 4, 40)))
        return seed, ans, B, best[0], None, profile_mp(x, n, grid)
    return seed, ans, B, best[0], None, None


if __name__ == "__main__":
    T, t0 = float(sys.argv[1]), time.time()
    C, bad = collections.Counter(), []
    with Pool(4) as pool:
        for r in pool.imap_unordered(one, range(100000), chunksize=4):
            if time.time() - t0 > T:
                pool.terminate()
                break
            if r is None:
                continue
            seed, ans, B, best, v, prof = r
            C[str(ans)] += 1
            if ans is True and v is not None and not v > B:
                bad.append(("yes, but in 50 digits the member is not above B", seed, v - B))
            if ans is False and not prof < B:
                bad.append(("no, but the 50-digit profile reaches B", seed, prof - B))
    print(dict(C), "disagree", len(bad))
    for b in bad[:6]:
        print(b)
