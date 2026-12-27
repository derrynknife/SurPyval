"""The cover on random samples, against a search of its own from many starts.

    python check_cover.py LAW KIND ROWS COVARIATES UNITS FIRST LAST MOST
"""

import sys
import time

import numpy as np
from samples import sample
from scipy.optimize import minimize

from surpyval.utils.covering_laws import LAWS, natural
from surpyval.utils.covering_proof import cover

np.seterr(all="ignore")
law, kind, rows = sys.argv[1:4]
p, n, first, last, most = map(int, sys.argv[4:9])


def search(M, rng, starts):
    """The best of many searches, in (k, log b) of z = x'k + b v."""
    to = natural if law == "probit" else (lambda t: t)

    def fun(q):
        v = M.value(to(np.r_[q[:-1], np.exp(np.clip(q[-1], -30, 30))]))[0]
        return -v if np.isfinite(v) else 1e300

    best, at = -np.inf, None
    for _ in range(starts):
        b = rng.normal() * 1.5 + 2
        q = np.r_[rng.normal(size=p + 1) * 3, b]
        q[0] -= np.exp(b) * rng.random()
        r = minimize(fun, q, method="BFGS")
        if -r.fun > best:
            best, at = -r.fun, to(np.r_[r.x[:-1], np.exp(r.x[-1])])
    return best, at


for seed in range(first, last):
    rng = np.random.default_rng([seed, 11])
    M = LAWS[law](*sample(rng, n, p, kind, law, rows))
    best, at = search(M, rng, 12)
    # (from a poor start, so that the cover has to find the top itself)
    start = at if seed % 2 else np.r_[np.zeros(p + 1), 1.0]
    t0 = time.perf_counter()
    c = cover(M, start, most=most)
    took = time.perf_counter() - t0
    bad = c.proven and best > c.value + 1e-6
    print(
        law,
        kind,
        rows,
        p,
        n,
        seed,
        "proven" if c.proven else "OPEN",
        c.cells,
        f"{took:.2f}s",
        f"over the search {c.value - best:.2g}",
        "HIGHER" if c.higher else "",
        "WRONG" if bad else "",
        flush=True,
    )
