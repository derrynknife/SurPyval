"""What it costs to count the peaks (theorem 7), in boxes, on the examples
with two parameters. ``python count_peaks.py`` (from the repository's root;
the seeds were fixed first)."""

import sys
import time

import numpy as np

sys.path[:0] = ["research/best_answer/general"]
import cases  # noqa: E402
import check_cases as cc  # noqa: E402

from surpyval.utils import enclosures as en  # noqa: E402
from surpyval.utils._peak_count import count_levels  # noqa: E402


def tell(name, terms, lo, hi):
    start = time.time()
    found = count_levels(terms, lo, hi, boxes=40_000)
    print(
        name,
        "complete" if found.complete else "NO COUNT",
        "peaks",
        found.peaks,
        "of",
        len(found.points),
        "balance",
        found.balance,
        "boxes",
        found.boxes,
        "%.2f s" % (time.time() - start),
        flush=True,
    )


x = np.random.default_rng(6).weibull(1.7, 60) * 3.0


def weibull(p):
    z = p[1] * np.log(x) - p[0]
    return en.log(p[1]) + z - en.exp(z)


tell("weibull, 60 rows", weibull, [-3.0, 0.2], [6.0, 5.0])

y = np.array([-4.0, -3.8, 0.1, 5.0, 5.3])


def cauchy(p):
    z = (y - p[0]) * en.exp(-p[1])
    return -p[1] - en.log1p(z.square())


tell("cauchy, 5 rows", cauchy, [-10.0, -4.0], [10.0, 4.0])

kept, joined = {}, cases._joined


def keep(at, low, high, top, pieces, out, level):
    kept["pieces"] = pieces
    return joined(at, low, high, top, pieces, out, level)


cases._joined = keep
for seed in range(6):
    prove, *_ = cc.kijima(np.random.default_rng([2, seed]))
    result = prove()
    if result["status"] != "proven":
        print("kijima", seed, result["status"])
        continue
    for terms, lo, hi, _ in kept["pieces"][:2]:
        lo = np.array(lo, dtype=float)
        near = terms.__name__ == "near"
        # (the edge q = 0 is not told)
        lo[0] = max(lo[0], 1e-3) if near else 0.0
        name = "kijima %d, %s (proof: %d boxes)" % (
            seed,
            "q < 1" if near else "q > 1",
            result["boxes"],
        )
        tell(name, terms, lo, hi)
