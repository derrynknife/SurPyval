"""How many peaks the log-likelihood has on data that the package comes with.
``python research/best_answer/general/count_known.py CASE`` with CASE offset,
kijima or frailty, from the repository's root."""

import sys
import time

import numpy as np

sys.path[:0] = ["research/best_answer/general"]
import cases  # noqa: E402

from surpyval import datasets  # noqa: E402
from surpyval.utils import enclosures as en  # noqa: E402
from surpyval.utils._peak_count import count_levels  # noqa: E402

kept, joined = {}, cases._joined


def keep(at, low, high, top, pieces, out, level):
    kept.update(pieces=pieces, level=level)
    return joined(at, low, high, top, pieces, out, level)


cases._joined = keep


def tell(name, terms, lo, hi, boxes=60_000):
    start = time.time()
    found = count_levels(terms, lo, hi, boxes=boxes)
    print(
        name,
        terms.__name__,
        np.round(lo, 3),
        np.round(hi, 3),
        "complete" if found.complete else "NO COUNT",
        "boxes",
        found.boxes,
        "%.1f s" % (time.time() - start),
    )
    for point in found.points:
        at = 0.5 * (point.lo + point.hi)
        value = cases._value(terms, at).mid[0]
        print("   up", point.up, "at", np.round(at, 4), "L", round(value, 4))
    sys.stdout.flush()


if sys.argv[1] == "offset":
    x = datasets.load_bearing_failures().iloc[:, 0].to_numpy()

    def terms(p):
        # (log alpha, log beta, the log of the offset below the first age)
        return cases._weibull(en.log((x - x.min()) + en.exp(p[2])), p[0], p[1])

    print(cases.weibull_offset(x, (70.0, 1.6, 10.0)))
    tell("bearings", terms, [3.0, -1.0, -4.0], [5.5, 1.5, 4.0])
elif sys.argv[1] == "kijima":
    g1 = datasets.load_g1_kaminskiy_krivtsov()["x"].to_numpy(dtype=float)
    mz = datasets.load_mettas_and_zhao()
    for name, x, i, c in (
        ("G1", g1, np.zeros(g1.size, int), np.zeros(g1.size, int)),
        ("Mettas and Zhao", *(mz[k].to_numpy() for k in "xic")),
    ):
        got = cases.kijima_one(x, i, c)
        print(name, {k: got.get(k) for k in ("status", "why", "params")})
        for terms, lo, hi, _ in kept["pieces"][:2]:
            lo = np.array(lo, dtype=float)
            if terms.__name__ == "near":
                lo[0] = 1e-3
            tell(name, terms, lo, hi)
else:
    df = datasets.load_kidney()
    got = cases.weibull_gamma_frailty(
        df["time"].to_numpy(float),
        1 - df["status"].to_numpy(),
        df["id"].to_numpy(),
    )
    print({k: got.get(k) for k in ("status", "why", "params", "boxes")})
    for terms, lo, hi, _ in kept["pieces"][:1]:
        lo = np.array(lo, dtype=float)
        lo[2] = 1e-3
        tell("kidney", terms, lo, hi, boxes=500_000)
