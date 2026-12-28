"""The method beside the present fit: values, times, peaks.

``python compare.py KIND COUNT [SIZE]``, KIND one of three, scales, windows,
groups."""

import sys
import time
import warnings

import numpy as np
from samples import data, groups, in_windows, like_three, scales

import surpyval as sp
from surpyval.univariate.parametric.fitters._one_curve import (
    curve_of,
    every_peak,
)
from surpyval.univariate.parametric.fitters._solved_peaks import solve

warnings.simplefilter("ignore")
kind, count = sys.argv[1], int(sys.argv[2])
size = int(sys.argv[3]) if len(sys.argv) > 3 else 40  # rows, or groups
rng = np.random.default_rng(2812)
LAWS = [sp.Weibull, sp.Gumbel, sp.GumbelLEV]


def clock(f):
    start = time.perf_counter()
    try:
        out = f()
    except Exception as error:
        out = error
    return out, 1e3 * (time.perf_counter() - start)


solve(sp.Weibull, data(like_three(np.random.default_rng(0))))
took, theirs, looks, rounds, many = [], [], [], [], []
off, bad, says = [], [], {}
for i in range(count):
    law = sp.Weibull
    if kind == "three":
        rows = like_three(rng)
    elif kind == "scales":
        K = int(rng.integers(2, 7))
        rows = scales(
            K, rng.uniform(8, 40), 1000 * K, int(rng.integers(6, 60))
        )
    elif kind == "groups":
        rows = groups(rng, size)
        law = sp.Weibull
    else:
        rows = in_windows(rng, size)
        law = LAWS[i % 3]
    some = data(rows)
    got, mine = clock(lambda: solve(law, some))
    fit, other = clock(lambda: law.fit(some))
    if "-v" in sys.argv:
        print(
            i, law.name, round(mine), round(other), str(got)[:150], flush=True
        )
    label = getattr(fit, "maximum", type(fit).__name__)
    if isinstance(got, Exception) or got is None:
        why = repr(got)[:60]
    else:
        why = got.why or ("" if got.exists else "none above the limit")
    key = (label, why or "solved")
    says[key] = says.get(key, 0) + 1
    if why:
        continue
    took.append(mine)
    theirs.append(other)
    looks.append(got.looks)
    rounds.append(got.rounds)
    many.append(len(every_peak(curve_of(law, some))))
    if not got.best:
        bad.append((i, "no peak", label))
        continue
    if not isinstance(fit, Exception):
        d = got.best[0].log_likelihood + fit.neg_ll()
        off.append(d)
        if d < -1e-6 - 1e-12 * abs(fit.neg_ll()) or d > 1e-5:
            bad.append((i, f"{d:.2e}", label, got.best[0].one))


def q(v):
    return " ".join(f"{x:.0f}" for x in np.percentile(v, [50, 90, 100]))


print(kind, size, "fit's label and mine:", says)
if took:
    print(
        "  peaks",
        dict(zip(*(v.tolist() for v in np.unique(many, return_counts=True)))),
    )
    print("  ms, half / nine in ten / most:", q(took), "| the fit", q(theirs))
    print("  faster in", int(np.sum(np.array(took) < theirs)), "of", len(took))
    print("  looks", q(looks), "| rounds", q(rounds))
if off:
    print(f"  mine less the fit's: {min(off):.1e} to {max(off):.1e}")
print("  bad", bad[:8])
