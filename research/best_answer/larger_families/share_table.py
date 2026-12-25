"""The share of complete samples whose GeneralizedGamma has a best answer, by
the number of failures and the law that drew them. Seeds fixed before the
run. On the log age the question doesn't change with a location or a scale, so
any Weibull or LogNormal gives the same shares; a Normal depends on its
coefficient of variation."""
import sys
from multiprocessing import Pool

import numpy as np

from complete import decide

SIZES = (5, 10, 20, 30, 50)
REPS = int(sys.argv[1]) if len(sys.argv) > 1 else 1000


def draw(law, n, rng):
    if law == "Weibull":
        return np.log(rng.weibull(1.5, n))
    if law == "LogNormal":
        return rng.normal(size=n)
    cv = {"Normal, CV 0.2": 0.2, "Normal, CV 0.4": 0.4}[law]
    x = np.empty(0)
    while len(x) < n:  # a Normal age below 0 isn't an age: draw again
        x = np.r_[x, (v := 1 + cv * rng.normal(size=n))[v > 0]]
    return np.log(x[:n])


def cell(job):
    law, n = job
    out = {True: 0, False: 0, None: 0}
    for rep in range(REPS):
        rng = np.random.default_rng([20261229, n, rep, len(law)])
        out[decide(draw(law, n, rng))[0]] += 1
    return job, out


if __name__ == "__main__":
    laws = ("Weibull", "LogNormal", "Normal, CV 0.2", "Normal, CV 0.4")
    with Pool(4) as pool:
        R = dict(pool.map(cell, [(l, n) for l in laws for n in SIZES]))
    print("| Failures | " + " | ".join(laws) + " |")
    print("|---" * (len(laws) + 1) + "|")
    for n in SIZES:
        row = []
        for l in laws:
            o = R[l, n]
            s = f"{100 * o[True] / REPS:.0f}%"
            row.append(s + (f" ({o[None]} unsettled)" if o[None] else ""))
        print(f"| {n} | " + " | ".join(row) + " |")
