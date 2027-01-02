"""Of small data sets that have no best Kijima fit (Weibull life of shape 2, 3
to 6 rows an item): how many have an ordinary peak, how far above it the limit
is, and what the fit does. Seeds first."""

import sys
import warnings

import numpy as np

from surpyval import Weibull
from surpyval.recurrent import GeneralizedRenewal
from surpyval.recurrent.renewal._repair_proof import RepairProblem
from surpyval.utils.no_maximum import NoFiniteMaximumError
from surpyval.utils.recurrent_utils import handle_xicn

warnings.simplefilter("ignore")
np.seterr(all="ignore")
grid = np.r_[-np.inf, np.linspace(-6, 14, 401)]
seeds = [int(s) for s in sys.argv[1].split(",")]
for lo, hi in ((1, 3), (3, 6), (8, 13)):
    for kind in ("i", "ii"):
        total, none, peaks, fits, refused = 0, 0, [], [], 0
        for seed in seeds:
            for number, q in enumerate((0.0, 0.5, 1.0)):
                rng = np.random.default_rng([13, seed, lo, number])
                for _ in range(30):
                    x, item, c, b = [], [], [], 2.0
                    for k in range(rng.integers(lo, hi)):
                        v = t = 0.0
                        rows = rng.integers(3, 7)
                        for j in range(rows):
                            g = (v**b - np.log(rng.uniform())) ** (1 / b) - v
                            t, v = t + g, v + q * g
                            x.append(t), item.append(k)
                            c.append(int(j == rows - 1))
                    data = handle_xicn(x, item, c, None)
                    problem = RepairProblem(data, Weibull, kind, 1.0)
                    total += 1
                    answer = problem.has_maximum()
                    if answer.exists is not False or answer.limit is None:
                        continue
                    none += 1
                    p = problem.p.best_at(grid)[0] - problem.h.shift
                    up = np.r_[True, p[1:] > p[:-1]]
                    down = np.r_[p[:-1] > p[1:], False]
                    if np.any(up & down):
                        peaks.append(answer.limit - p[up & down].max())
                    try:
                        model = GeneralizedRenewal.fit(x, item, c, kijima=kind)
                        assert model.maximum == "local maximum"
                        fits.append(answer.limit - model.log_likelihood)
                    except NoFiniteMaximumError:
                        refused += 1
        print(
            f"items {lo}-{hi - 1}, Kijima {kind}: {none} of {total} have no "
            f"best fit; {len(peaks)} of them an ordinary peak, the limit above "
            f"it by {np.round(np.sort(peaks), 3).tolist()}; fits kept "
            f"{len(fits)}, refused {refused}",
            flush=True,
        )
