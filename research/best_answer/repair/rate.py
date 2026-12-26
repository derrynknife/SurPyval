"""How often small data have no maximum under Kijima I and II (Weibull), and
how far the best interior value is below what they near; seeds first."""

import sys
import warnings

import numpy as np

from surpyval.recurrent import GeneralizedRenewal
from surpyval.utils.no_maximum import NoFiniteMaximumError

warnings.simplefilter("ignore")
rng = np.random.default_rng([12, int(sys.argv[1])])
R = int(sys.argv[2])
for lo, hi in ((1, 3), (3, 6), (8, 13)):
    for q in (0.0, 0.5, 1.0):
        out = {}
        for _ in range(R):
            x, item, c, b = [], [], [], 2.0
            for k in range(rng.integers(lo, hi)):
                v = t = 0.0
                rows = rng.integers(3, 7)
                for j in range(rows):
                    g = (v**b - np.log(rng.uniform())) ** (1 / b) - v
                    t, v = t + g, v + q * g
                    x.append(t), item.append(k), c.append(int(j == rows - 1))
            for kind in ("i", "ii"):
                key = "maximum"
                try:
                    GeneralizedRenewal.fit(x, item, c, kijima=kind)
                except NoFiniteMaximumError as e:
                    key = "q runs off" if "q runs" in str(e) else "one age"
                except ValueError:
                    key = "too few"
                out[kind, key] = out.get((kind, key), 0) + 1
        print(f"items {lo}-{hi - 1}, q {q}:", out, flush=True)
