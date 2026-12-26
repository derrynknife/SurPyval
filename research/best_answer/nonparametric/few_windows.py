"""The ceiling for a few windows closed on both sides, with censoring
(``_window_ceiling``, Theorems 29 to 31), on small random samples: no masses
found by the EM from many starts may be above it, and it may not say that there
is a best answer where Theorems 10, 11 and 27 say that there is none.

    python few_windows.py SEED SECONDS
"""

import sys
import time
from collections import Counter

import numpy as np

from surpyval.univariate.nonparametric import _npmle_proof as P
from surpyval.univariate.nonparametric._window_ceiling import (
    Windows,
    window_ceiling,
)

rng = np.random.default_rng(int(sys.argv[1]))
start, seen, boxes = time.time(), Counter(), []
while time.time() - start < float(sys.argv[2]):
    K, m = int(rng.integers(3, 7)), int(rng.integers(3, 9))
    wl, lo, hi, wh = np.sort(rng.integers(0, K, (m, 4)), axis=1).T
    n = rng.integers(1, 10, m).astype(float)
    rows, _ = P.simplify(P.Rows(lo, hi, wl, wh, n, K))
    if not len(rows.n):
        continue
    b = P.blocks(rows)
    if len(b.start) > 1 or b.left[0] or b.right[0] or b.exact[0]:
        continue
    known = P.npmle_existence(*rows)[0]
    found = window_ceiling(rows, np.full(rows.K, 1 / rows.K), 400)
    problem = Windows(rows)
    said = "no ceiling" if found.top is None else "ceiling"
    seen[f"{known}: {said}, {'exists' if found.exists else 'not known'}"] += 1
    assert not (known == "does not exist" and found.exists), rows
    if found.top is None:
        continue
    boxes.append(found.boxes)
    for _ in range(6):
        p = problem.climb(rng.dirichlet(np.full(rows.K, 0.5)), 600)
        assert problem.value(p) <= found.top + 1e-12, rows
for what, times in sorted(seen.items()):
    print(times, what)
print("boxes, median and most:", np.median(boxes), max(boxes))
