"""Of the samples that the rules on structure leave "undetermined": how many
the simpler samples settle, and whether what they say is so. Where a maximum
is said to exist, the masses proven to be within 1e-9 of the highest must not
need a window with next to no mass; where none is, the EM must drift."""

import collections
import time

import numpy as np

from surpyval.univariate.nonparametric._npmle_proof import prove, settle
from surpyval.univariate.nonparametric._turnbull_npmle import npmle_existence

rng = np.random.default_rng(5)
found, least, start = collections.Counter(), 1.0, time.time()
while time.time() - start < 40:
    K, m = int(rng.integers(3, 9)), int(rng.integers(3, 9))
    wl, lo, hi, wh = np.sort(rng.integers(0, K, (m, 4)), axis=1).T
    n = rng.integers(1, 4, m).astype(float)
    if npmle_existence(lo, hi, wl, wh, n, K)[0] != "undetermined":
        continue
    said = settle(lo, hi, wl, wh, n, K)
    answer = prove(lo, hi, wl, wh, n, rng.dirichlet(np.ones(K)))
    if answer.gap is None or answer.gap > 1e-9:
        found[said, "no masses proven"] += 1
        continue
    seen = min(answer.p[a : b + 1].sum() for a, b in zip(wl, wh))
    found[said, "a window next to empty" if seen < 1e-4 else "fine"] += 1
print(*sorted(found.items()), sep="\n")
