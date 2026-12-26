"""Theorem 26 (a) by numbers: a path that is 0 at the last time and explains
every row; the log-likelihood along b -> infinity with a small lift."""

import mpmath as mp
import numpy as np
from trial_26 import row

rng = np.random.default_rng(2620)
bad = 0
for k in range(60):
    fam = "WL"[k % 2]
    T = int(rng.integers(2, 6))
    times = np.sort(rng.choice(np.arange(1, 12), T, replace=False))
    t = np.repeat(times, rng.integers(1, 4, T))
    m = rng.uniform(0.5, 5)
    al = m * (times[-1] - t)
    c = rng.choice([0, 1, -1], len(t))
    c[0] = 0
    c[al == 0] = -1
    y = np.where(c == 0, al, al * np.exp(-c * rng.choice([0, 0.3], len(t))))
    y[al == 0] = rng.uniform(0.1, 3, (al == 0).sum())
    n = rng.choice([0.3, 1.0, 2.5], len(t))
    f = []
    with mp.workdps(60):
        for j in range(2, 9):
            b = mp.mpf(10) ** j
            eps = min(al[al > 0].min() / b / 2, y[al == 0].min() / 10)
            tot = mp.mpf(0)
            for yi, ai, ci, ni in zip(y, al, c, n):
                w = b * mp.log(mp.mpf(float(yi)) / (mp.mpf(float(ai)) + eps))
                w = max(min(w, 60), -60) if ci else w  # its chance is 1 there
                tot += float(ni) * (
                    row(fam, w, int(ci)) + (mp.log(b) if ci == 0 else 0)
                )
            f.append(tot)
    grow = [float(q - p) for p, q in zip(f, f[1:])]
    want = n[c == 0].sum() * np.log(10)
    bad += abs(grow[-1] - want) > 0.01 * want
print("60 sets, growth per factor 10 of b not n log 10:", bad)
