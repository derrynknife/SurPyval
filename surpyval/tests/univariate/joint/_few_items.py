"""A few items with a noisy line each, as ``WeibullJointPH.fit`` and
``WeibullJointAFT.fit`` take them: so few that a search can run off."""

import numpy as np


def few_items(k):
    """8 to 13 items, failed, running or found failed at a random age, their
    marker read every 0.6 (seed ``k``, from 0 to 399, of a list fixed before
    any was looked at)."""
    r = np.random.default_rng([4242, k])
    n, p = int(r.integers(8, 14)), int(r.integers(1, 3))
    while True:
        Z = r.integers(0, 2, (n, p)).astype(float)
        if np.linalg.matrix_rank(np.c_[np.ones(n), Z]) == p + 1:
            break
    level, rate = r.normal(1, 0.4, n), r.normal(0.5, 0.15, n)
    x = np.round(r.uniform(2.0, 6.0, n), 2)
    c = r.choice([0, 1, -1], n, p=[0.4, 0.5, 0.1])
    if not (c != 1).any():
        c[0] = 0
    markers = [
        {
            float(a): float(level[i] + rate[i] * a + r.normal(0, 0.1))
            for a in np.arange(0, x[i], 0.6)
        }
        for i in range(n)
    ]
    return {"x": x, "c": c, "Z": Z, "markers": markers}
