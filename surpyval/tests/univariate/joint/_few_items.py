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


def late_items(k):
    """10 to 18 items that fail soon after the level of 1 that their marker
    passed 2.5 before, or are running at 5.5, read at six even ages (seed
    ``k``, from 0 to 299, of a list fixed before any was looked at): a hazard
    that rises steeply after an age past half of most lives."""
    r = np.random.default_rng([2512, k])
    n = int(r.integers(10, 19))
    level, rate = r.normal(0.0, 0.3, n), np.maximum(r.normal(0.6, 0.2, n), 0.1)
    x = 2.5 + np.maximum((1.0 - level) / rate + r.normal(0, 0.15, n), 0.05)
    c = (x > 5.5).astype(int)
    x = np.round(np.minimum(x, 5.5), 3)
    markers = [
        {
            round(float(a), 3): float(
                level[i] + rate[i] * a + r.normal(0, 0.1)
            )
            for a in np.linspace(0, x[i], 6, endpoint=False)
        }
        for i in range(n)
    ]
    return {"x": x, "c": c, "markers": markers}


def one_law_items(k, e):
    """Ten items of two kinds, eight failed within about the share ``e`` of
    one Weibull law's age of its kind, 3 or 5, and two running before that
    (seed ``k``)."""
    r = np.random.default_rng([31, k])
    z = np.repeat([0.0, 1.0], 5)
    x = np.where(z == 1, 5.0, 3.0) * (1 + e * r.normal(size=10))
    c = np.zeros(10, dtype=int)
    c[[4, 9]] = 1
    x[[4, 9]] *= 0.7
    markers = []
    for v in x:
        level, slope = r.normal(0, 0.3), r.normal(0.5, 0.2)
        markers.append(
            {
                round(float(a), 3): float(
                    1 + level + slope * a + r.normal(0, 0.1)
                )
                for a in np.linspace(0, v, 6, endpoint=False)
            }
        )
    return {"x": x, "c": c, "Z": z[:, None], "markers": markers}
