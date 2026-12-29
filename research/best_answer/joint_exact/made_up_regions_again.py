"""Regions made up as in ``made_up_regions.py``, from other seeds: the ends by
Newton, the same without the look for another branch, and the region search's,
against the first crossing of the profile on a grid.

    python made_up_regions_again.py first last [seed]"""

import sys
import warnings
from collections import Counter

import numpy as np

import surpyval.univariate.joint._newton as newton
from surpyval._likelihood_ratio.profile import profile_bounds
from surpyval.univariate.regression._likelihood_ratio import LikelihoodRegion

C = 1.92
ASIDE = np.linspace(-7, 7, 5601)
OUT = np.arange(0, 7, 0.005)


class Region:
    def __init__(self, r):
        self.w_hat, self.edges = np.zeros(2), {}
        self.a = r.uniform(0, 0.5), r.uniform(0.5, 2), r.uniform(0, 6.28)

    def at(self, x, y):
        w, q, t = self.a
        wave = 1 + w * np.sin(q * x + t) * np.sin(q * y)
        return 0.5 * (x * x + y * y) * wave

    def F(self, z):
        return float(self.at(*z))

    def slope(self, z):
        h = 1e-6 * np.eye(2)
        return np.array([(self.F(z + e) - self.F(z - e)) / 2e-6 for e in h])

    around, bend = newton.Space.around, newton.Space.bend


class Along:
    def __init__(self, d):
        self.d = d

    def __call__(self, z):
        return float(self.d @ z)

    def slope(self, z):
        return self.d

    def bend(self, z, h):
        return np.zeros((2, 2))


def crossing(region, d):
    n = np.array([-d[1], d[0]])
    for v in OUT:
        if (
            np.min(region.at(v * d[0] + ASIDE * n[0], v * d[1] + ASIDE * n[1]))
            > C
        ):
            return v
    return np.inf


def told(end, true):
    if end is None:
        return "left"
    if end < true - 0.02:
        return "short"
    return "far" if end > true + 0.02 else "right"


def by_newton(region, along):
    try:
        return newton.end(region, along, 2 * C)[0]
    except newton.NotFound:
        return None


if __name__ == "__main__":
    first, last = int(sys.argv[1]), int(sys.argv[2])
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 778
    look = newton._no_other_branch
    counts = {k: Counter() for k in ("new", "without the look", "search")}
    both = Counter()
    for k in range(first, last):
        r = np.random.default_rng([seed, k])
        region, a = Region(r), r.uniform(0, 6.28)
        d = np.array([np.cos(a), np.sin(a)])
        true = crossing(region, d)
        new = by_newton(region, Along(d))
        newton._no_other_branch = lambda *a: None
        old = by_newton(region, Along(d))
        newton._no_other_branch = look
        with warnings.catch_warnings(record=True) as said:
            warnings.simplefilter("always")
            search = profile_bounds(
                LikelihoodRegion(
                    region.F,
                    np.zeros(2),
                    ["x", "y"],
                    [(None, None)] * 2,
                    set(),
                    np.eye(2),
                    None,
                    region.slope,
                ),
                lambda z: float(d @ z),
                0.05,
                "two-sided",
            )[1]
        # (the critical value of 95% is 1.92073 and not 1.92)
        got = [told(e, true) for e in (new, old, search)]
        for name, one in zip(counts, got):
            counts[name][
                one + (" warned" if name == "search" and said else "")
            ] += 1
        if "short" in got or "far" in got:
            both[tuple(got)] += 1
            print(
                k,
                round(true, 3),
                new,
                old,
                search,
                got,
                bool(said),
                flush=True,
            )
    print(counts, both)
