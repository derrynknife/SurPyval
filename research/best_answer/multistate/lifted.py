"""Small samples of causes with windows, fitted by a version of the package:
what each ends as, for a comparison of the refusals of two versions.

    PYTHONPATH=<version> python lifted.py SAMPLES FILE
    python lifted.py compare OLD NEW
"""

import json
import sys
import warnings
from collections import Counter


def fits(samples, out):
    import numpy as np

    import surpyval as sp
    from surpyval.univariate.competing_risks import ParametricCompetingRisks

    warnings.simplefilter("ignore")
    laws = [sp.Weibull, sp.LogNormal, sp.Gumbel, sp.Normal, sp.Exponential]
    laws += [sp.LogLogistic, sp.Gamma]
    rows = []
    for k in range(samples):
        rng = np.random.default_rng([25, k])
        looks = np.sort(rng.choice([1, 2, 3, 4, 5], rng.integers(1, 4), False))
        size = int(rng.integers(2, 14))
        t = 3 * rng.weibull(1.5, size)
        at = np.r_[0.0, looks]
        j = np.searchsorted(at, t)
        x = [[at[i - 1], at[i]] if i < at.size else [at[-1]] * 2 for i in j]
        c = [2 if i < at.size else 1 for i in j]
        e = [str(rng.choice(["a", "b"])) if v == 2 else None for v in c]
        dist = {v: laws[int(rng.integers(len(laws)))] for v in "ab"}
        if len({v for v in e if v}) < 2:
            continue
        try:
            fit = ParametricCompetingRisks.fit(x, e, c=c, dist=dist)
            row = [fit.maximum, float(fit.neg_ll())]
        except ValueError as err:
            row = [type(err).__name__, str(err)]
        names = [dist[v].name for v in "ab"]
        rows.append([k, *row, names, x, c, e])
    json.dump(rows, open(out, "w"))


def compare(old, new):
    count = Counter()
    for a, b in zip(json.load(open(old)), json.load(open(new))):
        assert a[0] == b[0]
        count[a[1], b[1]] += 1
        if not isinstance(a[2], str) and not isinstance(b[2], str):
            count["lower"] += b[2] > a[2] + 1e-6
    for key, n in sorted(count.items(), key=str):
        print(n, key)


if sys.argv[1] == "compare":
    compare(*sys.argv[2:4])
else:
    fits(int(sys.argv[1]), sys.argv[2])
