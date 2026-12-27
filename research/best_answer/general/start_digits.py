"""Two data sets on which the verdict of a regression hangs on the last digits
of the start of its search. Something runs off in both (the shape and the
coefficient; the coefficient of a group without a failure). The start, the
one-sample fit of the baseline, is moved by a share of itself, 12 times for
each size. Run on 27 Dec 2026: with 1e-12 the first came out "unverified" in 5
of 12 and "no finite maximum" in the others, and in the second the bounds of
alpha were nan in 2 of 12."""

import warnings
from collections import Counter

import numpy as np

import surpyval as sp
import surpyval.univariate.regression._fit_skeleton as skeleton
import surpyval.univariate.regression.frailty.frailty_fitter as frailty
from surpyval.tests.univariate.regression.test_wald_without_maximum import (
    data,
)
from surpyval.utils.no_maximum import fit_anyway

warnings.simplefilter("ignore")
START = skeleton.baseline_start


def moved(share, rng):
    def start(*args, **kwargs):
        found = START(*args, **kwargs)
        found.params = found.params * (1 + share * rng.normal(size=2))
        return found

    return start


x, Z, c = np.array([0.5, 1, 0.5, 1]), np.array([1.5, 0, 0, 0]), [0, 0, 1, 0]
x_2, Z_2, c_2 = data(0)
groups = np.arange(len(x_2)) % 4
for share in (0, 1e-12, 1e-9, 1e-7, 1e-5):
    first, second = Counter(), Counter()
    for seed in range(12):
        start = moved(share, np.random.default_rng(seed))
        skeleton.baseline_start = frailty.baseline_start = start
        with fit_anyway():
            # (searched for: a direct fit needs no start)
            solved = getattr(skeleton, "_without_a_search", None)
            skeleton._without_a_search = lambda *_: None
            model = sp.WeibullPH.fit(x, Z, c=c, center=True)
            first[model.maximum] += 1
            if solved is not None:
                skeleton._without_a_search = solved
            model = sp.WeibullFrailty.fit(x_2, Z=Z_2, c=c_2, groups=groups)
            second[
                "nan" if np.isnan(model.param_cb("alpha")).any() else "given"
            ] += 1
    print(share, dict(first), dict(second))
