"""The size of ``RenewalModel.infinite_count_test``'s two tests at
``q = 0``: how often each calls a renewal process's gaps shrinking, or
growing, at 5%.

The order test (``gap_trend``), on complete gaps of units watched to a
fixed time, whose last gap is unfinished and left out: 2000 data sets for
each of three lifetimes (Weibull shapes 2 and 0.7, LogNormal 0.8) and two
designs (one unit to 8, five units to 4; the lifetimes' scales are 1),
499 orders each, seed 36001 (cell ``j``, data set ``r`` from ``[36001, j,
r]``). It is exact, so each rate is checked at 5% by the suite's rule (3
Monte Carlo standard errors and 0.01). A data set with no unit of two
complete gaps has no test and counts as not rejected (up to 5% of the
one-unit sets).

The likelihood-ratio tests: 400 data sets of twenty units of a Weibull of
shape 2 watched to 2.5 (about 50 gaps), seed 36002, checked by the same
rule. It is an approximation, and is off with fewer gaps: in the
prototype (520 data sets a cell) it called one unit of ten gaps shrinking
6.5% (shape 2) and 8.7% (shape 0.8) of the time, and five units watched to
4 growing 7.9% and 13.3%. The method's docstring says so; those designs
are not checked here.

The designs, the seeds and the rule were fixed before any run. As it came
out: the order test 3.8% to 5.5% over its twelve rates; the
likelihood-ratio tests 4.3% shrinking and 6.8% growing.
"""

import os
import warnings

import numpy as np

from surpyval.recurrent import GeneralizedOneRenewal
from surpyval.recurrent.renewal.event_counts import gap_trend
from surpyval.tests.calibration._covers import no_registered_bound
from surpyval.tests.calibration._montecarlo import (
    check_rate,
    process_pool,
    smoke_reps,
)

#: The code this study checks: a change to it re-runs the study in
#: the release run (.github/calibration_plan.py).
MODULES = (
    "surpyval/recurrent/renewal/_bayes_fit.py",
    "surpyval/recurrent/renewal/event_counts.py",
    "surpyval/recurrent/renewal/fit_mixin.py",
    "surpyval/recurrent/renewal/generalized_one_renewal.py",
)

#: What this study covers (``_covers.py``).
COVERS = no_registered_bound("the size of a test")

ORDER_REPS, LR_REPS = smoke_reps(2000), smoke_reps(400)
LIVES = {
    "Weibull 2": lambda rng, n: rng.weibull(2.0, n),
    "Weibull 0.7": lambda rng, n: rng.weibull(0.7, n),
    "LogNormal 0.8": lambda rng, n: rng.lognormal(0.0, 0.8, n),
}
DESIGNS = ((1, 8.0), (5, 4.0))
CELLS = [(life, design) for life in LIVES for design in DESIGNS]


def _order_cell(j):
    life, (units, end) = CELLS[j]
    rejected = np.zeros(2, dtype=int)
    for r in range(ORDER_REPS):
        rng = np.random.default_rng([36001, j, r])
        gaps = []
        for _ in range(units):
            g = LIVES[life](rng, 400)
            gaps.append(g[np.cumsum(g) <= end])
        got = gap_trend(gaps, 499, rng)
        rejected += [got.p_shrinking <= 0.05, got.p_growing <= 0.05]
    return rejected


def _lr_replicate(r):
    rng = np.random.default_rng([36002, r])
    x, i, c = [], [], []
    for unit in range(20):
        t = np.cumsum(rng.weibull(2.0, 100))
        t = t[t <= 2.5]
        x += [*t, 2.5]
        i += [unit] * (t.size + 1)
        c += [0] * t.size + [1]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = GeneralizedOneRenewal.fit(x, i, c=c).infinite_count_test(
            n_perm=1, random_state=rng
        )
    return result.p_shrinking < 0.05, result.p_growing < 0.05


def test_size_of_the_order_test_for_units_watched_to_a_fixed_time():
    with process_pool(max_workers=min(os.cpu_count() or 1, 4)) as pool:
        found = list(pool.map(_order_cell, range(len(CELLS))))
    for (life, (units, end)), (down, up) in zip(CELLS, found):
        label = f"order of the gaps, {life}, {units} units to {end:g}"
        check_rate(int(down), ORDER_REPS, 0.05, label + ", shrinking")
        check_rate(int(up), ORDER_REPS, 0.05, label + ", growing")


def test_size_of_the_likelihood_ratio_tests():
    with process_pool(max_workers=min(os.cpu_count() or 1, 4)) as pool:
        found = np.array(list(pool.map(_lr_replicate, range(LR_REPS))))
    down, up = found.sum(axis=0)
    label = "likelihood ratio, 20 units to 2.5"
    check_rate(int(down), LR_REPS, 0.05, label + ", shrinking")
    check_rate(int(up), LR_REPS, 0.05, label + ", growing")
