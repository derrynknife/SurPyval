"""The size and power of ``mcf_diff``'s tests with few items: the
permutation reference (the default), the t reference (``method="t"``)
and the chi-squared one (``method="chi2"``, the published test).

Data, from the definition: two groups of items, each item's events a
Poisson process on (0, its end of watch], given its frailty. Designs
under the null, 48 (cells 0 to 47): 3, 5, 10 or 30 items in group a;
group b of the same size or twice it; every item watched to 10, or the
items of group a to a uniform time in (5, 10); events at rate 0.4 (about
4 an item), at rate 0.4 with a gamma frailty of variance 2 (shape 1/2),
or at rate 0.1 (about 1 an item). Designs with group a's rate doubled
(power), 12 (cells 48 to 59): 5, 10 or 30 items in each group, either
watch, Poisson or the frailty. Data set ``r`` of cell ``k`` from the seed
``[2026122501, k, r]``; 2000 data sets a null cell, 1000 a power cell;
the random arrangements of the permutation test (999 where there are
more than 10,000) drawn from the same generator after the data.

Checked, at the 5% level and for both weights: the rate at which the
permutation test and the t test reject a true null is at most 5% (by
the suite's tolerance, 3 Monte Carlo standard errors and 0.01; a test
that rejects less often than its level is not checked, as with few items
it must). The chi-squared test's rate and every power are printed, not
asserted.

The design, the seeds, the rule and the candidates were fixed before the
first run (25 December 2026), which chose the default by them: the
chi-squared test rejected 14% to 21% with 3 items a group and 9% to 14%
with 5; the permutation and t tests 1.5% to 6% and 1.5% to 7% in every
design; at a rate ratio of 2 the permutation test had the more power in
18 of the 24 designs and weights (up to 6 points with the frailty) and
the t test in 2 (up to 3.5 points). This file's first full run (the same
day, on b8936291; 30 minutes on four workers): the permutation test
rejected 1.45% to 6.1% under the null, the t test 1.45% to 6.65%, the
chi-squared 4.5% to 21.35% (31 and 32 designs of 48 over the tolerance);
the powers as above, to the third decimal but where the random
arrangements differ.
"""

import os
import warnings

import numpy as np
import pytest

from surpyval.recurrent import NonParametricCounting, mcf_diff
from surpyval.tests.calibration._covers import no_registered_bound
from surpyval.tests.calibration._montecarlo import (
    check_rate,
    process_pool,
    smoke_reps,
)

#: mcf_diff is a function of two fits, which the conformance registry
#: leaves out of its bounds
COVERS = no_registered_bound(
    "the size and power of mcf_diff's tests, a function of two fits and "
    "no model's own bound"
)

#: The code this study checks: a change to it re-runs the study in
#: the release run (.github/calibration_plan.py).
MODULES = ("surpyval/recurrent/nonparametric/",)

SEED = 2026122501
RATE, THETA, FEW, END = 0.4, 2.0, 0.1, 10.0
LEVEL = 0.05
WORKERS = min(os.cpu_count() or 1, 4)
METHODS = ("permutation", "t", "chi2")
WEIGHTS = ("constant", "linear")

NULL = [
    dict(n=n, groups=groups, watch=watch, proc=proc, ratio=1.0)
    for n in (3, 5, 10, 30)
    for groups in ("equal", "unequal")
    for watch in ("equal", "unequal")
    for proc in ("poisson", "frailty", "few")
]
POWER = [
    dict(n=n, groups="equal", watch=watch, proc=proc, ratio=2.0)
    for n in (5, 10, 30)
    for watch in ("equal", "unequal")
    for proc in ("poisson", "frailty")
]
CELLS = NULL + POWER


def _items(rng, n, rate, theta, ends):
    out = []
    for k in range(n):
        u = rng.gamma(1 / theta, theta) if theta > 0 else 1.0
        m = rng.poisson(rate * u * ends[k])
        out.append((float(ends[k]), np.sort(rng.uniform(0, ends[k], m))))
    return out


def _fit(items):
    x, i, c = [], [], []
    for k, (end, events) in enumerate(items):
        x += [*events, end]
        i += [k] * (len(events) + 1)
        c += [0] * len(events) + [1]
    return NonParametricCounting.fit(x, i=i, c=c)


def _one(args):
    k, r = args
    cell = CELLS[k]
    rate = FEW if cell["proc"] == "few" else RATE
    theta = THETA if cell["proc"] == "frailty" else 0.0
    n_a = cell["n"]
    n_b = n_a if cell["groups"] == "equal" else 2 * n_a
    rng = np.random.default_rng([SEED, k, r])
    ends_a = (
        rng.uniform(5, END, n_a)
        if cell["watch"] == "unequal"
        else np.full(n_a, END)
    )
    a = _items(rng, n_a, rate * cell["ratio"], theta, ends_a)
    b = _items(rng, n_b, rate, theta, np.full(n_b, END))
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fa, fb = _fit(a), _fit(b)
        for method in METHODS:
            got = mcf_diff(fa, fb, method=method, random_state=rng)
            out[method] = [got.tests[w]["p_value"] for w in WEIGHTS]
    return out


def _rates(k, reps):
    with process_pool(max_workers=WORKERS) as pool:
        out = list(pool.map(_one, [(k, r) for r in range(reps)]))
    p = {m: np.array([o[m] for o in out], dtype=float) for m in METHODS}
    # (no answer, a nan p-value, is no rejection; its share is printed,
    # as it is what a user with few items meets)
    for m in METHODS:
        print(
            "  ({} reference: no p-value in {} of {} data sets, by weight; "
            "a group whose items do not differ)".format(
                m, np.isnan(p[m]).sum(axis=0).tolist(), reps
            )
        )
    return {m: np.mean(p[m] <= LEVEL, axis=0) for m in METHODS}


def _name(cell):
    return "{} items, groups {}, watch {}, {}".format(
        cell["n"], cell["groups"], cell["watch"], cell["proc"]
    )


@pytest.mark.parametrize("k", range(len(NULL)))
def test_the_size_of_mcf_diff_s_tests(k):
    reps = smoke_reps(2000)
    rates = _rates(k, reps)
    for j, weight in enumerate(WEIGHTS):
        for method in ("permutation", "t"):
            check_rate(
                rates[method][j] * reps,
                reps,
                LEVEL,
                f"mcf_diff size, {method} reference, {weight} weight, "
                + _name(CELLS[k]),
                side="upper",
            )
        print(
            f"  (chi-squared, {weight} weight: {rates['chi2'][j]:.4f}; "
            "target 0.05, not asserted)"
        )


@pytest.mark.parametrize("k", range(len(NULL), len(CELLS)))
def test_the_power_of_mcf_diff_s_tests(k):
    reps = smoke_reps(1000)
    rates = _rates(k, reps)
    for j, weight in enumerate(WEIGHTS):
        print(
            "mcf_diff power at a rate ratio of 2, {}, {} weight: "
            "permutation {:.3f}, t {:.3f}, chi-squared {:.3f} (not "
            "asserted)".format(
                _name(CELLS[k]),
                weight,
                rates["permutation"][j],
                rates["t"][j],
                rates["chi2"][j],
            )
        )
