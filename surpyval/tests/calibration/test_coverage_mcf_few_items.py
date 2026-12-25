"""The 95% pointwise intervals of the MCF (``NonParametricCounting.mcf_cb``)
and of the difference of two (``MCFDiffResult.diff_cb``) with few items:
the default (the jackknife variance with Student's t) against the robust
variance with z (``variance="robust"``, the bounds of R's ``reda`` and of
SurPyval before 0.36).

Data, from the definition: each item's events a Poisson process on (0,
its end of watch], given its frailty: at rate 0.4 (about 4 an item over
10), at rate 0.4 with a gamma frailty of variance 2 (shape 1/2), or at
rate 0.1 (about 1 an item). The true MCF is 0.4 t or 0.1 t.

``mcf_cb``, 36 designs (cells 0 to 35): 3, 5, 10 or 30 items; every item
watched to 10 (ages 5 and 9.5), to a uniform time in (5, 10) (ages 5 and
9.5, where about a tenth of the items are still watched) or in (1, 10)
(ages 3, 6 and 9: about 78%, 44% and 11% still watched); the three
processes. Data set ``r`` of cell ``k`` from the seed ``[2026122501,
300 + k, r]``; 2000 a cell.

``diff_cb``, 48 designs (cells 0 to 47), with no difference: 3, 5, 10 or
30 items in group a, group b of the same size or twice it; every item
watched to 10, or group a's items to a uniform time in (5, 10); the three
processes; ages 5 and 9.5. Data set ``r`` of cell ``k`` from ``[2026122501,
400 + k, r]``, the default test's random arrangements drawn after the
data; 2000 a cell.

A coverage counts the data sets with an interval at the age; the share
with none (no event by then, or no spread between the items: ``[0, 0]``
or NaN) and the share where every item has left before it are printed.

Checked:

- in every design and at every age, the default covers at least as often
  as the robust interval, over the data sets where both give one (a count
  on the same data sets, without a tolerance);
- with 5 or more items (a group), without the frailty, at an age where
  all or nearly half of the items are still watched, the default covers
  at least 95%, by the suite's tolerance (3 Monte Carlo standard errors
  and 0.01).

Printed as recorded shortfalls, not asserted: 3 items, the heavy
frailty, and the ages where about a tenth of the items (of group a) are
still watched, the docstrings' "what remains"; the default's
over-coverage; for ``diff_cb``, the share of data sets where the default
bounds exclude 0 at some time of the follow-up, and the share where the
default test rejects at 5% while every bound holds 0.

The designs, the seeds and the candidates were fixed before the design
run of 25 December 2026 (a harness on the same data sets), which chose
the default; the checks above were written after it, from its numbers, as
a guard on what the default is meant to hold. That harness counted a data
set whose items had all had the same number of events by the age as a
miss of the default (its jackknife variance came out at 1e-32, not 0),
where the package gives NaN; so it put the default at 3 items 2 points
low (0.93 to 0.99). This file's first full run (25 December 2026, 16
minutes on four local workers): ``mcf_cb``'s default held 0.947 to 0.993
with 3 items, 0.888 to 0.983 with 5, 0.873 to 0.969 with 10 and 0.915 to
0.962 with 30, the robust interval 0.579 to 0.949; ``diff_cb``'s default
0.906 to 0.994 with 3 and 5 items a group, 0.909 to 0.973 with 10 and
0.938 to 0.962 with 30, the robust 0.769 to 0.954. The default covered
at least as often as the robust interval everywhere; the checked cells'
lowest were 0.945 (``mcf_cb``) and 0.937 (``diff_cb``). The default bounds
of ``diff_cb`` left out 0 at some time in 4% to 37% of data sets with 3
or 5 items a group and 13% to 54% with 10 or 30; the default test
rejected 1.6% to 6.1%, and while every bound held 0 in at most 2.0%.
"""

import os
import warnings

import numpy as np
import pytest

from surpyval.recurrent import NonParametricCounting, mcf_diff
from surpyval.tests.calibration._covers import covers
from surpyval.tests.calibration._montecarlo import (
    check_rate,
    process_pool,
    smoke_reps,
)

#: diff_cb is a function of two fits, which the conformance registry
#: leaves out of its bounds; mcf_cb is a registered bound
COVERS = (
    covers(
        "test_mcf_cb_with_few_items",
        "NonParametricCounting",
        "mcf_cb:mcf",
        "wald",
        "3 to 30 items, and ages where few are still watched; the default "
        "(jackknife, t) and variance='robust'",
    ),
)

#: The code this study checks: a change to it re-runs the study in
#: the release run (.github/calibration_plan.py).
MODULES = ("surpyval/recurrent/nonparametric/",)

SEED = 2026122501
RATE, THETA, FEW, END = 0.4, 2.0, 0.1, 10.0
LEVEL = 0.95
WORKERS = min(os.cpu_count() or 1, 4)

#: The ages of each watch, and those where about a tenth of the items
#: are still watched.
AGES = {"equal": (5.0, 9.5), "late": (5.0, 9.5), "early": (3.0, 6.0, 9.0)}
LATE = {("late", 9.5), ("early", 9.0)}

CB_CELLS = [
    dict(n=n, watch=watch, proc=proc)
    for n in (3, 5, 10, 30)
    for watch in ("equal", "late", "early")
    for proc in ("poisson", "frailty", "few")
]
DIFF_CELLS = [
    dict(n=n, groups=groups, watch=watch, proc=proc)
    for n in (3, 5, 10, 30)
    for groups in ("equal", "unequal")
    for watch in ("equal", "late")
    for proc in ("poisson", "frailty", "few")
]


def _rate_theta(proc):
    return (FEW if proc == "few" else RATE), (
        THETA if proc == "frailty" else 0.0
    )


def _ends(rng, watch, n):
    if watch == "equal":
        return np.full(n, END)
    return rng.uniform(5.0 if watch == "late" else 1.0, END, n)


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


def _held(bounds, truth, mcf=True):
    """1 or 0 where the interval holds ``truth`` or not; None where there
    is no interval: NaN, or an MCF's [0, 0] before the first event (a
    difference's interval may lie below 0)."""
    lo, hi = (float(v) for v in bounds)
    if not (np.isfinite(lo) and np.isfinite(hi)) or (mcf and hi <= 0):
        return None
    return int(lo <= truth <= hi)


def _one_cb(args):
    k, r = args
    cell = CB_CELLS[k]
    rate, theta = _rate_theta(cell["proc"])
    rng = np.random.default_rng([SEED, 300 + k, r])
    ends = _ends(rng, cell["watch"], cell["n"])
    items = _items(rng, cell["n"], rate, theta, ends)
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = _fit(items)
        for t in AGES[cell["watch"]]:
            if t > ends.max():
                out[t] = "past"
                continue
            out[t] = {
                name: _held(model.mcf_cb([t], variance=name)[0], rate * t)
                for name in ("jackknife", "robust")
            }
    return out


def _one_diff(args):
    k, r = args
    cell = DIFF_CELLS[k]
    rate, theta = _rate_theta(cell["proc"])
    rng = np.random.default_rng([SEED, 400 + k, r])
    n_a = cell["n"]
    n_b = n_a if cell["groups"] == "equal" else 2 * n_a
    ends = _ends(rng, cell["watch"], n_a)
    a = _items(rng, n_a, rate, theta, ends)
    b = _items(rng, n_b, rate, theta, np.full(n_b, END))
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = mcf_diff(_fit(a), _fit(b), random_state=rng)
        for t in (5.0, 9.5):
            if t > ends.max():
                out[t] = "past"
                continue
            out[t] = {
                name: _held(
                    result.diff_cb([t], variance=name)[0], 0.0, mcf=False
                )
                for name in ("jackknife", "robust")
            }
        bounds = result.diff_cb(result.x)
    outside = (bounds[:, 0] > 0) | (bounds[:, 1] < 0)
    out["outside"] = bool(np.any(outside))
    out["rejects"] = [
        bool(result.tests[w]["p_value"] <= 1 - LEVEL)
        for w in ("constant", "linear")
    ]
    return out


def _run(fn, k, reps):
    with process_pool(max_workers=WORKERS) as pool:
        return list(pool.map(fn, [(k, r) for r in range(reps)]))


def _check_age(out, t, reps, label, asserted):
    """The default's and the robust interval's coverage at age ``t``: the
    default at least the robust one over the data sets where both give
    one, and, where ``asserted``, at least 95%."""
    got = [o[t] for o in out]
    past = sum(g == "past" for g in got)
    live = [g for g in got if g != "past"]
    none = {
        name: sum(g[name] is None for g in live)
        for name in ("jackknife", "robust")
    }
    both = [
        g
        for g in live
        if g["jackknife"] is not None and g["robust"] is not None
    ]
    print(
        "{}, age {:g}: no interval in {} (default) and {} (robust) of {} "
        "data sets; every item gone before it in {}".format(
            label, t, none["jackknife"], none["robust"], reps, past
        )
    )
    if both:
        jack = sum(g["jackknife"] for g in both)
        robust = sum(g["robust"] for g in both)
        line = (
            "  default {:.4f}, robust {:.4f}, over the {} data sets with "
            "both".format(jack / len(both), robust / len(both), len(both))
        )
        print(line)
        assert jack >= robust, label + line
    robust = [g["robust"] for g in live if g["robust"] is not None]
    if robust:
        print(
            "  (the robust interval on its own: {:.4f} over {} data "
            "sets)".format(np.mean(robust), len(robust))
        )
    held = [g["jackknife"] for g in live if g["jackknife"] is not None]
    if not held:
        return
    if asserted:
        check_rate(
            sum(held),
            len(held),
            LEVEL,
            f"{label}, age {t:g}, the default, at least 95%",
            side="lower",
        )
    else:
        print(
            "  recorded, not asserted: the default {:.4f} over {} data "
            "sets (target 0.95)".format(np.mean(held), len(held))
        )


@pytest.mark.parametrize("k", range(len(CB_CELLS)))
def test_mcf_cb_with_few_items(k):
    reps = smoke_reps(2000)
    out = _run(_one_cb, k, reps)
    cell = CB_CELLS[k]
    label = "mcf_cb, {} items, watch {}, {}".format(
        cell["n"], cell["watch"], cell["proc"]
    )
    for t in AGES[cell["watch"]]:
        asserted = (
            cell["n"] >= 5
            and cell["proc"] != "frailty"
            and (cell["watch"], t) not in LATE
        )
        _check_age(out, t, reps, label, asserted)


@pytest.mark.parametrize("k", range(len(DIFF_CELLS)))
def test_diff_cb_with_few_items(k):
    reps = smoke_reps(2000)
    out = _run(_one_diff, k, reps)
    cell = DIFF_CELLS[k]
    label = "diff_cb, {} items, groups {}, watch {}, {}".format(
        cell["n"], cell["groups"], cell["watch"], cell["proc"]
    )
    for t in (5.0, 9.5):
        asserted = (
            cell["n"] >= 5
            and cell["proc"] != "frailty"
            and (cell["watch"], t) != ("late", 9.5)
        )
        _check_age(out, t, reps, label, asserted)
    outside = np.array([o["outside"] for o in out])
    rejects = np.array([o["rejects"] for o in out])
    print(
        "  (pointwise: the default bounds exclude 0 at some time in {:.3f} "
        "of data sets; the default test rejects at 5% in {} by weight, and "
        "while every bound holds 0 in {}; not asserted)".format(
            outside.mean(),
            np.round(rejects.mean(axis=0), 3).tolist(),
            np.round((rejects & ~outside[:, None]).mean(axis=0), 3).tolist(),
        )
    )
