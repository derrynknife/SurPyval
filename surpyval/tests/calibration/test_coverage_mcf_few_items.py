"""The 95% pointwise intervals of the MCF (``NonParametricCounting.mcf_cb``)
and of the difference of two (``MCFDiffResult.diff_cb``) with few items,
over long stretches watched by a few of them and over staggered ends: the
default (the jackknife variance with Student's t on Bell and McCaffrey's
count at each age, ``df_jackknife``, "(D)") against the jackknife with t
on the items less one ("(B)", the default for a while in 0.36's
development), the robust variance with z (``variance="robust"``, R's
``reda``'s, SurPyval 0.35's) and, for ``mcf_cb``, the jackknife with t
on Satterthwaite's count over the stretches of one risk set ("(H)").

How the default was chosen. A first study (26 December 2026, seeds
2026122601 to 2026122604, the cells below but the staggered ends) had
(H) as the default, under the rule below: it failed three cells, 30
items with 2 watched on, Poisson, age 12 (0.8725; (B) 0.860), 30 with 2,
gamma, age 30 (0.888; (B) 0.781) and 30 with 3, gamma, age 30 (0.9225;
(B) 0.852). Its count, from the items' own deviations, is noisy where a
stretch is short, and splits the variance into parts taken as
independent where the items' rates differ. (D) was chosen on a design
run of the coordinating session's, on other seeds (20,000 data sets a
cell, two-stretch data): it held 0.944 or more in 22 cells, (B) and (H)
falling short in several. This study is the check, on new seeds, and
its rule was fixed before it ran.

Data, from the definition: each item's events a Poisson process on (0,
its end of watch], given its rate: 0.4 (about 4 an item over 10), 0.4
times a gamma frailty of variance 2 (shape 1/2) or of variance 0.5 (the
long stretches' "gamma"), or 0.1 (about 1 an item). The true MCF is the
mean rate times t.

``mcf_cb``, the former 36 designs (cells 0 to 35): 3, 5, 10 or 30 items;
every item watched to 10 (ages 5 and 9.5), to a uniform time in (5, 10)
(ages 5 and 9.5, where about a tenth of the items are still watched) or
in (1, 10) (ages 3, 6 and 9); rate 0.4, the frailty of variance 2, or
0.1. Data set ``r`` of cell ``k`` from the seed ``[2026122611, k, r]``.

``mcf_cb`` over a long stretch, 18 designs: ``n`` = 5, 10 or 30 items all
watched to 10 and ``k`` = 2, 3 or 5 of them on to 50; rate 0.4, or 0.4
times a gamma of variance 0.5; ages 12, 30 and 49 (the start, middle and
end of the stretch). Seed ``[2026122612, k, r]``.

``mcf_cb`` over staggered ends, as fleets have them, 8 designs: 10 or 30
items, each watched to a uniform time in (25, 50) or to an exponential
time of mean 25 (cut at 50); rate 0.4 times a gamma of variance 0.5 or
of variance 2; ages 15, 30 and 45. Seed ``[2026122613, k, r]``.

``diff_cb``, with no difference: the former 48 designs (3, 5, 10 or 30
items in group a, group b of the same size or twice it; every item
watched to 10, or group a's to a uniform time in (5, 10); the three
processes; ages 5 and 9.5), seed ``[2026122614, k, r]``; and the 18 long
stretches, both groups so, seed ``[2026122615, k, r]``.

2000 data sets a cell. A coverage counts the data sets with an interval
at the age; the share with none (no event by then, no spread between the
items, or, by design, one item alone still watched: NaN) and the share
where every item has left are printed.

The rule, fixed before the run (26 December 2026), on the default's
coverage at each age: no long-stretch cell with ``k`` of 3 or 5 under
0.925, none with ``k`` = 2 under 0.89, no former cell under 0.89 at an
age where it gives an interval, and no staggered-ends cell under 0.89.
If a ``k`` = 2 cell falls under 0.89 it is recorded as it came out, a
known shortfall with its cause (a strict xfail); if any other cell falls
short, the default is not changed here and the cells are reported, with
nothing tuned. Printed, not asserted: (B)'s, (H)'s and the robust
interval's coverage, the default's and (H)'s median width against
(B)'s, and the share of data sets whose upper bound is over 5 times the
MCF (for ``diff_cb``, whose half width is over 5 times its standard
error); for the staggered ends, the default's coverage where 2 items
and where 3 or more are still watched at the age.
"""

import os
import warnings

import numpy as np
import pytest
from scipy.stats import t as student

from surpyval.recurrent import NonParametricCounting, mcf_diff
from surpyval.tests.calibration._covers import covers
from surpyval.tests.calibration._montecarlo import (
    process_pool,
    smoke_reps,
    smoke_run,
    smoke_tolerance,
)

COVERS = (
    covers(
        "test_mcf_cb_with_few_items",
        "NonParametricCounting",
        "mcf_cb:mcf",
        "wald",
        "3 to 30 items, and ages where few are still watched; the default "
        "(jackknife, t on its count), (B), (H) and variance='robust'",
    ),
    covers(
        "test_mcf_cb_over_a_long_stretch",
        "NonParametricCounting",
        "mcf_cb:mcf",
        "wald",
        "a long stretch watched by 2 to 5 of 5 to 30 items",
    ),
    covers(
        "test_mcf_cb_over_staggered_ends",
        "NonParametricCounting",
        "mcf_cb:mcf",
        "wald",
        "10 or 30 items with staggered ends, gamma rates of variance 0.5 "
        "and 2",
    ),
)

#: The code this study checks: a change to it re-runs the study in
#: the release run (.github/calibration_plan.py).
MODULES = ("surpyval/recurrent/nonparametric/",)

RATE, THETA, FEW, END, LONG = 0.4, 2.0, 0.1, 10.0, 50.0
LEVEL = 0.95
WORKERS = min(os.cpu_count() or 1, 4)

AGES = {"equal": (5.0, 9.5), "late": (5.0, 9.5), "early": (3.0, 6.0, 9.0)}
STRETCH_AGES = (12.0, 30.0, 49.0)
STAGGER_AGES = (15.0, 30.0, 45.0)

CB_CELLS = [
    dict(n=n, watch=watch, proc=proc)
    for n in (3, 5, 10, 30)
    for watch in ("equal", "late", "early")
    for proc in ("poisson", "frailty", "few")
]
STRETCH_CELLS = [
    dict(n=n, k=k, proc=proc)
    for n in (5, 10, 30)
    for k in (2, 3, 5)
    for proc in ("poisson", "gamma")
]
STAGGER_CELLS = [
    dict(n=n, ends=ends, proc=proc)
    for n in (10, 30)
    for ends in ("uniform", "exponential")
    for proc in ("gamma", "frailty")
]
DIFF_CELLS = [
    dict(n=n, groups=groups, watch=watch, proc=proc)
    for n in (3, 5, 10, 30)
    for groups in ("equal", "unequal")
    for watch in ("equal", "late")
    for proc in ("poisson", "frailty", "few")
]


def _rate_theta(proc):
    rate = FEW if proc == "few" else RATE
    theta = {"frailty": THETA, "gamma": 0.5}.get(proc, 0.0)
    return rate, theta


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


def _stagger_ends(rng, ends, n):
    if ends == "uniform":
        return rng.uniform(LONG / 2, LONG, n)
    return np.minimum(rng.exponential(LONG / 2, n), LONG)


def _stretch_ends(n, k):
    return np.r_[np.full(k, LONG), np.full(n - k, END)]


def _fit(items):
    x, i, c = [], [], []
    for k, (end, events) in enumerate(items):
        x += [*events, end]
        i += [k] * (len(events) + 1)
        c += [0] * len(events) + [1]
    return NonParametricCounting.fit(x, i=i, c=c)


def _at(model, values, t):
    j = np.searchsorted(model.x, t, side="right") - 1
    return float(values[j]) if j >= 0 else np.nan


def _h_count(items, var, t):
    """(H): Satterthwaite's count over the stretches of one risk set, the
    items' events within each less their mean over ``r - 1``, as the
    first study's default (every item watched from 0)."""
    n = len(items)
    ends = np.array([end for end, _ in items])
    cuts = np.unique(np.r_[0.0, ends[ends < t], t])
    terms = 0.0
    for a, b in zip(cuts[:-1], cuts[1:]):
        risk = ends >= b
        r = int(risk.sum())
        if r < 2:
            continue
        E = np.array(
            [
                np.sum((ev > a) & (ev <= b))
                for (_, ev), on in zip(items, risk)
                if on
            ]
        )
        V_s = (n - 1) / n * np.sum((E - E.mean()) ** 2) / (r - 1) ** 2
        terms += V_s**2 / (r - 1)
    if not (var > 0 and terms > 0):
        return np.nan
    return float(np.clip(var**2 / terms, 1.0, max(n - 1, 1)))


def _mcf_intervals(model, t, items=None):
    """The default's, (B)'s, (H)'s and the robust interval at ``t``, each
    ``(lower, upper)`` or None; and the MCF there."""
    m = float(model.mcf([t])[0])
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out["default"] = tuple(model.mcf_cb([t])[0])
        out["robust"] = tuple(model.mcf_cb([t], variance="robust")[0])
    var = _at(model, model.var_jackknife, t)
    lone = model.lone_from is not None and t >= model.lone_from
    counts = {
        "B": max(model.n_items - 1, 1),
        "H": _h_count(items, var, t) if items is not None else np.nan,
    }
    # (B) and (H) on the data sets the default gives an interval for
    # (where the items' counts differ, past rounding)
    given = np.all(np.isfinite(out["default"]))
    for name, df in counts.items():
        if given and m > 0 and var > 0 and not lone and np.isfinite(df):
            ratio = student.ppf(0.975, df) * np.sqrt(var) / m
            out[name] = (m * np.exp(-ratio), m * np.exp(ratio))
        else:
            out[name] = (np.nan, np.nan)
    for name, (lo, hi) in out.items():
        ok = np.isfinite(lo) and np.isfinite(hi) and hi > 0
        out[name] = (float(lo), float(hi)) if ok else None
    return out, m


def _one_cb(args):
    k, r = args
    cell = CB_CELLS[k]
    rate, theta = _rate_theta(cell["proc"])
    rng = np.random.default_rng([2026122611, k, r])
    ends = _ends(rng, cell["watch"], cell["n"])
    items = _items(rng, cell["n"], rate, theta, ends)
    model = _fit(items)
    out = {}
    for t in AGES[cell["watch"]]:
        if t > ends.max():
            out[t] = "past"
            continue
        out[t] = (*_mcf_intervals(model, t, items), rate * t)
    return out


def _one_stretch(args):
    k, r = args
    cell = STRETCH_CELLS[k]
    rate, theta = _rate_theta(cell["proc"])
    rng = np.random.default_rng([2026122612, k, r])
    ends = _stretch_ends(cell["n"], cell["k"])
    items = _items(rng, cell["n"], rate, theta, ends)
    model = _fit(items)
    return {
        t: (*_mcf_intervals(model, t, items), rate * t) for t in STRETCH_AGES
    }


def _one_stagger(args):
    k, r = args
    cell = STAGGER_CELLS[k]
    rate, theta = _rate_theta(cell["proc"])
    rng = np.random.default_rng([2026122613, k, r])
    ends = _stagger_ends(rng, cell["ends"], cell["n"])
    items = _items(rng, cell["n"], rate, theta, ends)
    model = _fit(items)
    out = {}
    for t in STAGGER_AGES:
        if t > ends.max():
            out[t] = "past"
            continue
        out[t] = (
            *_mcf_intervals(model, t, items),
            rate * t,
            int(np.sum(ends >= t)),
        )
    return out


def _diff_intervals(result, models, t):
    """The default's, (B)'s and the robust ``diff_cb`` at ``t``, and the
    standard error of the default."""
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out["default"] = tuple(result.diff_cb([t])[0])
        out["robust"] = tuple(result.diff_cb([t], variance="robust")[0])
    parts = [_at(m, m.var_jackknife, t) for m in models]
    df = [max(m.n_items - 1, 1) for m in models]
    var = sum(parts)
    terms = sum(p**2 / d for p, d in zip(parts, df) if p > 0)
    centre = float(result.diff([t])[0])
    lone = result.lone_from is not None and t >= result.lone_from
    given = np.all(np.isfinite(out["default"]))
    if given and var > 0 and terms > 0 and not lone:
        half = student.ppf(0.975, var**2 / terms) * np.sqrt(var)
        out["B"] = (centre - half, centre + half)
    else:
        out["B"] = (np.nan, np.nan)
    for name, (lo, hi) in out.items():
        ok = np.isfinite(lo) and np.isfinite(hi)
        out[name] = (float(lo), float(hi)) if ok else None
    return out, np.sqrt(var) if var > 0 else np.nan


def _one_diff(args):
    k, r = args
    cell = DIFF_CELLS[k]
    rate, theta = _rate_theta(cell["proc"])
    rng = np.random.default_rng([2026122614, k, r])
    n_a = cell["n"]
    n_b = n_a if cell["groups"] == "equal" else 2 * n_a
    ends = _ends(rng, cell["watch"], n_a)
    a = _fit(_items(rng, n_a, rate, theta, ends))
    b = _fit(_items(rng, n_b, rate, theta, np.full(n_b, END)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = mcf_diff(a, b, method="t")
    out = {}
    for t in (5.0, 9.5):
        if t > ends.max():
            out[t] = "past"
            continue
        out[t] = (*_diff_intervals(result, (a, b), t), 0.0)
    return out


def _one_diff_stretch(args):
    k, r = args
    cell = STRETCH_CELLS[k]
    rate, theta = _rate_theta(cell["proc"])
    rng = np.random.default_rng([2026122615, k, r])
    ends = _stretch_ends(cell["n"], cell["k"])
    a = _fit(_items(rng, cell["n"], rate, theta, ends))
    b = _fit(_items(rng, cell["n"], rate, theta, ends))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = mcf_diff(a, b, method="t")
    return {
        t: (*_diff_intervals(result, (a, b), t), 0.0) for t in STRETCH_AGES
    }


def _run(fn, k, reps):
    with process_pool(max_workers=WORKERS) as pool:
        return list(pool.map(fn, [(k, r) for r in range(reps)]))


def _check_age(out, t, reps, label, floor, mcf=True):
    """Print the default's, (B)'s, (H)'s and the robust coverage at ``t``,
    the default's and (H)'s median width against (B)'s and the default's
    far upper bounds; assert the default's coverage is at least
    ``floor``."""
    got = [o[t] for o in out]
    past = sum(isinstance(g, str) for g in got)
    live = [g for g in got if not isinstance(g, str)]
    rates = {}
    for name in ("default", "B", "H", "robust"):
        held = [
            int(iv[0] <= g[2] <= iv[1])
            for g in live
            if (iv := g[0].get(name)) is not None
        ]
        rates[name] = (np.mean(held) if held else np.nan, len(held))

    def width(name):
        w = [
            (g[0][name][1] - g[0][name][0]) / (g[0]["B"][1] - g[0]["B"][0])
            for g in live
            if g[0].get(name) is not None and g[0]["B"] is not None
        ]
        return np.median(w) if w else np.nan

    def far(g):
        lo, hi = g[0]["default"]
        return (hi > 5 * g[1]) if mcf else ((hi - lo) / 2 > 5 * g[1])

    wide = [
        far(g)
        for g in live
        if g[0]["default"] is not None and np.isfinite(g[1]) and g[1] > 0
    ]
    by_left = ""
    if live and len(live[0]) > 3:
        parts = []
        for name, keep in (("2", lambda w: w == 2), ("3+", lambda w: w >= 3)):
            held = [
                int(iv[0] <= g[2] <= iv[1])
                for g in live
                if keep(g[3]) and (iv := g[0]["default"]) is not None
            ]
            if held:
                parts.append(
                    "{} watched {:.4f} ({})".format(
                        name, np.mean(held), len(held)
                    )
                )
        by_left = "; default where " + ", ".join(parts) if parts else ""
    print(
        "{}, age {:g}: default {:.4f} ({} data sets), (B) {:.4f}, (H) {}, "
        "robust {:.4f}; none in {}, every item gone in {}, of {}; median "
        "width of (B)'s: default {:.2f}, (H) {}; {} over 5 times the {} in "
        "{:.3f}{}".format(
            label,
            t,
            rates["default"][0],
            rates["default"][1],
            rates["B"][0],
            "{:.4f}".format(rates["H"][0]) if rates["H"][1] else "-",
            rates["robust"][0],
            len(live) - rates["default"][1],
            past,
            reps,
            width("default"),
            "{:.2f}".format(width("H")) if rates["H"][1] else "-",
            "upper bound" if mcf else "half width",
            "MCF" if mcf else "standard error",
            np.mean(wide) if wide else np.nan,
            by_left,
        )
    )
    rate, counted = rates["default"]
    if counted:
        # (the rule is on the full run's coverage; a smoke run fails only
        # on a grossly wrong one)
        slack = smoke_tolerance(floor, counted) if smoke_run() else 0.0
        assert rate >= floor - slack, f"{label}, age {t:g}: {rate:.4f}"


@pytest.mark.parametrize("k", range(len(CB_CELLS)))
def test_mcf_cb_with_few_items(k):
    reps = smoke_reps(2000)
    out = _run(_one_cb, k, reps)
    cell = CB_CELLS[k]
    label = "mcf_cb, {} items, watch {}, {}".format(
        cell["n"], cell["watch"], cell["proc"]
    )
    for t in AGES[cell["watch"]]:
        _check_age(out, t, reps, label, 0.89)


@pytest.mark.parametrize("k", range(len(STRETCH_CELLS)))
def test_mcf_cb_over_a_long_stretch(k):
    reps = smoke_reps(2000)
    out = _run(_one_stretch, k, reps)
    cell = STRETCH_CELLS[k]
    label = "mcf_cb, {} items, {} watched on, {}".format(
        cell["n"], cell["k"], cell["proc"]
    )
    floor = 0.89 if cell["k"] == 2 else 0.925
    for t in STRETCH_AGES:
        _check_age(out, t, reps, label, floor)


@pytest.mark.parametrize("k", range(len(STAGGER_CELLS)))
def test_mcf_cb_over_staggered_ends(k):
    reps = smoke_reps(2000)
    out = _run(_one_stagger, k, reps)
    cell = STAGGER_CELLS[k]
    label = "mcf_cb, {} items, {} ends, {}".format(
        cell["n"], cell["ends"], cell["proc"]
    )
    for t in STAGGER_AGES:
        _check_age(out, t, reps, label, 0.89)


@pytest.mark.parametrize("k", range(len(DIFF_CELLS)))
def test_diff_cb_with_few_items(k):
    reps = smoke_reps(2000)
    out = _run(_one_diff, k, reps)
    cell = DIFF_CELLS[k]
    label = "diff_cb, {} items, groups {}, watch {}, {}".format(
        cell["n"], cell["groups"], cell["watch"], cell["proc"]
    )
    for t in (5.0, 9.5):
        _check_age(out, t, reps, label, 0.89, mcf=False)


@pytest.mark.parametrize("k", range(len(STRETCH_CELLS)))
def test_diff_cb_over_a_long_stretch(k):
    reps = smoke_reps(2000)
    out = _run(_one_diff_stretch, k, reps)
    cell = STRETCH_CELLS[k]
    label = "diff_cb, {} items a group, {} watched on, {}".format(
        cell["n"], cell["k"], cell["proc"]
    )
    floor = 0.89 if cell["k"] == 2 else 0.925
    for t in STRETCH_AGES:
        _check_age(out, t, reps, label, floor, mcf=False)
