"""Two versions of SurPyval on the same random data: the models beside the
one-sample fits and the regressions (nonparametric, competing risks,
multi-state, recurrent events, degradation, copulas).

    PYTHONPATH=<checkout> python other.py run OUT.jsonl [--group G ...]
        [--seeds 0:20] [--limit 90] [--part K/N]
    python other.py compare OLD.jsonl NEW.jsonl

``run`` fits every case of the groups to each seed's data with whichever
SurPyval is on the path, and writes a line a fit: the error, with where it was
raised, or the likelihood, ``maximum``, the parameters and the warnings, and
the time. It goes on where OUT ends. The data are drawn by numpy alone, so the
two versions get the same. ``compare`` lists where the second version

1. raises and the first returned a model (a ``NoFiniteMaximumError`` is
   counted, not listed),
2. has a lower log-likelihood by more than 1e-6,
3. has lost a warning, with a number that is not at a peak or has run off,
4. takes more than 3 times as long and more than 10 s;

and with ``--ask`` in both runs, where a bound or another answer of the fitted
model raises now, is slower, or differs though the fit is the same.
"""

import argparse
import inspect
import json
import os
import re
import signal
import sys
import time
import traceback
import warnings
import zlib

for _name in ("OMP", "OPENBLAS", "MKL"):
    os.environ.setdefault(f"{_name}_NUM_THREADS", "1")

import numpy as np

CASES = {}  # name -> (group, data, fit)


def case(group, name, data, fit):
    CASES[name] = (group, data, fit)


# -- the data ----------------------------------------------------------------
class Draw:
    """The numbers of one seed: its generator, how many units (few, some or an
    ordinary number, by the seed), its unit of time, and whether the times are
    rounded (so tied)."""

    def __init__(self, kind, seed):
        self.rng = np.random.default_rng([36, zlib.crc32(kind.encode()), seed])
        few = [(3, 7), (7, 16), (20, 45), (20, 61)][seed % 4]
        self.size = int(self.rng.integers(*few))
        self.unit = float(self.rng.choice([1.0, 1.0, 1e-3, 1e4]))
        self.rounded = seed % 4 == 3 or self.rng.random() < 0.2
        self.shape = float(self.rng.choice([0.6, 1.0, 1.5, 3.0]))
        self.off = float(self.rng.choice([0.0, 0.2, 0.5, 0.8]))

    def times(self, t):
        t = np.asarray(t, dtype=float)
        t = np.maximum(np.round(t), 1) if self.rounded else np.round(t, 3)
        return np.maximum(t, 1e-3) * self.unit

    def lives(self, size=None, scale=10.0):
        size = self.size if size is None else size
        return scale * self.rng.weibull(self.shape, size) + 1e-2

    def censored(self, lives):
        stop = np.where(
            self.rng.random(lives.shape) < self.off,
            self.rng.uniform(0, 1.5 * np.median(lives), lives.shape),
            np.inf,
        )
        return np.minimum(lives, stop), (stop < lives).astype(int)


def simple(d, entry=False, counts=False):
    life = d.lives()
    x, c = d.censored(life)
    out = {"x": d.times(x), "c": c}
    if entry:
        out["tl"] = np.where(d.rng.random(d.size) < 0.5, 0, 0.5) * out["x"]
    if counts:
        out["n"] = d.rng.integers(1, 4, d.size)
    return out


def ranges(d, window="", exact=0.3, left=0.15):
    """Inspection intervals, failures found, exact failures and units still
    running, with a truncation on the left, the right or both."""
    life = d.lives()
    step = float(d.rng.choice([1.0, 3.0]))
    low = np.floor(life / step) * step
    x = np.column_stack([low, low + step])
    c = np.full(d.size, 2)
    kind = d.rng.random(d.size)
    seen = kind < exact
    x[seen], c[seen] = np.maximum(np.round(life[seen], 1), 0.1)[:, None], 0
    found = ~seen & ((kind < exact + left) | (low == 0))
    x[found, 0], c[found] = x[found, 1], -1
    gone = d.rng.random(d.size) < 0.6 * d.off
    x[gone] = np.maximum(
        np.round(life[gone] * d.rng.random(gone.sum()), 1), 0.1
    )[:, None]
    c[gone] = 1
    out = {"x": x * d.unit, "c": c, "n": d.rng.integers(1, 3, d.size)}
    if "l" in window:
        late = d.rng.random(d.size) < 0.6
        out["tl"] = np.where(late, 0.5 * x[:, 0], 0.0) * d.unit
    if "r" in window:
        cut = d.rng.random(d.size) < 0.6
        out["tr"] = np.where(cut, 1.5 * x[:, 1] + 1, np.inf) * d.unit
    return out


def covariates(d, size=None, columns=1):
    size = d.size if size is None else size
    if d.rng.random() < 0.5:
        return d.rng.integers(0, 2, (size, columns)).astype(float)
    return d.rng.normal(size=(size, columns)).round(2)


def causes(d, Z=False, entry=False, interval=False, groups=False, count=False):
    z = covariates(d)
    k = int(d.rng.integers(2, 4))
    each = np.column_stack(
        [
            d.lives(scale=10.0 * (j + 1)) * np.exp(-0.5 * z[:, 0] * (j == 0))
            for j in range(k)
        ]
    )
    life, e = each.min(axis=1), np.array(list("abc"), dtype=object)
    e = e[each.argmin(axis=1)]
    x, c = d.censored(life)
    e = np.where(c == 1, None, e)
    out = {"x": d.times(np.ceil(x) if count else x), "e": e, "c": c}
    if count:
        out["x"] = np.ceil(x)
    if interval:
        low = np.floor(x)
        wide = (c == 0) & (d.rng.random(d.size) < 0.6)
        out["x"] = (
            np.where(wide[:, None], np.c_[low, low + 1], x[:, None]) * d.unit
        )
        out["c"] = np.where(wide, 2, c)
    if entry:
        first = out["x"] if out["x"].ndim == 1 else out["x"][:, 0]
        out["tl"] = np.where(d.rng.random(d.size) < 0.5, 0, 0.5) * first
    if Z:
        out["Z"] = z
    if groups:
        out["groups"] = d.rng.integers(0, max(2, d.size // 3), d.size)
    return out


def moves(d, Z=False, interval=False, ids=False, recover=True, count=False):
    """Spells of well, ill and dead, some units watched from later on."""
    rows = []
    for unit in range(max(3, d.size // 2)):
        state, now, z = "well", 0.0, float(d.rng.integers(0, 2))
        end = d.rng.uniform(5, 40)
        while state != "dead":
            to = ["ill", "dead"] if state == "well" else ["well", "dead"]
            if state == "ill" and not recover:
                to = ["dead"]
            wait = [
                d.lives(1, 8.0 * (j + 1))[0] * np.exp(-0.4 * z)
                for j in range(len(to))
            ]
            then = now + max(min(wait), 0.05)
            if count:
                then = np.ceil(then)
            if then >= end:
                last = np.ceil(end) if count else end
                rows.append(
                    (
                        now,
                        max(last, now + (1 if count else 0.01)),
                        state,
                        None,
                        unit,
                        z,
                    )
                )
                break
            rows.append((now, then, state, to[int(np.argmin(wait))], unit, z))
            now, state = then, to[int(np.argmin(wait))]
            if len(rows) > 400:
                break
    u = 1.0 if count else d.unit
    tl, x = (np.array([r[k] for r in rows], dtype=float) for k in (0, 1))
    e, s = (np.array([r[k] for r in rows], dtype=object) for k in (3, 2))
    pairs = [("well", "ill"), ("well", "dead"), ("ill", "dead")]
    pairs += [("ill", "well")] if recover else []
    # (a move that nobody made is refused)
    made = {(a, b) for a, b in zip(s, e)}
    pairs = [p for p in pairs if p in made] or pairs
    out = {"x": x * u, "e": e, "state": s, "tl": tl * u, "transitions": pairs}
    if interval:
        moved = np.array([v is not None for v in e])
        low = np.where(moved & (d.rng.random(x.size) < 0.4), (x + tl) / 2, x)
        out["x"] = np.column_stack([low, x]) * u
    if Z:
        out["Z"] = np.array([[r[5]] for r in rows])
    if ids:
        out["i"] = np.array([r[4] for r in rows])
    return out


def events(
    d,
    Z=False,
    e=False,
    terminal=False,
    entry=False,
    cluster=False,
    one=False,
    ends=True,
    spread=0.0,
):
    """Repeated failures of some items: a power-law or log-linear intensity,
    improving, constant or wearing out, each watched to an age of its own
    (or to its last failure)."""
    items = 1 if one else max(2, d.size // 3)
    power = float(d.rng.choice([0.5, 1.0, 2.0]))
    mean = float(d.rng.choice([1.5, 5.0, 12.0])) * (3 if one else 1)
    rows = []
    for i in range(items):
        z = float(d.rng.integers(0, 2))
        stop = float(d.rng.uniform(10, 30))
        rate = (
            mean
            * np.exp(0.5 * z)
            * (d.rng.gamma(1 / spread, spread) if spread else 1)
        )
        count = d.rng.poisson(rate * (stop / 20) ** power)
        x = np.sort(stop * d.rng.random(count) ** (1 / power))
        x = np.round(x, 3) + 1e-3
        dead = terminal and d.rng.random() < 0.5
        for v in x:
            rows.append((min(v, stop - 1e-3), i, 0, 0, z, stop))
        if ends or not count or terminal:
            rows.append((stop, i, 1, int(dead), z, stop))
    if not any(r[2] == 0 for r in rows):
        rows.insert(0, (1.0, 0, 0, 0, 0.0, 10.0))
    r = np.array(rows, dtype=float)
    out = {
        "x": r[:, 0] * d.unit,
        "i": r[:, 1].astype(int),
        "c": r[:, 2].astype(int),
    }
    if terminal:
        out["terminal"] = r[:, 3].astype(int)
    if Z:
        out["Z"] = r[:, 4][:, None]
    if e:
        kind = np.where(d.rng.random(len(r)) < 0.4, "b", "a").astype(object)
        out["e"] = np.where(out["c"] == 1, None, kind)
    if entry:
        first = np.array([out["x"][out["i"] == i].min() for i in range(items)])
        out["tl"] = (0.5 * first * (np.arange(items) % 2))[out["i"]]
    if cluster:
        out["cluster"] = out["i"] // 3
    return out


def one_item(d, **kwargs):
    out = events(d, one=True, **kwargs)
    return {k: v for k, v in out.items() if k != "i"}


def gaps(d):
    size = d.size + 2
    mean = np.exp(d.rng.choice([0.0, 0.1, 0.3]) * np.arange(size) / 3)
    x = np.cumsum(d.rng.exponential(mean) + 1e-3)
    return {"x": x * d.unit}


def inspections(d, Z=False, e=False):
    rows = []
    for i in range(max(2, d.size // 3)):
        z = float(d.rng.integers(0, 2))
        ages = np.unique(np.round(d.rng.uniform(1, 60, d.rng.integers(1, 6))))
        rate = 0.1 * np.exp(0.5 * z) * d.rng.choice([0.3, 1, 3])
        for age, wide in zip(ages, np.diff(np.r_[0, ages])):
            rows.append((age, i, d.rng.poisson(rate * wide), z))
    r = np.array(rows, dtype=float)
    if not r[:, 2].any():
        r[0, 2] = 1
    out = {"x": r[:, 0], "i": r[:, 1].astype(int), "n": r[:, 2]}
    if Z:
        out["Z"] = r[:, 3][:, None]
    if e:
        other = d.rng.poisson(0.7, len(r)).astype(float)
        out = {k: np.concatenate([v, v]) for k, v in out.items()}
        out["n"][len(r) :] = other
        out["e"] = np.repeat(np.array(["a", "b"], dtype=object), len(r))
    return out


def stages(d):
    size = int(d.rng.integers(3, 9))
    trials = d.rng.integers(3, 30, size)
    p = 0.95 - d.rng.uniform(0.1, 0.8) / np.arange(1, size + 1) ** 0.8
    return {"failures": trials - d.rng.binomial(trials, p), "trials": trials}


def readings(d, noise=1.0, zero=False, curve=1.0, Z=False):
    units, each = max(3, d.size // 4), int(d.rng.integers(3, 12))
    t = np.arange(0 if zero else 1, each + (0 if zero else 1)) * 10.0
    rows = []
    for i in range(units):
        slope = np.exp(d.rng.normal(0, 0.2))
        y = 5 + slope * t**curve + noise * d.rng.normal(size=t.size)
        rows.append(
            np.column_stack([t, np.maximum(y, 0.1), np.full(t.size, i)])
        )
    r = np.vstack(rows)
    out = {"x": r[:, 0], "y": np.round(r[:, 1], 3), "i": r[:, 2].astype(int)}
    if Z:
        out["Z"] = np.repeat(np.arange(units) % 2, t.size).astype(float)[
            :, None
        ]
    return {**out, "threshold": 5 + 2 * t[-1] ** curve}


def process(d, monotone, Z=False):
    units, each = max(2, d.size // 4), int(d.rng.integers(2, 12))
    t = np.r_[0, np.cumsum(d.rng.choice([5.0, 10.0], each))]
    rows = []
    for i in range(units):
        wide = np.diff(t)
        step = d.rng.gamma(0.2 * wide + 0.01, 1.0) + 1e-6
        if not monotone:
            step = 0.2 * wide + 0.5 * np.sqrt(wide) * d.rng.normal(size=each)
        rows.append(
            np.column_stack([t, np.r_[0, np.cumsum(step)], np.full(t.size, i)])
        )
    r = np.vstack(rows)
    out = {"x": r[:, 0], "y": r[:, 1], "i": r[:, 2].astype(int)}
    if Z:
        out["Z"] = np.repeat(np.arange(units) % 2, t.size).astype(float)[
            :, None
        ]
    return {**out, "threshold": 0.5 * t[-1]}


def destroyed(d):
    ages = np.repeat([10.0, 20.0, 30.0, 40.0], max(1, d.size // 4))
    y = np.exp(
        4.0
        - 0.02 * ages
        + d.rng.choice([0.05, 0.3]) * d.rng.normal(size=ages.size)
    )
    c = (d.rng.random(ages.size) < 0.4 * d.off).astype(int)
    return {"x": ages, "y": y, "c": c, "threshold": 20.0}


def pairs(d, series=2, kind=""):
    from scipy.stats import norm

    load = float(d.rng.choice([0.0, 0.4, 0.9, -0.6 if series == 2 else 0.7]))
    base = d.rng.normal(size=(d.size + 2, 1))
    sign = np.r_[1.0, np.full(series - 1, np.sign(load) or 1.0)]
    z = np.sqrt(abs(load)) * base * sign + np.sqrt(
        1 - abs(load)
    ) * d.rng.normal(size=(d.size + 2, series))
    x = 10 * (-norm.logsf(z)) ** (1 / d.shape) + 0.01
    out = {}
    if "c" in kind:
        x, out["c"] = d.censored(x)
    x = d.times(x)
    if "t" in kind:
        t = np.full((*x.shape, 2), [-np.inf, np.inf])
        late = d.rng.random(len(x)) < 0.5
        t[late, 0, 0] = 0.5 * x[late, 0]
        out["t"] = t
    if "i" in kind:
        wide = d.rng.random(x.shape) < 0.4
        out["c"] = np.where(wide, 2, 0)
        out["xl"], out["xr"] = np.where(wide, 0.8 * x, x), np.where(
            wide, 1.2 * x, x
        )
    return {"x": x, **out}


# -- the models --------------------------------------------------------------
def build():
    import surpyval as sp
    from surpyval import degradation as dg
    from surpyval import multistate as ms
    from surpyval import multivariate as mv
    from surpyval import recurrent as rc

    def fit(model, /, **options):
        return lambda d: model.fit(**d, **options)

    # nonparametric
    for est in ("Kaplan-Meier", "Nelson-Aalen", "Fleming-Harrington"):
        for w in ("", "l", "r", "lr"):
            case(
                "nonparametric",
                f"Turnbull {est} [{w}]",
                lambda d, w=w: ranges(d, w),
                fit(sp.Turnbull, turnbull_estimator=est),
            )
        case(
            "nonparametric",
            f"Turnbull {est} EM",
            ranges,
            fit(sp.Turnbull, turnbull_estimator=est, turnbull_algorithm="EM"),
        )
    for name in ("KaplanMeier", "NelsonAalen", "FlemingHarrington"):
        case("nonparametric", name, simple, fit(getattr(sp, name)))
        case(
            "nonparametric",
            f"{name} [entry]",
            lambda d: simple(d, True, True),
            fit(getattr(sp, name)),
        )
    for kind, options in (
        ("", {}),
        (" entry", {"entry": True}),
        (" ranges", {"interval": True}),
        (" ranges entry", {"interval": True, "entry": True}),
    ):
        for how in ("Nelson-Aalen", "Kaplan-Meier"):
            case(
                "nonparametric",
                f"CompetingRisks {how}{kind}",
                lambda d, o=options: causes(d, **o),
                fit(sp.CompetingRisks, how=how),
            )
    for name in ("IntervalCoxPH", "ProportionalOdds", "CoxPH"):
        for w in ("", "l"):
            if name == "CoxPH" or not w:
                case(
                    "semiparametric",
                    f"{name} ranges [{w}]",
                    lambda d, w=w: {**ranges(d, w), "Z": covariates(d)},
                    fit(getattr(sp, name)),
                )
    case(
        "semiparametric",
        "ProportionalOdds",
        lambda d: {**simple(d), "Z": covariates(d)},
        fit(sp.ProportionalOdds),
    )
    case(
        "nonparametric",
        "Dabrowska",
        lambda d: pairs(d, kind="c"),
        fit(mv.Dabrowska),
    )
    case(
        "nonparametric",
        "BivariateTurnbull",
        lambda d: pairs(d, kind="i"),
        fit(mv.BivariateTurnbull),
    )

    # competing risks
    for dist in (
        "Weibull",
        "Exponential",
        "LogNormal",
        "Gamma",
        "LogLogistic",
    ):
        for kind, options in (
            ("", {}),
            (" entry", {"entry": True}),
            (" ranges", {"interval": True}),
            (" ranges entry", {"interval": True, "entry": True}),
        ):
            case(
                "causes",
                f"ParametricCompetingRisks {dist}{kind}",
                lambda d, o=options: causes(d, **o),
                fit(sp.ParametricCompetingRisks, dist=getattr(sp, dist)),
            )
    for name in ("CompetingRisksProportionalHazards", "FineGray"):
        for entry in (False, True):
            more = {"event": "a"} if name == "FineGray" else {}
            case(
                "causes",
                name + " entry" * entry,
                lambda d, t=entry: causes(d, Z=True, entry=t),
                fit(getattr(sp, name), **more),
            )
    for model in ("WeibullPH", "WeibullAFT", "ExponentialPH", "LogNormalAFT"):
        for interval in (False, True):
            case(
                "causes",
                f"ParametricCompetingRisksRegression {model}"
                + " ranges" * interval,
                lambda d, t=interval: causes(d, Z=True, interval=t),
                fit(
                    sp.ParametricCompetingRisksRegression,
                    model=getattr(sp, model),
                ),
            )
    for dist in ("Weibull", "Exponential", "LogNormal"):
        case(
            "causes",
            f"CompetingRisksFrailty {dist}",
            lambda d: causes(d, Z=True, groups=True),
            fit(sp.CompetingRisksFrailty, distribution=getattr(sp, dist)),
        )
    case(
        "causes",
        "DiscreteTimeCompetingRisks",
        lambda d: causes(d, Z=True, count=True),
        fit(sp.DiscreteTimeCompetingRisks, baseline="log"),
    )

    # multi-state
    case("states", "MultiState", moves, fit(ms.MultiState))
    case(
        "states",
        "MultiStateProportionalHazards",
        lambda d: moves(d, Z=True),
        fit(ms.MultiStateProportionalHazards),
    )
    case(
        "states",
        "DiscreteTimeMultiState",
        lambda d: moves(d, Z=True, count=True),
        fit(ms.DiscreteTimeMultiState, baseline="log"),
    )
    for dist in ("Weibull", "Exponential", "LogNormal", "Gamma"):
        for clock in ("forward", "reset"):
            for interval in (False, True):
                case(
                    "states",
                    f"ParametricMultiState {dist} {clock}"
                    + " ranges" * interval,
                    lambda d, t=interval: moves(d, interval=t),
                    fit(
                        ms.ParametricMultiState,
                        dist=getattr(sp, dist),
                        clock=clock,
                    ),
                )
    for interval in (False, True):
        case(
            "states",
            (
                "ParametricMultiState ranges ids"
                if interval
                else "ParametricMultiState ids"
            ),
            lambda d, t=interval: moves(
                d, interval=t, ids=True, recover=False
            ),
            fit(ms.ParametricMultiState),
        )
    for model in ("WeibullPH", "WeibullAFT"):
        for clock in ("forward", "reset"):
            case(
                "states",
                f"ParametricMultiStateRegression {model} {clock}",
                lambda d: moves(d, Z=True),
                fit(
                    ms.ParametricMultiStateRegression,
                    model=getattr(sp, model),
                    clock=clock,
                ),
            )

    # recurrent events
    intensities = {
        n: getattr(rc, n)
        for n in (
            "HPP",
            "Duane",
            "CrowAMSAA",
            "CoxLewis",
            "GoelOkumoto",
            "MusaOkumoto",
            "InflectionS",
            "YamadaDelayedS",
            "RayleighDefects",
        )
    }
    intensities["SplineNHPP"] = rc.SplineNHPP(knots=1)
    intensities["ChangePoint"] = rc.ChangePoint(rc.GoelOkumoto)
    intensities["ChangePoint Duane"] = rc.ChangePoint(rc.Duane)
    for name, model in intensities.items():
        case("events", name, events, fit(model))
        case("events", f"{name} one item", one_item, fit(model))
        case(
            "events",
            f"{name} to the last failure",
            lambda d: events(d, ends=False),
            fit(model),
        )
        case(
            "events",
            f"{name} entry",
            lambda d: events(d, entry=True),
            fit(model),
        )
        if name != "HPP":
            case("events", f"{name} MSE", events, fit(model, how="MSE"))
        if name in (
            "Duane",
            "CrowAMSAA",
            "CoxLewis",
            "GoelOkumoto",
            "MusaOkumoto",
        ):
            for family in ("gamma", "lognormal"):
                case(
                    "frailty",
                    f"{name} {family} frailty",
                    lambda d: events(d, spread=0.7),
                    fit(model, frailty=family),
                )
        if name in ("Duane", "CoxLewis"):
            case(
                "frailty",
                f"{name} nested",
                lambda d: events(d, spread=0.7, cluster=True),
                fit(model, frailty="gamma", nested=True),
            )
    for name in ("GeneralizedRenewal", "GeneralizedOneRenewal", "ARA", "ARI"):
        kinds = [{}]
        if name == "GeneralizedRenewal":
            kinds = [{"kijima": "i"}, {"kijima": "ii"}]
        elif name in ("ARA", "ARI"):
            kinds = [{"m": 1}, {"m": 2}, {"m": np.inf}]
        others = (
            [{"baseline": rc.Duane}, {"baseline": rc.CoxLewis}]
            if name == "ARI"
            else [
                {"dist": sp.Exponential},
                {"dist": sp.LogNormal},
                {"dist": sp.Gamma},
            ]
        )
        for option in kinds + others:
            said = " ".join(
                f"{k}={getattr(v, 'name', v)}" for k, v in option.items()
            )
            for data, how in (
                (events, ""),
                (one_item, " one item"),
                (lambda d: events(d, ends=False), " to the last failure"),
            ):
                case(
                    "repair",
                    f"{name} {said}{how}",
                    data,
                    fit(getattr(rc, name), **option),
                )
    for name in (
        "ProportionalIntensityRenewal",
        "ProportionalIntensityG1Renewal",
        "ProportionalIntensityARA",
        "ProportionalIntensityARI",
    ):
        case(
            "repair", name, lambda d: events(d, Z=True), fit(getattr(rc, name))
        )
    case(
        "repair",
        "ProportionalIntensityRenewal ii",
        lambda d: events(d, Z=True),
        fit(rc.ProportionalIntensityRenewal, kijima="ii"),
    )
    for baseline in (
        "Duane",
        "CrowAMSAA",
        "CoxLewis",
        "GoelOkumoto",
        "MusaOkumoto",
    ):
        case(
            "events",
            f"ProportionalIntensityNHPP {baseline}",
            lambda d: events(d, Z=True),
            fit(rc.ProportionalIntensityNHPP, baseline=getattr(rc, baseline)),
        )
    for family in ("gamma", "lognormal"):
        case(
            "frailty",
            f"ProportionalIntensityNHPP {family}",
            lambda d: events(d, Z=True, spread=0.7),
            fit(rc.ProportionalIntensityNHPP, frailty=family),
        )
        case(
            "frailty",
            f"RecurrentCoxFrailty {family}",
            lambda d: events(d, Z=True, spread=0.7),
            fit(rc.RecurrentCoxFrailty, family=family),
        )
        case(
            "frailty",
            f"JointFrailty {family}",
            lambda d: events(d, Z=True, terminal=True, spread=0.7),
            fit(rc.JointFrailty, family=family),
        )
    case(
        "frailty",
        "CauseSpecificFrailty",
        lambda d: events(d, e=True, spread=0.7),
        fit(rc.CauseSpecificFrailty),
    )
    case(
        "events",
        "ProportionalIntensityHPP",
        lambda d: events(d, Z=True),
        fit(rc.ProportionalIntensityHPP),
    )
    for name in (
        "AndersenGill",
        "PrenticeWilliamsPeterson",
        "WeiLinWeissfeld",
    ):
        case(
            "events", name, lambda d: events(d, Z=True), fit(getattr(rc, name))
        )
    case(
        "events",
        "GhoshLin",
        lambda d: events(d, Z=True, terminal=True),
        fit(rc.GhoshLin),
    )
    case(
        "events",
        "TerminalMCF",
        lambda d: events(d, terminal=True),
        fit(rc.TerminalMCF),
    )
    case(
        "events",
        "NonParametricCounting",
        events,
        fit(rc.NonParametricCounting),
    )
    case(
        "events",
        "CauseSpecificMCF",
        lambda d: events(d, e=True),
        fit(rc.CauseSpecificMCF),
    )
    case(
        "events",
        "CauseSpecificNHPP",
        lambda d: events(d, e=True),
        fit(rc.CauseSpecificNHPP),
    )
    for name in (
        "CauseSpecificAndersenGill",
        "CauseSpecificProportionalIntensity",
    ):
        case(
            "events",
            name,
            lambda d: events(d, Z=True, e=True),
            fit(getattr(rc, name)),
        )
    for how in ("MLE", "pseudo"):
        case(
            "events",
            f"PanelCountMCF {how}",
            inspections,
            fit(rc.PanelCountMCF, how=how),
        )
        case(
            "events",
            f"PanelCountRegression {how}",
            lambda d: inspections(d, Z=True),
            fit(rc.PanelCountRegression, how=how),
        )
    case(
        "events",
        "CauseSpecificPanelCountMCF",
        lambda d: inspections(d, e=True),
        fit(rc.CauseSpecificPanelCountMCF),
    )
    case(
        "events",
        "CauseSpecificPanelCountRegression",
        lambda d: inspections(d, Z=True, e=True),
        fit(rc.CauseSpecificPanelCountRegression),
    )
    for name in (
        "CrowAMSAADiscrete",
        "LloydLipow",
        "GompertzGrowth",
        "ModifiedGompertzGrowth",
    ):
        case("events", name, stages, fit(getattr(rc, name)))
    case("events", "JelinskiMoranda", gaps, fit(rc.JelinskiMoranda))
    for psi in ("linear", "quadratic"):
        case(
            "events",
            f"LittlewoodVerrall {psi}",
            gaps,
            fit(rc.LittlewoodVerrall, psi=psi),
        )

    # degradation
    for path in (
        "linear",
        "quadratic",
        "exponential",
        "offset-exponential",
        "power",
        "logarithmic",
        "lloyd-lipow",
        "gompertz",
        "michaelis-menten",
        "best",
    ):
        case(
            "degradation",
            f"DegradationAnalysis {path}",
            readings,
            fit(dg.DegradationAnalysis, path=path),
        )
    for path in ("linear", "exponential"):
        case(
            "degradation",
            f"DegradationAnalysis {path} reml",
            readings,
            fit(dg.DegradationAnalysis, path=path, population_method="reml"),
        )
    for Z in (False, True):
        said = " Z" * Z
        case(
            "degradation",
            "GammaProcess" + said,
            lambda d, Z=Z: process(d, True, Z),
            fit(dg.GammaProcess),
        )
        case(
            "degradation",
            "WienerProcess" + said,
            lambda d, Z=Z: process(d, False, Z),
            fit(dg.WienerProcess),
        )
    case(
        "degradation",
        "GammaProcess resolution",
        lambda d: {**(r := process(d, True)), "y": np.round(r["y"], 1)},
        fit(dg.GammaProcess, resolution=0.1),
    )
    for dist in ("LogNormal", "Weibull", "Normal", "Gamma"):
        case(
            "degradation",
            f"DestructiveDegradation {dist}",
            destroyed,
            fit(dg.DestructiveDegradation, distribution=getattr(sp, dist)),
        )

    # copulas
    two = [sp.Weibull, sp.Weibull]
    for name in (
        "Clayton",
        "Gumbel",
        "Frank",
        "Joe",
        "AMH",
        "Gaussian",
        "StudentT",
        "Independence",
    ):
        model = getattr(mv, name)
        for kind, said in (
            ("", ""),
            ("c", " censored"),
            ("i", " ranges"),
            ("ct", " entry"),
        ):
            case(
                "copulas",
                name + said,
                lambda d, k=kind: pairs(d, kind=k),
                fit(model, margins=two),
            )
        case(
            "copulas",
            f"{name} MLE",
            lambda d: pairs(d, kind="c"),
            fit(model, margins=two, how="MLE"),
        )
    for name in ("Clayton", "Gumbel", "Frank", "Gaussian", "StudentT"):
        case(
            "copulas",
            f"{name} three",
            lambda d: pairs(d, 3, "c"),
            fit(getattr(mv, name), margins=[sp.Weibull] * 3),
        )
    case(
        "copulas",
        "Vine",
        lambda d: pairs(d, 3),
        fit(
            mv.Vine,
            margins=[sp.Weibull] * 3,
            order=[0, 1, 2],
            families=[[mv.Gaussian, mv.Clayton], [mv.Frank]],
        ),
    )
    for name in ("Clayton", "Gaussian"):
        case(
            "copulas",
            f"CopulaRegression {name}",
            lambda d: (lambda r: {**r, "Z": [covariates(d, len(r["x"]))] * 2})(
                pairs(d, kind="c")
            ),
            fit(
                mv.CopulaRegression,
                copula=getattr(mv, name),
                margins=[sp.WeibullPH] * 2,
            ),
        )


# -- a fit, and what is kept of it --------------------------------------------
class TooLong(BaseException):
    pass


def _stop(*_):
    raise TooLong


def number(model, names):
    for name in names:
        try:
            value = getattr(model, name)
            value = value() if callable(value) else value
            value = float(value)
        except Exception:
            continue
        return value
    return None


def flat(value):
    if isinstance(value, dict):
        return [k for v in value.values() for k in flat(v)]
    if isinstance(value, (list, tuple)):
        return [k for v in value for k in flat(v)]
    if hasattr(value, "params") or hasattr(value, "mcf_hat"):
        return values(value) or []
    return [float(k) for k in np.asarray(value, dtype=float).ravel()]


def values(model):
    """The numbers of a fit, for the models without a likelihood."""
    out = []
    names = ("params", "R", "mcf_hat", "beta", "CIF", "dA", "_est", "mass")
    for name in (*names, "path_param_mean", "life_model", "models"):
        try:
            out += flat(getattr(model, name))
        except Exception:
            continue
        if out and name in names:
            break
    return out[:300] or None


def curve_neg_ll(model, d):
    """The negative log-likelihood of an estimated curve on ``ranges``."""
    x, c, n = d["x"], d["c"], d["n"]
    at = np.asarray(model.x, dtype=float)
    step = np.r_[1.0, np.asarray(model.R, dtype=float)]

    def sf(t, before=False):
        return step[np.searchsorted(at, t, "left" if before else "right")]

    entry = d.get("tl", np.full(len(c), -np.inf))
    last = d.get("tr", np.full(len(c), np.inf))
    above = np.where(c == -1, sf(entry), sf(x[:, 0], False))
    above = np.where(c == 0, sf(x[:, 0], True), above)
    end = np.where(np.isfinite(last), sf(last), 0.0)
    below = np.where(c == 1, end, sf(x[:, 1]))
    with np.errstate(all="ignore"):
        return -float(np.sum(n * np.log((above - below) / (sf(entry) - end))))


def answers(model, d, limit):
    """What the fitted model answers by default: each method's numbers, or its
    error. The arguments are guesses, the same for both versions: a call that
    the model does not take is an error in both."""
    x = np.asarray(d.get("x", [1.0, 2.0]), dtype=float)
    at = float(np.median(x))
    Z = d.get("Z")
    rows = [] if Z is None else [np.asarray(Z, dtype=float)[:1]]
    names = ("cb", "cif_cb", "mcf_cb", "life_cb", "sf", "cif", "mcf")
    calls = {
        name: [([at], *rows), ([at], "a"), ([at], *rows, "a")]
        for name in names
    }
    names = ("param_cb", "mean_cb", "covariance", "aic", "bic")
    names += ("standard_errors", "summary", "theta_cb", "median_cb")
    calls |= {name: [()] for name in names}
    if hasattr(model, "param_cb"):
        # (the refusal of an unknown name lists those there are)
        try:
            model.param_cb("?")
        except Exception as error:
            known = re.findall(r"'([^']+)'", str(error).split("[")[-1])
            known = [k for k in known if len(k) < 30]
            calls["param_cb"] = [(k,) for k in known[-1:]] or [()]
    out = {}
    for name, tries in calls.items():
        if not hasattr(model, name):
            continue
        for args in tries:
            start = time.perf_counter()
            try:
                signal.alarm(limit)
                ask = getattr(model, name)
                # (a bootstrap draws the same in both versions)
                seeds = "random_state" in inspect.signature(ask).parameters
                same = {"random_state": 1} if seeds else {}
                said = {"numbers": _numbers(ask(*args, **same))}
            except TooLong:
                said = {"error": "too long", "said": ""}
            except Exception as error:
                said = told(error)
            finally:
                signal.alarm(0)
            said["time"] = round(time.perf_counter() - start, 3)
            out[name] = said
            if said.get("error") not in (
                "TypeError",
                "KeyError",
                "ValueError",
            ):
                break
    return out


def _numbers(value):
    try:
        if hasattr(value, "to_numpy"):
            value = value.select_dtypes("number").to_numpy()
        return flat(value)[:40]
    except Exception:
        return None


def told(error):
    """An error, where it was raised, and whether by a ``raise`` of ours."""
    frames = traceback.extract_tb(error.__traceback__)
    own = [f for f in frames if "/surpyval/" in f.filename][-1:]
    last = own and frames[-1] is own[0] and "raise" in (own[0].line or "")
    where = [f"{f.filename.split('/surpyval/')[-1]}:{f.lineno}" for f in own]
    return {
        "error": type(error).__name__,
        "said": str(error)[:600],
        "meant": bool(last),
        "at": where,
    }


def record(name, seed, limit, ask=False):
    group, data, fit = CASES[name]
    out = {"case": name, "group": group, "seed": seed}
    d = data(Draw(name.split(" MLE")[0], seed))
    signal.signal(signal.SIGALRM, _stop)
    start = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        signal.alarm(limit)
        try:
            model = fit(d)
            signal.alarm(0)
            out["state"] = "model"
        except TooLong:
            out["state"] = "too long"
        except Exception as error:
            signal.alarm(0)
            out.update(state="error", **told(error))
        finally:
            signal.alarm(0)
    out["time"] = round(time.perf_counter() - start, 3)
    out["warned"] = sorted(
        {f"{w.category.__name__}: {str(w.message)[:260]}" for w in caught}
    )
    if out["state"] == "model":
        signal.alarm(limit)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                out["neg_ll"] = number(model, ("neg_ll", "_neg_ll"))
                if out["neg_ll"] is None:
                    ll = number(
                        model,
                        ("loglik", "log_likelihood", "log_like", "log_lik"),
                    )
                    out["neg_ll"] = None if ll is None else -ll
                if name.startswith("Turnbull Kaplan-Meier"):
                    out["neg_ll"] = curve_neg_ll(model, d)
                verdict = getattr(model, "maximum", None)
                out["maximum"] = (
                    verdict if isinstance(verdict, str) else repr(verdict)
                )
                out["values"] = values(model)
                signal.alarm(0)
                if ask:
                    out["answers"] = answers(model, d, limit)
        except TooLong:
            out["after"] = "too long"
        finally:
            signal.alarm(0)
    return out


def run(args):
    build()
    names = [
        n for n, v in CASES.items() if not args.group or v[0] in args.group
    ]
    if args.match:
        names = [n for n in names if args.match in n]
    first, last = (int(v) for v in args.seeds.split(":"))
    jobs = [(n, s) for s in range(first, last) for n in names]
    if args.part:
        k, of = (int(v) for v in args.part.split("/"))
        jobs = jobs[k::of]
    done = set()
    if os.path.exists(args.out):
        done = {(r["case"], r["seed"]) for r in read(args.out)}
    until = time.monotonic() + args.minutes * 60
    with open(args.out, "a") as file:
        for name, seed in jobs:
            if (name, seed) in done:
                continue
            if time.monotonic() > until:
                print("stopped at the time given:", name, seed)
                return
            try:
                line = record(name, seed, args.limit, args.ask)
            except Exception as error:  # the script's own fault, not a fit's
                line = {
                    "case": name,
                    "seed": seed,
                    "state": "no data",
                    "said": repr(error),
                }
            file.write(json.dumps(line) + "\n")
            file.flush()
    print("done")


def read(path):
    with open(path) as file:
        return [json.loads(line) for line in file]


# -- the two beside each other -------------------------------------------------
def kind(warning):
    """A warning without its numbers."""
    return re.sub(r"[-+.\d]+(e[-+]?\d+)?", "#", warning)[:90]


def compare(args):
    old, new = (
        {(r["case"], r["seed"]): r for r in read(p)}
        for p in (args.old, args.new)
    )
    both = [k for k in old if k in new]
    print(f"{len(both)} fits in both")
    states = {}
    for k in both:
        pair = (old[k]["state"], new[k]["state"])
        states[pair] = states.get(pair, 0) + 1
    print(states)

    def show(title, rows):
        print(f"\n## {title}: {len(rows)}")
        for r in rows:
            print("  ", r)

    raised, meant = [], 0
    for k in both:
        a, b = old[k], new[k]
        if a["state"] == "model" and b["state"] == "error":
            if b["error"] == "NoFiniteMaximumError":
                meant += 1
                continue
            raised.append(
                (
                    *k,
                    b["error"],
                    "ours" if b["meant"] else "BARE",
                    b["at"],
                    b["said"][:200],
                    a.get("maximum"),
                )
            )
    print(f"\n0.36 returns and dev proves there is no maximum: {meant}")
    show("1. returns, then raises", raised)
    show(
        "1b. raises, then raises bare",
        [
            (*k, new[k]["error"], new[k]["at"], new[k]["said"][:160])
            for k in both
            if old[k]["state"] == new[k]["state"] == "error"
            and not new[k]["meant"]
        ],
    )
    lower = []
    for k in both:
        a, b = (r.get("neg_ll") for r in (old[k], new[k]))
        if a is None or b is None or not np.isfinite(a):
            continue
        if not np.isfinite(b) or b - a > 1e-6:
            lower.append(
                (
                    *k,
                    f"{a:.8g} -> {b:.8g}",
                    old[k]["maximum"],
                    new[k]["maximum"],
                    len(new[k]["warned"]),
                )
            )
    show("2. a lower likelihood", lower)
    moved = []
    for k in both:
        a, b = old[k], new[k]
        if a["state"] != "model" or b["state"] != "model":
            continue
        if a.get("neg_ll") is None:
            u, v = (np.array(r.get("values") or []) for r in (a, b))
            if u.size != v.size:
                moved.append((*k, f"{u.size} numbers, now {v.size}"))
            elif u.size and not np.allclose(
                u, v, rtol=1e-3, atol=1e-6, equal_nan=True
            ):
                worst = int(np.nanargmax(abs(u - v) / (abs(u) + 1e-6)))
                moved.append(
                    (
                        *k,
                        f"{u[worst]:.6g} -> {v[worst]:.6g}",
                        a["maximum"],
                        b["maximum"],
                    )
                )
    show("2b. no likelihood, and other numbers", moved)
    lost = []
    for k in both:
        a, b = old[k], new[k]
        if a["state"] != "model" or b["state"] != "model":
            continue
        gone = {kind(w) for w in a["warned"]} - {kind(w) for w in b["warned"]}
        off = any(abs(v) > 1e6 for v in b.get("values") or [])
        if gone and (b["maximum"] != "verified" or off):
            lost.append(
                (
                    *k,
                    a["maximum"],
                    b["maximum"],
                    a["neg_ll"],
                    b["neg_ll"],
                    sorted(gone),
                    len(b["warned"]),
                    (b.get("values") or [])[:4],
                )
            )
    show("3. a warning lost, not at a peak or run off", lost)
    asked = {"raises": [], "slower": [], "numbers": []}
    for k in both:
        for name, a in (old[k].get("answers") or {}).items():
            b = (new[k].get("answers") or {}).get(name)
            if b is None or "error" in a:
                continue
            if "error" in b:
                asked["raises"].append((*k, name, b, new[k]["maximum"]))
                continue
            if b["time"] > 10 and b["time"] > 3 * a["time"]:
                asked["slower"].append((*k, name, a["time"], b["time"]))
            u, v = (np.array(r.get("numbers") or []) for r in (a, b))
            same = (
                abs((old[k]["neg_ll"] or 0) - (new[k]["neg_ll"] or 0)) < 1e-6
            )
            if same and not (
                u.size == v.size
                and np.allclose(u, v, rtol=0.01, atol=1e-6, equal_nan=True)
            ):
                asked["numbers"].append(
                    (
                        *k,
                        name,
                        u[:4].tolist(),
                        v[:4].tolist(),
                        new[k]["maximum"],
                    )
                )
    show("5. an answer that raises now", asked["raises"])
    show("6. an answer that is slower", asked["slower"])
    show("7. the same fit, and other answers", asked["numbers"])
    show(
        "4. slower",
        [
            (*k, old[k]["time"], new[k]["time"], new[k]["state"])
            for k in both
            if new[k]["time"] > 10 and new[k]["time"] > 3 * old[k]["time"]
        ],
    )
    show(
        "no data (the script's fault)",
        [
            (*k, new[k]["said"][:200])
            for k in both
            if new[k]["state"] == "no data"
        ],
    )


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="what", required=True)
    one = sub.add_parser("run")
    one.add_argument("out")
    one.add_argument("--group", nargs="*")
    one.add_argument("--match", default="")
    one.add_argument("--seeds", default="0:20")
    one.add_argument("--limit", type=int, default=90)
    one.add_argument("--minutes", type=float, default=28)
    one.add_argument("--part", default="")
    one.add_argument("--ask", action="store_true")  # the bounds too
    two = sub.add_parser("compare")
    two.add_argument("old")
    two.add_argument("new")
    args = parser.parse_args()
    (run if args.what == "run" else compare)(args)


if __name__ == "__main__":
    sys.exit(main())
