"""Which scale the bands of the additive hazards models should be on: the
second study.

The first (``additive_band_scale.py``) compared the log-log, log and plain
scales by a rule fixed before its run, and the rule picked ``"log"``. That was
set aside after its results were seen, because the rule did not weigh the
one-sided lower bound of the survival, the one that a reliability is read
from: ``"log"`` took it from 0.958 to 0.915 on average at the 77 of 89 ages
where log-log is right, and below 0.93 at 60 of them. Log-log falls short in
one kind of cell only, a unit of low hazard at the edge of a continuous
covariate, and there at the upper end of the survival.

So a fourth scale is tried, thought of from those results: ``"mixed"``, the
lower end of the survival by log-log and the upper end by log. They cannot
judge it, and this study does, with other seeds and with one design more.
Everything below, the fallback included, was written and committed before its
first run.

Design
------
The three designs of the first study, its units, ages, sides and numbers of
units, from ``default_rng([20261227, d, N, r])``. And a fourth, that nobody
had seen results for:

- cumulative hazard ``(t / 4)^2 + 0.4 arm t + 0.4 z t``: a Weibull baseline of
  shape 2, an arm (half of the units) and a covariate uniform on (0, 1), both
  with an effect constant in time, so that all three models are right;
  ``CoxAalen`` has both additive, and the normal covariate as before;
- ``N`` = 100; units at (arm, z) = (0, 0), (0, 0.5) and (1, 1): low, middle
  and high; a unit's group is the half of its arm nearest to it in ``z``;
- censored uniformly on ``(0, end)``, 30% on average, and the ages chosen as
  in the first study.

2,000 samples of each design and ``N``.

Rule
----
The cells and which of them are judged are as in the first study, over the
four designs and three models together. ``"mixed"`` becomes the default of
the three models if all of these hold:

1. its lowest coverage over the cells judged is above log-log's and above
   log's;
2. on each of the three sides it has no more ages with a coverage below 0.93
   than log-log has, and no more than log has; and over the three sides
   together fewer than each of them;
3. the mean width of its two-sided bands is at most 1.5 times log-log's, over
   the ages judged where both cover 0.93 or more two-sided.

If not, log-log stays the default (not ``"log"``), and the docs get a
paragraph on units of low hazard. ``"log"`` and ``"plain"`` are shown beside
them and are no candidates.

    python scripts/studies/additive_band_scale_2.py [samples]

prints every cell and the verdict, and writes them to
``scripts/studies/additive_band_scale_2.txt`` when it runs all 2,000 samples.

Result
------
(Run once, on 25 Dec 2026; a minute on four cores.) 110 of the 180 ages are
judged. Lowest coverage: mixed 0.925, log-log 0.775, log 0.867; ages below 0.93
over the three sides: 1, 40 and 97; mixed is 1.18 times as wide as log-log. The
rule's answer is ``"mixed"``. As ``1 - u <= exp(-u)`` and ``1 + u <= exp(u)``,
its band holds those of log and log-log, so the rule's first two parts could
not fail: what was judged is the width. And none of this shows that where the
estimate is just above 0 its lower end is 0: ``additive_band_scale_3.py``.
"""

import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import additive_band_scale as first
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq

import surpyval as sp

SEED, SAMPLES = 20261227, 2000
SCALES = (*first.SCALES, "mixed")
SIDES, MODELS = first.SIDES, first.MODELS
#: The fourth design: its number, its effects and the units asked about.
FOURTH, EFFECT, SHAPE_SCALE = 3, 0.4, 4.0
UNITS = {"low": (0.0, 0.0), "middle": (0.0, 0.5), "high": (1.0, 1.0)}


def cumulative(arm, z, t):
    return (t / SHAPE_SCALE) ** 2 + EFFECT * (arm + z) * t


def failed(arm: float, z: float, t: float, end: float) -> float:
    """The chance that a unit is seen to fail by ``t``: before a censoring
    time uniform on ``(0, end)``."""

    def density(s):
        rate = 2 * s / SHAPE_SCALE**2 + EFFECT * (arm + z)
        return rate * np.exp(-cumulative(arm, z, s)) * (1 - s / end)

    return quad(density, 0, min(t, end))[0]


def over(unit: "str | None", value) -> float:
    """The mean of ``value(arm, z)`` over all units, or over the group of
    ``unit``: the half of its arm nearest to it in ``z``."""
    if unit is None:
        return (
            quad(lambda z: value(0.0, z), 0, 1)[0]
            + quad(lambda z: value(1.0, z), 0, 1)[0]
        ) / 2
    arm, z = UNITS[unit]
    lo = min(max(z - 0.25, 0.0), 0.5)
    return quad(lambda v: value(arm, v), lo, lo + 0.5)[0] / 0.5


def fourth_design() -> tuple:
    """``(end, {unit: ages}, {unit: expected failures of its group})``."""
    end = brentq(
        lambda e: over(None, lambda a, z: failed(a, z, e, e)) - 0.7, 1, 100
    )
    ages, counts = {}, {}
    for unit in UNITS:

        def share(t, unit=unit):
            return over(unit, lambda a, z: failed(a, z, t, end))

        ages[unit] = np.array(
            [
                brentq(lambda t: share(t) - s * share(end), 0, end)
                for s in first.SHARES
            ]
        )
        counts[unit] = 25 * np.array([share(t) for t in ages[unit]])
    return end, ages, counts


def fourth(name, rng, N, end):
    """``(x, z, u, c)`` of a sample of the fourth design."""
    arm, z = np.repeat([0.0, 1.0], N // 2), rng.random(N)
    u = rng.normal(size=N)
    times = np.exp(first.MULTIPLIES * u) if name == "CoxAalen" else np.ones(N)
    a, E = EFFECT * (arm + z), rng.exponential(size=N) / times
    # (the root of cumulative(arm, z, t) = E)
    k = SHAPE_SCALE**2 / 2
    life = k * (np.sqrt(a**2 + 2 * E / k) - a)
    censored = rng.uniform(0, end, N)
    x, c = np.minimum(life, censored), (life > censored).astype(int)
    return x, np.c_[arm, z], u, c


def earlier(name, rng, design, N, end):
    """``(x, z, u, c)`` of a sample of a design of the first study."""
    if first.DESIGNS[design][1] == "two arms":
        z = np.repeat([0.0, 1.0], N // 2)
    else:
        z = rng.random(N)
    u = rng.normal(size=N)
    cox = name == "CoxAalen"
    h = first.hazard(design, z) * (
        np.exp(first.MULTIPLIES * u) if cox else 1.0
    )
    life, censored = rng.exponential(1 / h), rng.uniform(0, end, N)
    x, c = np.minimum(life, censored), (life > censored).astype(int)
    return x, z[:, None], u, c


def estimate(name, x, Z, u, c, t, at):
    """The predicted ``H`` and its standard error at ``t`` for a unit of
    covariates ``at``, as the model's ``cb`` takes them."""
    if name == "AdditiveHazards":
        model = sp.AdditiveHazards.fit(x, Z, c=c)
        H, se = model._hazard_with_se(t, np.tile(at, (t.size, 1)))
        past = t > model.x[-1]
        return np.where(past, np.nan, H), np.where(past, np.nan, se)
    if name == "AalenAdditive":
        model = sp.AalenAdditive.fit(x, Z, c=c)
        H, _, rows, _ = model._cumulative_hazard(t, [at])
        return H, model._H_se(t, rows)
    added = list(range(Z.shape[1]))
    model = sp.CoxAalen.fit(x, np.c_[Z, u], c=c, additive=added)
    H, est, X, Zm, _, risk = model._cumulative_hazard(t, [[*at, 0.0]])
    return H, model._H_se(t, X, Zm, est, risk)


def replicate(job):
    """For a sample, ``{(model, unit): (H, se)}``."""
    warnings.simplefilter("ignore")
    design, N, r, end, asked = job
    out = {}
    for name in MODELS:
        extra = [1] if name == "CoxAalen" else []
        rng = np.random.default_rng([SEED, design, N, r, *extra])
        if design == FOURTH:
            x, Z, u, c = fourth(name, rng, N, end)
        else:
            x, Z, u, c = earlier(name, rng, design, N, end)
        for unit, (t, at) in asked.items():
            try:
                found = estimate(name, x, Z, u, c, t, at)
            except ValueError:
                found = np.full((2, t.size), np.nan)
            out[name, unit] = np.array(found)
    return out


def bounds(H, se, scale, side):
    """The bounds of the survival on ``scale``."""
    if scale != "mixed":
        return first.bounds(H, se, scale, side)
    low = first.bounds(H, se, "log-log", side)[0]
    return low, first.bounds(H, se, "log", side)[1]


def studied() -> list:
    """``(design, name, N, end, {unit: (ages, covariates)}, {unit: true
    survival}, {unit: expected failures})`` for each design and ``N``."""
    out = []
    for design, name, _, units in first.DESIGNS:
        ages = {unit: first.ages(design, unit) for unit in units}
        asked = {
            unit: (ages[unit], [first.covariate(design, unit)])
            for unit in units
        }
        truth = {u: np.exp(-first.HAZARD[u] * ages[u]) for u in units}
        for N in (50, 200):
            count = {u: first.expected(design, u, N) for u in units}
            end = first.end_of(design)
            out.append((design, name, N, end, asked, truth, count))
    end, ages, count = fourth_design()
    asked = {unit: (ages[unit], list(UNITS[unit])) for unit in UNITS}
    truth = {u: np.exp(-cumulative(*UNITS[u], ages[u])) for u in UNITS}
    out.append((FOURTH, "Weibull", 100, end, asked, truth, count))
    return out


def run(samples: int) -> list:
    """The cells, as ``additive_band_scale.run`` gives them."""
    cells = []
    with ProcessPoolExecutor() as pool:
        for design, name, N, end, asked, truth, count in studied():
            jobs = [(design, N, r, end, asked) for r in range(samples)]
            found = list(pool.map(replicate, jobs, chunksize=25))
            for model in MODELS:
                for unit, (ages, _) in asked.items():
                    H, se = np.stack([f[model, unit] for f in found], axis=1)
                    there = ~(np.isnan(H) | np.isnan(se))
                    given = np.maximum(there.sum(axis=0), 1)
                    cover, width = {}, {}
                    for scale in SCALES:
                        for side in SIDES:
                            low, high = bounds(H, se, scale, side)
                            holds = (low <= truth[unit]) & (
                                truth[unit] <= high
                            )
                            cover[scale, side] = holds.sum(axis=0) / given
                            if side == "two-sided":
                                wide = np.where(there, high - low, 0.0)
                                width[scale] = wide.sum(axis=0) / given
                    for k, t in enumerate(ages):
                        cells.append(
                            (
                                model,
                                name,
                                N,
                                unit,
                                t,
                                count[unit][k],
                                1 - there[:, k].mean(),
                                {key: v[k] for key, v in cover.items()},
                                {key: v[k] for key, v in width.items()},
                            )
                        )
    return cells


def verdict(cells: list) -> list:
    """The lines of the rule's answer."""
    used = [cell for cell in cells if first.judged(cell)]
    lines = [f"{len(used)} of {len(cells)} ages judged, 3 sides each"]
    least, short = {}, {}
    for scale in SCALES:
        value, cell, side = min(
            ((c[7][scale, side], c, side) for c in used for side in SIDES),
            key=lambda v: v[0],
        )
        least[scale] = value
        short[scale] = [
            sum(c[7][scale, side] < 0.93 for c in used) for side in SIDES
        ]
        means = [np.mean([c[7][scale, side] for c in used]) for side in SIDES]
        lines.append(
            f"{scale:8s} lowest coverage {value:.3f} ({cell[0]}, {cell[1]}, "
            f"N={cell[2]}, {cell[3]}, age {cell[4]:.3g}, {side}); ages below "
            "0.93: "
            + ", ".join(f"{s} {k}" for s, k in zip(SIDES, short[scale]))
            + f", in all {sum(short[scale])}; mean coverage: "
            + ", ".join(f"{s} {m:.3f}" for s, m in zip(SIDES, means))
        )
    both = [
        c
        for c in used
        if min(c[7][s, "two-sided"] for s in ("log-log", "mixed")) >= 0.93
    ]
    ratio = np.mean([c[8]["mixed"] for c in both]) / np.mean(
        [c[8]["log-log"] for c in both]
    )
    lines.append(
        f"mean width, mixed over log-log: {ratio:.3f} ({len(both)} ages "
        "where both cover 0.93 or more)"
    )
    others = ("log-log", "log")
    asked = {
        "1. its lowest coverage is above theirs": all(
            least["mixed"] > least[s] for s in others
        ),
        "2. no more ages below 0.93 on each side, and fewer in all": all(
            all(m <= k for m, k in zip(short["mixed"], short[s]))
            and sum(short["mixed"]) < sum(short[s])
            for s in others
        ),
        "3. its mean width is at most 1.5 times log-log's": ratio <= 1.5,
    }
    lines += [f"{name}: {'yes' if v else 'no'}" for name, v in asked.items()]
    best = "mixed" if all(asked.values()) else "log-log"
    lines.append(f"the default by the rule: {best}")
    return lines


def table(cells: list) -> list:
    names = "log-log  log   plain mixed"
    lines = [
        f"{'model':15s} {'design':10s} {'N':>3s}  {'unit':6s} {'age':>7s} "
        f"{'failures':>8s} {'no band':>7s} | two-sided: {names} | "
        f"lower:     {names} | upper:     {names} | width:     {names}"
    ]
    for cell in cells:
        model, design, N, unit, t, count, none, cover, width = cell
        parts = [
            f"{model:15s} {design:10s} {N:3d}  {unit:6s} {t:7.3f} "
            f"{count:7.1f}{' ' if first.judged(cell) else '*'} {none:7.3f}"
        ]
        for side in SIDES:
            values = " ".join(f"{cover[s, side]:6.3f}" for s in SCALES)
            parts.append(" " * 10 + values)
        parts.append(" " * 10 + " ".join(f"{width[s]:6.3f}" for s in SCALES))
        lines.append(" | ".join(parts))
    lines.append(
        "(* not judged: fewer than 5 failures expected by the age, or no band "
        "in more than half of the samples)"
    )
    return lines


if __name__ == "__main__":
    count = int(sys.argv[1]) if len(sys.argv) > 1 else SAMPLES
    results = run(count)
    text = "\n".join(table(results) + [""] + verdict(results)) + "\n"
    print(text)
    if count == SAMPLES:
        Path(__file__).with_suffix(".txt").write_text(text)
