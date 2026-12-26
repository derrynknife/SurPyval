"""Which scale the bands of the additive hazards models should be on.

``AalenAdditive.cb``, ``CoxAalen.cb`` and ``AdditiveHazards.cb`` give Wald
bounds of the survival on the log-log scale. An earlier simulation, of one
unit of low hazard, had the 95% band hold the truth in 74% to 82% of samples
where one on the plain scale held it in 94% to 98%. This study decides the
default. Everything below was written, and committed, before its first run.

The scales are those of ``survival_bounds``: ``"log-log"`` (``log H +- z se /
H``), ``"log"`` (``H +- z se``) and ``"plain"`` (``S +- z S se``), ``H`` the
predicted cumulative hazard, ``S = exp(-H)`` and ``se`` the model's own
standard error of ``H``.

Design
------
- *Models*: ``AalenAdditive``; ``CoxAalen`` with, beside the additive
  covariate, a standard normal covariate that multiplies the hazard by
  ``exp(0.5 u)``, asked at ``u = 0``; ``AdditiveHazards`` (Lin and Ying).
- *Units*: of constant hazard 0.05 (low), 0.25 (middle) and 1 (high).
- *Two arms*, half of the units in each. Two samples: hazards 0.05 and 1,
  which gives the low and the high unit, and 0.25 and 1, for the middle one.
- *One continuous covariate*, uniform on (0, 1), with hazard ``0.05 + 0.95
  z``: the units at ``z`` = 0, 0.2105 and 1.
- ``N`` = 50 and 200 units, censored uniformly on ``(0, end)``, the ``end``
  that censors 30% of them on average.
- *Ages*, for each unit: those by which 10%, 30%, 60% and 90% of the observed
  failures of its group have happened, on average. The group is the unit's
  arm, or the third of the units nearest to it in the covariate.
  (Worked out for a multiplier of 1, and used for ``CoxAalen`` too.)
- 2,000 samples of each design and ``N``, replicate ``r`` of design ``d``
  from ``default_rng([20261226, d, N, r])``; the three models are fitted to
  the same samples (``CoxAalen``'s have the second covariate, and lives of
  their own, from the same seed with a 1 added at its end).
- Two-sided 95% bounds, and each one-sided 95% bound.

A sample in which the fit stopped before the age has no band there; it is
left out of that cell, and the share of such samples is given. A cell with a
band in fewer than half of the samples is shown and not judged. (A coverage
of a method that says that it does not know is that of the answers it gives.)

Rule
----
A *cell* is a model, a design, an ``N``, a unit, an age and a side
(two-sided, lower, upper). The cells judged are those whose group has 5
expected failures or more by the age. For each scale take the lowest coverage
over all the cells judged, for the three models together.

A scale whose lowest coverage is higher than log-log's by 0.03 or more
becomes the default of the three models, unless its mean width (of the
two-sided bands, cut to 0 to 1) is above 1.5 times log-log's, over the cells
judged where both cover 0.93 or more two-sided: the mean of the one's widths
over those cells against the mean of the other's. If two scales pass, the one
with the higher lowest coverage does. Otherwise log-log stays, and the docs
get a paragraph on units of low hazard.

    python scripts/studies/additive_band_scale.py [samples]

prints every cell and the verdict, and writes them to
``scripts/studies/additive_band_scale.txt`` when it runs all 2,000 samples.

Result
------
(Run once, on 25 Dec 2026; five minutes on four cores.) 89 of the 144 ages
are judged. Lowest coverage: log-log 0.779, log 0.874, plain 0.827; the mean
width of log is 1.05 times log-log's, that of plain 1.01. The rule's answer is
``"log"``. What it does not weigh: log-log falls short in one kind of cell
only, the unit of hazard 0.05 at the edge of the continuous covariate (12
ages: 0.850 two-sided, 0.810 for the upper bound of the survival). At the
other 77 ages it covers 0.954, and 0.958 for the lower bound, where log covers
0.937 and 0.915.

The rule's answer was set aside, these results seen, for that reason: a
reliability is read from the lower bound, and ``"log"`` took it below 0.93 at
60 of the 77. ``additive_band_scale_2.py`` and ``additive_band_scale_3.py`` are
what followed.
"""

import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.stats import norm

import surpyval as sp
from surpyval.univariate.regression.proportional_hazards._curve_variance import (  # noqa: E501
    survival_bounds,
)

SEED, SAMPLES = 20261226, 2000
SCALES = ("log-log", "log", "plain")
SIDES = ("two-sided", "lower", "upper")
MODELS = ("AalenAdditive", "CoxAalen", "AdditiveHazards")
HAZARD = {"low": 0.05, "middle": 0.25, "high": 1.0}
SHARES = (0.1, 0.3, 0.6, 0.9)
#: The number of a design, its name, and the units asked about in it.
DESIGNS = (
    (0, "two arms", 0.05, ("low", "high")),
    (1, "two arms", 0.25, ("middle",)),
    (2, "continuous", 0.05, ("low", "middle", "high")),
)
MULTIPLIES = 0.5


def covariate(design: int, unit: str) -> float:
    """The additive covariate of ``unit``."""
    if DESIGNS[design][1] == "two arms":
        return float(unit == "high")
    return (HAZARD[unit] - 0.05) / 0.95


def hazard(design: int, z):
    low = DESIGNS[design][2]
    return low + (1.0 - low) * z


def over(design: int, unit: "str | None", value) -> float:
    """The mean of ``value(hazard)`` over the units of a design, or over
    those of the group of ``unit``."""
    if DESIGNS[design][1] == "two arms":
        if unit is not None:
            return value(HAZARD[unit])
        return (value(hazard(design, 0.0)) + value(1.0)) / 2
    lo, hi = 0.0, 1.0
    if unit is not None:
        # (the third of the units nearest to it)
        z = covariate(design, unit)
        lo = min(max(z - 1 / 6, 0.0), 2 / 3)
        hi = lo + 1 / 3
    return quad(lambda z: value(hazard(design, z)), lo, hi)[0] / (hi - lo)


def failed(h: float, t: float, end: float) -> float:
    """The chance that a unit of hazard ``h`` is seen to fail by ``t``."""
    t = min(t, end)
    e = np.exp(-h * t)
    return (1 - e) - (1 - e * (1 + h * t)) / (h * end)


def end_of(design: int) -> float:
    """The end of the censoring times that censors 30% of the units."""
    return brentq(
        lambda end: over(design, None, lambda h: failed(h, end, end)) - 0.7,
        0.1,
        1e4,
    )


def ages(design: int, unit: str) -> np.ndarray:
    end = end_of(design)

    def share(t):
        return over(design, unit, lambda h: failed(h, t, end))

    return np.array(
        [brentq(lambda t: share(t) - s * share(end), 0, end) for s in SHARES]
    )


def expected(design: int, unit: str, N: int) -> np.ndarray:
    """The expected failures of the unit's group by each age."""
    end = end_of(design)
    size = N / (2 if DESIGNS[design][1] == "two arms" else 3)
    return size * np.array(
        [
            over(design, unit, lambda h: failed(h, t, end))
            for t in ages(design, unit)
        ]
    )


def estimate(name: str, x, z, u, c, t, at):
    """The predicted ``H`` and its standard error at ``t`` for a unit of
    covariate ``at``, as the model's ``cb`` takes them."""
    if name == "AdditiveHazards":
        model = sp.AdditiveHazards.fit(x, z, c=c)
        H, se = model._hazard_with_se(t, np.full((t.size, 1), at))
        past = t > model.x[-1]
        return np.where(past, np.nan, H), np.where(past, np.nan, se)
    if name == "AalenAdditive":
        model = sp.AalenAdditive.fit(x, z, c=c)
        H, _, rows, _ = model._cumulative_hazard(t, [[at]])
        return H, model._H_se(t, rows)
    model = sp.CoxAalen.fit(x, np.c_[z, u], c=c, additive=[0])
    H, est, X, Zm, _, risk = model._cumulative_hazard(t, [[at, 0.0]])
    return H, model._H_se(t, X, Zm, est, risk)


def replicate(job):
    """For a sample, ``{(model, unit): (H, se)}``."""
    warnings.simplefilter("ignore")
    design, N, r, ends, asked = job
    out = {}
    for name in MODELS:
        cox = name == "CoxAalen"
        rng = np.random.default_rng([SEED, design, N, r] + [1] * cox)
        if DESIGNS[design][1] == "two arms":
            z = np.repeat([0.0, 1.0], N // 2)
        else:
            z = rng.random(N)
        u = rng.normal(size=N)
        h = hazard(design, z) * (np.exp(MULTIPLIES * u) if cox else 1.0)
        life, censored = rng.exponential(1 / h), rng.uniform(0, ends, N)
        x, c = np.minimum(life, censored), (life > censored).astype(int)
        for unit, t in asked.items():
            try:
                found = estimate(name, x, z, u, c, t, covariate(design, unit))
            except ValueError:
                found = np.full((2, t.size), np.nan)
            out[name, unit] = np.array(found)
    return out


def bounds(H, se, scale: str, side: str):
    """The bounds of the survival on ``scale``, both ends (1 or 0 where the
    side has none)."""
    z = norm.isf(0.025 if side == "two-sided" else 0.05)
    lo, hi = survival_bounds(H, se, z, scale)
    low, high = np.exp(-hi), np.exp(-lo)
    if side == "lower":
        high = np.ones_like(high)
    elif side == "upper":
        low = np.zeros_like(low)
    gone = np.isnan(H) | np.isnan(se)
    return np.where(gone, np.nan, low), np.where(gone, np.nan, high)


def run(samples: int) -> list:
    """The cells: ``(model, design, N, unit, age, expected failures, share
    without a band, {(scale, side): coverage}, {scale: width})``."""
    cells = []
    with ProcessPoolExecutor() as pool:
        for design, name, _, units in DESIGNS:
            end = end_of(design)
            asked = {unit: ages(design, unit) for unit in units}
            for N in (50, 200):
                jobs = [(design, N, r, end, asked) for r in range(samples)]
                found = list(pool.map(replicate, jobs, chunksize=25))
                for model in MODELS:
                    for unit in units:
                        H, se = np.stack(
                            [f[model, unit] for f in found], axis=1
                        )
                        truth = np.exp(-HAZARD[unit] * asked[unit])
                        there = ~(np.isnan(H) | np.isnan(se))
                        cover, width = {}, {}
                        for scale in SCALES:
                            for side in SIDES:
                                low, high = bounds(H, se, scale, side)
                                holds = (low <= truth) & (truth <= high)
                                cover[scale, side] = holds.sum(
                                    axis=0
                                ) / there.sum(axis=0)
                                if side == "two-sided":
                                    wide = np.clip(high, 0, 1) - np.clip(
                                        low, 0, 1
                                    )
                                    width[scale] = np.nanmean(wide, axis=0)
                        count = expected(design, unit, N)
                        for k, t in enumerate(asked[unit]):
                            cells.append(
                                (
                                    model,
                                    name,
                                    N,
                                    unit,
                                    t,
                                    count[k],
                                    1 - there[:, k].mean(),
                                    {key: v[k] for key, v in cover.items()},
                                    {key: v[k] for key, v in width.items()},
                                )
                            )
    return cells


def judged(cell) -> bool:
    return cell[5] >= 5 and cell[6] <= 0.5


def verdict(cells: list) -> list:
    """The lines of the rule's answer."""
    used = [cell for cell in cells if judged(cell)]
    lines = [f"{len(used)} of {len(cells)} ages judged, 3 sides each"]
    least, ratio = {}, {}
    for scale in SCALES:
        value, cell, side = min(
            (
                (cell[7][scale, side], cell, side)
                for cell in used
                for side in SIDES
            ),
            key=lambda v: v[0],
        )
        least[scale] = value
        lines.append(
            f"lowest coverage, {scale}: {value:.3f} ({cell[0]}, {cell[1]}, "
            f"N={cell[2]}, {cell[3]}, age {cell[4]:.3g}, {side})"
        )
    for scale in SCALES[1:]:
        both = [
            cell
            for cell in used
            if min(cell[7][s, "two-sided"] for s in ("log-log", scale)) >= 0.93
        ]
        if both:
            ratio[scale] = np.mean([c[8][scale] for c in both]) / np.mean(
                [c[8]["log-log"] for c in both]
            )
            lines.append(
                f"mean width, {scale} over log-log: {ratio[scale]:.3f} "
                f"({len(both)} ages where both cover 0.93 or more)"
            )
        else:
            ratio[scale] = 0.0
            lines.append(f"mean width, {scale}: no age where both cover 0.93")
    passed = [
        scale
        for scale in SCALES[1:]
        if least[scale] >= least["log-log"] + 0.03 and ratio[scale] <= 1.5
    ]
    best = max(passed, key=lambda s: least[s]) if passed else "log-log"
    lines.append(f"the default by the rule: {best}")
    return lines


def table(cells: list) -> list:
    head = (
        "model           design      N   unit   age     failures no band | "
        "two-sided: loglog  log   plain | lower: loglog  log   plain | "
        "upper: loglog  log   plain | width: loglog  log   plain"
    )
    lines = [head]
    for cell in cells:
        model, design, N, unit, t, count, none, cover, width = cell
        parts = [
            f"{model:15s} {design:10s} {N:3d}  {unit:6s} {t:7.3f} {count:7.1f}"
            f"{' ' if judged(cell) else '*'} {none:6.3f} "
        ]
        for side, pad in zip(SIDES, (11, 7, 7)):
            parts.append(
                " " * pad
                + " ".join(f"{cover[scale, side]:.3f}" for scale in SCALES)
            )
        parts.append(
            " " * 7 + " ".join(f"{width[scale]:.3f}" for scale in SCALES)
        )
        lines.append(" | ".join(parts))
    lines.append("(* not judged: fewer than 5 failures expected by the age)")
    return lines


if __name__ == "__main__":
    count = int(sys.argv[1]) if len(sys.argv) > 1 else SAMPLES
    results = run(count)
    text = "\n".join(table(results) + [""] + verdict(results)) + "\n"
    print(text)
    if count == SAMPLES:
        Path(__file__).with_suffix(".txt").write_text(text)
