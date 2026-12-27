"""Which scale the bands of the additive hazards models should be on: the
third study.

The second (``additive_band_scale_2.py``) picked ``"mixed"`` by its rule: the
lower end of the survival by log-log and the upper end by log. Its lower end
has a fault that no coverage shows. ``H exp(z se / H)`` is least at ``H = z
se`` and grows without limit as ``H`` falls to 0, so where the estimate is just
above 0 the band is empty of news: the survival is somewhere in [0, 1]. (In
Aalen's model of 20 units, with an estimate of 0.985, one time after a band of
[0.937, 1] at an estimate of 1.) A quantile's lower end is read from the same
curve, and is then the first failure or so. Such a band holds the truth and
says nothing.

Two scales are added that end this, both with ``"mixed"``'s upper end:

- ``"joined"``: the upper end of ``H`` is log-log's while ``se <= H``, and ``H
  + se (e^z - 1)`` where ``H`` is less; the two meet at ``H = se``.
- ``"held"``: it is log-log's while ``z se <= H``, and ``e z se`` where ``H``
  is less, the least that log-log's formula gives for this ``se``. Unlike
  the others with log-log's formula, its upper end of ``H`` never rises when
  the estimate falls, and it is never below log's.

At an estimate of 0 both take the value that they come to there, ``se (e^z -
1)`` and ``e z se``, where ``"log-log"`` and ``"mixed"`` have log's ``z se``.
This was settled on the first study's samples: where the estimate was 0 with a
standard error (3,374 answers), the truth was below ``z se`` in 0.870
(``AalenAdditive``), 0.856 (``CoxAalen``) and 0.963 (``AdditiveHazards``) of
them, below ``se (e^z - 1)`` in 0.960, 0.940 and 1, and below ``e z se`` in
0.948, 0.930 and 1.

Everything here, the fallback included, was written and committed before the
first run. No longer does a candidate hold log-log's band by construction, so
the rule's first two parts can refuse one.

Design
------
The four designs of the second study, its units, ages, sides and numbers of
units, from ``default_rng([20261228, d, N, r])``. And a fifth:

- a covariate of three levels, 0, 1 and 2, drawn for each unit with equal
  chances, of hazard 0.05, 0.5 and 0.95, no censoring, ``N`` = 100; for
  ``CoxAalen`` the normal covariate beside it multiplies by ``exp(0.7 u)``;
- the units asked about are the levels (low, middle and high), and the ages
  those by which 10%, 30%, 60% and 90% of such units have failed.

2,000 samples of each design and ``N``.

Two measures beside the coverage and the width:

- *empty bands*: over all the units asked about, at every time of the fitted
  curve of every sample (the units' observed times, up to where the fit
  stopped), the predictions with an estimated survival above 0.9; and the
  share of them whose two-sided 95% band has a lower end below 0.01.
- *the median life*, in the fifth design, by ``CoxAalen``: how often the
  two-sided 95% interval that ``quantile_cb(0.5)`` reads from the band holds
  the true median, and the median over the samples of its lower end as a share
  of the true median. (An end that the curve does not reach is open: a lower
  end is then the last time of the curve.) It is shown and not judged.

Rule
----
The cells and which of them are judged are as in the first study, over the
five designs and three models together. ``"mixed"``, ``"joined"`` and
``"held"`` are the candidates. One passes if

1. its lowest coverage over the cells judged is above log-log's and above
   log's;
2. on each of the three sides it has no more ages with a coverage below 0.93
   than log-log has, and no more than log has; and over the three sides
   together fewer than each of them;
3. the mean width of its two-sided bands is at most 1.5 times log-log's, over
   the ages judged where both cover 0.93 or more two-sided;
4. fewer than 1% of its bands are empty, in each of the three models.

Of those that pass, the one with the smallest share of empty bands over the
three models together becomes the default; if two are equal, the one with the
narrower bands on average over the ages judged. If none passes, the default is
log-log with the lower end of ``"joined"``, and the docs get a paragraph on
units of low hazard.

    python scripts/studies/additive_band_scale_3.py [samples]

prints every cell and the verdict, and writes them to
``scripts/studies/additive_band_scale_3.txt`` when it runs all 2,000 samples.

Result
------
(Run once, on 25 Dec 2026; a minute on four cores.) 132 of the 216 ages are
judged. The bands of ``"mixed"`` and log-log are empty in 8.6% of the
predictions above 0.9, those of ``"joined"`` in 0.01% and those of ``"held"``
in less, so ``"mixed"`` fails the fourth part and the others pass all four.
Ages below 0.93 over the three sides: held 8, joined 7, mixed 5, log-log 44,
log 124; lowest coverage 0.916 for the three candidates, 0.783 and 0.865; width
over log-log's 1.16, 1.17 and 1.17. The lower end of the low unit's median life
is 0.48 of the truth in the middle sample by ``"held"``, and 0.03 by
``"mixed"``. The rule's answer is ``"held"``, by the share of empty bands: it
is what ``bound_type="mixed"`` is in the package, where the ``"mixed"`` of the
table has never been.
"""

import sys
import warnings
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import additive_band_scale as first
import additive_band_scale_2 as second
import numpy as np
from scipy.stats import norm

import surpyval as sp

SEED, SAMPLES = 20261228, 2000
CANDIDATES = ("mixed", "joined", "held")
SCALES = (*first.SCALES, *CANDIDATES)
SIDES, MODELS = first.SIDES, first.MODELS
#: The fifth design: its number, the hazard of each level and the multiplier.
FIFTH, LEVELS, MULTIPLIES = 4, (0.05, 0.5, 0.95), 0.7
UNITS = {"low": 0, "middle": 1, "high": 2}


def fifth(name, rng, N):
    """``(x, z, u, c)`` of a sample of the fifth design."""
    level, u = rng.integers(0, 3, N), rng.normal(size=N)
    times = np.exp(MULTIPLIES * u) if name == "CoxAalen" else np.ones(N)
    x = rng.exponential(size=N) / (np.array(LEVELS)[level] * times)
    return x, level[:, None].astype(float), u, np.zeros(N, dtype=int)


def studied() -> list:
    """The second study's, with the fifth design."""
    ages = {
        unit: -np.log1p(-np.array(first.SHARES)) / LEVELS[k]
        for unit, k in UNITS.items()
    }
    asked = {unit: (ages[unit], [float(k)]) for unit, k in UNITS.items()}
    truth = {u: np.exp(-LEVELS[k] * ages[u]) for u, k in UNITS.items()}
    count = {u: 100 / 3 * np.array(first.SHARES) for u in UNITS}
    return [
        *second.studied(),
        (FIFTH, "three levels", 100, np.inf, asked, truth, count),
    ]


def fitted(name, x, Z, u, c):
    """The times of the curve of a fit, and the function that gives the
    predicted ``H`` and its standard error at times ``t`` for a unit of
    covariates ``at``, as the model's ``cb`` takes them."""
    if name == "AdditiveHazards":
        model = sp.AdditiveHazards.fit(x, Z, c=c)

        def curve(t, at):
            H, se = model._hazard_with_se(t, np.tile(at, (t.size, 1)))
            past = t > model.x[-1]
            return np.where(past, np.nan, H), np.where(past, np.nan, se)

    elif name == "AalenAdditive":
        model = sp.AalenAdditive.fit(x, Z, c=c)

        def curve(t, at):
            H, _, rows, _ = model._cumulative_hazard(t, [at])
            return H, model._H_se(t, rows)

    else:
        added = list(range(Z.shape[1]))
        model = sp.CoxAalen.fit(x, np.c_[Z, u], c=c, additive=added)

        def curve(t, at):
            H, est, X, Zm, _, risk = model._cumulative_hazard(t, [[*at, 0.0]])
            return H, model._H_se(t, X, Zm, est, risk)

    return np.asarray(model.x, dtype=float), curve


def bounds(H, se, scale, side):
    """The bounds of the survival on ``scale``, both ends (1 or 0 where the
    side has none)."""
    if scale in first.SCALES:
        return first.bounds(H, se, scale, side)
    high = first.bounds(H, se, "log", side)[1]
    low = first.bounds(H, se, "log-log", side)[0]
    if scale == "mixed" or side == "upper":
        return low, high
    z = norm.isf(0.025 if side == "two-sided" else 0.05)
    if scale == "joined":
        near = H < se
        end = H + se * np.expm1(z)
    else:
        near = H < z * se
        end = np.e * z * se
    return np.where(near, np.exp(-end), low), high


def median(times, H, se, scale):
    """The two ends of ``quantile_cb(0.5)``, as ``CoxAalen`` reads them from
    its band at ``times``; the last time, or infinity, where one is open."""
    low, high = bounds(H, se, scale, "two-sided")
    down, up = np.flatnonzero(low <= 0.5), np.flatnonzero(high < 0.5)
    return (
        times[down[0]] if down.size else times[-1],
        times[up[0]] if up.size else np.inf,
    )


def replicate(job):
    """For a sample: ``{(model, unit): (H, se)}`` at the ages, ``{(model,
    scale): (bands above 0.9, those that are empty)}`` and ``{(unit, scale):
    the interval of the median life}``."""
    warnings.simplefilter("ignore")
    design, N, r, end, asked = job
    out, empty, lives = {}, defaultdict(lambda: np.zeros(2)), {}
    for name in MODELS:
        extra = [1] if name == "CoxAalen" else []
        rng = np.random.default_rng([SEED, design, N, r, *extra])
        if design == FIFTH:
            x, Z, u, c = fifth(name, rng, N)
        elif design == second.FOURTH:
            x, Z, u, c = second.fourth(name, rng, N, end)
        else:
            x, Z, u, c = second.earlier(name, rng, design, N, end)
        try:
            times, curve = fitted(name, x, Z, u, c)
        except ValueError:
            for unit, (t, _) in asked.items():
                out[name, unit] = np.full((2, t.size), np.nan)
            continue
        for unit, (t, at) in asked.items():
            out[name, unit] = np.array(curve(t, at))
            H, se = curve(times, at)
            there = ~(np.isnan(H) | np.isnan(se))
            H, se, on = H[there], se[there], times[there]
            sure = np.exp(-H) > 0.9
            for scale in SCALES:
                low = bounds(H[sure], se[sure], scale, "two-sided")[0]
                empty[name, scale] += sure.sum(), (low < 0.01).sum()
                if design == FIFTH and name == "CoxAalen":
                    lives[unit, scale] = median(on, H, se, scale)
    return out, dict(empty), lives


def run(samples: int) -> tuple:
    """The cells, as ``additive_band_scale.run`` gives them; ``{(model,
    scale): share of empty bands}``, ``None`` for the three models together;
    and ``{(unit, scale): (coverage of the median life, median of its lower
    end over the truth)}``."""
    cells, empty, lives = [], defaultdict(lambda: np.zeros(2)), {}
    with ProcessPoolExecutor() as pool:
        for design, name, N, end, asked, truth, count in studied():
            jobs = [(design, N, r, end, asked) for r in range(samples)]
            found = list(pool.map(replicate, jobs, chunksize=25))
            for _, some, _ in found:
                for (model, scale), pair in some.items():
                    empty[model, scale] += pair
                    empty[None, scale] += pair
            if design == FIFTH:
                for unit, k in UNITS.items():
                    true = np.log(2) / LEVELS[k]
                    for scale in SCALES:
                        ends = [f[2][unit, scale] for f in found if f[2]]
                        lo, hi = np.array(ends).T
                        lives[unit, scale] = (
                            np.mean((lo <= true) & (true <= hi)),
                            np.median(lo) / true,
                        )
            for model in MODELS:
                for unit, (ages, _) in asked.items():
                    pairs = [f[0][model, unit] for f in found]
                    H, se = np.stack(pairs, axis=1)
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
    share = {key: v[1] / max(v[0], 1) for key, v in empty.items()}
    return cells, share, lives


def verdict(cells: list, empty: dict, lives: dict) -> list:
    """The lines of the rule's answer."""
    used = [cell for cell in cells if first.judged(cell)]
    lines = [f"{len(used)} of {len(cells)} ages judged, 3 sides each"]
    least, short, wide, ratio = {}, {}, {}, {}
    for scale in SCALES:
        value, cell, side = min(
            ((c[7][scale, side], c, side) for c in used for side in SIDES),
            key=lambda v: v[0],
        )
        least[scale] = value
        short[scale] = [
            sum(c[7][scale, side] < 0.93 for c in used) for side in SIDES
        ]
        wide[scale] = np.mean([c[8][scale] for c in used])
        means = [np.mean([c[7][scale, side] for c in used]) for side in SIDES]
        both = [
            c
            for c in used
            if min(c[7][s, "two-sided"] for s in ("log-log", scale)) >= 0.93
        ]
        ratio[scale] = np.mean([c[8][scale] for c in both]) / np.mean(
            [c[8]["log-log"] for c in both]
        )
        lines += [
            f"{scale:8s} lowest coverage {value:.3f} ({cell[0]}, {cell[1]}, "
            f"N={cell[2]}, {cell[3]}, age {cell[4]:.3g}, {side}); ages below "
            "0.93: "
            + ", ".join(f"{s} {k}" for s, k in zip(SIDES, short[scale]))
            + f", in all {sum(short[scale])}; mean coverage: "
            + ", ".join(f"{s} {m:.3f}" for s, m in zip(SIDES, means)),
            f"{'':8s} mean width {wide[scale]:.3f}; over log-log's "
            f"{ratio[scale]:.3f} ({len(both)} ages where both cover 0.93 or "
            "more); empty bands: "
            + ", ".join(f"{m} {empty[m, scale]:.4f}" for m in MODELS)
            + f", in all {empty[None, scale]:.4f}",
            f"{'':8s} the median life, coverage and median lower end over the "
            "truth: "
            + ", ".join(
                f"{unit} {lives[unit, scale][0]:.3f} "
                f"{lives[unit, scale][1]:.3f}"
                for unit in UNITS
            ),
        ]
    others, passed = ("log-log", "log"), []
    for scale in CANDIDATES:
        asked = (
            all(least[scale] > least[s] for s in others),
            all(
                all(m <= k for m, k in zip(short[scale], short[s]))
                and sum(short[scale]) < sum(short[s])
                for s in others
            ),
            ratio[scale] <= 1.5,
            all(empty[m, scale] < 0.01 for m in MODELS),
        )
        lines.append(
            f"{scale}: "
            + ", ".join(
                f"{k}. {'yes' if v else 'no'}" for k, v in enumerate(asked, 1)
            )
        )
        if all(asked):
            passed.append(scale)
    best = (
        min(passed, key=lambda s: (empty[None, s], wide[s]))
        if passed
        else "log-log with the lower end of joined"
    )
    lines.append(f"the default by the rule: {best}")
    return lines


def table(cells: list) -> list:
    names = " ".join(f"{s:>7s}" for s in SCALES)
    lines = [
        f"{'model':15s} {'design':12s} {'N':>3s}  {'unit':6s} {'age':>7s} "
        f"{'failures':>8s} {'no band':>7s} | two-sided: {names} | "
        f"lower:     {names} | upper:     {names} | width:     {names}"
    ]
    for cell in cells:
        model, design, N, unit, t, count, none, cover, width = cell
        parts = [
            f"{model:15s} {design:12s} {N:3d}  {unit:6s} {t:7.3f} "
            f"{count:7.1f}{' ' if first.judged(cell) else '*'} {none:7.3f}"
        ]
        for side in SIDES:
            values = " ".join(f"{cover[s, side]:7.3f}" for s in SCALES)
            parts.append(" " * 11 + values)
        parts.append(" " * 11 + " ".join(f"{width[s]:7.3f}" for s in SCALES))
        lines.append(" | ".join(parts))
    lines.append(
        "(* not judged: fewer than 5 failures expected by the age, or no band "
        "in more than half of the samples)"
    )
    return lines


if __name__ == "__main__":
    count = int(sys.argv[1]) if len(sys.argv) > 1 else SAMPLES
    results = run(count)
    text = "\n".join(table(results[0]) + [""] + verdict(*results)) + "\n"
    print(text)
    if count == SAMPLES:
        Path(__file__).with_suffix(".txt").write_text(text)
