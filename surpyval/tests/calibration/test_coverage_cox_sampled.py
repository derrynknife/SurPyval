"""The bounds of the curves of Cox fits to samples of a cohort
(``CaseCohortModel.cb``, ``NestedCaseControlModel.cb``) against the true
curve.

A cohort of 1000: ``z0`` standard normal, ``z1`` 1 for 40%, cumulative
hazard ``0.25 (t / 10)^1.5 exp(0.6 z0 - 0.4 z1)``, followed to a uniform
time on (6, 12). Half enter at 0 and half at a uniform time on (0, 3);
those who fail before they enter are never seen. Times are on a grid of
0.2 (a failure within an interval is recorded at its end, an entry at the
start of its own), so there are ties, and the survival at a grid time is
exactly the continuous curve's.

From each cohort:

- a case-cohort sample, 15% of the cohort at random and every case:
  Prentice's fit and Lin-Ying's; and one of 15% drawn within the two
  levels of ``z1`` (10% and 22.5%), Borgan II's;
- a nested case-control sample, two controls for each case, a tied case
  in one set with the others of its time: the exact likelihood, with
  ``at_risk``.

**Coverage** of the 95% two-sided bounds (the default ``log-log`` scale)
on the survival at t = 4 and 8, at ``z = (0, 0)`` and ``(1.5, 1)``. Slack
0.02: the intervals are large-sample, and the Cox model's coefficient is
that of the continuous time, the data being grouped.

A sample with nobody of the subcohort at risk at some case's time is
refused by Prentice's fit, as documented. It is left out of that method's
coverage and counted; more than 5% of them fails the study.

The study is 1000 replicates. Seed 20261225. The design, seed and rules
were fixed before the first run, but for the rule on refused samples: the
first run stopped at one, before any coverage was computed, and the rule
was added then, the design and seed unchanged.
"""

import numpy as np

from surpyval import CoxPH
from surpyval.tests.calibration._covers import covers
from surpyval.tests.calibration._montecarlo import check_coverage, smoke_reps

#: The code this study checks: a change to it re-runs the study in
#: the release run (.github/calibration_plan.py).
MODULES = (
    "surpyval/univariate/regression/proportional_hazards/case_cohort.py",
    "surpyval/univariate/regression/proportional_hazards/_sampled_curves.py",
    "surpyval/univariate/regression/proportional_hazards/_curve_variance.py",
    "surpyval/univariate/regression/proportional_hazards/_weighted_cox.py",
    "surpyval/univariate/regression/proportional_hazards/cox_likelihood.py",
    "surpyval/univariate/regression/proportional_hazards/cox_ph.py",
    "surpyval/univariate/regression/semi_parametric_regression_model.py",
)
#: The bounds this study covers (_covers.py).
COVERS = (
    covers(
        "test_sampled_cohort_curve_coverage",
        ("CoxPH[case-cohort]", "CoxPH[nested case-control]"),
        "cb:sf",
        "wald",
    ),
)

N = 1000
REPS = smoke_reps(1000)
SEED = 20261225
BETA = np.array([0.6, -0.4])
TIMES = np.array([4.0, 8.0])
ROWS = np.array([[0.0, 0.0], [1.5, 1.0]])
GRID = 0.2


def _truth():
    H = 0.25 * (TIMES / 10) ** 1.5
    return np.exp(-H * np.exp(ROWS @ BETA)[:, None])


def _cohort(rng):
    z = np.column_stack([rng.normal(size=N), rng.random(N) < 0.4])
    t = 10 * (4 * rng.exponential(size=N) * np.exp(-(z @ BETA))) ** (1 / 1.5)
    end = rng.uniform(6, 12, N)
    tl = np.where(rng.random(N) < 0.5, rng.uniform(0, 3, N), 0.0)
    # Grid steps, whole numbers, so that equal times are equal
    t, end, tl = np.ceil(t / GRID), np.floor(end / GRID), np.floor(tl / GRID)
    seen = t > tl
    x, c = np.minimum(t, end), (t > end).astype(int)
    return x[seen] * GRID, z[seen], c[seen], tl[seen] * GRID


def _matched(rng, x, z, c, tl):
    unit, case, sets, times, size = [], [], [], [], []
    for s, t in enumerate(np.unique(x[c == 0])):
        at = np.flatnonzero((tl < t) & (t <= x))
        dying = (x[at] == t) & (c[at] == 0)
        dead, rest = at[dying], at[~dying]
        k = min(2 * dead.size, rest.size)
        drawn = rng.choice(rest, k, replace=False)
        unit += [*dead, *drawn]
        case += [1] * dead.size + [0] * k
        sets += [s] * (dead.size + k)
        times += [t] * (dead.size + k)
        size += [at.size] * (dead.size + k)
    return {
        "Z": z[unit],
        "case": np.array(case),
        "sets": np.array(sets),
        "x": np.array(times),
        "at_risk": np.array(size),
    }


def _fits(rng):
    x, z, c, tl = _cohort(rng)
    n = x.size
    sub = np.zeros(n, bool)
    sub[rng.choice(n, round(0.15 * n), replace=False)] = True
    level = z[:, 1].astype(int)
    within = np.zeros(n, bool)
    for g, share in ((0, 0.10), (1, 0.225)):
        idx = np.flatnonzero(level == g)
        within[rng.choice(idx, round(share * idx.size), replace=False)] = True

    def fit(drawn, size, method, **kw):
        keep = drawn | (c == 0)
        kw = {k: v[keep] for k, v in kw.items()}
        try:
            return CoxPH.fit_case_cohort(
                x[keep],
                z[keep],
                drawn[keep],
                size,
                c=c[keep],
                tl=tl[keep],
                method=method,
                **kw,
            )
        except ValueError as error:
            if "no subcohort member is at risk" not in str(error):
                raise
            return None

    sizes = {g: int(np.sum(level == g)) for g in (0, 1)}
    return {
        "Prentice": fit(sub, n, "prentice"),
        "Lin-Ying": fit(sub, n, "lin-ying"),
        "Borgan II": fit(within, sizes, "borgan-ii", sampling_strata=level),
        "nested case-control": CoxPH.fit_nested_case_control(
            **_matched(rng, x, z, c, tl)
        ),
    }


def test_sampled_cohort_curve_coverage():
    rng = np.random.default_rng(SEED)
    bounds: dict = {}
    refused: dict = {}
    for _ in range(REPS):
        for name, model in _fits(rng).items():
            if model is None:
                refused[name] = refused.get(name, 0) + 1
                continue
            bounds.setdefault(name, []).append(
                [model.cb(TIMES, row) for row in ROWS]
            )
    truth = _truth()
    print(f"samples refused, of {REPS}: {refused or 'none'}")
    failures = [
        f"{name}: {count} of {REPS} samples refused"
        for name, count in refused.items()
        if count > max(0.05 * REPS, 1)
    ]
    for name, found in bounds.items():
        got = np.array(found)
        for i, row in enumerate(ROWS):
            for j, t in enumerate(TIMES):
                lo, hi = got[:, i, j, 0], got[:, i, j, 1]
                label = f"{name} sf({t:g}) 95% at z = ({row[0]:g}, {row[1]:g})"
                try:
                    check_coverage(
                        lo, hi, truth[i, j], 0.95, label, slack=0.02
                    )
                except AssertionError as error:
                    failures.append(str(error))
    # (every cell is reported, not the first that fails)
    assert not failures, "\n".join(failures)
