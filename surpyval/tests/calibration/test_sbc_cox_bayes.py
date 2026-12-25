"""Simulation-based calibration of the Bayesian Cox fit,
``CoxPH.fit_bayes`` (Talts et al., 2018; the design of
``test_sbc_bayes.py``).

If the fit is right, then drawing the coefficients and the baseline's
heights from their priors, simulating data from them and fitting gives a
posterior in which the truth is as likely to fall at any rank among the
posterior's draws: the ranks are uniform. That needs proper priors, so
not the fit's default (no prior on the heights, which is Cox's model and
is checked against ``CoxPH`` in ``tests/bayes/test_cox_bayes.py``): each
scenario has a normal prior on every coefficient and a gamma process on
the heights (``baseline_prior``, ``baseline_strength``), on a grid given
by ``breakpoints``.

The rules and seeds were fixed before the first run (DECISIONS.md,
7 Dec 2026):

- 500 replicates per scenario; replicate ``r`` draws the true
  coefficients and heights from the prior and simulates its data with
  seed ``12700 + r``, and takes 999 joint posterior draws
  (``draw_models``) with seed ``13200 + r``;
- the rank of the truth among the draws, for each coefficient, for the
  baseline's cumulative hazard at ``T_H`` and for the survival function
  at ``T_S`` at the covariates ``ROW`` (in the first stratum of a
  stratified fit), in 20 bins, passes a chi-square test of uniformity at
  the 0.001 level;
- the 95% interval's coverage (the truth between the 2.5% and 97.5%
  points of the draws) is within 0.02 of 0.95;
- a replicate whose fit refuses fails the scenario.

The design is fixed for each scenario and does not depend on a
replicate's truth: the covariates (drawn once, with seed ``12600`` plus
the scenario's position), the entry times, the strata, and the end of
follow-up, the grid's last cut (a unit still running then is censored
there).

The prior: each coefficient ``Normal(mean, 0.5)``; the baseline a gamma
process centred on a Weibull's cumulative hazard, ``(t / 10) ** 1.5``,
with strength 5, on the cuts 2, 4, 6, 8, 10, 13 and 16.

Scenarios:

- one coefficient, 40 units (the grid engine);
- two coefficients, 60 units, a third of them entering at time 3
  (delayed entry; the grid engine);
- one coefficient, two strata of 30 units, a baseline each;
- four coefficients, 120 units (the Laplace engine).
"""

import warnings

import numpy as np
import pytest
from scipy import stats

import surpyval as sp
from surpyval.tests.calibration._covers import covers
from surpyval.tests.calibration._montecarlo import (
    check_rate,
    smoke_reps,
    smoke_run,
)

#: The code this study checks: a change to it re-runs the study in
#: the release run (.github/calibration_plan.py).
MODULES = (
    "surpyval/bayes/",
    "surpyval/univariate/parametric/distributions/normal.py",
    "surpyval/univariate/regression/proportional_hazards/",
    "surpyval/univariate/regression/semi_parametric_regression_model.py",
)
#: The bounds this study covers (_covers.py).
COVERS = (
    covers(
        "test_simulation_based_calibration",
        "CoxPH[bayes]",
        ("param_cri", "cri:sf"),
        "credible",
        "with a proper prior on the baseline",
    ),
)

pytestmark = pytest.mark.calibration

REPS = smoke_reps(500)
DRAWS = 999
BINS = 20
SEED_DESIGN = 12600
SEED_TRUTH = 12700
SEED_DRAWS = 13200

CUTS = np.array([0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 13.0, 16.0])
STRENGTH = 5.0
SPREAD = 0.5
T_H = 8.0
T_S = 6.0


def guess(t):
    """The prior's guess of the baseline's cumulative hazard."""
    return (np.asarray(t, dtype=float) / 10.0) ** 1.5


#: label: (coefficients' prior means, units, late entries, strata)
SCENARIOS = {
    "one coefficient": ((0.5,), 40, False, 1),
    "two coefficients, delayed entry": ((0.5, -0.3), 60, True, 1),
    "two strata": ((0.5,), 60, False, 2),
    "four coefficients (Laplace)": ((0.5, -0.3, 0.0, 0.2), 120, False, 1),
}


def design(label):
    """The scenario's covariates, entry times and strata."""
    means, n, late, strata = SCENARIOS[label]
    rng = np.random.default_rng(SEED_DESIGN + sorted(SCENARIOS).index(label))
    Z = rng.normal(size=(n, len(means)))
    if len(means) > 1:
        Z[:, 1] = (Z[:, 1] > 0).astype(float)
    entry = np.where(late & (np.arange(n) % 3 == 0), 3.0, 0.0)
    return Z, entry, np.arange(n) % strata


def cumulative(heights, t):
    """A piecewise-constant hazard's cumulative hazard at ``t``."""
    cum = np.concatenate([[0.0], np.cumsum(heights * np.diff(CUTS))])
    return np.interp(t, CUTS, cum)


def simulate(beta, heights, Z, entry, strata, rng):
    """Lives from the model with coefficients ``beta`` and each
    stratum's ``heights``, each unit seen from its entry (it has not
    failed by then) and censored at the grid's last cut."""
    n = len(Z)
    x = np.empty(n)
    c = np.zeros(n, dtype=int)
    risk = np.exp(Z @ beta)
    need = rng.exponential(size=n)
    for i in range(n):
        h = heights[strata[i]]
        cum = np.concatenate([[0.0], np.cumsum(h * np.diff(CUTS))])
        level = cumulative(h, entry[i]) + need[i] / risk[i]
        if level >= cum[-1]:
            x[i], c[i] = CUTS[-1], 1
        else:
            j = int(np.searchsorted(cum, level, side="right")) - 1
            x[i] = CUTS[j] + (level - cum[j]) / h[j]
    return x, c


def one_replicate(label, r, seed_truth=SEED_TRUTH, seed_draws=SEED_DRAWS):
    """``(ranks, None)`` of the truth among the posterior's draws for
    each quantity, or ``(None, why)`` where the fit refuses."""
    means, n, late, n_strata = SCENARIOS[label]
    Z, entry, strata = design(label)
    rng = np.random.default_rng(seed_truth + r)
    beta = rng.normal(means, SPREAD)
    shape = STRENGTH * np.diff(guess(CUTS))
    rate = STRENGTH * np.diff(CUTS)
    heights = rng.gamma(shape, 1.0 / rate, size=(n_strata, shape.size))
    x, c = simulate(beta, heights, Z, entry, strata, rng)
    names = [f"coef_{k}" for k in range(len(means))]
    priors = {
        name: sp.Normal.from_params([m, SPREAD])
        for name, m in zip(names, means)
    }
    kw = {"stratum": 0} if n_strata > 1 else {}
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = sp.CoxPH.fit_bayes(
                x,
                Z,
                c,
                tl=entry if late else None,
                strata=strata if n_strata > 1 else None,
                priors=priors,
                breakpoints=CUTS[1:],
                baseline_prior=guess,
                baseline_strength=STRENGTH,
            )
            draws = model.draw_models(DRAWS, random_state=seed_draws + r)
    except ValueError as e:
        return None, str(e)[:120]
    row = np.full((1, len(means)), 0.5)
    zero = np.zeros((1, len(means)))
    truth = {name: beta[k] for k, name in enumerate(names)}
    truth["H0"] = cumulative(heights[0], T_H)
    truth["sf"] = np.exp(-np.exp(row[0] @ beta) * cumulative(heights[0], T_S))
    values = {
        name: [m.params[k] for m in draws] for k, name in enumerate(names)
    }
    values["H0"] = [float(m.Hf(T_H, zero, **kw)) for m in draws]
    values["sf"] = [float(m.sf(T_S, row, **kw)) for m in draws]
    return {
        k: int(np.sum(np.asarray(values[k]) < truth[k])) for k in truth
    }, None


def _ranks(label):
    ranks, refused = {}, []
    for r in range(REPS):
        got, why = one_replicate(label, r)
        if got is None:
            refused.append((r, why))
            continue
        for k, v in got.items():
            ranks.setdefault(k, []).append(v)
    return ranks, refused


# The cells (scenario, quantity) whose coverage fails its rule, kept as
# expected failures with the numbers (DECISIONS.md, 7 Dec 2026); the
# rule is not loosened. Only that cell's coverage is excused: its ranks
# must still be uniform, every other cell of its scenario must pass, a
# refused fit fails, and the cell passing its rule fails too (the
# record is then out of date).
_FOUND = {
    ("one coefficient", "coef_0"): (
        "The coefficient's 95% coverage is 0.972, 486 of 500 (rule: "
        "within 0.02 of 0.95). Its ranks are uniform (chi-square p = "
        "0.61), and the scenario's other two cells pass (the baseline's "
        "cumulative hazard 0.940, p = 0.34; sf 0.930, p = 0.66). On "
        "1,000 fresh replicates (seeds 14100 + r and 14600 + r, an "
        "investigation, not the study) the three coverages were 0.940, "
        "0.948 and 0.939 with p = 0.15, 0.42 and 0.86; pooled with "
        "them the cell is 1,426 of 1,500, 0.951. Taken as this seed "
        "set's excursion"
    ),
}


def _check(label, ranks, refused):
    assert not refused, f"{label}: {len(refused)} fits refused: {refused[:3]}"
    failures, excused, stale = [], [], []
    for name, rk in ranks.items():
        rk = np.asarray(rk)
        counts = np.bincount(rk * BINS // (DRAWS + 1), minlength=BINS)
        expected = len(rk) / BINS
        stat = float(np.sum((counts - expected) ** 2 / expected))
        p = float(stats.chi2.sf(stat, BINS - 1))
        cover = float(np.mean((rk >= 25) & (rk < DRAWS + 1 - 25)))
        print(
            f"{label} {name}: chi-square p = {p:.4f}, "
            f"95% coverage {cover:.3f}"
        )
        if p < 0.001:
            failures.append(f"{name}: ranks not uniform (p = {p:.2e})")
        known = (label, name) in _FOUND
        if abs(cover - 0.95) > 0.02:
            (excused if known else failures).append(
                f"{name}: 95% coverage {cover:.3f}"
            )
        elif known:
            stale.append(f"{name}: 95% coverage {cover:.3f} now passes")
    assert not failures, f"{label}: " + "; ".join(failures)
    assert (
        not stale
    ), f"{label}: recorded as failing in _FOUND, but " + "; ".join(stale)
    if excused:
        # the cell still fails its rule: the scenario reports as an
        # expected failure, not as a pass
        why = [_FOUND[(label, said.split(":")[0])] for said in excused]
        pytest.xfail("; ".join(excused) + ". " + " ".join(why))


@pytest.mark.parametrize("label", sorted(SCENARIOS))
def test_simulation_based_calibration(label):
    ranks, refused = _ranks(label)
    if smoke_run():
        # the rank-uniformity test is the full run's; a smoke run checks
        # the 95% coverage of the ranks by the smoke rule
        assert not refused, f"{label}: {len(refused)} refused: {refused[:3]}"
        for name, rk in ranks.items():
            rk = np.asarray(rk)
            hits = np.sum((rk >= 25) & (rk < DRAWS + 1 - 25))
            check_rate(hits, rk.size, 0.95, f"{label} {name} 95%", 0.0)
        return
    _check(label, ranks, refused)


def _uniform(n, cover, rng):
    """Ranks of ``n`` replicates: uniform, with the share ``cover``
    inside the 95% interval."""
    inside = rng.integers(25, DRAWS + 1 - 25, n)
    outside = np.where(
        rng.random(n) < 0.5,
        rng.integers(0, 25, n),
        rng.integers(DRAWS + 1 - 25, DRAWS + 1, n),
    )
    return list(np.where(np.arange(n) < round(cover * n), inside, outside))


def test_the_expected_failure_covers_one_cell_only():
    """The check itself (no fit): with the recorded cell failing as
    recorded it reports an expected failure (not a pass); another cell
    of that scenario failing, the
    recorded cell's ranks not uniform, a refused fit, or the recorded
    cell passing, each fails."""
    rng = np.random.default_rng(12599)
    label = "one coefficient"
    good = {k: _uniform(500, 0.95, rng) for k in ("coef_0", "H0", "sf")}
    as_found = dict(good, coef_0=_uniform(500, 0.972, rng))
    with pytest.raises(pytest.xfail.Exception, match="coverage 0.972"):
        _check(label, as_found, [])
    with pytest.raises(AssertionError, match="H0: 95% coverage"):
        _check(label, dict(as_found, H0=_uniform(500, 0.90, rng)), [])
    with pytest.raises(AssertionError, match="sf: 95% coverage"):
        _check(label, dict(as_found, sf=_uniform(500, 0.99, rng)), [])
    with pytest.raises(AssertionError, match="coef_0: ranks not uniform"):
        _check(label, dict(as_found, coef_0=[10] * 14 + [500] * 486), [])
    with pytest.raises(AssertionError, match="fits refused"):
        _check(label, as_found, [(3, "refused")])
    with pytest.raises(AssertionError, match="now passes"):
        _check(label, good, [])
    with pytest.raises(AssertionError, match="coef_0: 95% coverage"):
        _check("two strata", as_found, [])
