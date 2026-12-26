"""Coverage of the likelihood-ratio bounds of the additive hazards
regressions, ``h(t | Z) = h0(t) + beta'Z``.

**An effect that adds hazard.** Coefficients 0.05 and 0.03 on a 0/1
covariate (half the units) and the size of a normal one, censored
uniformly on (0, 25). 95% two-sided ``method="lr"`` bounds of every
parameter (``param_cb``) and of the survival and the hazard at 6 for Z =
(1, 0.5) (``cb``), n = 200 and n = 40:

- ``WeibullAH``, baseline Weibull(10, 1.5): 500 replicates each, seeds
  160211 (n = 200) and 160212 (n = 40);
- ``AH(Gompertz)``, baseline hazard ``0.05 exp(0.1 t)``: 500 each, seeds
  160215 and 160216;
- ``AH(Rayleigh)``, baseline scale 7: 500 each, seeds 160217 and 160218;
- ``ExponentialAH``, baseline rate 0.1: n = 200 only, 300 replicates, seed
  160219, the parameters, the survival and the 10% quantile
  (``quantile_cb``).

**No effect** (``WeibullAH``). Two equal groups with the same Weibull(10,
2) lives, all observed: the coefficient is 0. The bound of the
coefficient, n = 200 and n = 40, 500 replicates each, seeds 160213 and
160214.

A shortfall is expected in this last study. With a Weibull shape of 2 or
more the information about a coefficient near 0 is infinite (the baseline
hazard starts from 0, where the earliest failures say most about an added
constant), so the likelihood ratio does not have the chi-squared
distribution its cut-off is taken from. The search for the ends is right;
the law is not. Simulated beforehand on other seeds, 10,000 samples a
size, the interval held the truth 0.919 of the time at n = 200 and 0.905
at n = 40, about the rule's lower limit, 0.911.

Replicate ``r`` of a study is drawn from ``[seed, r]``. The rule is
``check_coverage``'s: within three Monte Carlo standard errors plus 0.01 of
0.95 (0.95 +- 0.039 at 500 replicates, 0.048 at 300), a nan bound a miss. An
interval with no finite end holds any truth: it counts as a hit, as the rule
has it, and the number of them is printed. The designs, seeds, replicates and
the rule were fixed before any run. (The Gompertz and the Rayleigh baselines
are not cases of the conformance registry, so ``COVERS`` does not name them.)
"""

import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval.tests._helpers import random_right_censoring
from surpyval.tests.calibration._covers import covers
from surpyval.tests.calibration._functions import (
    Truth,
    check_lines,
    replicates,
    with_truth,
)
from surpyval.tests.calibration._montecarlo import smoke_reps

#: The code this study checks: a change to it re-runs the study in
#: the release run (.github/calibration_plan.py).
MODULES = (
    "surpyval/_likelihood_ratio/",
    "surpyval/univariate/parametric/distributions/",
    "surpyval/univariate/regression/",
)
#: The bounds this study covers (_covers.py).
COVERS = (
    *(
        covers(
            f"test_an_effect_that_adds_hazard[Weibull-{n}]",
            "WeibullAH",
            ("param_cb", "cb:sf", "cb:hf"),
            "lr",
            f"n = {n}",
        )
        for n in (200, 40)
    ),
    *(
        covers(
            f"test_no_effect[{n}]",
            "WeibullAH",
            "param_cb",
            "lr",
            f"a coefficient of 0 with shape 2, n = {n}: a shortfall is "
            "expected",
        )
        for n in (200, 40)
    ),
    covers(
        "test_exponential_baseline",
        "ExponentialAH",
        ("param_cb", "cb:sf", "quantile_cb:qf"),
        "lr",
    ),
)

pytestmark = pytest.mark.calibration

COEFS = np.array([0.05, 0.03])
ASKED = np.array([1.0, 0.5])
T, P = 6.0, 0.1
UPPER = 1000.0
#: {baseline: (its H0, its parameters, {n: seed})}
BASELINES = {
    "Weibull": (
        lambda t: (t / 10.0) ** 1.5,
        {"alpha": 10.0, "beta": 1.5},
        {200: 160211, 40: 160212},
    ),
    "Gompertz": (
        lambda t: 0.5 * np.expm1(0.1 * t),
        {"shape": 0.1, "rate": 0.05},
        {200: 160215, 40: 160216},
    ),
    "Rayleigh": (
        lambda t: 0.5 * (t / 7.0) ** 2,
        {"sigma": 7.0},
        {200: 160217, 40: 160218},
    ),
    "Exponential": (
        lambda t: 0.1 * t,
        {"failure_rate": 0.1},
        {200: 160219},
    ),
}
NO_EFFECT = {200: 160213, 40: 160214}


def _lives(rng, H, Z):
    """``H0(t) + (beta'Z) t = E`` with E exponential, by bisection."""
    e, added = rng.exponential(size=len(Z)), Z @ COEFS
    lo, hi = np.zeros(len(Z)), np.full(len(Z), 200.0)
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        below = H(mid) + added * mid < e
        lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
    return 0.5 * (lo + hi)


def _fitter(baseline):
    if baseline in ("Weibull", "Exponential"):
        return getattr(sp, f"{baseline}AH")
    return sp.AH(getattr(sp, baseline))


def _asked(baseline):
    """The bounds asked for, ``(label, model -> bound)``."""
    names = [*BASELINES[baseline][1], "coef_0", "coef_1"]
    out = [
        (
            f"param_cb {p}",
            lambda m, p=p: m.param_cb(p, method="lr"),
        )
        for p in names
    ]
    z = ASKED[None, :]
    out.append((f"sf({T:g})", lambda m: m.cb(T, z, on="sf", method="lr")))
    if baseline == "Exponential":
        out.append(
            (f"quantile {P}", lambda m: m.quantile_cb(P, z, method="lr"))
        )
    else:
        out.append((f"hf({T:g})", lambda m: m.cb(T, z, on="hf", method="lr")))
    return out


def _truth(baseline):
    H, params, _ = BASELINES[baseline]
    life = Truth(lambda t: H(t) + float(ASKED @ COEFS) * t, UPPER)
    last = life.qf(P) if baseline == "Exponential" else life.hf(T)
    return [*params.values(), *COEFS, life.sf(T), last]


def _added(job):
    baseline, n, r = job
    warnings.simplefilter("ignore")  # (in the replicate's own process)
    H, _, seeds = BASELINES[baseline]
    rng = np.random.default_rng([seeds[n], r])
    Z = np.column_stack([rng.binomial(1, 0.5, n), np.abs(rng.normal(size=n))])
    x, c = random_right_censoring(_lives(rng, H, Z), rng, 25.0)
    model = _fitter(baseline).fit(x, Z, c=c)
    return [np.ravel(bound(model)) for _, bound in _asked(baseline)]


_GOMPERTZ = (
    "Recorded 25 December 2026, against a lower limit of 0.911. A real "
    "shortfall at 40 units (about 29 failures) for four parameters: on 800 "
    "fresh samples (an investigation, not the study) the shape's bound "
    "covered 0.888 and the rate's 0.906. In 67% of those the fit warned "
    "that the likelihood has no highest point; the shape's covered 0.866 "
    "in them and 0.931 in the rest"
)
#: The lines that miss the rule, kept as strict expected failures of that
#: line alone: ``{line: (coverage, why)}``.
RECORDED = {
    "GompertzAH lr n=40 param_cb shape": (0.896, _GOMPERTZ),
    "GompertzAH lr n=40 param_cb rate": (0.906, _GOMPERTZ),
    "WeibullAH lr no effect n=40 param_cb coef_0": (
        0.904,
        "Recorded 25 December 2026: 0.904 against a lower limit of 0.911, "
        "as expected before the run (0.905 on 10,000 other samples): the "
        "chi-squared cut-off does not hold for a coefficient of 0 with a "
        "Weibull shape of 2 or more (see the module's description)",
    ),
}


def _check(out, truth, labels):
    check_lines(with_truth(out, truth), labels, 0.95, RECORDED)


def _study(baseline, n, reps):
    out = replicates(_added, [(baseline, n, r) for r in range(reps)])
    labels = [f"{baseline}AH lr n={n} {what}" for what, _ in _asked(baseline)]
    _check(out, _truth(baseline), labels)


@pytest.mark.parametrize("n", [200, 40])
@pytest.mark.parametrize("baseline", ["Weibull", "Gompertz", "Rayleigh"])
def test_an_effect_that_adds_hazard(baseline, n):
    _study(baseline, n, smoke_reps(500))


def test_exponential_baseline():
    _study("Exponential", 200, smoke_reps(300))


def _nothing_added(job):
    n, r = job
    warnings.simplefilter("ignore")  # (in the replicate's own process)
    rng = np.random.default_rng([NO_EFFECT[n], r])
    Z = np.repeat([0.0, 1.0], n // 2)[:, None]
    model = sp.WeibullAH.fit(10.0 * rng.weibull(2.0, n), Z)
    return [np.ravel(model.param_cb("coef_0", method="lr"))]


@pytest.mark.parametrize("n", [200, 40])
def test_no_effect(n):
    # A shortfall is expected here: see the module's description.
    out = replicates(_nothing_added, [(n, r) for r in range(smoke_reps(500))])
    _check(out, [0.0], [f"WeibullAH lr no effect n={n} param_cb coef_0"])
