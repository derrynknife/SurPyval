"""Coverage of the Bayesian regressions' credible intervals (the Laplace
engine): a proportional hazards, an accelerated failure time, a
proportional odds and an additive hazards model.

If the parameters are drawn from the priors and the data from them, an
exact posterior's 90% interval holds the truth in 90% of replicates; this
measures what the normal approximation costs.

The rules and seeds were fixed before the first run (25 Nov 2026):

- 300 replicates per scenario; replicate ``r`` draws the true parameters
  from the priors and simulates its data with seed ``47100 + r``;
- each parameter's 90% two-sided interval (5% to 95% points) holds the
  truth in 0.90 +- 0.05 of replicates (three standard errors at 300);
- a replicate whose fit refuses fails the scenario.

The design is fixed for every replicate: 40 units, the covariate evenly
spaced from -1 to 1, and Type I censoring at a time from the priors'
central model (every parameter at its prior median), so that it does not
depend on the truth.

The proportional odds and additive hazards scenarios were added on 7 Dec
2026 under the same rules and seeds, before their first run. The
additive model's priors keep its hazard, ``failure_rate + beta z``, above 0
for every draw that matters (the coefficient's prior standard deviation
is a tenth of the rate's prior median): a truth with a negative hazard
at a covariate in the design is not a model, and would fail to simulate.

That scenario stays far from the edge of the additive model's support
and checks parameters only, so a second study follows it,
``test_additive_hazards_near_the_edge``, with rules of its own fixed
before its first run (7 Dec 2026, after the review of the fit): one
truth near the edge, the default priors, and the credible interval of
``sf`` at covariates of the data.

- The truth: an exponential baseline with rate 0.01 and a coefficient of
  -0.008, so the hazard falls from 0.01 at ``z = 0`` to 0.002 at ``z =
  1``; 60 units with ``z`` evenly spaced from 0 to 1, censored at 200.
  Replicate ``r`` is simulated with seed ``47400 + r``; 300 replicates.
- The fit: ``ExponentialAH.fit_bayes(x, Z, c)``, no priors given.
- A fit whose maximum is on the edge of the support is refused (a gap
  of the engine, by design). Refusals are counted and printed; more
  than a quarter of the replicates refused fails the study, as it would
  then say little.
- Of the fits made: no end of a 90% credible interval of ``sf(100)`` at
  ``z`` = 0, 0.5 or 1 may be outside [0, 1]; and each of the three
  intervals holds the true ``sf(100)`` in 0.90 +- 0.05 of the fits. These
  are intervals of a posterior with weak default priors, conditional on
  the fit not being refused, so their frequentist coverage is not
  guaranteed: a shortfall is reported with its numbers, not tuned away.
"""

import functools
import warnings

import numpy as np
import pytest
from scipy import stats

import surpyval as sp
from surpyval.tests.calibration._covers import covers
from surpyval.tests.calibration._credible import (
    CURVES,
    check_functions,
    intervals,
    regression_answers,
)
from surpyval.tests.calibration._montecarlo import (
    check_rate,
    smoke_reps,
    smoke_run,
)

#: The code this study checks: a change to it re-runs the study in
#: the release run (.github/calibration_plan.py).
MODULES = (
    "surpyval/univariate/parametric/distributions/lognormal.py",
    "surpyval/univariate/parametric/distributions/normal.py",
    "surpyval/univariate/regression/_fit_skeleton.py",
    "surpyval/univariate/regression/_penalised_fit.py",
    "surpyval/univariate/regression/_regression_fitter.py",
    "surpyval/univariate/regression/accelerated_failure_time/",
    "surpyval/univariate/regression/additive_hazards/",
    "surpyval/univariate/regression/proportional_odds/",
    "surpyval/univariate/parametric/distributions/exponential.py",
    "surpyval/univariate/parametric/distributions/weibull.py",
    "surpyval/univariate/regression/proportional_hazards/",
    "surpyval/univariate/regression/regression_data.py",
    "surpyval/univariate/regression/tvc_fit.py",
)
#: The bounds this study covers (_covers.py).
COVERS = (
    *(
        covers(
            f"test_laplace_regression_coverage[{name}]",
            f"{name}[bayes]",
            "param_cri",
            "credible",
        )
        for name in ("WeibullPH", "WeibullPO", "ExponentialAH")
    ),
    *(
        covers(
            f"test_credible_intervals_of_functions[{name}]",
            f"{name}[bayes]",
            (*CURVES, "quantile_cri:qf"),
            "credible",
        )
        for name in ("WeibullPH", "WeibullPO", "ExponentialAH")
    ),
    covers(
        "test_additive_hazards_near_the_edge",
        "ExponentialAH[bayes]",
        "cri:sf",
        "credible",
    ),
)

pytestmark = pytest.mark.calibration

REPS = smoke_reps(300)
LEVEL = 0.90
TOLERANCE = 0.05
N = 40
Z = np.linspace(-1.0, 1.0, N)[:, None]

SCENARIOS = {
    "WeibullPH": dict(
        fitter=sp.WeibullPH,
        priors={
            "alpha": sp.LogNormal.from_params([np.log(100.0), 0.3]),
            "beta": sp.LogNormal.from_params([np.log(1.5), 0.2]),
            "coef_0": sp.Normal.from_params([0.0, 0.5]),
        },
        # the central model's 70% quantile at Z = 0
        censor=lambda: 100.0 * (-np.log(0.3)) ** (1 / 1.5),
    ),
    "LogNormalAFT": dict(
        fitter=sp.LogNormalAFT,
        priors={
            "mu": sp.Normal.from_params([4.0, 0.3]),
            "sigma": sp.LogNormal.from_params([np.log(0.5), 0.2]),
            "coef_0": sp.Normal.from_params([0.0, 0.5]),
        },
        censor=lambda: float(np.exp(4.0 + 0.5 * stats.norm.ppf(0.7))),
    ),
    "WeibullPO": dict(
        fitter=sp.WeibullPO,
        priors={
            "alpha": sp.LogNormal.from_params([np.log(100.0), 0.3]),
            "beta": sp.LogNormal.from_params([np.log(1.5), 0.2]),
            "coef_0": sp.Normal.from_params([0.0, 0.5]),
        },
        # the central model's 70% quantile at Z = 0
        censor=lambda: 100.0 * (-np.log(0.3)) ** (1 / 1.5),
    ),
    "ExponentialAH": dict(
        fitter=sp.ExponentialAH,
        priors={
            "failure_rate": sp.LogNormal.from_params([np.log(0.01), 0.2]),
            "coef_0": sp.Normal.from_params([0.0, 0.001]),
        },
        # the central model's 70% quantile at Z = 0
        censor=lambda: -np.log(0.3) / 0.01,
    ),
}


def _truth(priors, names, rng):
    return np.array(
        [float(priors[k].random(1, random_state=rng)[0]) for k in names]
    )


#: The credible intervals of functions kept from a run's fits
#: (_credible.py), by the scenario.
FUNCTIONS: dict = {}
WITH_FUNCTIONS = ("WeibullPH", "WeibullPO", "ExponentialAH")


@functools.cache
def coverage(name):
    spec = SCENARIOS[name]
    fitter, priors, censor = spec["fitter"], spec["priors"], spec["censor"]()
    template = fitter.fit(np.linspace(10.0, 300.0, N), Z)
    names = list(template.parameter_names)
    hits = {k: [] for k in names}
    refused, ks = [], []
    for r in range(REPS):
        rng = np.random.default_rng(47100 + r)
        theta = _truth(priors, names, rng)
        life, _ = template.with_params(theta).random(1, Z, random_state=rng)
        x = np.minimum(life, censor)
        c = (life > censor).astype(int)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model = fitter.fit_bayes(x, Z, c, priors=priors)
        except ValueError as e:
            refused.append((r, str(e)[:120]))
            continue
        ks.append(model.diagnostics["pareto_k"])
        for k, p in enumerate(names):
            lo, hi = model.param_cri(p, alpha_ci=1 - LEVEL)
            hits[p].append(lo <= theta[k] <= hi)
        if name in WITH_FUNCTIONS:
            FUNCTIONS.setdefault(name, []).append(
                intervals(model, regression_answers(name, theta))
            )
    return {k: float(np.mean(v)) for k, v in hits.items()}, refused, ks


@pytest.mark.parametrize("name", list(SCENARIOS))
def test_laplace_regression_coverage(name):
    cover, refused, ks = coverage(name)
    print(
        f"{name}: coverage "
        + ", ".join(f"{k} {v:.3f}" for k, v in cover.items())
        + f"; Pareto k median {np.median(ks):.2f}"
    )
    assert not refused, f"{name}: {len(refused)} refused: {refused[:3]}"
    if smoke_run():
        for k, v in cover.items():
            check_rate(v * REPS, REPS, LEVEL, f"{name} {k}", slack=0.0)
        return
    bad = {k: v for k, v in cover.items() if abs(v - LEVEL) > TOLERANCE}
    assert not bad, f"{name}: 90% coverage {bad}"


#: The intervals of functions that miss their rule, kept as strict
#: expected failures of that line alone: ``{line: (coverage, why)}``.
RECORDED = {
    "WeibullPH df": (
        251 / 300,
        "Recorded 25 December 2026: 0.837 against a lower limit of 0.838. "
        "A real, small shortfall of the Laplace fit at n = 40: on 1,200 "
        "fresh replicates (an investigation, not the study) it covered "
        "0.869, 3.6 standard errors below 0.90",
    ),
}


@pytest.mark.parametrize("name", WITH_FUNCTIONS)
def test_credible_intervals_of_functions(name):
    """``cri`` and ``quantile_cri`` of the same fits (_credible.py)."""
    coverage(name)
    check_functions(name, FUNCTIONS[name], RECORDED)


EDGE_RATE, EDGE_COEF = 0.01, -0.008
EDGE_N, EDGE_CENSOR, EDGE_T = 60, 200.0, 100.0
EDGE_Z = (0.0, 0.5, 1.0)
EDGE_REFUSED = 0.25


def near_the_edge():
    """(coverage of sf(100) at each z, share of interval ends outside
    [0, 1], refusals) over the replicates."""
    Zs = np.linspace(0.0, 1.0, EDGE_N)[:, None]
    truth = np.exp(-(EDGE_RATE + EDGE_COEF * np.array(EDGE_Z)) * EDGE_T)
    hits, outside, refused = [], 0, []
    for r in range(REPS):
        rng = np.random.default_rng(47400 + r)
        life = rng.exponential(1.0 / (EDGE_RATE + EDGE_COEF * Zs[:, 0]))
        x = np.minimum(life, EDGE_CENSOR)
        c = (life > EDGE_CENSOR).astype(int)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model = sp.ExponentialAH.fit_bayes(x, Zs, c)
                bands = np.array(
                    [
                        np.ravel(model.cri(EDGE_T, [[z]], alpha_ci=1 - LEVEL))
                        for z in EDGE_Z
                    ]
                )
        except ValueError as e:
            refused.append((r, str(e)[:80]))
            continue
        outside += int(np.any(bands < 0) or np.any(bands > 1))
        hits.append((bands[:, 0] <= truth) & (truth <= bands[:, 1]))
    return np.mean(hits, axis=0), outside, refused


def test_additive_hazards_near_the_edge():
    cover, outside, refused = near_the_edge()
    fitted = REPS - len(refused)
    print(
        "ExponentialAH near the edge: "
        f"{len(refused)} of {REPS} refused; of the {fitted} fitted, "
        f"{outside} with an interval end outside [0, 1]; coverage of "
        "sf(100) at z = "
        + ", ".join(f"{z:g}: {v:.3f}" for z, v in zip(EDGE_Z, cover))
    )
    if smoke_run():
        label = "ExponentialAH near the edge"
        check_rate(
            len(refused), REPS, EDGE_REFUSED, label + " refused", 0.0, "upper"
        )
        assert outside == 0, f"{outside} fits with an interval outside [0, 1]"
        for z, v in zip(EDGE_Z, cover):
            check_rate(v * fitted, fitted, LEVEL, f"{label} z={z:g}", 0.0)
        return
    assert (
        len(refused) <= EDGE_REFUSED * REPS
    ), f"{len(refused)} of {REPS} refused: {refused[:3]}"
    assert outside == 0, f"{outside} fits with an interval outside [0, 1]"
    bad = {
        z: float(v)
        for z, v in zip(EDGE_Z, cover)
        if abs(v - LEVEL) > TOLERANCE
    }
    assert not bad, f"90% coverage of sf(100) at z: {bad}"
